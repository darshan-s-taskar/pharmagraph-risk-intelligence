"""Tests for the end-to-end pipeline orchestrator."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

import run_all


class FakeClock:
    """Deterministic elapsed-time source for orchestration tests."""

    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 1.0
        return self.value


class FakeRunner:
    """Capture subprocess invocations without running pipeline stages."""

    def __init__(self, fail_module: str | None = None, return_code: int = 3) -> None:
        self.fail_module = fail_module
        self.return_code = return_code
        self.calls: list[dict[str, object]] = []

    def __call__(self, command, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append({"command": list(command), **kwargs})
        code = self.return_code if self.fail_module in command else 0
        return subprocess.CompletedProcess(command, code, stdout="hidden", stderr="")


@pytest.fixture()
def project_root(tmp_path: Path) -> Path:
    """Create a tiny repository-shaped root for orchestration tests."""
    (tmp_path / "src").mkdir()
    (tmp_path / "AGENTS.md").write_text("# AGENTS\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "\n".join(
            [
                "project:",
                "  name: PharmaGraph-Integrity",
                "  seed: 42",
                "paths:",
                "  data_dir: data",
                "  results_dir: results",
                "genai:",
                "  reports:",
                "    output_dir: results/reports",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return tmp_path


def _run_with_fake(project_root: Path, runner: FakeRunner) -> tuple[int, str]:
    output = io.StringIO()
    code = run_all.run_pipeline(
        project_root=project_root,
        executable="python-test",
        runner=runner,
        clock=FakeClock(),
        output=output,
    )
    return code, output.getvalue()


def test_verified_stage_order() -> None:
    modules = [stage.module for stage in run_all.build_stage_plan()]
    assert modules == [
        "src.generator.run",
        "src.ledger.run",
        "src.graph.run",
        "src.models.run_baselines",
        "src.models.run_gnn",
        "src.evaluation.compare",
        "src.localization.localizer",
        "src.optimizer.inspection",
        "src.genai.reports",
        "src.genai.consistency",
    ]


def test_all_mandatory_stages_execute_once(project_root: Path) -> None:
    runner = FakeRunner()
    code, _output = _run_with_fake(project_root, runner)
    assert code == 0
    assert len(runner.calls) == len(run_all.build_stage_plan())
    assert [call["command"][2] for call in runner.calls] == [  # type: ignore[index]
        stage.module for stage in run_all.build_stage_plan()
    ]


def test_execution_stops_at_first_failed_mandatory_stage(project_root: Path) -> None:
    runner = FakeRunner(fail_module="src.models.run_gnn", return_code=7)
    code, output = _run_with_fake(project_root, runner)
    assert code == 7
    assert [call["command"][2] for call in runner.calls] == [  # type: ignore[index]
        "src.generator.run",
        "src.ledger.run",
        "src.graph.run",
        "src.models.run_baselines",
        "src.models.run_gnn",
    ]
    assert "Failing stage: 5 - GraphSAGE training and evaluation" in output


def test_later_stages_do_not_execute_after_failure(project_root: Path) -> None:
    runner = FakeRunner(fail_module="src.graph.run")
    _code, _output = _run_with_fake(project_root, runner)
    executed = [call["command"][2] for call in runner.calls]  # type: ignore[index]
    assert "src.models.run_baselines" not in executed
    assert "src.genai.consistency" not in executed


def test_failure_returns_nonzero_exit_code(project_root: Path) -> None:
    runner = FakeRunner(fail_module="src.ledger.run", return_code=9)
    code, output = _run_with_fake(project_root, runner)
    assert code == 9
    assert "Result: FAILURE" in output


def test_successful_execution_returns_zero(project_root: Path) -> None:
    code, output = _run_with_fake(project_root, FakeRunner())
    assert code == 0
    assert "Result: SUCCESS" in output


def test_progress_output_contains_stage_names(project_root: Path) -> None:
    _code, output = _run_with_fake(project_root, FakeRunner())
    for stage in run_all.build_stage_plan():
        assert stage.name in output


def test_elapsed_time_and_final_summary_output_exists(project_root: Path) -> None:
    _code, output = _run_with_fake(project_root, FakeRunner())
    assert "completed in" in output
    assert "Pipeline summary" in output
    assert "Total elapsed time:" in output
    assert "Stages completed: 10 / 10" in output


def test_repository_root_path_handling_uses_project_root(
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    runner = FakeRunner()
    code, _output = _run_with_fake(project_root, runner)
    assert code == 0
    assert {call["cwd"] for call in runner.calls} == {project_root.resolve()}
    assert (project_root / "data").exists()
    assert (project_root / "results" / "reports").exists()


def test_dashboard_is_not_launched_by_default(project_root: Path) -> None:
    runner = FakeRunner()
    _code, output = _run_with_fake(project_root, runner)
    commands = [" ".join(call["command"]) for call in runner.calls]  # type: ignore[arg-type]
    assert all("streamlit" not in command.lower() for command in commands)
    assert "Launch dashboard with: streamlit run dashboard/app.py" in output


def test_restricted_labels_are_not_printed_by_run_all(project_root: Path) -> None:
    _code, output = _run_with_fake(project_root, FakeRunner())
    lowered = output.lower()
    for term in run_all.FORBIDDEN_LOG_TERMS:
        assert term.lower() not in lowered


def test_invalid_repository_root_fails_precisely(tmp_path: Path) -> None:
    output = io.StringIO()
    code = run_all.run_pipeline(
        project_root=tmp_path,
        executable="python-test",
        runner=FakeRunner(),
        clock=FakeClock(),
        output=output,
    )
    assert code != 0
    assert "Repository setup failed" in output.getvalue()
    assert "Repository root validation failed" in output.getvalue()
