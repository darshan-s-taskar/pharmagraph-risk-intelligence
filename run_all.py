"""Run the verified PharmaGraph-Integrity pipeline end to end."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO

from src.config import load_config


FORBIDDEN_LOG_TERMS = (
    "labels_batches.csv",
    "labels_nodes.csv",
    "labels_edges.csv",
    "attack_manifest.csv",
    "true_source_node_id",
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
)


@dataclass(frozen=True)
class PipelineStage:
    """A verified pipeline CLI stage."""

    number: int
    name: str
    module: str
    mandatory: bool = True

    def command(self, executable: str) -> list[str]:
        """Return the subprocess command for this stage."""
        return [executable, "-m", self.module]


Runner = Callable[..., subprocess.CompletedProcess[str]]
Clock = Callable[[], float]


def build_stage_plan() -> list[PipelineStage]:
    """Return the mandatory stages in verified dependency order."""
    return [
        PipelineStage(1, "Synthetic data generation and attack injection", "src.generator.run"),
        PipelineStage(2, "Event ledger and custody-rule evaluation", "src.ledger.run"),
        PipelineStage(3, "Graph, feature, and split construction", "src.graph.run"),
        PipelineStage(4, "Baseline model training and evaluation", "src.models.run_baselines"),
        PipelineStage(5, "GraphSAGE training and evaluation", "src.models.run_gnn"),
        PipelineStage(6, "Model comparison and per-attack evaluation", "src.evaluation.compare"),
        PipelineStage(7, "Counterfeit source localization", "src.localization.localizer"),
        PipelineStage(8, "Inspection-budget optimization", "src.optimizer.inspection"),
        PipelineStage(9, "Grounded report and evidence-pack generation", "src.genai.reports"),
        PipelineStage(10, "Factual-consistency evaluation", "src.genai.consistency"),
    ]


def get_project_root() -> Path:
    """Return the repository root inferred from this file."""
    return Path(__file__).resolve().parent


def validate_repository_root(project_root: Path) -> None:
    """Fail clearly if the resolved root is not the project root."""
    required = ["AGENTS.md", "config.yaml", "src"]
    missing = [name for name in required if not (project_root / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Repository root validation failed. Missing required path(s): "
            + ", ".join(missing)
        )


def prepare_output_directories(project_root: Path) -> None:
    """Create expected output directories without touching generated files."""
    config = load_config(project_root / "config.yaml")
    data_dir = project_root / str(config.get("paths", {}).get("data_dir", "data"))
    results_dir = project_root / str(config.get("paths", {}).get("results_dir", "results"))
    report_dir = project_root / str(
        config.get("genai", {})
        .get("reports", {})
        .get("output_dir", results_dir / "reports")
    )
    for directory in [data_dir, results_dir, results_dir / "figures", report_dir]:
        directory.mkdir(parents=True, exist_ok=True)


def build_cpu_environment(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment that preserves CPU-only execution."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PHARMAGRAPH_CPU_ONLY"] = "1"
    return env


def format_command(command: Sequence[str]) -> str:
    """Format a subprocess command for human-readable logs."""
    return subprocess.list2cmdline([str(part) for part in command])


def run_stage(
    stage: PipelineStage,
    *,
    executable: str,
    project_root: Path,
    env: dict[str, str],
    runner: Runner = subprocess.run,
    clock: Clock = time.perf_counter,
    output: TextIO = sys.stdout,
) -> tuple[int, float]:
    """Run one mandatory stage and return its code and elapsed time."""
    command = stage.command(executable)
    print(f"[{stage.number:02d}] {stage.name}", file=output)
    print(f"Command: {format_command(command)}", file=output)
    print("Status: starting", file=output)
    start = clock()
    completed = runner(
        command,
        cwd=project_root,
        env=env,
        shell=False,
        text=True,
        capture_output=True,
    )
    elapsed = clock() - start
    if completed.returncode == 0:
        print(f"Status: completed in {elapsed:.2f}s", file=output)
    else:
        print(f"Status: failed in {elapsed:.2f}s", file=output)
        print(f"Failing stage: {stage.number} - {stage.name}", file=output)
        print(f"Return code: {completed.returncode}", file=output)
        print(
            "Stage output was captured and withheld by run_all.py to avoid "
            "printing restricted artifact names; rerun the failing command "
            "directly for detailed module logs.",
            file=output,
        )
    print("", file=output)
    return int(completed.returncode), float(elapsed)


def run_pipeline(
    *,
    project_root: Path | None = None,
    executable: str | None = None,
    runner: Runner = subprocess.run,
    clock: Clock = time.perf_counter,
    output: TextIO = sys.stdout,
) -> int:
    """Run all verified mandatory stages in dependency order."""
    root = (project_root or get_project_root()).resolve()
    python_executable = executable or sys.executable
    start = clock()
    completed_stages = 0
    try:
        validate_repository_root(root)
        prepare_output_directories(root)
    except Exception as exc:
        print(f"Repository setup failed: {exc}", file=output)
        return 1

    stages = build_stage_plan()
    env = build_cpu_environment()
    print("PharmaGraph-Integrity end-to-end pipeline", file=output)
    print(f"Repository root: {root}", file=output)
    print(f"Python executable: {python_executable}", file=output)
    print("CPU-only execution: enforced via subprocess environment", file=output)
    print("", file=output)

    for stage in stages:
        return_code, _elapsed = run_stage(
            stage,
            executable=python_executable,
            project_root=root,
            env=env,
            runner=runner,
            clock=clock,
            output=output,
        )
        if return_code != 0:
            total_elapsed = clock() - start
            print("Pipeline summary", file=output)
            print(f"Stages completed: {completed_stages} / {len(stages)}", file=output)
            print(f"Total elapsed time: {total_elapsed:.2f}s", file=output)
            print("Result: FAILURE", file=output)
            return return_code or 1
        completed_stages += 1

    total_elapsed = clock() - start
    print("Pipeline summary", file=output)
    print(f"Stages completed: {completed_stages} / {len(stages)}", file=output)
    print(f"Total elapsed time: {total_elapsed:.2f}s", file=output)
    print("Result: SUCCESS", file=output)
    print("", file=output)
    print("Dashboard was not launched automatically.", file=output)
    print("Launch dashboard with: streamlit run dashboard/app.py", file=output)
    return 0


def main() -> int:
    """CLI entry point."""
    return run_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
