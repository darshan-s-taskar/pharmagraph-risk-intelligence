"""Unit tests for the Streamlit dashboard shell and design system."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from dashboard.components.layout import (
    ARTIFACT_REGISTRY,
    PAGE_REGISTRY,
    RESEARCH_DISCLAIMER,
    get_artifact_status,
    render_status_badge,
    responsive_columns,
)
from dashboard.components.theme import PLOTLY_SEQUENCE, THEME_COLORS, apply_plotly_theme, get_dashboard_css


EXPECTED_PAGES = {
    "Executive Overview",
    "Risk Intelligence",
    "Batch Investigation",
    "Source Localization",
    "Inspection Optimizer",
    "GenAI Reports",
    "System Health",
}

EXPECTED_ARTIFACTS = {
    "data/graph_data.pt",
    "results/baselines.json",
    "results/gnn_sage.json",
    "results/comparison.json",
    "results/localization.json",
    "results/optimization.json",
    "results/genai_generation.json",
    "results/genai_eval.json",
}


def test_page_registry_contains_all_expected_pages() -> None:
    assert {page["display_name"] for page in PAGE_REGISTRY} == EXPECTED_PAGES


def test_page_keys_and_display_names_are_unique() -> None:
    keys = [page["key"] for page in PAGE_REGISTRY]
    names = [page["display_name"] for page in PAGE_REGISTRY]
    assert len(keys) == len(set(keys))
    assert len(names) == len(set(names))


def test_each_page_has_non_empty_description() -> None:
    assert all(page["description"].strip() for page in PAGE_REGISTRY)


def test_artifact_status_returns_expected_eight_artifacts(tmp_path: Path) -> None:
    records = get_artifact_status(tmp_path)
    assert len(records) == 8
    assert {record["relative_path"] for record in records} == EXPECTED_ARTIFACTS
    assert {artifact["relative_path"] for artifact in ARTIFACT_REGISTRY} == EXPECTED_ARTIFACTS


def test_existing_temp_files_are_reported_ready(tmp_path: Path) -> None:
    ready_path = tmp_path / "results" / "gnn_sage.json"
    ready_path.parent.mkdir(parents=True)
    ready_path.write_text("{}", encoding="utf-8")
    records = get_artifact_status(tmp_path)
    graphsage = next(record for record in records if record["relative_path"] == "results/gnn_sage.json")
    assert graphsage["exists"] is True
    assert graphsage["status_text"] == "Ready"


def test_missing_temp_files_are_reported_not_generated(tmp_path: Path) -> None:
    records = get_artifact_status(tmp_path)
    assert all(record["exists"] is False for record in records)
    assert {record["status_text"] for record in records} == {"Not generated"}


def test_artifact_status_paths_do_not_reference_ground_truth_files() -> None:
    forbidden = {
        "attack_manifest.csv",
        "labels_nodes.csv",
        "labels_edges.csv",
        "labels_batches.csv",
    }
    for artifact in ARTIFACT_REGISTRY:
        assert not any(name in artifact["relative_path"] for name in forbidden)


def test_theme_css_contains_important_class_names() -> None:
    css = get_dashboard_css()
    for class_name in [
        "pg-hero",
        "pg-eyebrow",
        "pg-title",
        "pg-subtitle",
        "pg-badge",
        "pg-card",
        "pg-card-title",
        "pg-card-value",
        "pg-card-caption",
        "pg-status",
        "pg-status-ready",
        "pg-status-missing",
        "pg-section-title",
        "pg-divider",
        "pg-footer",
        "pg-disclaimer",
        "pg-navigation-caption",
        "pg-sidebar-title",
        "pg-sidebar-panel",
        "pg-notice",
        "pg-card-accent",
    ]:
        assert class_name in css


def test_theme_css_has_no_external_http_imports() -> None:
    css = get_dashboard_css().lower()
    assert "http://" not in css
    assert "https://" not in css
    assert "@import" not in css
    assert "<script" not in css


def test_shared_theme_exposes_semantic_colors() -> None:
    assert THEME_COLORS["graphsage"] == "#2dd4bf"
    assert THEME_COLORS["lightgbm"] == "#60a5fa"
    assert THEME_COLORS["critical"] == "#fb7185"
    assert len(PLOTLY_SEQUENCE) >= 5


def test_plotly_theme_helper_updates_figure_when_available() -> None:
    import plotly.graph_objects as go

    fig = go.Figure(data=[go.Bar(x=["GraphSAGE"], y=[0.9])])
    themed = apply_plotly_theme(fig, "Risk performance")

    assert themed.layout.title.text == "Risk performance"
    assert themed.layout.paper_bgcolor == "rgba(0,0,0,0)"


def test_layout_helpers_are_safe_and_deterministic() -> None:
    assert responsive_columns(0) == 1
    assert responsive_columns(6, max_columns=4) == 4
    assert "pg-status-ready" in render_status_badge("Ready", "ready")
    assert "<script" not in render_status_badge("<bad>", "ready")


def test_dashboard_modules_import_without_launching_streamlit() -> None:
    importlib.import_module("dashboard.app")
    importlib.import_module("dashboard.components.theme")
    importlib.import_module("dashboard.components.layout")


def test_dashboard_app_bootstraps_project_root_for_streamlit_execution() -> None:
    app = importlib.import_module("dashboard.app")
    assert hasattr(app, "PROJECT_ROOT")
    assert Path(app.PROJECT_ROOT).name == "pharmagraph-integrity"
    assert str(app.PROJECT_ROOT) in sys.path
    importlib.import_module("dashboard.components.theme")
    importlib.import_module("dashboard.components.layout")


def test_app_has_no_stale_system_health_loader_import() -> None:
    app = importlib.import_module("dashboard.app")
    data_loader = importlib.import_module("dashboard.data_loader")
    source = Path(app.__file__).read_text(encoding="utf-8")

    assert "load_system_health_data_cached" not in source
    assert not hasattr(data_loader, "load_system_health_data_cached")
    assert app.render_system_health.__module__ == "dashboard.views.system_health"


def test_dashboard_uses_views_directory_not_streamlit_pages() -> None:
    app = importlib.import_module("dashboard.app")
    dashboard_root = Path(app.PROJECT_ROOT) / "dashboard"

    assert (dashboard_root / "views").exists()
    assert not (dashboard_root / "pages").exists()
    assert app.render_executive_overview.__module__ == "dashboard.views.executive_overview"


def test_all_custom_navigation_renderers_importable() -> None:
    renderers = {
        "executive_overview": "render_executive_overview",
        "risk_intelligence": "render_risk_intelligence",
        "batch_investigation": "render_batch_investigation",
        "source_localization": "render_source_localization",
        "inspection_optimizer": "render_inspection_optimizer",
        "genai_reports": "render_genai_reports",
        "system_health": "render_system_health",
    }
    for module_name, function_name in renderers.items():
        module = importlib.import_module(f"dashboard.views.{module_name}")
        assert callable(getattr(module, function_name))


def test_app_preserves_stable_custom_navigation_key() -> None:
    app = importlib.import_module("dashboard.app")
    source = Path(app.__file__).read_text(encoding="utf-8")
    assert 'key="dashboard_navigation"' in source


def test_dashboard_python_files_do_not_use_deprecated_width_argument() -> None:
    app = importlib.import_module("dashboard.app")
    dashboard_root = Path(app.PROJECT_ROOT) / "dashboard"
    offenders = []
    for path in dashboard_root.rglob("*.py"):
        if "use_container_width" in path.read_text(encoding="utf-8"):
            offenders.append(path.relative_to(dashboard_root).as_posix())
    assert offenders == []


def test_dashboard_python_files_do_not_add_script_tags() -> None:
    app = importlib.import_module("dashboard.app")
    dashboard_root = Path(app.PROJECT_ROOT) / "dashboard"
    offenders = []
    for path in dashboard_root.rglob("*.py"):
        if "<script" in path.read_text(encoding="utf-8").lower():
            offenders.append(path.relative_to(dashboard_root).as_posix())
    assert offenders == []


def test_required_safety_warnings_remain_present() -> None:
    app = importlib.import_module("dashboard.app")
    dashboard_root = Path(app.PROJECT_ROOT) / "dashboard" / "views"
    combined = "\n".join(path.read_text(encoding="utf-8") for path in dashboard_root.glob("*.py"))

    assert "not proof" in combined
    assert "does not expose ground truth" in combined
    assert "unconstrained LLM generation is hallucination-free" in combined
    assert "does not retrain" in combined
    assert "models" in combined


def test_restricted_artifact_handling_still_classified() -> None:
    system_health = importlib.import_module("dashboard.views.system_health")
    registry = system_health.build_artifact_registry()
    record = next(item for item in registry if item["relative_path"] == "results/localization_per_batch.csv")
    assert record["classification"] == "restricted_hidden_label"
    assert record["required"] is False


def test_research_disclaimer_contains_required_cautions() -> None:
    disclaimer = RESEARCH_DISCLAIMER.lower()
    assert "synthetic data" in disclaimer
    assert "not proof" in disclaimer
