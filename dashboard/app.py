"""Premium Streamlit dashboard shell for PharmaGraph-Integrity."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.layout import (
    PAGE_REGISTRY,
    render_footer,
    render_hero,
    render_page_placeholder,
    render_sidebar_identity,
)
from dashboard.components.theme import inject_dashboard_theme
from dashboard.data_loader import (
    get_artifact_status,
    load_batch_investigation_data_cached,
    load_executive_overview_data_cached,
    load_genai_reports_data_cached,
    load_inspection_optimizer_data_cached,
    load_risk_intelligence_data_cached,
    load_source_localization_data_cached,
)
from dashboard.views.batch_investigation import render_batch_investigation
from dashboard.views.executive_overview import render_executive_overview
from dashboard.views.genai_reports import render_genai_reports
from dashboard.views.inspection_optimizer import render_inspection_optimizer
from dashboard.views.risk_intelligence import render_risk_intelligence
from dashboard.views.source_localization import render_source_localization
from dashboard.views.system_health import render_system_health


def get_project_root() -> Path:
    """Return the project root from the dashboard app location."""
    return PROJECT_ROOT


def main() -> None:
    """Run the Streamlit dashboard shell."""
    import streamlit as st

    st.set_page_config(
        page_title="PharmaGraph Integrity",
        page_icon="PG",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_theme()

    project_root = get_project_root()
    status_records = get_artifact_status(project_root)
    ready_count = sum(1 for record in status_records if record["exists"])
    page_names = [page["display_name"] for page in PAGE_REGISTRY]

    with st.sidebar:
        render_sidebar_identity(ready_count, len(status_records))
        st.markdown('<div class="pg-divider"></div><div class="pg-navigation-caption">Navigation</div>', unsafe_allow_html=True)
        selected_page = st.radio("Navigation", page_names, index=0, key="dashboard_navigation")

    selected = next(page for page in PAGE_REGISTRY if page["display_name"] == selected_page)
    if selected["key"] == "executive_overview":
        overview_data = load_executive_overview_data_cached(project_root)
        render_executive_overview(overview_data)
    elif selected["key"] == "risk_intelligence":
        risk_data = load_risk_intelligence_data_cached(project_root)
        render_risk_intelligence(risk_data)
    elif selected["key"] == "batch_investigation":
        batch_data = load_batch_investigation_data_cached(project_root)
        render_batch_investigation(batch_data)
    elif selected["key"] == "source_localization":
        source_data = load_source_localization_data_cached(project_root)
        render_source_localization(source_data)
    elif selected["key"] == "inspection_optimizer":
        optimizer_data = load_inspection_optimizer_data_cached(project_root)
        render_inspection_optimizer(optimizer_data)
    elif selected["key"] == "genai_reports":
        genai_data = load_genai_reports_data_cached(project_root)
        render_genai_reports(genai_data)
    elif selected["key"] == "system_health":
        render_system_health({"project_root": str(project_root)})
    else:
        render_hero()
        st.markdown('<div class="pg-section-title">Workspace</div>', unsafe_allow_html=True)
        render_page_placeholder(selected["display_name"], selected["description"])

    render_footer()


if __name__ == "__main__":
    main()

