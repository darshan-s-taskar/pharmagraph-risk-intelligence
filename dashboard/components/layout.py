"""Reusable layout helpers for the PharmaGraph-Integrity dashboard shell."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Iterable


RESEARCH_DISCLAIMER = (
    "Research prototype using synthetic data. Risk scores and source rankings are "
    "decision-support signals, not proof of counterfeit activity or misconduct."
)

PAGE_REGISTRY: tuple[dict[str, str], ...] = (
    {
        "key": "executive_overview",
        "display_name": "Executive Overview",
        "description": "A high-level command surface for model, evidence, and operational readiness.",
    },
    {
        "key": "risk_intelligence",
        "display_name": "Risk Intelligence",
        "description": "Future workspace for GraphSAGE risk scoring, model comparison, and batch triage.",
    },
    {
        "key": "batch_investigation",
        "display_name": "Batch Investigation",
        "description": "Future workspace for custody timelines, violations, and evidence packs.",
    },
    {
        "key": "source_localization",
        "display_name": "Source Localization",
        "description": "Future workspace for ranked upstream source candidates and localization evidence.",
    },
    {
        "key": "inspection_optimizer",
        "display_name": "Inspection Optimizer",
        "description": "Future workspace for budget curves and risk-based inspection plans.",
    },
    {
        "key": "genai_reports",
        "display_name": "GenAI Reports",
        "description": "Future workspace for grounded investigation reports and consistency checks.",
    },
    {
        "key": "system_health",
        "display_name": "System Health",
        "description": "Future workspace for artifact readiness, pipeline status, and local execution notes.",
    },
)

ARTIFACT_REGISTRY: tuple[dict[str, str], ...] = (
    {
        "key": "graph_data",
        "display_name": "PyG Graph Artifact",
        "relative_path": "data/graph_data.pt",
    },
    {
        "key": "baselines",
        "display_name": "Baseline Model Results",
        "relative_path": "results/baselines.json",
    },
    {
        "key": "graphsage",
        "display_name": "GraphSAGE Results",
        "relative_path": "results/gnn_sage.json",
    },
    {
        "key": "comparison",
        "display_name": "Model Comparison",
        "relative_path": "results/comparison.json",
    },
    {
        "key": "localization",
        "display_name": "Source Localization",
        "relative_path": "results/localization.json",
    },
    {
        "key": "optimization",
        "display_name": "Inspection Optimization",
        "relative_path": "results/optimization.json",
    },
    {
        "key": "genai_generation",
        "display_name": "Grounded GenAI Reports",
        "relative_path": "results/genai_generation.json",
    },
    {
        "key": "genai_eval",
        "display_name": "GenAI Consistency Evaluation",
        "relative_path": "results/genai_eval.json",
    },
)

FEATURE_CARDS: tuple[dict[str, str], ...] = (
    {
        "title": "Graph Risk Detection",
        "caption": "Batch-level integrity signals from the frozen GraphSAGE risk model.",
    },
    {
        "title": "Source Localization",
        "caption": "Ranked distributor and warehouse candidates for follow-up investigation.",
    },
    {
        "title": "Inspection Optimization",
        "caption": "Risk-prioritized inspection planning under fixed operational budgets.",
    },
    {
        "title": "Grounded GenAI Reports",
        "caption": "Evidence-cited investigation narratives with deterministic consistency checks.",
    },
)


def get_artifact_status(project_root: Path) -> list[dict[str, Any]]:
    """Return readiness records from local artifact existence checks only."""
    records: list[dict[str, Any]] = []
    for artifact in ARTIFACT_REGISTRY:
        relative_path = artifact["relative_path"]
        exists = (project_root / relative_path).exists()
        records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": relative_path,
                "exists": exists,
                "status_text": "Ready" if exists else "Not generated",
            }
        )
    return records


def render_hero() -> None:
    """Render the dashboard hero section."""
    render_page_header(
        eyebrow="AI-POWERED SUPPLY-CHAIN INTELLIGENCE",
        title="PharmaGraph Integrity",
        description=(
            "A local research dashboard for GraphSAGE risk detection, counterfeit source "
            "localization, inspection-budget optimization, and grounded pharmaceutical "
            "investigation reporting."
        ),
        badges=[
            "GraphSAGE",
            "Synthetic Benchmark",
            "Evidence-Grounded Reports",
            "CPU-Compatible",
        ],
    )


def render_feature_cards() -> None:
    """Render the executive overview feature cards."""
    import streamlit as st

    columns = st.columns(4)
    for column, feature in zip(columns, FEATURE_CARDS):
        with column:
            st.markdown(
                _card_html(
                    title=feature["title"],
                    value="",
                    caption=feature["caption"],
                ),
                unsafe_allow_html=True,
            )


def render_status_cards(status_records: list[dict[str, Any]]) -> None:
    """Render artifact readiness cards."""
    import streamlit as st

    columns = st.columns(4)
    for index, record in enumerate(status_records):
        status_class = "pg-status-ready" if record["exists"] else "pg-status-missing"
        with columns[index % 4]:
            st.markdown(
                f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(str(record["display_name"]))}</div>
  <span class="pg-status {status_class}">{escape(str(record["status_text"]))}</span>
  <div class="pg-card-caption" style="margin-top:0.7rem;">{escape(str(record["relative_path"]))}</div>
</div>
""",
                unsafe_allow_html=True,
            )


def render_page_placeholder(page_name: str, description: str) -> None:
    """Render a polished placeholder for future dashboard pages."""
    import streamlit as st

    st.markdown(
        f"""
<section class="pg-card">
  <span class="pg-badge">Scheduled for dashboard implementation</span>
  <div class="pg-card-value">{escape(page_name)}</div>
  <div class="pg-card-caption">{escape(description)}</div>
</section>
""",
        unsafe_allow_html=True,
    )
    render_research_disclaimer()


def render_research_disclaimer() -> None:
    """Render the permanent research disclaimer."""
    import streamlit as st

    st.markdown(
        f'<div class="pg-disclaimer">{escape(RESEARCH_DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


def render_page_header(
    *,
    eyebrow: str,
    title: str,
    description: str,
    badges: Iterable[str] = (),
    notice: str | None = None,
    notice_variant: str = "warning",
) -> None:
    """Render the standardized compact dashboard page header."""
    import streamlit as st

    badge_markup = "".join(f'<span class="pg-badge">{escape(str(label))}</span>' for label in badges)
    st.markdown(
        f"""
<section class="pg-hero">
  <div class="pg-eyebrow">{escape(eyebrow)}</div>
  <h1 class="pg-title">{escape(title)}</h1>
  <div class="pg-subtitle">{escape(description)}</div>
  <div>{badge_markup}</div>
</section>
""",
        unsafe_allow_html=True,
    )
    if notice:
        render_notice_banner(notice, variant=notice_variant)


def render_section_header(title: str, caption: str | None = None) -> None:
    """Render a consistent section title with optional supporting copy."""
    import streamlit as st

    caption_markup = f'<div class="pg-section-kicker">{escape(caption)}</div>' if caption else ""
    st.markdown(
        f'<div class="pg-section-title">{escape(title)}</div>{caption_markup}',
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: Any, caption: str, *, accent: bool = False) -> None:
    """Render a reusable KPI card."""
    import streamlit as st

    card_class = "pg-card pg-card-accent" if accent else "pg-card"
    value_text = "" if value is None else str(value)
    st.markdown(
        f"""
<div class="{card_class}">
  <div class="pg-card-title">{escape(str(title))}</div>
  <div class="pg-card-value">{escape(value_text)}</div>
  <div class="pg-card-caption">{escape(str(caption))}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_status_badge(label: str, status: str = "ready") -> str:
    """Return status badge HTML for fixed dashboard labels."""
    status_class = {
        "ready": "pg-status-ready",
        "missing": "pg-status-missing",
        "partial": "pg-status-partial",
        "invalid": "pg-status-invalid",
        "restricted": "pg-badge-restricted",
        "optional": "pg-badge-secondary",
    }.get(status, "pg-badge-secondary")
    return f'<span class="pg-status {status_class}">{escape(label)}</span>'


def render_notice_banner(message: str, *, variant: str = "warning") -> None:
    """Render a styled notice banner."""
    import streamlit as st

    class_name = {
        "info": "pg-notice pg-notice-info",
        "critical": "pg-notice pg-notice-critical",
        "warning": "pg-disclaimer",
    }.get(variant, "pg-disclaimer")
    st.markdown(f'<div class="{class_name}">{escape(message)}</div>', unsafe_allow_html=True)


def render_empty_state(title: str, message: str) -> None:
    """Render a compact empty-state card."""
    import streamlit as st

    st.markdown(
        f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(title)}</div>
  <div class="pg-card-caption">{escape(message)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def responsive_columns(count: int, *, max_columns: int = 4) -> int:
    """Return a conservative column count for repeated cards."""
    if count <= 0:
        return 1
    return max(1, min(count, max_columns))


def render_sidebar_identity(ready_count: int, total_count: int) -> None:
    """Render the custom sidebar identity and readiness summary."""
    import streamlit as st

    readiness = f"{ready_count} / {total_count} artifacts ready"
    st.markdown(
        f"""
<div class="pg-sidebar-kicker">Graph AI Risk Intelligence</div>
<div class="pg-sidebar-title">PharmaGraph Integrity</div>
<div class="pg-navigation-caption">Graph AI for pharmaceutical supply-chain integrity</div>
<div class="pg-sidebar-panel">
  <div class="pg-card-title" style="margin-bottom:0.25rem;">System readiness</div>
  <div class="pg-card-value" style="font-size:1.25rem;">{escape(readiness)}</div>
  <div class="pg-card-caption">Local frozen artifacts only.</div>
</div>
<span class="pg-badge">Prototype</span>
<span class="pg-badge pg-badge-secondary">Synthetic data</span>
<div class="pg-navigation-caption" style="margin-top:0.75rem;">Prototype v0.1 - local CPU execution</div>
""",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the dashboard footer."""
    import streamlit as st

    st.markdown(
        """
<div class="pg-divider"></div>
<footer class="pg-footer">
  PharmaGraph-Integrity - MTech CSE Research Prototype - Synthetic data only - Local CPU execution
</footer>
""",
        unsafe_allow_html=True,
    )


def _card_html(title: str, value: str, caption: str) -> str:
    value_markup = f'<div class="pg-card-value">{escape(value)}</div>' if value else ""
    return f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(title)}</div>
  {value_markup}
  <div class="pg-card-caption">{escape(caption)}</div>
</div>
"""
