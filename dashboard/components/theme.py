"""Shared visual theme utilities for the PharmaGraph-Integrity dashboard."""

from __future__ import annotations

from typing import Any


THEME_COLORS: dict[str, str] = {
    "background": "#071018",
    "surface": "#0f1d2a",
    "surface_strong": "#14283a",
    "border": "rgba(148, 163, 184, 0.18)",
    "border_strong": "rgba(45, 212, 191, 0.35)",
    "text": "#eef6ff",
    "muted": "#9fb0c3",
    "soft": "#c9d7e5",
    "graphsage": "#2dd4bf",
    "lightgbm": "#60a5fa",
    "random_forest": "#818cf8",
    "rules": "#fbbf24",
    "random_expected": "#94a3b8",
    "critical": "#fb7185",
    "warning": "#fbbf24",
    "restricted": "#c084fc",
}

PLOTLY_SEQUENCE: list[str] = [
    THEME_COLORS["graphsage"],
    THEME_COLORS["lightgbm"],
    THEME_COLORS["random_forest"],
    THEME_COLORS["rules"],
    THEME_COLORS["random_expected"],
    THEME_COLORS["critical"],
    THEME_COLORS["restricted"],
]


def get_dashboard_css() -> str:
    """Return local CSS for the dashboard visual system."""
    return """
<style>
:root {
  --pg-bg: #071018;
  --pg-bg-elevated: #0b1622;
  --pg-panel: rgba(15, 29, 42, 0.82);
  --pg-panel-soft: rgba(15, 29, 42, 0.56);
  --pg-panel-strong: rgba(20, 40, 58, 0.94);
  --pg-border: rgba(148, 163, 184, 0.18);
  --pg-border-strong: rgba(45, 212, 191, 0.35);
  --pg-text: #eef6ff;
  --pg-muted: #9fb0c3;
  --pg-soft: #c9d7e5;
  --pg-accent: #2dd4bf;
  --pg-accent-blue: #60a5fa;
  --pg-indigo: #818cf8;
  --pg-warning: #fbbf24;
  --pg-danger: #fb7185;
  --pg-restricted: #c084fc;
  --pg-shadow: 0 18px 46px rgba(0, 0, 0, 0.28);
  --pg-shadow-soft: 0 12px 28px rgba(0, 0, 0, 0.20);
  --pg-radius: 16px;
  --pg-radius-sm: 10px;
  --pg-font: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
  color: var(--pg-text);
  background:
    radial-gradient(circle at 12% 0%, rgba(45, 212, 191, 0.14), transparent 30rem),
    radial-gradient(circle at 88% 8%, rgba(96, 165, 250, 0.13), transparent 34rem),
    linear-gradient(135deg, #071018 0%, #0a1420 42%, #08111a 100%);
  font-family: var(--pg-font);
}

.block-container {
  max-width: 1420px;
  padding-top: 1.35rem;
  padding-bottom: 2.3rem;
}

section[data-testid="stSidebar"] {
  border-right: 1px solid rgba(148, 163, 184, 0.16);
  background:
    linear-gradient(180deg, rgba(8, 18, 28, 0.98), rgba(8, 18, 28, 0.92)),
    radial-gradient(circle at 18% 0%, rgba(45, 212, 191, 0.14), transparent 18rem);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color: var(--pg-text);
  letter-spacing: 0;
}

div[role="radiogroup"] label {
  min-height: 2.45rem;
  padding: 0.35rem 0.45rem;
  border-radius: 12px;
  transition: background 140ms ease, border-color 140ms ease, color 140ms ease;
}

div[role="radiogroup"] label:hover {
  background: rgba(45, 212, 191, 0.08);
}

div[role="radiogroup"] label:has(input:checked) {
  border: 1px solid rgba(45, 212, 191, 0.34);
  background: linear-gradient(90deg, rgba(45, 212, 191, 0.16), rgba(96, 165, 250, 0.08));
  color: #f8fbff;
}

.stButton > button,
.stDownloadButton > button {
  border: 1px solid rgba(45, 212, 191, 0.28);
  border-radius: 999px;
  color: #eafffb;
  background: linear-gradient(135deg, rgba(20, 184, 166, 0.18), rgba(96, 165, 250, 0.12));
  box-shadow: 0 10px 22px rgba(0, 0, 0, 0.18);
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: rgba(45, 212, 191, 0.55);
  background: linear-gradient(135deg, rgba(20, 184, 166, 0.28), rgba(96, 165, 250, 0.18));
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
  border-color: rgba(148, 163, 184, 0.22);
  border-radius: 12px;
  color: var(--pg-text);
  background: rgba(7, 16, 24, 0.76);
}

.stSlider [data-baseweb="slider"] {
  padding-top: 0.45rem;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.15);
}

.stTabs [data-baseweb="tab"] {
  border-radius: 999px 999px 0 0;
  color: var(--pg-muted);
  background: rgba(15, 29, 42, 0.36);
}

.stTabs [aria-selected="true"] {
  color: #eafffb;
  background: rgba(45, 212, 191, 0.12);
  border-bottom: 2px solid var(--pg-accent);
}

[data-testid="stMetric"],
.stDataFrame,
.stDataEditor,
.stExpander {
  border-radius: var(--pg-radius-sm);
}

.js-plotly-plot,
[data-testid="stPlotlyChart"] {
  border-radius: var(--pg-radius);
}

.pg-hero {
  position: relative;
  overflow: hidden;
  margin-bottom: 1.15rem;
  padding: 1.35rem 1.45rem;
  border: 1px solid var(--pg-border);
  border-radius: 22px;
  background:
    linear-gradient(135deg, rgba(20, 184, 166, 0.14), rgba(59, 130, 246, 0.08)),
    rgba(8, 18, 28, 0.84);
  box-shadow: var(--pg-shadow);
}

.pg-hero::after {
  content: "";
  position: absolute;
  inset: auto -7rem -8rem auto;
  width: 17rem;
  height: 17rem;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(45, 212, 191, 0.16), transparent 68%);
  pointer-events: none;
}

.pg-eyebrow {
  margin-bottom: 0.55rem;
  color: var(--pg-accent);
  font-size: 0.72rem;
  font-weight: 780;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}

.pg-title {
  margin: 0;
  color: #f8fbff;
  font-size: clamp(1.95rem, 3vw, 2.65rem);
  font-weight: 790;
  letter-spacing: 0;
  line-height: 1.05;
}

.pg-subtitle {
  max-width: 66rem;
  margin-top: 0.52rem;
  color: var(--pg-soft);
  font-size: 0.98rem;
  line-height: 1.58;
}

.pg-badge,
.pg-status {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  margin: 0.42rem 0.42rem 0 0;
  padding: 0.34rem 0.58rem;
  border: 1px solid rgba(45, 212, 191, 0.25);
  border-radius: 999px;
  color: #d9fff8;
  background: rgba(20, 184, 166, 0.10);
  font-size: 0.76rem;
  font-weight: 680;
}

.pg-badge-secondary {
  border-color: rgba(96, 165, 250, 0.24);
  color: #dbeafe;
  background: rgba(96, 165, 250, 0.10);
}

.pg-badge-warning,
.pg-status-partial {
  border-color: rgba(251, 191, 36, 0.32);
  color: #fde7ae;
  background: rgba(251, 191, 36, 0.10);
}

.pg-badge-danger,
.pg-status-invalid,
.pg-status-missing {
  border-color: rgba(251, 113, 133, 0.34);
  color: #ffe4e8;
  background: rgba(251, 113, 133, 0.10);
}

.pg-badge-restricted {
  border-color: rgba(192, 132, 252, 0.34);
  color: #f3e8ff;
  background: rgba(192, 132, 252, 0.10);
}

.pg-status-ready {
  color: #b9fff2;
  background: rgba(20, 184, 166, 0.15);
  border-color: rgba(45, 212, 191, 0.34);
}

.pg-card {
  height: 100%;
  min-height: 8.1rem;
  padding: 1rem 1.08rem;
  border: 1px solid var(--pg-border);
  border-radius: var(--pg-radius);
  background:
    linear-gradient(180deg, rgba(255, 255, 255, 0.026), transparent 64%),
    var(--pg-panel);
  box-shadow: var(--pg-shadow-soft);
  transition: transform 150ms ease, border-color 150ms ease, background 150ms ease;
}

.pg-card:hover {
  transform: translateY(-1px);
  border-color: var(--pg-border-strong);
  background:
    linear-gradient(180deg, rgba(255, 255, 255, 0.035), transparent 64%),
    var(--pg-panel-strong);
}

.pg-card-title {
  color: #f3f8ff;
  font-size: 0.9rem;
  font-weight: 740;
  margin-bottom: 0.42rem;
}

.pg-card-value {
  color: #f8fbff;
  font-size: clamp(1.25rem, 2vw, 1.78rem);
  font-weight: 800;
  margin: 0.16rem 0 0.32rem;
  line-height: 1.12;
  overflow-wrap: anywhere;
}

.pg-card-caption {
  color: var(--pg-muted);
  font-size: 0.82rem;
  line-height: 1.48;
}

.pg-card-accent {
  border-color: rgba(45, 212, 191, 0.32);
  background:
    linear-gradient(135deg, rgba(45, 212, 191, 0.11), rgba(96, 165, 250, 0.06)),
    var(--pg-panel);
}

.pg-section-title {
  margin: 1.45rem 0 0.7rem;
  color: #f8fbff;
  font-size: 1.04rem;
  font-weight: 770;
  letter-spacing: 0;
}

.pg-section-kicker {
  margin-top: -0.35rem;
  margin-bottom: 0.75rem;
  color: var(--pg-muted);
  font-size: 0.84rem;
  line-height: 1.45;
}

.pg-divider {
  height: 1px;
  margin: 1.05rem 0;
  background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.28), transparent);
}

.pg-footer {
  margin-top: 1.8rem;
  color: var(--pg-muted);
  font-size: 0.78rem;
  line-height: 1.65;
}

.pg-disclaimer,
.pg-notice {
  margin: 0.95rem 0 0.85rem;
  padding: 0.82rem 0.95rem;
  border: 1px solid rgba(251, 191, 36, 0.25);
  border-radius: 14px;
  color: #fde7ae;
  background: rgba(251, 191, 36, 0.075);
  font-size: 0.84rem;
  line-height: 1.52;
}

.pg-notice-info {
  border-color: rgba(96, 165, 250, 0.24);
  color: #dbeafe;
  background: rgba(96, 165, 250, 0.08);
}

.pg-notice-critical {
  border-color: rgba(251, 113, 133, 0.30);
  color: #ffe4e8;
  background: rgba(251, 113, 133, 0.08);
}

.pg-navigation-caption {
  color: var(--pg-muted);
  font-size: 0.78rem;
  line-height: 1.45;
}

.pg-sidebar-title {
  margin: 0 0 0.2rem;
  color: #f8fbff;
  font-size: 1.15rem;
  font-weight: 820;
  letter-spacing: 0;
}

.pg-sidebar-kicker {
  color: var(--pg-accent);
  font-size: 0.68rem;
  font-weight: 780;
  letter-spacing: 0.11em;
  text-transform: uppercase;
}

.pg-sidebar-panel {
  margin: 0.55rem 0 0.9rem;
  padding: 0.82rem 0.86rem;
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 14px;
  background: rgba(15, 29, 42, 0.58);
}

@media (max-width: 900px) {
  .block-container {
    padding-left: 1rem;
    padding-right: 1rem;
  }

  .pg-hero {
    padding: 1.08rem 1rem;
  }

  .pg-title {
    font-size: 1.85rem;
  }

  .pg-card {
    min-height: auto;
  }
}
</style>
"""


def register_plotly_template() -> None:
    """Register and activate the shared Plotly visual template when available."""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except ModuleNotFoundError:
        return

    pio.templates["pharmagraph_dark"] = go.layout.Template(
        layout={
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "Segoe UI, Arial, sans-serif", "color": THEME_COLORS["text"], "size": 12},
            "colorway": PLOTLY_SEQUENCE,
            "margin": {"l": 36, "r": 18, "t": 56, "b": 36},
            "hoverlabel": {
                "bgcolor": "rgba(15, 29, 42, 0.96)",
                "bordercolor": "rgba(45, 212, 191, 0.35)",
                "font": {"color": THEME_COLORS["text"]},
            },
            "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": THEME_COLORS["soft"]}},
            "xaxis": {
                "gridcolor": "rgba(148, 163, 184, 0.14)",
                "zerolinecolor": "rgba(148, 163, 184, 0.18)",
                "linecolor": "rgba(148, 163, 184, 0.22)",
                "tickfont": {"color": THEME_COLORS["soft"]},
                "title": {"font": {"color": THEME_COLORS["soft"]}},
            },
            "yaxis": {
                "gridcolor": "rgba(148, 163, 184, 0.14)",
                "zerolinecolor": "rgba(148, 163, 184, 0.18)",
                "linecolor": "rgba(148, 163, 184, 0.22)",
                "tickfont": {"color": THEME_COLORS["soft"]},
                "title": {"font": {"color": THEME_COLORS["soft"]}},
            },
        }
    )
    pio.templates.default = "pharmagraph_dark"


def apply_plotly_theme(fig: Any, title: str | None = None) -> Any:
    """Apply the shared chart theme to an existing Plotly figure."""
    if fig is None:
        return None
    register_plotly_template()
    fig.update_layout(
        template="pharmagraph_dark",
        title=title if title is not None else fig.layout.title.text,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": THEME_COLORS["text"]},
        hoverlabel={
            "bgcolor": "rgba(15, 29, 42, 0.96)",
            "bordercolor": "rgba(45, 212, 191, 0.35)",
            "font": {"color": THEME_COLORS["text"]},
        },
        margin={"l": 36, "r": 18, "t": 56, "b": 36},
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    return fig


def inject_dashboard_theme() -> None:
    """Inject the dashboard CSS and activate the shared Plotly template."""
    import streamlit as st

    register_plotly_template()
    st.markdown(get_dashboard_css(), unsafe_allow_html=True)
