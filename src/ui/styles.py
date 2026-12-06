"""Compatibility bridge exposing the AEGIS design system tokens and helpers."""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

from src.ui.design_system import (
    DESIGN_TOKENS,
    REGIME_COLORS,
    inject_design_system_css,
    render_metric_card,
    style_institutional_figure,
)

PALETTE = {
    "bg_canvas": DESIGN_TOKENS["bg_canvas"],
    "bg_card": DESIGN_TOKENS["bg_card"],
    "bg_subtle": DESIGN_TOKENS["bg_subtle"],
    "border": DESIGN_TOKENS["border"],
    "border_strong": DESIGN_TOKENS["border_strong"],
    "text_primary": DESIGN_TOKENS["text_primary"],
    "text_secondary": DESIGN_TOKENS["text_secondary"],
    "text_muted": DESIGN_TOKENS["text_muted"],
    "forest": DESIGN_TOKENS["forest"],
    "emerald": DESIGN_TOKENS["emerald"],
    "sage": DESIGN_TOKENS["sage"],
    "mint_tint": DESIGN_TOKENS["mint_tint"],
    "slate": DESIGN_TOKENS["slate"],
    "amber": DESIGN_TOKENS["attention_fg"],
    "amber_bg": DESIGN_TOKENS["attention_bg"],
    "crimson": DESIGN_TOKENS["critical_fg"],
    "crimson_bg": DESIGN_TOKENS["critical_bg"],
}

__all__ = [
    "PALETTE",
    "REGIME_COLORS",
    "inject_institutional_css",
    "render_banner",
    "render_kpi_card",
    "render_page_header",
    "style_plotly_figure",
]


def inject_institutional_css() -> None:
    """Apply the unified AEGIS design system styles."""
    inject_design_system_css()


def style_plotly_figure(
    fig: go.Figure,
    *,
    title: Optional[str] = None,
    height: int = 380,
    yaxis_title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_tickformat: Optional[str] = None,
) -> go.Figure:
    """Apply uniform institutional light-mode styling to a Plotly figure."""
    return style_institutional_figure(
        fig,
        title=title,
        height=height,
        yaxis_title=yaxis_title,
        xaxis_title=xaxis_title,
        yaxis_tickformat=yaxis_tickformat,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    *,
    accent: str = "",
) -> None:
    """Render a clean white KPI metric card using unified design tokens."""
    render_metric_card(label=label, value=value, delta=delta, accent=accent)


def render_page_header(title: str, subtitle: str, badge_text: str = "Read-Only Analytics") -> None:
    """Render an institutional section header with status pill."""
    st.markdown(
        f'<div class="aegis-page-header"><div><h1 class="aegis-page-title">{html.escape(title)}</h1>'
        f'<div class="aegis-page-subtitle">{html.escape(subtitle)}</div></div>'
        f'<span class="aegis-pill">{html.escape(badge_text)}</span></div>',
        unsafe_allow_html=True,
    )


def render_banner(message: str, *, tone: str = "green") -> None:
    """Render an informational banner cleanly."""
    cls = "aegis-banner amber" if tone == "amber" else "aegis-banner"
    st.markdown(
        f'<div class="{cls}">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )
