"""Institutional fintech design system: tokens, typography, badges, cards, and charts."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Literal, Optional

import plotly.graph_objects as go
import streamlit as st

StatusTone = Literal["healthy", "attention", "critical", "neutral"]


@dataclass(frozen=True)
class NavigationSection:
    """Top-level workspace navigation descriptor (zero numeric prefixes)."""

    section_id: str
    label: str
    icon: str
    short_description: str


NAV_SECTIONS: tuple[NavigationSection, ...] = (
    NavigationSection(
        section_id="Overview",
        label="Overview",
        icon=":material/space_dashboard:",
        short_description="Portfolio Command Center with cohort health, drift alerts, and next steps.",
    ),
    NavigationSection(
        section_id="Portfolios",
        label="Portfolios",
        icon=":material/pie_chart:",
        short_description="Individual client accounts, holdings, allocations, and mandate limits.",
    ),
    NavigationSection(
        section_id="Strategy Lab",
        label="Strategy Lab",
        icon=":material/science:",
        short_description="Side-by-side synthetic comparison of AEGIS vs. Static SAA baseline.",
    ),
    NavigationSection(
        section_id="Risk & Controls",
        label="Risk & Controls",
        icon=":material/verified_user:",
        short_description="Volatility methodologies, drawdown boundaries, and passive exposure drift.",
    ),
    NavigationSection(
        section_id="Agent Activity",
        label="Agent Activity",
        icon=":material/hub:",
        short_description="5-stage multi-agent decision pipeline, regime detections, and approvals.",
    ),
    NavigationSection(
        section_id="Audit Trail",
        label="Audit Trail",
        icon=":material/receipt_long:",
        short_description="Read-only transaction ledger, linear costs, and SHA-256 compliance logs.",
    ),
)

NAV_SECTION_IDS: tuple[str, ...] = tuple(item.section_id for item in NAV_SECTIONS)
NAV_BY_ID: dict[str, NavigationSection] = {item.section_id: item for item in NAV_SECTIONS}


DESIGN_TOKENS: dict[str, str] = {
    # Neutral canvas & pure white surfaces
    "bg_canvas": "#F4F6F5",
    "bg_card": "#FFFFFF",
    "bg_subtle": "#F8FAF9",
    "bg_toolbar": "#FAFCFB",
    # Restrained borders
    "border": "#E1E7E3",
    "border_strong": "#C8D4CD",
    # Ink / Charcoal text hierarchy
    "text_primary": "#111815",
    "text_secondary": "#4A5952",
    "text_muted": "#6B7A72",
    # Restrained Forest / Emerald / Sage palette
    "forest": "#14532D",
    "forest_hover": "#166534",
    "emerald": "#059669",
    "sage": "#4B6F63",
    "mint_tint": "#ECF4EF",
    "slate": "#5B6B64",
    # Semantic statuses
    "healthy_fg": "#15803D",
    "healthy_bg": "#ECFDF3",
    "healthy_border": "#BBF7D0",
    "attention_fg": "#B45309",
    "attention_bg": "#FFFBEB",
    "attention_border": "#FDE68A",
    "critical_fg": "#B91C1C",
    "critical_bg": "#FEF2F2",
    "critical_border": "#FECACA",
    "neutral_fg": "#334155",
    "neutral_bg": "#F1F5F3",
    "neutral_border": "#D5DED9",
}

REGIME_COLORS: dict[int, str] = {
    0: "#059669",  # Calm / Expansion
    1: "#3D6E5D",  # Normal
    2: "#D97706",  # Elevated Vol
    3: "#B91C1C",  # High-Vol Stress
}

AEGIS_LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="36" height="36" rx="9" fill="#14532D"/>
  <path d="M18 6L28 10.6V17.4C28 23.6 23.8 28.4 18 30.2C12.2 28.4 8 23.6 8 17.4V10.6L18 6Z" fill="#1E6B43" stroke="#A7F3D0" stroke-width="1.35"/>
  <path d="M13 21.5L18 12.2L23 21.5" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M14.8 18.6H21.2" stroke="#6EE7B7" stroke-width="1.8" stroke-linecap="round"/>
</svg>
""".strip()


def status_badge_html(
    label: str,
    *,
    tone: StatusTone = "neutral",
    icon: str = "•",
) -> str:
    """Build an accessible status pill that pairs semantic color with icon + text."""
    safe_label = html.escape(label)
    safe_icon = html.escape(icon)
    return (
        f'<span class="aegis-status-badge tone-{tone}" role="status">'
        f'<span class="aegis-status-icon" aria-hidden="true">{safe_icon}</span>'
        f"<span>{safe_label}</span>"
        f"</span>"
    )


def inject_design_system_css() -> None:
    """Inject modular institutional CSS tokens without fragile internal DOM selectors."""
    t = DESIGN_TOKENS
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

        :root {{
            --aegis-font-body: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            --aegis-font-display: 'Manrope', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --aegis-canvas: {t["bg_canvas"]};
            --aegis-surface: {t["bg_card"]};
            --aegis-surface-subtle: {t["bg_subtle"]};
            --aegis-border: {t["border"]};
            --aegis-border-strong: {t["border_strong"]};
            --aegis-ink: {t["text_primary"]};
            --aegis-ink-2: {t["text_secondary"]};
            --aegis-ink-muted: {t["text_muted"]};
            --aegis-forest: {t["forest"]};
            --aegis-emerald: {t["emerald"]};
            --aegis-sage: {t["sage"]};
            --aegis-mint: {t["mint_tint"]};
        }}

        html, body, .stApp {{
            font-family: var(--aegis-font-body);
            background-color: var(--aegis-canvas);
            color: var(--aegis-ink);
        }}

        h1, h2, h3, .aegis-display-font {{
            font-family: var(--aegis-font-display);
            letter-spacing: -0.02em;
            color: var(--aegis-ink);
        }}

        .block-container {{
            padding-top: 2.35rem;
            padding-bottom: 3rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 1440px;
        }}

        /* Brand & Global Header Bar */
        .aegis-topbar-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-height: 40px;
        }}
        .aegis-wordmark {{
            font-family: var(--aegis-font-display);
            font-size: 1.12rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: var(--aegis-ink);
            line-height: 1.1;
            white-space: nowrap;
        }}
        .aegis-descriptor {{
            font-size: 0.74rem;
            font-weight: 500;
            color: var(--aegis-ink-muted);
            line-height: 1.2;
            margin-top: 0.1rem;
            white-space: nowrap;
        }}
        .aegis-header-divider {{
            height: 1px;
            background-color: var(--aegis-border);
            margin: 0.55rem 0 0.7rem 0;
        }}
        .aegis-context-meta {{
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            justify-content: flex-end;
            gap: 0.45rem;
            min-height: 36px;
        }}
        .aegis-asof-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--aegis-ink-2);
            background: var(--aegis-surface-subtle);
            border: 1px solid var(--aegis-border);
            border-radius: 6px;
            padding: 0.28rem 0.62rem;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .aegis-context-summary {{
            font-size: 0.78rem;
            color: var(--aegis-ink-muted);
            padding-top: 0.15rem;
        }}

        /* Accessible Status Badges */
        .aegis-status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.22rem 0.54rem;
            border-radius: 6px;
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
            border: 1px solid transparent;
        }}
        .aegis-status-badge.tone-healthy {{
            background-color: {t["healthy_bg"]};
            color: {t["healthy_fg"]};
            border-color: {t["healthy_border"]};
        }}
        .aegis-status-badge.tone-attention {{
            background-color: {t["attention_bg"]};
            color: {t["attention_fg"]};
            border-color: {t["attention_border"]};
        }}
        .aegis-status-badge.tone-critical {{
            background-color: {t["critical_bg"]};
            color: {t["critical_fg"]};
            border-color: {t["critical_border"]};
        }}
        .aegis-status-badge.tone-neutral {{
            background-color: {t["neutral_bg"]};
            color: {t["neutral_fg"]};
            border-color: {t["neutral_border"]};
        }}

        /* Hero Command Center Banner */
        .aegis-hero-card {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-left: 4px solid var(--aegis-forest);
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 2px rgba(17, 24, 21, 0.04);
            margin-bottom: 1rem;
        }}
        .aegis-hero-top {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.85rem;
        }}
        .aegis-hero-title {{
            font-family: var(--aegis-font-display);
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--aegis-ink);
            margin: 0.2rem 0 0.35rem 0;
            line-height: 1.15;
            letter-spacing: -0.025em;
        }}
        .aegis-hero-eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--aegis-forest);
        }}
        .aegis-hero-desc {{
            font-size: 0.94rem;
            line-height: 1.55;
            color: var(--aegis-ink-2);
            max-width: 78ch;
            margin: 0;
        }}
        .aegis-hero-meta-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.55rem;
            margin-top: 0.85rem;
            padding-top: 0.75rem;
            border-top: 1px solid var(--aegis-border);
            font-size: 0.81rem;
            color: var(--aegis-ink-muted);
            font-variant-numeric: tabular-nums;
        }}

        /* Onboarding Welcome Strip */
        .aegis-onboarding-box {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border-strong);
            border-top: 3px solid var(--aegis-emerald);
            border-radius: 10px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 2px rgba(17, 24, 21, 0.03);
        }}
        .aegis-onboarding-title {{
            font-family: var(--aegis-font-display);
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin-bottom: 0.25rem;
        }}
        .aegis-onboarding-lead {{
            font-size: 0.88rem;
            color: var(--aegis-ink-2);
            line-height: 1.5;
            margin-bottom: 0.65rem;
        }}
        .aegis-onboarding-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
        }}
        .aegis-onboarding-item {{
            background: var(--aegis-surface-subtle);
            border: 1px solid var(--aegis-border);
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            font-size: 0.82rem;
            color: var(--aegis-ink-2);
            line-height: 1.45;
        }}
        .aegis-onboarding-item strong {{
            color: var(--aegis-ink);
            display: block;
            margin-bottom: 0.2rem;
        }}

        /* Hierarchy KPI Cards & Responsive CSS Grids */
        .aegis-kpi-grid-2 {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.85rem;
        }}
        .aegis-kpi-grid-3 {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.95rem;
        }}
        .aegis-kpi-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
        }}
        .aegis-kpi-grid-5 {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }}
        .aegis-kpi-hero {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-top: 3px solid var(--aegis-forest);
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 3px rgba(17, 24, 21, 0.05);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 100%;
            box-sizing: border-box;
        }}
        .aegis-kpi-hero .aegis-kpi-value {{
            font-family: var(--aegis-font-display);
            font-size: clamp(1.5rem, 2.1vw, 2.0rem);
            font-weight: 800;
            color: var(--aegis-ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin: 0.22rem 0 0.35rem 0;
        }}
        .aegis-kpi-hero .aegis-kpi-hint {{
            font-size: 0.79rem;
            color: var(--aegis-ink-muted);
            margin-top: 0.35rem;
            line-height: 1.38;
        }}

        .aegis-kpi-card {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-top: 2px solid var(--aegis-border-strong);
            border-radius: 9px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(17, 24, 21, 0.03);
            min-height: 120px;
            height: 100%;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .aegis-kpi-card.accent-emerald {{
            border-top-color: {t["emerald"]};
        }}
        .aegis-kpi-card.accent-amber {{
            border-top-color: {t["attention_fg"]};
        }}
        .aegis-kpi-card.accent-sage {{
            border-top-color: {t["sage"]};
        }}
        .aegis-kpi-card.accent-forest {{
            border-top-color: {t["forest"]};
        }}
        .aegis-kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            color: var(--aegis-ink-muted);
            line-height: 1.3;
        }}
        .aegis-kpi-value {{
            font-family: var(--aegis-font-display);
            font-size: clamp(1.08rem, 1.45vw, 1.35rem);
            font-weight: 700;
            color: var(--aegis-ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            margin: 0.28rem 0 0.22rem 0;
        }}
        .aegis-kpi-delta {{
            font-size: 0.8rem;
            line-height: 1.3;
            min-height: 1.3em;
            color: var(--aegis-ink-2);
            font-variant-numeric: tabular-nums;
        }}
        .aegis-kpi-subcaption {{
            font-size: 0.75rem;
            line-height: 1.35;
            color: var(--aegis-ink-muted);
            margin-top: 0.25rem;
        }}

        /* Institutional Cards & Panels */
        .aegis-panel {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 2px rgba(17, 24, 21, 0.03);
            margin-bottom: 0.9rem;
        }}
        .aegis-panel-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }}
        .aegis-panel-title {{
            font-family: var(--aegis-font-display);
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin: 0;
        }}
        .aegis-attention-row {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.65rem 0;
            border-top: 1px solid var(--aegis-border);
        }}
        .aegis-attention-row:first-child {{
            border-top: none;
            padding-top: 0.15rem;
        }}
        .aegis-attention-name {{
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--aegis-ink);
            margin-bottom: 0.15rem;
        }}
        .aegis-attention-detail {{
            font-size: 0.81rem;
            color: var(--aegis-ink-2);
            line-height: 1.42;
        }}

        .aegis-step-card {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-radius: 9px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.5rem;
        }}
        .aegis-step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--aegis-forest);
            margin-bottom: 0.25rem;
        }}
        .aegis-step-title {{
            font-family: var(--aegis-font-display);
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin-bottom: 0.25rem;
        }}
        .aegis-step-desc {{
            font-size: 0.82rem;
            color: var(--aegis-ink-2);
            line-height: 1.45;
            min-height: 4.4em;
        }}

        /* Stage 4: Client Directory & Individual Workspace */
        .aegis-dir-header-strip {{
            display: grid;
            grid-template-columns: 2.1fr 1.0fr 1.05fr 0.9fr 0.95fr 0.9fr 1.15fr;
            gap: 0.65rem;
            padding: 0.5rem 0.95rem;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--aegis-ink-muted);
            border-bottom: 1px solid var(--aegis-border-strong);
            margin-bottom: 0.4rem;
        }}
        .aegis-client-card {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-radius: 9px;
            padding: 0.72rem 0.95rem;
            transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease;
        }}
        .aegis-client-card:hover {{
            border-color: var(--aegis-forest);
            box-shadow: 0 2px 6px rgba(20, 83, 45, 0.08);
        }}
        .aegis-client-card.is-selected {{
            border-color: var(--aegis-forest);
            border-left: 4px solid var(--aegis-forest);
            background-color: #F7FBF8;
        }}
        .aegis-client-card-grid {{
            display: grid;
            grid-template-columns: 2.1fr 1.0fr 1.05fr 0.9fr 0.95fr 0.9fr 1.15fr;
            gap: 0.65rem;
            align-items: center;
        }}
        .aegis-client-name {{
            font-family: var(--aegis-font-display);
            font-size: 0.94rem;
            font-weight: 700;
            color: var(--aegis-ink);
            line-height: 1.25;
        }}
        .aegis-client-sub {{
            font-size: 0.76rem;
            color: var(--aegis-ink-muted);
            margin-top: 0.1rem;
        }}
        .aegis-num-cell {{
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--aegis-ink);
            font-variant-numeric: tabular-nums;
        }}
        .aegis-num-sub {{
            font-size: 0.73rem;
            color: var(--aegis-ink-muted);
            font-variant-numeric: tabular-nums;
        }}
        .aegis-mobile-field-label {{
            display: none;
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--aegis-ink-muted);
            margin-bottom: 0.1rem;
        }}
        .aegis-limit-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 0.75rem;
        }}
        .aegis-limit-tile {{
            background-color: var(--aegis-surface-subtle);
            border: 1px solid var(--aegis-border);
            border-radius: 8px;
            padding: 0.65rem 0.78rem;
        }}
        .aegis-limit-label {{
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--aegis-ink-muted);
        }}
        .aegis-limit-val {{
            font-family: var(--aegis-font-display);
            font-size: 1.1rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin: 0.15rem 0;
            font-variant-numeric: tabular-nums;
        }}
        .aegis-limit-note {{
            font-size: 0.74rem;
            color: var(--aegis-ink-2);
            line-height: 1.35;
        }}

        /* Legacy / Shared Page Headers & Banners (preserved for Sections 2-6 until their stage) */
        .aegis-page-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            border-bottom: 1px solid var(--aegis-border);
            padding-bottom: 0.75rem;
            margin-bottom: 1.15rem;
        }}
        .aegis-page-title {{
            font-family: var(--aegis-font-display);
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin: 0;
        }}
        .aegis-page-subtitle {{
            font-size: 0.9rem;
            color: var(--aegis-ink-2);
            margin-top: 0.22rem;
        }}
        .aegis-pill {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background-color: var(--aegis-mint);
            color: var(--aegis-forest);
            border: 1px solid var(--aegis-border-strong);
        }}
        .aegis-banner {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-left: 4px solid var(--aegis-emerald);
            border-radius: 8px;
            padding: 0.7rem 1rem;
            font-size: 0.86rem;
            color: var(--aegis-ink-2);
            margin-bottom: 1rem;
        }}
        .aegis-banner.amber {{
            background-color: {t["attention_bg"]};
            border-left-color: {t["attention_fg"]};
            color: #78350F;
        }}
        .aegis-section-title {{
            font-family: var(--aegis-font-display);
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin-top: 1.1rem;
            margin-bottom: 0.55rem;
        }}
        .aegis-workflow-strip {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 1rem;
        }}
        .aegis-stage-card {{
            background-color: var(--aegis-surface);
            border: 1px solid var(--aegis-border);
            border-radius: 9px;
            padding: 0.75rem 0.85rem;
        }}
        .aegis-stage-num {{
            font-size: 0.7rem;
            font-weight: 700;
            color: var(--aegis-emerald);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .aegis-stage-name {{
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--aegis-ink);
            margin: 0.15rem 0;
        }}
        .aegis-stage-meta {{
            font-size: 0.79rem;
            color: var(--aegis-ink-2);
        }}

        /* Keyboard focus visibility */
        button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {{
            outline: 2px solid var(--aegis-forest) !important;
            outline-offset: 2px !important;
        }}

        @media (max-width: 1080px) {{
            .aegis-kpi-grid-3,
            .aegis-kpi-grid-4,
            .aegis-kpi-grid-5 {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .aegis-limit-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .aegis-dir-header-strip {{
                display: none;
            }}
            .aegis-client-card-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.55rem 0.75rem;
            }}
            .aegis-mobile-field-label {{
                display: block;
            }}
        }}

        @media (max-width: 960px) {{
            .block-container {{
                padding-top: 3.4rem;
            }}
            .aegis-onboarding-grid {{
                grid-template-columns: 1fr;
            }}
            .aegis-workflow-strip {{
                grid-template-columns: 1fr;
            }}
            .aegis-context-meta {{
                justify-content: flex-start;
                flex-wrap: wrap;
            }}
            .aegis-descriptor {{
                white-space: normal;
            }}
            .aegis-hero-title {{
                font-size: 1.45rem;
            }}
            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
                gap: 0.65rem !important;
            }}
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
        }}

        @media (max-width: 640px) {{
            .aegis-kpi-grid-2,
            .aegis-kpi-grid-3,
            .aegis-kpi-grid-4,
            .aegis-kpi-grid-5 {{
                grid-template-columns: 1fr;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_hero_kpi_html(
    label: str,
    value: str,
    delta: str = "",
    hint: str = "",
    *,
    badge_html: str = "",
) -> str:
    """Return HTML string for a primary hero KPI card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_delta = html.escape(delta) if delta else ""
    safe_hint = html.escape(hint) if hint else ""
    delta_block = f'<div class="aegis-kpi-delta">{safe_delta}</div>' if safe_delta else ""
    hint_block = f'<div class="aegis-kpi-hint">{safe_hint}</div>' if safe_hint else ""
    return (
        f'<div class="aegis-kpi-hero">'
        f'<div><div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">'
        f'<span class="aegis-kpi-label">{safe_label}</span>{badge_html}</div>'
        f'<div class="aegis-kpi-value">{safe_value}</div></div>'
        f"<div>{delta_block}{hint_block}</div>"
        f"</div>"
    )


def build_metric_card_html(
    label: str,
    value: str,
    delta: str = "",
    *,
    caption: str = "",
    accent: str = "",
    badge_html: str = "",
) -> str:
    """Return HTML string for a secondary institutional metric card."""
    cls = f"aegis-kpi-card {accent}".strip()
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    delta_text = html.escape(delta) if delta else "&nbsp;"
    caption_block = (
        f'<div class="aegis-kpi-subcaption">{html.escape(caption)}</div>' if caption else ""
    )
    header_html = (
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;">'
        f'<span class="aegis-kpi-label">{safe_label}</span>{badge_html}</div>'
        if badge_html
        else f'<div class="aegis-kpi-label">{safe_label}</div>'
    )
    return (
        f'<div class="{cls}">'
        f"<div>{header_html}"
        f'<div class="aegis-kpi-value">{safe_value}</div></div>'
        f'<div><div class="aegis-kpi-delta">{delta_text}</div>{caption_block}</div>'
        f"</div>"
    )


def render_hero_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    hint: str = "",
    *,
    badge_html: str = "",
) -> None:
    """Render a primary hero KPI card with clear visual hierarchy."""
    st.markdown(
        build_hero_kpi_html(label=label, value=value, delta=delta, hint=hint, badge_html=badge_html),
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    delta: str = "",
    *,
    caption: str = "",
    accent: str = "",
    badge_html: str = "",
) -> None:
    """Render a secondary institutional metric card."""
    st.markdown(
        build_metric_card_html(
            label=label, value=value, delta=delta, caption=caption, accent=accent, badge_html=badge_html
        ),
        unsafe_allow_html=True,
    )


def style_institutional_figure(
    fig: go.Figure,
    *,
    title: Optional[str] = None,
    height: int = 360,
    yaxis_title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_tickformat: Optional[str] = None,
) -> go.Figure:
    """Apply consistent institutional Plotly formatting across charts."""
    t = DESIGN_TOKENS
    layout_kwargs: dict = {
        "height": height,
        "paper_bgcolor": t["bg_card"],
        "plot_bgcolor": t["bg_card"],
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "color": t["text_primary"],
            "size": 12,
        },
        "margin": {"l": 56, "r": 24, "t": 68 if title else 28, "b": 46},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0.92)",
        },
        "xaxis": {
            "showgrid": False,
            "linecolor": t["border"],
            "tickcolor": t["border"],
            "title": xaxis_title,
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": "#EEF3F0",
            "linecolor": t["border"],
            "zerolinecolor": t["border_strong"],
            "title": yaxis_title,
            "automargin": True,
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": html.escape(title),
            "font": {
                "family": "Manrope, Inter, sans-serif",
                "size": 14,
                "color": t["text_primary"],
            },
            "x": 0.01,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        }
    if yaxis_tickformat:
        layout_kwargs["yaxis"]["tickformat"] = yaxis_tickformat

    fig.update_layout(**layout_kwargs)
    return fig
