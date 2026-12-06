"""Global institutional application header, navigation, scope toolbar, and restricted settings."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import streamlit as st

from src.core.config import DEFAULT_DB_PATH
from src.models.domain import SimulationRun
from src.ui.data_service import _strategy_from_detector_field
from src.ui.design_system import (
    AEGIS_LOGO_SVG,
    NAV_BY_ID,
    NAV_SECTION_IDS,
    status_badge_html,
)


@dataclass(frozen=True)
class GlobalHeaderContext:
    """Resolved workspace selection and settings produced by the global shell."""

    active_section: str
    guided_mode: bool
    db_path: Path
    selected_run_id: Optional[str]
    selected_run: Optional[SimulationRun]
    start_iso: Optional[str]
    end_iso: Optional[str]


def init_shell_state() -> None:
    """Initialize global session state keys cleanly."""
    if st.session_state.get("aegis_active_nav") not in NAV_SECTION_IDS:
        st.session_state["aegis_active_nav"] = NAV_SECTION_IDS[0]
    if st.session_state.get("aegis_terminology_mode") not in ("Guided", "Advanced"):
        st.session_state["aegis_terminology_mode"] = "Guided"
    if "aegis_onboarding_visible" not in st.session_state:
        st.session_state["aegis_onboarding_visible"] = True
    if "aegis_dev_diag_enabled" not in st.session_state:
        st.session_state["aegis_dev_diag_enabled"] = False


def navigate_to(section_id: str) -> None:
    """Callback-safe helper to switch the active primary navigation workspace."""
    if section_id in NAV_SECTION_IDS:
        st.session_state["aegis_active_nav"] = section_id


def set_onboarding_visible(visible: bool) -> None:
    """Callback-safe helper to toggle the first-use onboarding strip."""
    st.session_state["aegis_onboarding_visible"] = visible


def _clear_custom_db_override(default_path: Path) -> None:
    st.session_state["aegis_custom_db_path"] = str(default_path)


def _format_strategy_display(strategy_code: str) -> str:
    if strategy_code == "AEGIS":
        return "AEGIS Regime-Aware"
    if strategy_code == "STATIC_SAA":
        return "Static SAA Baseline"
    return strategy_code


def _build_run_option_map(runs: list[SimulationRun]) -> dict[str, str]:
    """Create human-readable unique option labels for simulation runs."""
    raw_counts: dict[str, int] = {}
    base_labels: list[tuple[str, SimulationRun]] = []
    for run in runs:
        raw_strat = _strategy_from_detector_field(run.detector_method)
        short_strat = "AEGIS" if raw_strat == "AEGIS" else ("Static SAA" if raw_strat == "STATIC_SAA" else raw_strat)
        base = f"{short_strat} · {run.num_clients} accts ({run.start_date.isoformat()} → {run.end_date.isoformat()})"
        raw_counts[base] = raw_counts.get(base, 0) + 1
        base_labels.append((base, run))

    options: dict[str, str] = {}
    for base, run in base_labels:
        label = base if raw_counts[base] == 1 else f"{base} · #{run.run_id[-6:]}"
        options[label] = run.run_id
    return options


def resolve_configured_db_path() -> Path:
    """Resolve the active SQLite DB path from environment or restricted settings state."""
    env_or_default = Path(os.environ.get("AEGIS_DB_PATH", str(DEFAULT_DB_PATH)))
    custom_raw = st.session_state.get("aegis_custom_db_path")
    if isinstance(custom_raw, str) and custom_raw.strip():
        return Path(custom_raw.strip())
    return env_or_default


def render_global_header_and_controls(
    completed_runs: list[SimulationRun],
) -> tuple[str, bool, Optional[SimulationRun], Optional[str], Optional[str]]:
    """Render the shared global header (Left/Center/Right) and run context toolbar.

    Returns:
        `(active_section, guided_mode, selected_run, start_iso, end_iso)`
    """
    init_shell_state()
    default_db = Path(os.environ.get("AEGIS_DB_PATH", str(DEFAULT_DB_PATH)))
    active_db = resolve_configured_db_path()

    # Pre-resolve filtered runs and current selection cleanly for right-header context badge
    selected_run_meta: Optional[SimulationRun] = None
    start_iso: Optional[str] = None
    end_iso: Optional[str] = None
    available_strategies = sorted(
        {_strategy_from_detector_field(r.detector_method) for r in completed_runs}
    )

    # Pure top application header card
    with st.container(border=True):
        col_brand, col_nav, col_right = st.columns([1.50, 6.15, 2.35], vertical_alignment="center")

        with col_brand:
            st.markdown(
                f'<div class="aegis-topbar-brand">'
                f"<div>{AEGIS_LOGO_SVG}</div>"
                f"<div>"
                f'<div class="aegis-wordmark">AEGIS</div>'
                f'<div class="aegis-descriptor">Portfolio Intelligence</div>'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with col_nav:
            selected_nav = st.segmented_control(
                "Primary Navigation",
                options=list(NAV_SECTION_IDS),
                format_func=lambda sid: f"{NAV_BY_ID[sid].icon} {NAV_BY_ID[sid].label}",
                selection_mode="single",
                required=True,
                key="aegis_active_nav",
                label_visibility="collapsed",
                width="content",
                wrap=True,
            )
            active_section = selected_nav or NAV_SECTION_IDS[0]

        # Resolve active strategy/run preview before drawing right-hand status badge
        strategy_preview = st.session_state.get("aegis_strategy_filter", "All Strategies")
        runs_preview = [
            r
            for r in completed_runs
            if strategy_preview == "All Strategies"
            or _strategy_from_detector_field(r.detector_method) == strategy_preview
        ] or completed_runs
        runs_preview = sorted(
            runs_preview,
            key=lambda r: (
                0 if _strategy_from_detector_field(r.detector_method) == "AEGIS" else 1,
                -r.started_at.timestamp(),
            ),
        )
        run_option_map = _build_run_option_map(runs_preview)
        preview_run_id = run_option_map.get(st.session_state.get("aegis_selected_run_label", ""))
        if preview_run_id:
            preview_run = next((r for r in completed_runs if r.run_id == preview_run_id), runs_preview[0])
        elif runs_preview:
            preview_run = runs_preview[0]
        else:
            preview_run = None

        preview_as_of: Optional[str] = None
        if preview_run is not None:
            saved_dates = st.session_state.get(f"aegis_date_window_{preview_run.run_id}")
            if isinstance(saved_dates, tuple) and len(saved_dates) == 2:
                preview_as_of = saved_dates[1].isoformat()
            elif isinstance(saved_dates, tuple) and len(saved_dates) == 1:
                preview_as_of = saved_dates[0].isoformat()
            else:
                preview_as_of = preview_run.end_date.isoformat()

        with col_right:
            r_meta, r_settings = st.columns([1.22, 1.08], vertical_alignment="center")
            with r_meta:
                badge = status_badge_html("SIMULATION · READ-ONLY", tone="neutral", icon="◆")
                as_of_html = (
                    f'<div style="font-size:0.72rem;color:#6B7A72;font-weight:600;margin-top:0.2rem;font-variant-numeric:tabular-nums;">As of {html.escape(preview_as_of)}</div>'
                    if preview_as_of
                    else ""
                )
                st.markdown(
                    f'<div style="display:flex;flex-direction:column;align-items:flex-end;">{badge}{as_of_html}</div>',
                    unsafe_allow_html=True,
                )
            with r_settings:
                with st.popover("Settings", icon=":material/settings:", width="stretch"):
                    st.markdown("**Workspace Preferences**")
                    active_mode = st.session_state.get("aegis_terminology_mode", "Guided")
                    st.caption(
                        f"Language Mode: **{active_mode}** (switch anytime in the header toolbar)."
                    )

                    st.divider()
                    dev_enabled = st.toggle(
                        "Developer & Technical Diagnostics",
                        key="aegis_dev_diag_enabled",
                        help="Restricted view for engineering diagnostics, raw SQLite path configuration, and cache controls.",
                    )
                    if dev_enabled:
                        st.caption("Restricted developer controls (hidden in standard view):")
                        st.text_input(
                            "SQLite Database Path (Read-Only URI)",
                            value=str(active_db),
                            key="aegis_custom_db_path",
                            help="Opened strictly with SQLite ?mode=ro and PRAGMA query_only=ON.",
                        )
                        c_reset, c_cache = st.columns(2)
                        with c_reset:
                            st.button(
                                "Reset DB Path",
                                on_click=_clear_custom_db_override,
                                args=(default_db,),
                                width="stretch",
                            )
                        with c_cache:
                            if st.button("Clear UI Cache", width="stretch"):
                                st.cache_data.clear()
                                st.rerun()
                        if preview_run is not None:
                            st.code(
                                (
                                    f"run_id: {preview_run.run_id}\n"
                                    f"detector: {preview_run.detector_method}\n"
                                    f"db_exists: {active_db.exists()}\n"
                                    f"access_mode: SQLITE_RO (query_only=ON)"
                                ),
                                language="text",
                            )
                        else:
                            st.code(
                                f"db_exists: {active_db.exists()}\ncompleted_runs: {len(completed_runs)}",
                                language="text",
                            )
                    else:
                        st.caption("Strict SQLite read-only mode enabled. Technical diagnostics hidden.")

        # Second row inside unified global header: Scope & Run selectors + As-of + Guided toggle
        if completed_runs:
            st.markdown('<div class="aegis-header-divider"></div>', unsafe_allow_html=True)
            c_strat, c_run, c_dates, c_mode = st.columns([1.3, 2.8, 1.9, 1.5], vertical_alignment="bottom")

            with c_strat:
                strategy_filter = st.selectbox(
                    "Strategy Focus",
                    ["All Strategies"] + available_strategies,
                    format_func=lambda s: "All Strategies" if s == "All Strategies" else _format_strategy_display(s),
                    key="aegis_strategy_filter",
                )

            runs_for_strategy = [
                r
                for r in completed_runs
                if strategy_filter == "All Strategies"
                or _strategy_from_detector_field(r.detector_method) == strategy_filter
            ] or completed_runs

            runs_for_strategy = sorted(
                runs_for_strategy,
                key=lambda r: (
                    0 if _strategy_from_detector_field(r.detector_method) == "AEGIS" else 1,
                    -r.started_at.timestamp(),
                ),
            )
            run_option_map = _build_run_option_map(runs_for_strategy)

            with c_run:
                selected_run_label = st.selectbox(
                    "Active Simulation Run",
                    options=list(run_option_map.keys()),
                    key="aegis_selected_run_label",
                )
            selected_run_id = run_option_map[selected_run_label]
            selected_run_meta = next(r for r in completed_runs if r.run_id == selected_run_id)

            with c_dates:
                date_bounds = (selected_run_meta.start_date, selected_run_meta.end_date)
                date_range = st.date_input(
                    "Evaluation Period",
                    value=date_bounds,
                    min_value=selected_run_meta.start_date,
                    max_value=selected_run_meta.end_date,
                    key=f"aegis_date_window_{selected_run_meta.run_id}",
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_iso, end_iso = date_range[0].isoformat(), date_range[1].isoformat()
                elif isinstance(date_range, tuple) and len(date_range) == 1:
                    start_iso, end_iso = date_range[0].isoformat(), date_range[0].isoformat()
                else:
                    start_iso = selected_run_meta.start_date.isoformat()
                    end_iso = selected_run_meta.end_date.isoformat()

            with c_mode:
                st.segmented_control(
                    "Language Mode",
                    options=["Guided", "Advanced"],
                    key="aegis_terminology_mode",
                    required=True,
                    width="stretch",
                    help="Guided translates institutional terms into plain English; Advanced shows standard financial terminology.",
                )

    guided_mode = st.session_state.get("aegis_terminology_mode", "Guided") == "Guided"
    return active_section, guided_mode, selected_run_meta, start_iso, end_iso
