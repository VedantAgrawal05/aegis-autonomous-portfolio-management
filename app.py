"""AEGIS Autonomous Portfolio Intelligence — Read-Only Platform Shell."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_empty_database_state
from src.ui.data_service import (
    DashboardDataService,
    StrategyInsightSummary,
    _strategy_from_detector_field,
    cached_list_runs,
    cached_load_directory_summary,
    cached_load_run_bundle,
    cached_load_strategy_insight_summary,
    cached_market_data,
    make_db_token,
)
from src.ui.design_system import inject_design_system_css
from src.ui.layout import (
    render_global_header_and_controls,
    resolve_configured_db_path,
)
from src.ui.styles import render_page_header
from src.ui.views import (
    render_agent_activity,
    render_client_portfolios,
    render_overview,
    render_risk_analytics,
    render_strategy_comparison,
    render_transactions_audit,
)


def _resolve_pair_ids(
    completed_runs: list,
    selected_run_id: str,
    selected_strategy: str,
) -> tuple[str | None, str | None]:
    """Identify paired AEGIS and Static SAA run IDs from run metadata."""
    aegis_runs = [
        r for r in completed_runs if _strategy_from_detector_field(r.detector_method) == "AEGIS"
    ]
    saa_runs = [
        r for r in completed_runs if _strategy_from_detector_field(r.detector_method) == "STATIC_SAA"
    ]
    aegis_id = (
        selected_run_id
        if selected_strategy == "AEGIS"
        else (aegis_runs[0].run_id if aegis_runs else None)
    )
    saa_id = (
        selected_run_id
        if selected_strategy == "STATIC_SAA"
        else (saa_runs[0].run_id if saa_runs else None)
    )
    return aegis_id, saa_id


def _resolve_comparison_pair(
    db_token: tuple[str, int, int],
    completed_runs: list,
    selected_run_id: str,
    selected_strategy: str,
    start_iso: str,
    end_iso: str,
):
    """Load matching AEGIS and Static SAA bundles scoped cleanly to the selected date window."""
    aegis_id, saa_id = _resolve_pair_ids(completed_runs, selected_run_id, selected_strategy)
    aegis_b = cached_load_run_bundle(db_token, aegis_id, start_iso, end_iso) if aegis_id else None
    saa_b = cached_load_run_bundle(db_token, saa_id, start_iso, end_iso) if saa_id else None
    return aegis_b, saa_b


def main() -> None:
    st.set_page_config(
        page_title="AEGIS | Autonomous Portfolio Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_design_system_css()

    db_path = resolve_configured_db_path()
    service = DashboardDataService(db_path)

    if not service.database_exists():
        render_global_header_and_controls([])
        render_page_header(
            "Portfolio Command Center",
            "Offline simulation analytics awaiting simulation data",
            badge_text="SIMULATION · NO ACTIVE RUN",
        )
        render_empty_database_state()
        return

    db_token = make_db_token(db_path)
    all_runs = cached_list_runs(db_token)
    completed_runs = [r for r in all_runs if r.status == "COMPLETED"]

    if not completed_runs:
        render_global_header_and_controls([])
        render_page_header(
            "Portfolio Command Center",
            "Read-only workspace awaiting completed simulation runs",
            badge_text="SIMULATION · NO COMPLETED RUNS",
        )
        render_empty_database_state()
        return

    active_section, guided_mode, selected_run_meta, start_iso, end_iso = render_global_header_and_controls(
        completed_runs
    )
    if selected_run_meta is None or start_iso is None or end_iso is None:
        render_empty_database_state()
        return

    selected_run_id = selected_run_meta.run_id
    selected_strategy = _strategy_from_detector_field(selected_run_meta.detector_method)

    try:
        if (
            active_section == "Portfolios"
            and st.session_state.get("aegis_portfolios_mode", "directory") == "directory"
        ):
            with st.spinner("Loading client portfolio directory..."):
                directory_summary = cached_load_directory_summary(
                    db_token, selected_run_id, start_iso, end_iso
                )
            if directory_summary is None:
                render_empty_database_state("The selected simulation run could not be loaded.")
                return
            render_client_portfolios(
                service,
                None,
                guided_mode=guided_mode,
                directory_summary=directory_summary,
            )
            return

        with st.spinner("Loading simulation run analytics..."):
            bundle = cached_load_run_bundle(db_token, selected_run_id, start_iso, end_iso)
        if bundle is None:
            render_empty_database_state("The selected simulation run could not be loaded.")
            return

        if active_section == "Overview":
            aegis_id, saa_id = _resolve_pair_ids(
                completed_runs, selected_run_id, selected_strategy
            )
            with st.spinner("Computing strategy comparison summary..."):
                if bundle.strategy == "AEGIS":
                    aegis_summary = StrategyInsightSummary.from_bundle(bundle)
                    saa_summary = (
                        cached_load_strategy_insight_summary(db_token, saa_id, start_iso, end_iso)
                        if saa_id
                        else None
                    )
                else:
                    saa_summary = StrategyInsightSummary.from_bundle(bundle)
                    aegis_summary = (
                        cached_load_strategy_insight_summary(db_token, aegis_id, start_iso, end_iso)
                        if aegis_id
                        else None
                    )
            render_overview(
                bundle,
                guided_mode=guided_mode,
                aegis_summary=aegis_summary,
                saa_summary=saa_summary,
            )
        elif active_section == "Portfolios":
            aegis_id, saa_id = _resolve_pair_ids(
                completed_runs, selected_run_id, selected_strategy
            )
            benchmark_id = saa_id if bundle.strategy == "AEGIS" else aegis_id
            render_client_portfolios(
                service,
                bundle,
                guided_mode=guided_mode,
                benchmark_loader=(
                    (lambda: cached_load_run_bundle(db_token, benchmark_id, start_iso, end_iso))
                    if benchmark_id
                    else None
                ),
                market_loader=cached_market_data,
            )
        elif active_section == "Strategy Lab":
            with st.spinner("Loading paired AEGIS and Static SAA simulation runs..."):
                aegis_b, saa_b = _resolve_comparison_pair(
                    db_token, completed_runs, selected_run_id, bundle.strategy, start_iso, end_iso
                )
            render_strategy_comparison(aegis_b, saa_b, guided_mode=guided_mode)
        elif active_section == "Risk & Controls":
            with st.spinner("Loading synthetic market risk inputs..."):
                market_df = cached_market_data()
            render_risk_analytics(bundle, market_df, guided_mode=guided_mode)
        elif active_section == "Agent Activity":
            with st.spinner("Loading synthetic market context and workflow audits..."):
                market_df = cached_market_data()
            render_agent_activity(
                bundle,
                service=service,
                all_runs=completed_runs,
                market_df=market_df,
                guided_mode=guided_mode,
            )
        elif active_section == "Audit Trail":
            render_transactions_audit(
                bundle,
                all_runs,
                service=service,
                guided_mode=guided_mode,
            )
    except Exception as exc:
        st.error(
            f"Unable to render `{active_section}` for run `{selected_run_id}`: {exc}"
        )


if __name__ == "__main__":
    main()
