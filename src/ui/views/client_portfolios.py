"""Stage 4: Institutional Client Directory & Individual Client Portfolio Workspace."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.assets import RiskTolerance
from src.models.domain import ClientProfile, PortfolioSnapshot
from src.ui.data_service import (
    ClientDirectorySummary,
    DashboardDataService,
    RunAnalyticsBundle,
)
from src.ui.design_system import (
    DESIGN_TOKENS,
    StatusTone,
    build_metric_card_html,
    status_badge_html,
    style_institutional_figure,
)
from src.ui.terminology import term_label
from src.utils.finance_math import compute_exposure_and_concentration

CLIENT_SUBNAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("Overview", ":material/space_dashboard:"),
    ("Holdings", ":material/pie_chart:"),
    ("Performance", ":material/show_chart:"),
    ("Risk", ":material/verified_user:"),
    ("Activity", ":material/history:"),
)
CLIENT_SUBNAV_IDS: tuple[str, ...] = tuple(item[0] for item in CLIENT_SUBNAV_ITEMS)
CLIENT_SUBNAV_ICONS: dict[str, str] = dict(CLIENT_SUBNAV_ITEMS)

_TIER_ORDER = {
    RiskTolerance.CONSERVATIVE.value: 0,
    RiskTolerance.MODERATE.value: 1,
    RiskTolerance.AGGRESSIVE.value: 2,
}


@dataclass(frozen=True)
class ClientDirectoryEntry:
    """Flattened read-only directory summary for one client inside a single run."""

    client_id: str
    full_name: str
    risk_tolerance: str
    investment_objective: str
    portfolio_value: float
    total_return: float
    annualized_return: float
    max_drawdown: float
    cash_balance: float
    cash_weight: float
    status_label: str
    status_category: str  # "Healthy" | "Passive Drift" | "Risk / Policy Alert"
    status_tone: StatusTone
    status_icon: str
    drift_snapshots: int


def _classify_client_policy_status(
    *,
    compliance_breaches: int,
    risk_rejections: int,
    drawdown_breaches: int,
    drift_snapshots: int,
) -> tuple[str, str, StatusTone, str]:
    """Classify client policy status while never mislabeling passive drift as a breach."""
    if compliance_breaches > 0:
        return ("Policy Breach", "Risk / Policy Alert", "critical", "✕")
    if risk_rejections > 0 or drawdown_breaches > 0:
        return ("Risk Alert", "Risk / Policy Alert", "attention", "⚠")
    if drift_snapshots > 0:
        return ("Passive Drift", "Passive Drift", "attention", "⚠")
    return ("Healthy", "Healthy", "healthy", "✓")


def build_client_directory_entries(
    bundle: Optional[RunAnalyticsBundle] = None,
    *,
    summary: Optional[ClientDirectorySummary] = None,
) -> list[ClientDirectoryEntry]:
    """Assemble run-isolated summary records from either a full bundle or directory summary."""
    entries: list[ClientDirectoryEntry] = []
    if summary is not None:
        for row in sorted(summary.rows, key=lambda r: r.client_id):
            status_label, status_cat, status_tone, status_icon = _classify_client_policy_status(
                compliance_breaches=row.compliance_breaches_count,
                risk_rejections=row.risk_rejections_count,
                drawdown_breaches=row.drawdown_breaches_count,
                drift_snapshots=row.drift_snapshots,
            )
            entries.append(
                ClientDirectoryEntry(
                    client_id=row.client_id,
                    full_name=row.full_name,
                    risk_tolerance=row.risk_tolerance,
                    investment_objective=row.investment_objective,
                    portfolio_value=float(row.portfolio_value),
                    total_return=float(row.total_return),
                    annualized_return=float(row.annualized_return),
                    max_drawdown=float(row.max_drawdown),
                    cash_balance=float(row.cash_balance),
                    cash_weight=float(row.cash_weight),
                    status_label=status_label,
                    status_category=status_cat,
                    status_tone=status_tone,
                    status_icon=status_icon,
                    drift_snapshots=row.drift_snapshots,
                )
            )
        return entries

    if bundle is None:
        return entries

    for cid, client in sorted(bundle.clients_by_id.items()):
        metrics = bundle.client_metrics.get(cid)
        snap = bundle.latest_snapshots_by_client.get(cid)
        if metrics is None:
            continue

        cur_nav = snap.total_nav if snap is not None else metrics.ending_nav
        cur_cash = snap.cash_balance if snap is not None else 0.0
        cash_w = snap.weights.get("CASH", 0.0) if snap is not None else 0.0
        drift_cnt = metrics.exposure_drift.total_drift_snapshots if metrics.exposure_drift else 0

        status_label, status_cat, status_tone, status_icon = _classify_client_policy_status(
            compliance_breaches=metrics.compliance_breaches_count,
            risk_rejections=metrics.risk_rejections_count,
            drawdown_breaches=metrics.drawdown_breaches_count,
            drift_snapshots=drift_cnt,
        )
        entries.append(
            ClientDirectoryEntry(
                client_id=cid,
                full_name=client.full_name,
                risk_tolerance=client.risk_tolerance.value,
                investment_objective=client.investment_objective,
                portfolio_value=float(cur_nav),
                total_return=float(metrics.total_return),
                annualized_return=float(metrics.annualized_return),
                max_drawdown=float(metrics.max_drawdown),
                cash_balance=float(cur_cash),
                cash_weight=float(cash_w),
                status_label=status_label,
                status_category=status_cat,
                status_tone=status_tone,
                status_icon=status_icon,
                drift_snapshots=drift_cnt,
            )
        )
    return entries


def filter_and_sort_directory_entries(
    entries: list[ClientDirectoryEntry],
    *,
    search_query: str = "",
    risk_tier: str = "All Risk Tiers",
    status_filter: str = "All Statuses",
    sort_by: str = "Portfolio Value (High → Low)",
) -> list[ClientDirectoryEntry]:
    """Filter and sort client directory entries deterministically."""
    q = search_query.strip().lower()
    filtered = []
    for row in entries:
        if q and q not in row.client_id.lower() and q not in row.full_name.lower():
            continue
        if risk_tier != "All Risk Tiers" and row.risk_tolerance != risk_tier:
            continue
        if status_filter != "All Statuses" and row.status_category != status_filter:
            continue
        filtered.append(row)

    sort_key_map = {
        "Portfolio Value (High → Low)": (lambda r: (-r.portfolio_value, r.client_id)),
        "Portfolio Value (Low → High)": (lambda r: (r.portfolio_value, r.client_id)),
        "Total Return (High → Low)": (lambda r: (-r.total_return, r.client_id)),
        "Total Return (Low → High)": (lambda r: (r.total_return, r.client_id)),
        "Largest Drop (Mildest First)": (lambda r: (-r.max_drawdown, r.client_id)),
        "Largest Drop (Deepest First)": (lambda r: (r.max_drawdown, r.client_id)),
        "Risk Tier (Conservative → Aggressive)": (
            lambda r: (_TIER_ORDER.get(r.risk_tolerance, 9), r.client_id)
        ),
        "Risk Tier (Aggressive → Conservative)": (
            lambda r: (-_TIER_ORDER.get(r.risk_tolerance, 9), r.client_id)
        ),
        "Client ID (A → Z)": (lambda r: (r.client_id,)),
    }
    key_fn = sort_key_map.get(sort_by, sort_key_map["Portfolio Value (High → Low)"])
    return sorted(filtered, key=key_fn)


def _open_client_workspace(client_id: str) -> None:
    st.session_state["aegis_selected_client_id"] = client_id
    st.session_state["aegis_portfolios_mode"] = "workspace"
    st.session_state["aegis_workspace_client_select"] = client_id


def _back_to_directory() -> None:
    st.session_state["aegis_portfolios_mode"] = "directory"


def _on_workspace_switcher_change() -> None:
    choice = st.session_state.get("aegis_workspace_client_select")
    if isinstance(choice, str) and choice:
        st.session_state["aegis_selected_client_id"] = choice


def _reset_directory_filters() -> None:
    st.session_state["aegis_dir_search"] = ""
    st.session_state["aegis_dir_tier"] = "All Risk Tiers"
    st.session_state["aegis_dir_status"] = "All Statuses"
    st.session_state["aegis_dir_sort"] = "Portfolio Value (High → Low)"


def _tier_badge_html(tier_value: str) -> str:
    if tier_value == RiskTolerance.CONSERVATIVE.value:
        return status_badge_html(tier_value, tone="healthy", icon="●")
    if tier_value == RiskTolerance.MODERATE.value:
        return status_badge_html(tier_value, tone="neutral", icon="◆")
    return status_badge_html(tier_value, tone="attention", icon="▲")


def _render_directory_view(
    bundle: Optional[RunAnalyticsBundle] = None,
    *,
    guided_mode: bool,
    directory_summary: Optional[ClientDirectorySummary] = None,
) -> None:
    """Render searchable, filterable 50-client portfolio directory."""
    if directory_summary is not None:
        agg = directory_summary.aggregate_metrics
        strategy = directory_summary.strategy
    elif bundle is not None:
        agg = bundle.aggregate_metrics
        strategy = bundle.strategy
    else:
        st.warning("No client directory summary is available.")
        return

    strategy_label = (
        "AEGIS Regime-Aware" if strategy == "AEGIS" else "Static SAA Baseline"
    )
    all_entries = build_client_directory_entries(bundle, summary=directory_summary)
    cons_cnt = sum(1 for e in all_entries if e.risk_tolerance == RiskTolerance.CONSERVATIVE.value)
    mod_cnt = sum(1 for e in all_entries if e.risk_tolerance == RiskTolerance.MODERATE.value)
    aggr_cnt = sum(1 for e in all_entries if e.risk_tolerance == RiskTolerance.AGGRESSIVE.value)

    st.markdown(
        f"""
        <div class="aegis-hero-card">
          <div class="aegis-hero-top">
            <div>
              <div class="aegis-hero-eyebrow">Portfolio Directory · {html.escape(strategy_label)}</div>
              <h1 class="aegis-hero-title">Client Portfolios</h1>
              <p class="aegis-hero-desc">
                Monitor individual client accounts, investment objectives, allocation and portfolio health.
                Select any account below to launch its dedicated portfolio workspace.
              </p>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.4rem;">
              {status_badge_html(f"{len(all_entries)} Simulated Portfolios", tone="healthy", icon="✓")}
              {status_badge_html("Offline Simulation · Read-Only", tone="neutral", icon="◆")}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary_html = "".join(
        [
            build_metric_card_html(
                label="Portfolios Monitored",
                value=f"{agg.num_clients} Accounts",
                delta="Isolated simulated mandates",
                caption="Click any row to open account details",
                accent="accent-forest",
            ),
            build_metric_card_html(
                label=term_label("aum", guided=guided_mode),
                value=f"${agg.total_ending_aum:,.0f}",
                delta=f"Initial Capital: ${agg.total_initial_aum:,.0f}",
                caption="Combined cash & holdings value",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label="Average Portfolio Return",
                value=f"{agg.mean_total_return * 100:+.2f}%",
                delta=f"Weighted Total: {agg.aum_weighted_total_return * 100:+.2f}%",
                caption=f"Annualized mean: {agg.mean_annualized_return * 100:+.2f}%",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label="Clients by Risk Tier",
                value=f"{cons_cnt} / {mod_cnt} / {aggr_cnt}",
                delta="Cons · Mod · Aggr",
                caption="Tiered volatility & exposure caps",
                accent="accent-forest",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{summary_html}</div>', unsafe_allow_html=True)

    # Search, Filters, and Sort Bar directly mapped above the Directory
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2.2, 1.3, 1.3, 1.8], vertical_alignment="bottom")
        with f1:
            search_q = st.text_input(
                "Search Client",
                key="aegis_dir_search",
                placeholder="Search by client name or ID (e.g., AEGIS-001)",
            )
        with f2:
            tier_choice = st.selectbox(
                "Risk Profile",
                ["All Risk Tiers", "Conservative", "Moderate", "Aggressive"],
                key="aegis_dir_tier",
            )
        with f3:
            status_choice = st.selectbox(
                "Portfolio Status",
                ["All Statuses", "Healthy", "Passive Drift", "Risk / Policy Alert"],
                key="aegis_dir_status",
            )
        with f4:
            sort_choice = st.selectbox(
                "Sort By",
                [
                    "Portfolio Value (High → Low)",
                    "Portfolio Value (Low → High)",
                    "Total Return (High → Low)",
                    "Total Return (Low → High)",
                    "Largest Drop (Mildest First)",
                    "Largest Drop (Deepest First)",
                    "Risk Tier (Conservative → Aggressive)",
                    "Risk Tier (Aggressive → Conservative)",
                    "Client ID (A → Z)",
                ],
                key="aegis_dir_sort",
            )

        filtered = filter_and_sort_directory_entries(
            all_entries,
            search_query=search_q,
            risk_tier=tier_choice,
            status_filter=status_choice,
            sort_by=sort_choice,
        )

        st.caption(
            f"Showing **{len(filtered)}** of **{len(all_entries)}** simulated client portfolios · "
            "Passive Drift reflects price movement between 21-day rebalances (never a compliance breach)."
        )

        if not filtered:
            st.info("No client portfolios match the current search and filter criteria.")
            st.button(
                "Reset Directory Filters",
                on_click=_reset_directory_filters,
                key="aegis_dir_reset_btn",
                width="content",
            )
            return

        drop_heading = "Largest Drop" if guided_mode else "Max Drawdown"
        st.markdown(
            f"""
            <div class="aegis-dir-header-strip">
              <div>Client Account</div>
              <div>Risk Profile</div>
              <div>{html.escape(term_label("nav", guided=guided_mode))}</div>
              <div>Total Return</div>
              <div>{html.escape(drop_heading)}</div>
              <div>Cash Alloc.</div>
              <div>Policy Status</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_cid = st.session_state.get("aegis_selected_client_id")
        for row in filtered:
            is_sel = row.client_id == selected_cid
            sel_cls = "aegis-client-card is-selected" if is_sel else "aegis-client-card"
            ret_color = DESIGN_TOKENS["healthy_fg"] if row.total_return >= 0 else DESIGN_TOKENS["critical_fg"]
            status_badge = status_badge_html(
                row.status_label,
                tone=row.status_tone,
                icon=row.status_icon,
            )
            c_info, c_action = st.columns([6.4, 1.3], vertical_alignment="center")
            with c_info:
                st.markdown(
                    f"""
                    <div class="{sel_cls}">
                      <div class="aegis-client-card-grid">
                        <div>
                          <div class="aegis-client-name">{html.escape(row.full_name)} · {html.escape(row.client_id)}</div>
                          <div class="aegis-client-sub">{html.escape(row.investment_objective)}</div>
                        </div>
                        <div>{_tier_badge_html(row.risk_tolerance)}</div>
                        <div>
                          <div class="aegis-num-cell">${row.portfolio_value:,.2f}</div>
                          <div class="aegis-num-sub">Ann: {row.annualized_return * 100:+.2f}%</div>
                        </div>
                        <div class="aegis-num-cell" style="color:{ret_color};">{row.total_return * 100:+.2f}%</div>
                        <div class="aegis-num-cell">{row.max_drawdown * 100:.2f}%</div>
                        <div>
                          <div class="aegis-num-cell">{row.cash_weight * 100:.1f}%</div>
                          <div class="aegis-num-sub">${row.cash_balance:,.0f}</div>
                        </div>
                        <div>{status_badge}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_action:
                st.button(
                    "Open Workspace →",
                    key=f"aegis_open_client_{row.client_id}",
                    on_click=_open_client_workspace,
                    args=(row.client_id,),
                    type="primary" if is_sel else "secondary",
                    width="stretch",
                )


def _render_workspace_header_and_kpis(
    bundle: RunAnalyticsBundle,
    client: ClientProfile,
    latest_snap: Optional[PortfolioSnapshot],
    *,
    guided_mode: bool,
) -> None:
    """Render persistent selected-client bar, mandate limits, and 6 performance KPIs."""
    all_clients = sorted(bundle.clients_by_id.values(), key=lambda c: c.client_id)
    metrics = bundle.client_metrics[client.client_id]
    agg = bundle.aggregate_metrics
    as_of_date = latest_snap.snapshot_date.isoformat() if latest_snap else bundle.run.end_date.isoformat()
    strategy_label = "AEGIS Regime-Aware" if bundle.strategy == "AEGIS" else "Static SAA Baseline"

    drift_cnt = metrics.exposure_drift.total_drift_snapshots if metrics.exposure_drift else 0
    s_label, _, s_tone, s_icon = _classify_client_policy_status(
        compliance_breaches=metrics.compliance_breaches_count,
        risk_rejections=metrics.risk_rejections_count,
        drawdown_breaches=metrics.drawdown_breaches_count,
        drift_snapshots=drift_cnt,
    )

    # Top Workspace Navigation Strip (always keeps selected client visible)
    nav_l, nav_c, nav_r = st.columns([1.45, 2.8, 1.5], vertical_alignment="center")
    with nav_l:
        st.button(
            "← Back to Client Directory",
            on_click=_back_to_directory,
            key="aegis_back_to_dir_btn",
            width="content",
        )
    with nav_c:
        client_ids = [c.client_id for c in all_clients]
        if st.session_state.get("aegis_workspace_client_select") not in client_ids:
            st.session_state["aegis_workspace_client_select"] = client.client_id
        st.selectbox(
            "Selected Client Account",
            options=client_ids,
            format_func=lambda cid: f"{cid} — {bundle.clients_by_id[cid].full_name} ({bundle.clients_by_id[cid].risk_tolerance.value})",
            key="aegis_workspace_client_select",
            on_change=_on_workspace_switcher_change,
            label_visibility="collapsed",
        )
    with nav_r:
        st.markdown(
            f'<div style="display:flex;justify-content:flex-end;gap:0.4rem;flex-wrap:wrap;">'
            f'{status_badge_html(s_label, tone=s_tone, icon=s_icon)}'
            f'<span class="aegis-asof-chip">As of {html.escape(as_of_date)}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # A. Client Identity & Mandate Card
    restricted_txt = ", ".join(client.restricted_assets) if client.restricted_assets else "None"
    permitted_txt = ", ".join(sym for sym in client.permitted_assets if sym != "CASH")
    if guided_mode:
        limit_notes = (
            "Caps concentration in any single holding.",
            "Maximum share invested outside cash.",
            "Baseline liquidity floor held in cash.",
            "Target annual value-swing ceiling.",
            "Loss drop limit triggering defensive halt.",
        )
    else:
        limit_notes = (
            "Single-asset max portfolio weight.",
            "Total non-cash risky asset cap.",
            "Required minimum CASH weight floor.",
            "Max estimated 60d annualized vol.",
            "Client max drawdown stop threshold.",
        )

    st.markdown(
        f"""
        <div class="aegis-hero-card">
          <div class="aegis-hero-top">
            <div>
              <div class="aegis-hero-eyebrow">Client Account · {html.escape(client.client_id)} · {html.escape(strategy_label)}</div>
              <h1 class="aegis-hero-title">{html.escape(client.full_name)}</h1>
              <p class="aegis-hero-desc">
                <strong>Investment Objective:</strong> {html.escape(client.investment_objective)} ·
                <strong>Initial Capital:</strong> ${client.initial_capital:,.0f} ·
                <strong>Simulation Run:</strong> {html.escape(strategy_label)} (As of {html.escape(as_of_date)})
              </p>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.4rem;">
              {_tier_badge_html(client.risk_tolerance.value)}
              {status_badge_html("Simulated Account · Read-Only", tone="neutral", icon="◆")}
            </div>
          </div>
          <div class="aegis-hero-meta-row">
            <span><strong>Permitted Assets:</strong> {html.escape(permitted_txt)} + CASH</span>
            <span>·</span>
            <span><strong>Restricted Assets:</strong> {html.escape(restricted_txt)}</span>
          </div>
          <div class="aegis-limit-grid">
            <div class="aegis-limit-tile">
              <div class="aegis-limit-label">Max Single Asset</div>
              <div class="aegis-limit-val">{client.max_asset_exposure:.0%}</div>
              <div class="aegis-limit-note">{html.escape(limit_notes[0])}</div>
            </div>
            <div class="aegis-limit-tile">
              <div class="aegis-limit-label">Max Risky Assets</div>
              <div class="aegis-limit-val">{client.max_risky_exposure:.0%}</div>
              <div class="aegis-limit-note">{html.escape(limit_notes[1])}</div>
            </div>
            <div class="aegis-limit-tile">
              <div class="aegis-limit-label">Min Cash Reserve</div>
              <div class="aegis-limit-val">{client.min_cash_reserve:.0%}</div>
              <div class="aegis-limit-note">{html.escape(limit_notes[2])}</div>
            </div>
            <div class="aegis-limit-tile">
              <div class="aegis-limit-label">Max Volatility</div>
              <div class="aegis-limit-val">{client.max_annualized_volatility:.0%}</div>
              <div class="aegis-limit-note">{html.escape(limit_notes[3])}</div>
            </div>
            <div class="aegis-limit-tile">
              <div class="aegis-limit-label">Max Drawdown</div>
              <div class="aegis-limit-val">{client.max_drawdown_limit:.0%}</div>
              <div class="aegis-limit-note">{html.escape(limit_notes[4])}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Client Performance Overview (6 prominent KPIs in responsive 3x2 grid)
    cur_nav = latest_snap.total_nav if latest_snap is not None else metrics.ending_nav
    cur_cash = latest_snap.cash_balance if latest_snap is not None else 0.0
    cash_w = latest_snap.weights.get("CASH", 0.0) if latest_snap is not None else 0.0
    ret_vs_cohort_pp = (metrics.total_return - agg.mean_total_return) * 100.0
    ann_vs_cohort_pp = (metrics.annualized_return - agg.mean_annualized_return) * 100.0

    perf_html = "".join(
        [
            build_metric_card_html(
                label=term_label("nav", guided=guided_mode),
                value=f"${cur_nav:,.2f}",
                delta=f"Initial Capital: ${client.initial_capital:,.0f}",
                caption=f"Gain/Loss: ${cur_nav - client.initial_capital:+,.2f}",
                accent="accent-forest",
            ),
            build_metric_card_html(
                label="Total Return",
                value=f"{metrics.total_return * 100:+.2f}%",
                delta=f"vs. Cohort Mean: {ret_vs_cohort_pp:+.2f} pp",
                caption=f"50-client cohort avg: {agg.mean_total_return * 100:+.2f}%",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label=term_label("annualized_return", guided=guided_mode),
                value=f"{metrics.annualized_return * 100:+.2f}%",
                delta=f"vs. Cohort Mean: {ann_vs_cohort_pp:+.2f} pp",
                caption=f"{term_label('sharpe', guided=guided_mode)}: {metrics.sharpe_ratio:.2f}",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label=term_label("volatility", guided=guided_mode),
                value=f"{metrics.annualized_volatility * 100:.2f}%",
                delta=f"Policy Limit: {client.max_annualized_volatility:.0%}",
                caption="Full-horizon realized daily fluctuation" if guided_mode else "Sample daily std * sqrt(252)",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label="Largest Drop from Peak" if guided_mode else "Maximum Drawdown",
                value=f"{metrics.max_drawdown * 100:.2f}%",
                delta=f"Policy Limit: {client.max_drawdown_limit:.0%}",
                caption="Peak-to-trough decline over window",
                accent="accent-amber",
            ),
            build_metric_card_html(
                label="Cash Available",
                value=f"${cur_cash:,.2f}",
                delta=f"Weight: {cash_w * 100:.2f}% (Min: {client.min_cash_reserve:.0%})",
                caption="Cash reserve held outside invested securities",
                accent="accent-sage",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-3">{perf_html}</div>', unsafe_allow_html=True)


def _render_sub_overview(
    service: DashboardDataService,
    bundle: RunAnalyticsBundle,
    client: ClientProfile,
    c_snaps: list[PortfolioSnapshot],
    *,
    guided_mode: bool,
) -> None:
    """Contextual Sub-Section 1: Account overview, mandate fit, and asset-class split."""
    metrics = bundle.client_metrics[client.client_id]
    latest_snap = c_snaps[-1] if c_snaps else None
    positions = service.get_client_holdings_for_run(bundle, client.client_id)

    drift_cnt = metrics.exposure_drift.total_drift_snapshots if metrics.exposure_drift else 0
    audits = [a for a in bundle.workflow_audits if a.client_id == client.client_id]

    with st.container(border=True):
        st.markdown(
            f'<div class="aegis-panel-header">'
            f'<div class="aegis-panel-title">Account Health Summary</div>'
            f'{status_badge_html("0 Trade-Time Breaches" if metrics.compliance_breaches_count == 0 else "Compliance Alert", tone="healthy" if metrics.compliance_breaches_count == 0 else "critical", icon="✓" if metrics.compliance_breaches_count == 0 else "✕")}'
            f"</div>",
            unsafe_allow_html=True,
        )
        if guided_mode:
            st.markdown(
                f"This **{client.risk_tolerance.value}** mandate executed **{metrics.executed_trades_count:,}** simulated trades "
                f"with total simulated costs of **${metrics.total_transaction_costs:,.2f}** and **{metrics.compliance_breaches_count}** "
                f"trade-time policy violations across **{len(audits)}** scheduled rebalance checkpoints. "
                f"Between rebalances, market price movements caused **{drift_cnt}** passive exposure drift days "
                f"(tracked separately in the **Risk** tab and never counted as compliance violations)."
            )
        else:
            st.markdown(
                f"Mandate execution summary across **{len(audits)}** LangGraph rebalance cycles: "
                f"**{metrics.executed_trades_count:,}** executed orders, gross turnover **{metrics.turnover:.2f}x**, "
                f"linear costs **${metrics.total_transaction_costs:,.2f}**, compliance breaches **{metrics.compliance_breaches_count}**, "
                f"risk gate rejections **{metrics.risk_rejections_count}**, and **{drift_cnt}** passive between-rebalance drift snapshots."
            )

    col_left, col_right = st.columns(2)
    with col_left:
        if latest_snap is not None:
            class_totals: dict[str, float] = {"Cash": latest_snap.weights.get("CASH", 0.0) * 100.0}
            for p in positions:
                class_totals[p.asset_class] = class_totals.get(p.asset_class, 0.0) + p.weight * 100.0
            cls_df = pd.DataFrame(
                [{"Asset Class": k, "Weight (%)": v} for k, v in sorted(class_totals.items(), key=lambda kv: -kv[1])]
            )
            fig_cls = go.Figure(
                data=[
                    go.Bar(
                        x=cls_df["Asset Class"],
                        y=cls_df["Weight (%)"],
                        marker_color=DESIGN_TOKENS["forest"],
                        text=[f"{v:.1f}%" for v in cls_df["Weight (%)"]],
                        textposition="outside",
                    )
                ]
            )
            style_institutional_figure(
                fig_cls,
                title=f"Asset Class Mix ({latest_snap.snapshot_date.isoformat()})",
                yaxis_title="Share of Portfolio (%)",
                height=310,
            )
            max_y = max(cls_df["Weight (%)"].tolist()) if not cls_df.empty else 50.0
            fig_cls.update_yaxes(range=[0, max(max_y * 1.25, 15.0)])
            fig_cls.update_layout(showlegend=False)
            st.plotly_chart(fig_cls, width="stretch")

    with col_right:
        if c_snaps:
            fig_mini = go.Figure(
                data=[
                    go.Scatter(
                        x=[s.snapshot_date for s in c_snaps],
                        y=[s.total_nav for s in c_snaps],
                        name=term_label("nav", guided=guided_mode),
                        mode="lines",
                        line={"color": DESIGN_TOKENS["emerald"], "width": 2.3},
                        fill="tozeroy",
                        fillcolor="rgba(5, 150, 105, 0.08)",
                        hovertemplate="%{x}<br>$%{y:,.2f}<extra></extra>",
                    )
                ]
            )
            style_institutional_figure(
                fig_mini,
                title=f"{term_label('nav', guided=guided_mode)} Trend (USD · Simulated)",
                yaxis_title="Value ($)",
                height=310,
            )
            fig_mini.update_yaxes(tickprefix="$", tickformat=",.0f")
            st.plotly_chart(fig_mini, width="stretch")


def _render_sub_holdings(
    service: DashboardDataService,
    bundle: RunAnalyticsBundle,
    client_id: str,
    latest_snap: Optional[PortfolioSnapshot],
    *,
    guided_mode: bool,
) -> None:
    """Contextual Sub-Section 2: Intuitive allocation chart BEFORE derived holdings table."""
    positions = service.get_client_holdings_for_run(bundle, client_id)

    if latest_snap is None and not positions:
        st.info("No holding snapshots are available for this client in the selected date range.")
        return

    if latest_snap is not None:
        alloc_items = [
            (sym, w) for sym, w in sorted(latest_snap.weights.items(), key=lambda kv: -kv[1]) if w > 1e-6
        ]
        col_bar, col_cls = st.columns([1.45, 1.0])
        with col_bar:
            fig_alloc = go.Figure(
                data=[
                    go.Bar(
                        x=[k for k, _ in alloc_items],
                        y=[v * 100.0 for _, v in alloc_items],
                        marker_color=[
                            DESIGN_TOKENS["sage"] if k == "CASH" else DESIGN_TOKENS["forest"]
                            for k, _ in alloc_items
                        ],
                        text=[f"{v * 100:.1f}%" for _, v in alloc_items],
                        textposition="outside",
                        hovertemplate="%{x}<br>Weight: %{y:.2f}%<extra></extra>",
                    )
                ]
            )
            style_institutional_figure(
                fig_alloc,
                title=f"Current Portfolio Allocation ({latest_snap.snapshot_date.isoformat()})",
                yaxis_title="Portfolio Weight (%)",
                height=330,
            )
            max_alloc = max((v * 100.0 for _, v in alloc_items), default=10.0)
            fig_alloc.update_yaxes(range=[0, max(max_alloc * 1.24, 15.0)])
            fig_alloc.update_layout(showlegend=False)
            st.plotly_chart(fig_alloc, width="stretch")

        with col_cls:
            class_map: dict[str, float] = {"Cash": latest_snap.weights.get("CASH", 0.0) * 100.0}
            for p in positions:
                class_map[p.asset_class] = class_map.get(p.asset_class, 0.0) + p.weight * 100.0
            cls_labels = list(class_map.keys())
            cls_vals = [class_map[k] for k in cls_labels]
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=cls_labels,
                        values=cls_vals,
                        hole=0.52,
                        marker_colors=[
                            DESIGN_TOKENS["forest"],
                            DESIGN_TOKENS["emerald"],
                            DESIGN_TOKENS["sage"],
                            "#94A39B",
                        ][: len(cls_labels)],
                        textinfo="label+percent",
                        hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
                    )
                ]
            )
            style_institutional_figure(fig_donut, title="Asset Class Composition", height=330)
            fig_donut.update_layout(margin={"l": 16, "r": 16, "t": 58, "b": 16})
            st.plotly_chart(fig_donut, width="stretch")

    st.markdown('<div class="aegis-section-title">Run-Isolated Holdings & Reconstructed Quantities</div>', unsafe_allow_html=True)
    hold_rows = [
        {
            "Asset Name": p.asset_name,
            "Symbol": p.symbol,
            "Asset Class": p.asset_class,
            "Quantity": f"{p.quantity:,.4f}",
            "Implied Price ($)": f"${p.implied_price:,.2f}",
            "Market Value ($)": f"${p.market_value_usd:,.2f}",
            "Portfolio Weight": f"{p.weight * 100:.2f}%",
        }
        for p in positions
    ]
    if latest_snap is not None:
        hold_rows.append(
            {
                "Asset Name": "US Dollar Cash Reserve",
                "Symbol": "CASH",
                "Asset Class": "Cash",
                "Quantity": f"{latest_snap.cash_balance:,.2f}",
                "Implied Price ($)": "$1.00",
                "Market Value ($)": f"${latest_snap.cash_balance:,.2f}",
                "Portfolio Weight": f"{latest_snap.weights.get('CASH', 0.0) * 100:.2f}%",
            }
        )

    st.dataframe(pd.DataFrame(hold_rows), width="stretch", hide_index=True)
    st.caption(
        "Derived Valuation Notice: Implied Price ($) is derived from the selected run's snapshot market value "
        "divided by net reconstructed quantity from executed simulated transactions, rather than an independently sourced historical market quote."
        if guided_mode
        else "Methodology: Net holding quantities are reconstructed solely from EXECUTED trades in the active run_id; "
        "Implied Price ($) = snapshot market_value_usd / reconstructed net quantity (not an external quote feed)."
    )


def _render_sub_performance(
    bundle: RunAnalyticsBundle,
    benchmark_bundle: Optional[RunAnalyticsBundle],
    client: ClientProfile,
    c_snaps: list[PortfolioSnapshot],
    *,
    guided_mode: bool,
) -> None:
    """Contextual Sub-Section 3: Client value, cumulative return, drawdown & benchmark comparison."""
    if not c_snaps:
        st.info("No performance snapshots available for the selected date range.")
        return

    bench_snaps: list[PortfolioSnapshot] = []
    bench_label = ""
    if benchmark_bundle is not None:
        bench_snaps = sorted(
            [s for s in benchmark_bundle.snapshots if s.client_id == client.client_id],
            key=lambda s: s.snapshot_date,
        )
        bench_label = (
            "Static SAA Baseline (Same Client)"
            if benchmark_bundle.strategy == "STATIC_SAA"
            else "AEGIS Regime-Aware (Same Client)"
        )

    if bench_snaps:
        c_metrics = bundle.client_metrics[client.client_id]
        b_metrics = benchmark_bundle.client_metrics.get(client.client_id) if benchmark_bundle else None
        if b_metrics is not None:
            ret_diff = (c_metrics.total_return - b_metrics.total_return) * 100.0
            vol_diff = (c_metrics.annualized_volatility - b_metrics.annualized_volatility) * 100.0
            st.info(
                f"**Simulated Benchmark Comparison ({bench_label}):** This portfolio returned "
                f"**{c_metrics.total_return * 100:+.2f}%** vs. **{b_metrics.total_return * 100:+.2f}%** "
                f"({ret_diff:+.2f} pp), with annualized volatility **{c_metrics.annualized_volatility * 100:.2f}%** "
                f"vs. **{b_metrics.annualized_volatility * 100:.2f}%** ({vol_diff:+.2f} pp). Offline synthetic simulation only."
            )

    col_nav, col_ret = st.columns(2)
    with col_nav:
        fig_nav = go.Figure()
        fig_nav.add_trace(
            go.Scatter(
                x=[s.snapshot_date for s in c_snaps],
                y=[s.total_nav for s in c_snaps],
                name=f"{bundle.strategy} ({client.client_id})",
                line={"color": DESIGN_TOKENS["forest"], "width": 2.4},
                hovertemplate="%{x}<br>$%{y:,.2f}<extra></extra>",
            )
        )
        if bench_snaps:
            fig_nav.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in bench_snaps],
                    y=[s.total_nav for s in bench_snaps],
                    name=bench_label,
                    line={"color": DESIGN_TOKENS["slate"], "width": 1.8, "dash": "dash"},
                    hovertemplate="%{x}<br>Benchmark: $%{y:,.2f}<extra></extra>",
                )
            )
        fig_nav.add_hline(
            y=client.initial_capital,
            line_dash="dot",
            line_color=DESIGN_TOKENS["border_strong"],
            annotation_text=f"Initial Capital (${client.initial_capital:,.0f})",
        )
        style_institutional_figure(
            fig_nav,
            title=f"{term_label('nav', guided=guided_mode)} Over Time ($)",
            yaxis_title="Value ($)",
            height=330,
        )
        fig_nav.update_yaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(fig_nav, width="stretch")

    with col_ret:
        fig_ret = go.Figure()
        fig_ret.add_trace(
            go.Scatter(
                x=[s.snapshot_date for s in c_snaps],
                y=[s.cumulative_return * 100.0 for s in c_snaps],
                name=f"{bundle.strategy} Return (%)",
                line={"color": DESIGN_TOKENS["emerald"], "width": 2.4},
                hovertemplate="%{x}<br>%{y:+.2f}%<extra></extra>",
            )
        )
        if bench_snaps:
            fig_ret.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in bench_snaps],
                    y=[s.cumulative_return * 100.0 for s in bench_snaps],
                    name=bench_label,
                    line={"color": DESIGN_TOKENS["slate"], "width": 1.8, "dash": "dash"},
                    hovertemplate="%{x}<br>Benchmark: %{y:+.2f}%<extra></extra>",
                )
            )
        fig_ret.add_hline(y=0.0, line_dash="dot", line_color=DESIGN_TOKENS["border_strong"])
        style_institutional_figure(
            fig_ret,
            title="Cumulative Return Trajectory (%)",
            yaxis_title="Return (%)",
            height=330,
        )
        fig_ret.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_ret, width="stretch")

    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=[s.snapshot_date for s in c_snaps],
            y=[s.drawdown * 100.0 for s in c_snaps],
            name=f"{bundle.strategy} Drawdown (%)",
            line={"color": DESIGN_TOKENS["emerald"], "width": 2.0},
            fill="tozeroy",
            fillcolor="rgba(5, 150, 105, 0.09)",
            hovertemplate="%{x}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )
    if bench_snaps:
        fig_dd.add_trace(
            go.Scatter(
                x=[s.snapshot_date for s in bench_snaps],
                y=[s.drawdown * 100.0 for s in bench_snaps],
                name=f"{bench_label} Drawdown (%)",
                line={"color": DESIGN_TOKENS["slate"], "width": 1.6, "dash": "dash"},
                hovertemplate="%{x}<br>Benchmark DD: %{y:.2f}%<extra></extra>",
            )
        )
    fig_dd.add_hline(
        y=client.max_drawdown_limit * 100.0,
        line_dash="dash",
        line_color=DESIGN_TOKENS["critical_fg"],
        annotation_text=f"Policy Drawdown Limit ({client.max_drawdown_limit:.0%})",
    )
    style_institutional_figure(
        fig_dd,
        title="Drawdown History vs. Policy Threshold (%)"
        if not guided_mode
        else "Drop from Peak Over Time vs. Policy Limit (%)",
        yaxis_title="Drawdown (%)",
        height=310,
    )
    fig_dd.update_yaxes(ticksuffix="%")
    st.plotly_chart(fig_dd, width="stretch")


def _render_sub_risk(
    service: DashboardDataService,
    bundle: RunAnalyticsBundle,
    client: ClientProfile,
    c_snaps: list[PortfolioSnapshot],
    market_df: Optional[pd.DataFrame],
    *,
    guided_mode: bool,
) -> None:
    """Contextual Sub-Section 4: Exposure limits, distinct passive drift, and risk contribution."""
    metrics = bundle.client_metrics[client.client_id]
    latest_snap = c_snaps[-1] if c_snaps else None
    drift = metrics.exposure_drift

    st.info(
        "**Rebalance Approval vs. Passive Drift:** Rebalance-time limits are strictly verified by the Risk and Compliance agents "
        f"(Trade-Time Compliance Breaches: **{metrics.compliance_breaches_count}**). Between 21-day rebalances, price moves can gently pull weights "
        "past targets (**Passive Drift**), which is monitored separately and is **never classified as a compliance violation**."
    )

    if latest_snap is not None:
        exp = compute_exposure_and_concentration(latest_snap.weights)
        non_cash = [(k, v) for k, v in latest_snap.weights.items() if k != "CASH"]
        top_sym, top_w = max(non_cash, key=lambda kv: kv[1]) if non_cash else ("None", 0.0)
        est_60d_vol, rc_df = service.compute_asset_risk_contributions(bundle, client.client_id, market_df)

        risk_cards_html = "".join(
            [
                build_metric_card_html(
                    label="Current Risky Exposure",
                    value=f"{exp['risky_exposure'] * 100:.2f}%",
                    delta=f"Policy Cap: {client.max_risky_exposure:.0%}",
                    caption="Total invested share outside cash",
                    accent="accent-forest",
                ),
                build_metric_card_html(
                    label="Top Single Holding",
                    value=f"{top_w * 100:.2f}%",
                    delta=f"{top_sym} · Limit: {client.max_asset_exposure:.0%}",
                    caption=f"HHI concentration: {exp['concentration_hhi']:.3f}" if not guided_mode else "Largest single security weight",
                    accent="accent-emerald",
                ),
                build_metric_card_html(
                    label="Current Cash Reserve",
                    value=f"{exp['cash_weight'] * 100:.2f}%",
                    delta=f"Min Reserve: {client.min_cash_reserve:.0%}",
                    caption="Liquidity cushion held in CASH",
                    accent="accent-sage",
                ),
                build_metric_card_html(
                    label=term_label("volatility", guided=guided_mode),
                    value=f"{metrics.annualized_volatility * 100:.2f}%",
                    delta=f"20d Rolling: {latest_snap.rolling_volatility * 100:.2f}% · Limit: {client.max_annualized_volatility:.0%}",
                    caption=f"60d Causal Covariance Est: {est_60d_vol * 100:.2f}%",
                    accent="accent-sage",
                ),
            ]
        )
        st.markdown(f'<div class="aegis-kpi-grid-4">{risk_cards_html}</div>', unsafe_allow_html=True)

        # Daily passive exposure trajectory vs client limits
        if c_snaps:
            exp_rows = []
            for s in c_snaps:
                e = compute_exposure_and_concentration(s.weights)
                exp_rows.append(
                    {
                        "date": s.snapshot_date,
                        "risky_pct": e["risky_exposure"] * 100.0,
                        "cash_pct": e["cash_weight"] * 100.0,
                    }
                )
            exp_df = pd.DataFrame(exp_rows)
            fig_exp = go.Figure()
            fig_exp.add_trace(
                go.Scatter(
                    x=exp_df["date"],
                    y=exp_df["risky_pct"],
                    name="Risky Asset Weight (%)",
                    line={"color": DESIGN_TOKENS["forest"], "width": 2.1},
                )
            )
            fig_exp.add_trace(
                go.Scatter(
                    x=exp_df["date"],
                    y=exp_df["cash_pct"],
                    name="Cash Reserve Weight (%)",
                    line={"color": DESIGN_TOKENS["emerald"], "width": 2.0},
                )
            )
            fig_exp.add_hline(
                y=client.max_risky_exposure * 100.0,
                line_dash="dash",
                line_color=DESIGN_TOKENS["attention_fg"],
                annotation_text=f"Max Risky ({client.max_risky_exposure:.0%})",
            )
            fig_exp.add_hline(
                y=client.min_cash_reserve * 100.0,
                line_dash="dot",
                line_color=DESIGN_TOKENS["sage"],
                annotation_text=f"Min Cash ({client.min_cash_reserve:.0%})",
            )
            style_institutional_figure(
                fig_exp,
                title="Daily Realized Exposure vs. Mandate Guardrails (Passive Drift History)",
                yaxis_title="Portfolio Share (%)",
                height=320,
            )
            fig_exp.update_yaxes(ticksuffix="%")
            st.plotly_chart(fig_exp, width="stretch")

        # Asset Risk Contribution breakdown
        if not rc_df.empty:
            st.markdown(
                f'<div class="aegis-section-title">{html.escape(term_label("risk_contribution", guided=guided_mode))} (60-Day Causal Covariance)</div>',
                unsafe_allow_html=True,
            )
            col_rc_chart, col_rc_tbl = st.columns([1.3, 1.0])
            with col_rc_chart:
                fig_rc = go.Figure(
                    data=[
                        go.Bar(
                            x=rc_df["Symbol"],
                            y=rc_df["Risk Contribution"] * 100.0,
                            marker_color=DESIGN_TOKENS["forest"],
                            text=[f"{v * 100:.1f}%" for v in rc_df["Risk Contribution"]],
                            textposition="outside",
                        )
                    ]
                )
                style_institutional_figure(
                    fig_rc,
                    title="Share of Total Portfolio Volatility by Holding (%)",
                    yaxis_title="Risk Share (%)",
                    height=300,
                )
                max_rc = max((v * 100.0 for v in rc_df["Risk Contribution"]), default=20.0)
                fig_rc.update_yaxes(range=[0, max(max_rc * 1.25, 15.0)])
                fig_rc.update_layout(showlegend=False)
                st.plotly_chart(fig_rc, width="stretch")
            with col_rc_tbl:
                rc_disp = rc_df.copy()
                rc_disp["Weight (%)"] = rc_disp["Weight"].map(lambda v: f"{v * 100:.2f}%")
                rc_disp["Risk Share (%)"] = rc_disp["Risk Contribution"].map(lambda v: f"{v * 100:.2f}%")
                st.dataframe(
                    rc_disp[["Symbol", "Weight (%)", "Risk Share (%)"]],
                    width="stretch",
                    hide_index=True,
                )
                top_risk_row = rc_df.iloc[0]
                st.caption(
                    f"Primary risk driver: **{top_risk_row['Symbol']}** accounts for "
                    f"**{top_risk_row['Risk Contribution'] * 100:.1f}%** of estimated 60-day covariance volatility."
                )

    st.markdown('<div class="aegis-section-title">Historical Passive Exposure Drift Summary (Tolerance: 0.1 pp)</div>', unsafe_allow_html=True)
    if drift is not None:
        d_rows = [
            {
                "Drift Monitor Check": "Single-Asset Weight > Policy Limit + 0.1 pp",
                "Snapshot Days": drift.single_asset_drift_count,
                "Largest Excursion": f"+{drift.max_single_asset_excess * 100:.2f}%",
                "Excursion Date": (
                    drift.max_single_asset_excess_date.isoformat()
                    if drift.max_single_asset_excess_date
                    else "-"
                ),
            },
            {
                "Drift Monitor Check": "Total Risky Weight > Policy Limit + 0.1 pp",
                "Snapshot Days": drift.risky_exposure_drift_count,
                "Largest Excursion": f"+{drift.max_risky_excess * 100:.2f}%",
                "Excursion Date": (
                    drift.max_risky_excess_date.isoformat()
                    if drift.max_risky_excess_date
                    else "-"
                ),
            },
            {
                "Drift Monitor Check": "Cash Reserve < Minimum Reserve - 0.1 pp",
                "Snapshot Days": drift.min_cash_drift_count,
                "Largest Excursion": f"-{drift.max_cash_shortfall * 100:.2f}%",
                "Excursion Date": (
                    drift.max_cash_shortfall_date.isoformat()
                    if drift.max_cash_shortfall_date
                    else "-"
                ),
            },
        ]
        st.dataframe(pd.DataFrame(d_rows), width="stretch", hide_index=True)


def _render_sub_activity(
    bundle: RunAnalyticsBundle,
    client_id: str,
    *,
    guided_mode: bool,
) -> None:
    """Contextual Sub-Section 5: Scoped client transactions, risk/compliance decisions, & audits."""
    c_txs = [t for t in bundle.transactions if t.client_id == client_id]
    c_audits = sorted(
        [a for a in bundle.workflow_audits if a.client_id == client_id],
        key=lambda a: (a.as_of_date, a.rebalance_id),
        reverse=True,
    )
    c_comp = {
        (c.as_of_date, c.approval_token or c.log_id): c
        for c in bundle.compliance_logs
        if c.client_id == client_id
    }
    comp_by_client_date = {c.as_of_date: c for c in bundle.compliance_logs if c.client_id == client_id}

    executed_txs = [t for t in c_txs if t.status.value == "EXECUTED"]
    proposed_only = [t for t in c_txs if t.status.value != "EXECUTED"]
    rejected_workflows = [a for a in c_audits if a.execution_status not in {"EXECUTED", "NO_TRADES"}]
    comp_approved_cnt = sum(1 for a in c_audits if a.compliance_approved is True)

    act_cards_html = "".join(
        [
            build_metric_card_html(
                label="Executed Trades",
                value=f"{len(executed_txs):,}",
                delta=f"Non-executed/Proposed: {len(proposed_only):,}",
                accent="accent-forest",
            ),
            build_metric_card_html(
                label="Rebalance Cycles",
                value=f"{len(c_audits):,}",
                delta=f"Halted/Rejected: {len(rejected_workflows):,}",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label="Compliance Approvals",
                value=f"{comp_approved_cnt:,} / {len(c_audits):,}",
                delta="SHA-256 token verified",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label="Total Trade Costs",
                value=f"${sum(t.total_transaction_cost for t in executed_txs):,.2f}",
                delta="10 bps one-way simulated",
                accent="accent-sage",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{act_cards_html}</div>', unsafe_allow_html=True)

    # Rebalance Decision & Compliance Audit History
    st.markdown('<div class="aegis-section-title">Risk, Compliance & Execution Audit History</div>', unsafe_allow_html=True)
    if c_audits:
        audit_rows = []
        for a in c_audits:
            regime_txt = str(
                a.agent_decisions.get("market_regime")
                or a.agent_decisions.get("regime")
                or "-"
            )
            audit_rows.append(
                {
                    "Rebalance Date": a.as_of_date.isoformat(),
                    "Rebalance ID": a.rebalance_id,
                    "Regime": regime_txt,
                    "Risk Check": "Approved" if a.risk_approved else "Rejected / None",
                    "Compliance Check": "Approved" if a.compliance_approved else "Rejected / None",
                    "Execution Outcome": a.execution_status,
                    "Proposed Trades": len(a.proposed_trade_ids),
                    "Executed Trades": len(a.executed_trade_ids),
                    "Audit Reference": a.audit_id,
                }
            )
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        cycle_map = {f"{a.as_of_date.isoformat()} · {a.rebalance_id} ({a.execution_status})": a for a in c_audits}
        sel_cycle = st.selectbox(
            "Inspect Decision Record",
            options=list(cycle_map.keys()),
            key=f"aegis_client_audit_sel_{client_id}",
        )
        chosen = cycle_map[sel_cycle]
        comp_rec = (
            c_comp.get((chosen.as_of_date, chosen.compliance_token or ""))
            or comp_by_client_date.get(chosen.as_of_date)
        )
        with st.expander("Decision Rationale & Authorization Details", expanded=not guided_mode):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(f"**Audit ID:** `{chosen.audit_id}`")
                st.markdown(f"**Risk Approved:** `{chosen.risk_approved}`")
                st.markdown(f"**Compliance Approved:** `{chosen.compliance_approved}`")
                st.markdown(f"**Execution Status:** `{chosen.execution_status}`")
                if chosen.rejection_reasons:
                    st.warning("Rejection reasons: " + "; ".join(chosen.rejection_reasons))
            with d2:
                st.markdown(f"**Compliance Token:** `{chosen.compliance_token or 'None'}`")
                if comp_rec is not None:
                    st.markdown(f"**Proposal Fingerprint:** `{comp_rec.proposal_fingerprint or 'Legacy / None'}`")
                    st.markdown(f"**Checks Passed:** `{len(comp_rec.checks_passed)}` · **Failed:** `{len(comp_rec.checks_failed)}`")
                st.markdown(
                    f"**Proposed IDs:** {len(chosen.proposed_trade_ids)} · **Executed IDs:** {len(chosen.executed_trade_ids)}"
                )
    else:
        st.info("No rebalance workflow audits recorded for this client inside the selected window.")

    # Scoped Client Transaction Blotter
    st.markdown('<div class="aegis-section-title">Client Transaction Ledger (Read-Only)</div>', unsafe_allow_html=True)
    if c_txs:
        tf1, tf2 = st.columns(2)
        with tf1:
            side_f = st.selectbox(
                "Filter Side",
                ["All", "BUY", "SELL"],
                key=f"aegis_client_tx_side_{client_id}",
            )
        with tf2:
            status_f = st.selectbox(
                "Filter Status",
                ["All"] + sorted({t.status.value for t in c_txs}),
                key=f"aegis_client_tx_status_{client_id}",
            )
        scoped_txs = [
            t
            for t in sorted(c_txs, key=lambda x: (x.trade_date, x.trade_id), reverse=True)
            if (side_f == "All" or t.side.value == side_f)
            and (status_f == "All" or t.status.value == status_f)
        ]
        if scoped_txs:
            tx_df = pd.DataFrame(
                [
                    {
                        "Date": t.trade_date.isoformat(),
                        "Trade ID": t.trade_id,
                        "Side": t.side.value,
                        "Symbol": t.symbol,
                        "Quantity": round(t.quantity, 4),
                        "Exec Price ($)": round(t.unit_price, 4),
                        "Notional ($)": round(t.notional, 2),
                        "Commission ($)": round(t.fee_usd, 4),
                        "Slippage ($)": round(t.slippage_usd, 4),
                        "Total Cost ($)": round(t.total_transaction_cost, 4),
                        "Status": t.status.value,
                        "Compliance Token": t.compliance_token or "-",
                    }
                    for t in scoped_txs
                ]
            )
            st.dataframe(tx_df, width="stretch", hide_index=True)
        else:
            st.info("No client transactions match the selected filters.")
    else:
        st.info("No transactions recorded for this client in the selected simulation run.")


def render_client_portfolios(
    service: DashboardDataService,
    bundle: Optional[RunAnalyticsBundle] = None,
    *,
    guided_mode: bool = True,
    benchmark_bundle: Optional[RunAnalyticsBundle] = None,
    market_df: Optional[pd.DataFrame] = None,
    directory_summary: Optional[ClientDirectorySummary] = None,
    bundle_loader: Optional[Callable[[], Optional[RunAnalyticsBundle]]] = None,
    benchmark_loader: Optional[Callable[[], Optional[RunAnalyticsBundle]]] = None,
    market_loader: Optional[Callable[[], Optional[pd.DataFrame]]] = None,
) -> None:
    """Render Stage 4 Client Directory and Individual Client Portfolio Workspace."""
    if st.session_state.get("aegis_portfolios_mode") not in ("directory", "workspace"):
        st.session_state["aegis_portfolios_mode"] = "directory"
    if st.session_state.get("aegis_client_subnav") not in CLIENT_SUBNAV_IDS:
        st.session_state["aegis_client_subnav"] = CLIENT_SUBNAV_IDS[0]

    if st.session_state["aegis_portfolios_mode"] == "directory":
        if directory_summary is not None:
            valid_ids = sorted(r.client_id for r in directory_summary.rows)
        elif bundle is not None:
            valid_ids = sorted(bundle.clients_by_id.keys())
        elif bundle_loader is not None:
            with st.spinner("Loading client portfolio directory..."):
                bundle = bundle_loader()
            valid_ids = sorted(bundle.clients_by_id.keys()) if bundle is not None else []
        else:
            valid_ids = []

        if not valid_ids:
            st.warning("No client mandates are present in the selected simulation run.")
            return
        if st.session_state.get("aegis_selected_client_id") not in valid_ids:
            st.session_state["aegis_selected_client_id"] = valid_ids[0]

        _render_directory_view(
            bundle, guided_mode=guided_mode, directory_summary=directory_summary
        )
        return

    if bundle is None and bundle_loader is not None:
        with st.spinner("Loading client portfolio workspace..."):
            bundle = bundle_loader()
    if bundle is None:
        st.warning("No client mandates are present in the selected simulation run.")
        return

    valid_ids = sorted(bundle.clients_by_id.keys())
    if not valid_ids:
        st.warning("No client mandates are present in the selected simulation run.")
        return

    if st.session_state.get("aegis_selected_client_id") not in bundle.clients_by_id:
        st.session_state["aegis_selected_client_id"] = valid_ids[0]

    client_id = st.session_state["aegis_selected_client_id"]
    client = bundle.clients_by_id[client_id]
    c_snaps = sorted(
        [s for s in bundle.snapshots if s.client_id == client_id],
        key=lambda s: s.snapshot_date,
    )
    latest_snap = c_snaps[-1] if c_snaps else bundle.latest_snapshots_by_client.get(client_id)

    _render_workspace_header_and_kpis(bundle, client, latest_snap, guided_mode=guided_mode)

    subnav = st.segmented_control(
        "Client Workspace Sections",
        options=list(CLIENT_SUBNAV_IDS),
        format_func=lambda sid: f"{CLIENT_SUBNAV_ICONS[sid]} {sid}",
        selection_mode="single",
        required=True,
        key="aegis_client_subnav",
        label_visibility="collapsed",
        wrap=True,
        width="content",
    )
    active_sub = subnav or CLIENT_SUBNAV_IDS[0]

    if active_sub == "Overview":
        _render_sub_overview(service, bundle, client, c_snaps, guided_mode=guided_mode)
    elif active_sub == "Holdings":
        _render_sub_holdings(service, bundle, client_id, latest_snap, guided_mode=guided_mode)
    elif active_sub == "Performance":
        if benchmark_bundle is None and benchmark_loader is not None:
            with st.spinner("Loading Static SAA comparison series..."):
                benchmark_bundle = benchmark_loader()
        _render_sub_performance(bundle, benchmark_bundle, client, c_snaps, guided_mode=guided_mode)
    elif active_sub == "Risk":
        if market_df is None and market_loader is not None:
            with st.spinner("Loading synthetic market risk inputs..."):
                market_df = market_loader()
        _render_sub_risk(service, bundle, client, c_snaps, market_df, guided_mode=guided_mode)
    elif active_sub == "Activity":
        _render_sub_activity(bundle, client_id, guided_mode=guided_mode)
