"""Stage 5 Part B: Portfolio Risk & Controls Governance Workspace."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core.config import ASSET_CATALOG
from src.models.assets import RiskTolerance
from src.simulation.metrics import EXPOSURE_DRIFT_TOLERANCE
from src.ui.components import drift_tier_dataframe
from src.ui.data_service import DashboardDataService, RunAnalyticsBundle
from src.ui.design_system import (
    DESIGN_TOKENS,
    StatusTone,
    build_metric_card_html,
    status_badge_html,
    style_institutional_figure,
)
from src.ui.terminology import term_label
from src.utils.finance_math import compute_exposure_and_concentration

_NEAR_THRESHOLD_BUFFER = 0.03  # 3.0 percentage points headroom warning band


@dataclass(frozen=True)
class RiskLimitUtilizationRow:
    """Client mandate limit utilization, headroom, and passive-drift classification."""

    client_id: str
    client_name: str
    risk_tolerance: str
    single_obs: float
    single_lim: float
    single_headroom: float
    risky_obs: float
    risky_lim: float
    risky_headroom: float
    cash_obs: float
    cash_lim: float
    cash_headroom: float
    vol_obs: float
    vol_lim: float
    vol_headroom: float
    dd_obs: float
    dd_lim: float
    dd_headroom: float
    drift_snapshots: int
    compliance_breaches: int
    risk_rejections: int
    status_label: str
    status_tone: StatusTone
    status_icon: str


@dataclass(frozen=True)
class ClientDriftEvent:
    """Single historical snapshot where passive market weights drifted past 0.1 pp tolerance."""

    snapshot_date: str
    client_id: str
    drift_types: str
    single_excess_pct: float
    risky_excess_pct: float
    cash_shortfall_pct: float
    max_excursion_pct: float


@dataclass(frozen=True)
class RiskGovernanceEvent:
    """Read-only risk exception, assessment, drawdown alert, or drift audit entry."""

    event_date: str
    client_id: str
    category: str      # "Approved Rebalance" | "Rejected Rebalance" | "Drawdown Alert" | "Passive Drift"
    status: str
    summary: str
    reasons: str
    reference_id: str


def compute_risk_limit_utilization(
    bundle: RunAnalyticsBundle,
    *,
    risk_filter: Optional[RiskTolerance] = None,
    client_id: Optional[str] = None,
) -> list[RiskLimitUtilizationRow]:
    """Evaluate observed exposure/risk metrics against client limits and compute remaining headroom."""
    rows: list[RiskLimitUtilizationRow] = []
    for cid, client in sorted(bundle.clients_by_id.items()):
        if risk_filter is not None and client.risk_tolerance != risk_filter:
            continue
        if client_id is not None and cid != client_id:
            continue
        snap = bundle.latest_snapshots_by_client.get(cid)
        metrics = bundle.client_metrics.get(cid)
        if snap is None or metrics is None:
            continue

        exp = compute_exposure_and_concentration(snap.weights)
        single_obs = float(exp["max_single_weight"])
        risky_obs = float(exp["risky_exposure"])
        cash_obs = float(exp["cash_weight"])
        vol_obs = float(metrics.annualized_volatility)
        dd_obs = float(metrics.max_drawdown)

        single_head = float(client.max_asset_exposure - single_obs)
        risky_head = float(client.max_risky_exposure - risky_obs)
        cash_head = float(cash_obs - client.min_cash_reserve)
        vol_head = float(client.max_annualized_volatility - vol_obs)
        # dd_obs and max_drawdown_limit are <= 0; dd_head > 0 means still above drawdown floor
        dd_head = float(dd_obs - client.max_drawdown_limit)

        drift_cnt = metrics.exposure_drift.total_drift_snapshots if metrics.exposure_drift else 0
        min_exp_head = min(single_head, risky_head, cash_head, vol_head, dd_head)

        if metrics.compliance_breaches_count > 0:
            s_lbl, s_tone, s_icon = ("Breach", "critical", "✕")
        elif metrics.risk_rejections_count > 0 or metrics.drawdown_breaches_count > 0 or min_exp_head < -EXPOSURE_DRIFT_TOLERANCE:
            s_lbl, s_tone, s_icon = ("Passive / Risk Watch", "attention", "⚠")
        elif min_exp_head < _NEAR_THRESHOLD_BUFFER:
            s_lbl, s_tone, s_icon = ("Approaching Limit", "attention", "⚠")
        elif drift_cnt > 0:
            s_lbl, s_tone, s_icon = ("Within Limits (Hist. Drift)", "neutral", "ℹ")
        else:
            s_lbl, s_tone, s_icon = ("Comfortable", "healthy", "✓")

        rows.append(
            RiskLimitUtilizationRow(
                client_id=cid,
                client_name=client.full_name,
                risk_tolerance=client.risk_tolerance.value,
                single_obs=single_obs,
                single_lim=float(client.max_asset_exposure),
                single_headroom=single_head,
                risky_obs=risky_obs,
                risky_lim=float(client.max_risky_exposure),
                risky_headroom=risky_head,
                cash_obs=cash_obs,
                cash_lim=float(client.min_cash_reserve),
                cash_headroom=cash_head,
                vol_obs=vol_obs,
                vol_lim=float(client.max_annualized_volatility),
                vol_headroom=vol_head,
                dd_obs=dd_obs,
                dd_lim=float(client.max_drawdown_limit),
                dd_headroom=dd_head,
                drift_snapshots=drift_cnt,
                compliance_breaches=metrics.compliance_breaches_count,
                risk_rejections=metrics.risk_rejections_count,
                status_label=s_lbl,
                status_tone=s_tone,
                status_icon=s_icon,
            )
        )
    return rows


def compute_client_drift_events(
    bundle: RunAnalyticsBundle,
    client_id: str,
) -> list[ClientDriftEvent]:
    """Identify snapshot dates where passive weights exceeded client limits beyond 0.1 pp tolerance."""
    client = bundle.clients_by_id.get(client_id)
    if client is None:
        return []
    tol = EXPOSURE_DRIFT_TOLERANCE
    events: list[ClientDriftEvent] = []
    snaps = sorted(
        [s for s in bundle.snapshots if s.client_id == client_id],
        key=lambda s: s.snapshot_date,
        reverse=True,
    )
    for snap in snaps:
        exp = compute_exposure_and_concentration(snap.weights)
        single_ex = max(0.0, float(exp["max_single_weight"] - client.max_asset_exposure))
        risky_ex = max(0.0, float(exp["risky_exposure"] - client.max_risky_exposure))
        cash_short = max(0.0, float(client.min_cash_reserve - exp["cash_weight"]))

        tags = []
        if single_ex > tol:
            tags.append("Single-Asset")
        if risky_ex > tol:
            tags.append("Total Risky")
        if cash_short > tol:
            tags.append("Cash Shortfall")
        if tags:
            events.append(
                ClientDriftEvent(
                    snapshot_date=snap.snapshot_date.isoformat(),
                    client_id=client_id,
                    drift_types=", ".join(tags),
                    single_excess_pct=single_ex * 100.0,
                    risky_excess_pct=risky_ex * 100.0,
                    cash_shortfall_pct=cash_short * 100.0,
                    max_excursion_pct=max(single_ex, risky_ex, cash_short) * 100.0,
                )
            )
    return events


def build_risk_history_records(
    bundle: RunAnalyticsBundle,
    *,
    client_filter: str = "All Clients",
    category_filter: str = "All Events",
    date_filter: str = "All Dates",
) -> list[RiskGovernanceEvent]:
    """Build filterable read-only log of risk assessments, rejections, drawdown alerts, & passive drift."""
    records: list[RiskGovernanceEvent] = []
    target_clients = (
        [client_filter]
        if client_filter != "All Clients" and client_filter in bundle.clients_by_id
        else sorted(bundle.clients_by_id.keys())
    )
    client_set = set(target_clients)

    for aud in bundle.workflow_audits:
        if aud.client_id not in client_set:
            continue
        dec = aud.agent_decisions or {}
        regime = dec.get("market_regime", "N/A")
        r_breaches = dec.get("risk_breaches") or []
        rejected = (aud.risk_approved is False) or (aud.execution_status in {"REJECTED_RISK", "FAILED", "REJECTED"})
        cat = "Rejected Rebalance" if rejected else "Approved Rebalance"
        reasons_txt = "; ".join(str(r) for r in (aud.rejection_reasons or r_breaches)) or "All mandate checks passed"
        records.append(
            RiskGovernanceEvent(
                event_date=aud.as_of_date.isoformat(),
                client_id=aud.client_id,
                category=cat,
                status=aud.execution_status,
                summary=f"Rebalance {aud.rebalance_id} · Regime: {regime}",
                reasons=reasons_txt,
                reference_id=aud.audit_id,
            )
        )

    for cid in target_clients:
        client = bundle.clients_by_id[cid]
        for snap in bundle.snapshots:
            if snap.client_id != cid:
                continue
            if snap.drawdown <= client.max_drawdown_limit:
                records.append(
                    RiskGovernanceEvent(
                        event_date=snap.snapshot_date.isoformat(),
                        client_id=cid,
                        category="Drawdown Alert",
                        status="THRESHOLD_REACHED",
                        summary=f"Drawdown {snap.drawdown * 100:.2f}% reached limit {client.max_drawdown_limit:.0%}",
                        reasons="Rebalancing defensive safeguard applies on next review.",
                        reference_id=f"DD-{cid}-{snap.snapshot_date.isoformat()}",
                    )
                )
        for ev in compute_client_drift_events(bundle, cid):
            records.append(
                RiskGovernanceEvent(
                    event_date=ev.snapshot_date,
                    client_id=cid,
                    category="Passive Drift",
                    status="PASSIVE_MONITORED",
                    summary=f"{ev.drift_types} passive excursion ({ev.max_excursion_pct:.2f}%)",
                    reasons="Market-driven weight shift between rebalances (not a compliance breach).",
                    reference_id=f"DRIFT-{cid}-{ev.snapshot_date}",
                )
            )

    if category_filter != "All Events":
        records = [r for r in records if r.category == category_filter]
    if date_filter != "All Dates":
        records = [r for r in records if r.event_date == date_filter]

    return sorted(records, key=lambda r: (r.event_date, r.client_id), reverse=True)


def _render_risk_controls_hero(bundle: RunAnalyticsBundle) -> None:
    agg = bundle.aggregate_metrics
    strategy_name = "AEGIS Regime-Aware" if bundle.strategy == "AEGIS" else "Static SAA Baseline"
    breach_badge = (
        status_badge_html("0 Trade-Time Compliance Breaches", tone="healthy", icon="✓")
        if agg.total_compliance_breaches == 0
        else status_badge_html(f"{agg.total_compliance_breaches} Compliance Breaches", tone="critical", icon="✕")
    )
    st.markdown(
        f"""
        <div class="aegis-hero-card">
          <div class="aegis-hero-top">
            <div>
              <div class="aegis-hero-eyebrow">Risk Governance &amp; Mandate Controls · {html.escape(strategy_name)}</div>
              <h1 class="aegis-hero-title">Risk &amp; Controls</h1>
              <p class="aegis-hero-desc">
                Monitor portfolio risk, assess client mandate compliance and identify exposure drift across the portfolio cohort.
              </p>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.4rem;">
              {breach_badge}
              {status_badge_html("Independent Pre-Trade Gate · Read-Only", tone="neutral", icon="◆")}
            </div>
          </div>
          <div class="aegis-hero-meta-row">
            <span><strong>Rebalance Enforcement:</strong> Risk &amp; Compliance agents screen every rebalance order before execution</span>
            <span>·</span>
            <span><strong>Between-Rebalance Monitoring:</strong> Passive price drift tracked separately at 0.1 pp tolerance</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_analytics(
    bundle: RunAnalyticsBundle,
    market_df: Optional[pd.DataFrame],
    *,
    guided_mode: bool = True,
) -> None:
    """Render Stage 5 Risk & Controls Governance Workspace."""
    _render_risk_controls_hero(bundle)

    # Top mapped Cohort Filters (Risk Tier & Optional Client Focus)
    f_tier_col, f_client_col = st.columns([1.2, 2.0])
    with f_tier_col:
        tier_filter_str = st.selectbox(
            "Risk Tier Scope",
            [
                "All Tiers",
                RiskTolerance.CONSERVATIVE.value,
                RiskTolerance.MODERATE.value,
                RiskTolerance.AGGRESSIVE.value,
            ],
            key="aegis_risk_tier_scope",
        )
    risk_filter = None if tier_filter_str == "All Tiers" else RiskTolerance(tier_filter_str)

    scoped_risk_df = DashboardDataService.build_client_risk_snapshot_table(
        bundle, risk_filter=risk_filter
    )
    if scoped_risk_df.empty:
        st.warning("No client risk snapshots match the selected risk tier.")
        return

    with f_client_col:
        client_choices = ["All Clients"] + scoped_risk_df["Client ID"].tolist()
        if st.session_state.get("aegis_risk_client_scope") not in client_choices:
            st.session_state["aegis_risk_client_scope"] = "All Clients"
        selected_client_scope = st.selectbox(
            "Client Focus (Optional Drill-Down)",
            options=client_choices,
            format_func=lambda cid: (
                f"All Filtered Clients ({len(scoped_risk_df)} accounts)"
                if cid == "All Clients"
                else f"{cid} — {bundle.clients_by_id[cid].full_name} ({bundle.clients_by_id[cid].risk_tolerance.value})"
            ),
            key="aegis_risk_client_scope",
        )

    single_client_filter = None if selected_client_scope == "All Clients" else selected_client_scope
    util_rows = compute_risk_limit_utilization(
        bundle, risk_filter=risk_filter, client_id=single_client_filter
    )
    scoped_ids = [r.client_id for r in util_rows]
    scoped_df = scoped_risk_df[scoped_risk_df["Client ID"].isin(scoped_ids)].copy()

    # 2. Risk Command Summary (6 focused metrics in 3x2 grid)
    avg_vol = float(scoped_df["Ann. Volatility"].mean())
    worst_dd = float(scoped_df["Max Drawdown"].min())
    scoped_risk_rej = sum(bundle.client_metrics[c].risk_rejections_count for c in scoped_ids)
    scoped_comp_breach = sum(bundle.client_metrics[c].compliance_breaches_count for c in scoped_ids)
    scoped_drift_snaps = sum(r.drift_snapshots for r in util_rows)
    needing_attention_cnt = sum(1 for r in util_rows if r.status_label != "Comfortable")

    cmd_cards = "".join(
        [
            build_metric_card_html(
                label=term_label("volatility", guided=guided_mode),
                value=f"{avg_vol * 100:.2f}%",
                delta=f"Across {len(scoped_df)} selected account(s)",
                caption="Full-horizon realized daily value swings" if guided_mode else "Mean sample std(daily ret) * sqrt(252)",
                accent="accent-forest",
            ),
            build_metric_card_html(
                label="Worst Drawdown" if not guided_mode else "Worst Peak-to-Trough Drop",
                value=f"{worst_dd * 100:.2f}%",
                delta=f"Cohort mean: {scoped_df['Max Drawdown'].mean() * 100:.2f}%",
                caption="Deepest decline experienced in scope",
                accent="accent-amber",
            ),
            build_metric_card_html(
                label="Risk Gate Rejections",
                value=f"{scoped_risk_rej:,}",
                delta="Pre-trade rebalance gate",
                accent="accent-emerald" if scoped_risk_rej == 0 else "accent-amber",
                badge_html=status_badge_html(
                    "0 Rejected" if scoped_risk_rej == 0 else f"{scoped_risk_rej} Rejected",
                    tone="healthy" if scoped_risk_rej == 0 else "attention",
                    icon="✓" if scoped_risk_rej == 0 else "⚠",
                ),
            ),
            build_metric_card_html(
                label=term_label("compliance_breaches", guided=guided_mode),
                value=f"{scoped_comp_breach:,}",
                delta="Passive drift excluded by policy",
                accent="accent-emerald" if scoped_comp_breach == 0 else "accent-amber",
                badge_html=status_badge_html(
                    "Compliant" if scoped_comp_breach == 0 else "Breach",
                    tone="healthy" if scoped_comp_breach == 0 else "critical",
                    icon="✓" if scoped_comp_breach == 0 else "✕",
                ),
            ),
            build_metric_card_html(
                label=term_label("passive_drift", guided=guided_mode),
                value=f"{scoped_drift_snaps:,} snapshots",
                delta="Monitored at 0.1 pp tolerance",
                caption="Between-rebalance passive market drift (NOT a breach)",
                accent="accent-sage",
                badge_html=status_badge_html("Passive Monitor", tone="attention" if scoped_drift_snaps > 0 else "healthy", icon="⚠" if scoped_drift_snaps > 0 else "✓"),
            ),
            build_metric_card_html(
                label="Portfolios Needing Attention",
                value=f"{needing_attention_cnt:,} / {len(util_rows)}",
                delta="Near cap, drawdown, or hist. drift",
                accent="accent-sage",
                badge_html=status_badge_html(
                    "All Comfortable" if needing_attention_cnt == 0 else "Review Flagged",
                    tone="healthy" if needing_attention_cnt == 0 else "attention",
                    icon="✓" if needing_attention_cnt == 0 else "⚠",
                ),
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-3">{cmd_cards}</div>', unsafe_allow_html=True)

    # 6. Explicit Volatility Methodology Separation (never merged!)
    inspect_cid = single_client_filter or scoped_ids[0]
    est_60d_vol, rc_df = DashboardDataService.compute_asset_risk_contributions(
        bundle, inspect_cid, market_df
    )
    mean_20d_vol = float(scoped_df["Rolling 20d Vol"].mean())

    st.markdown('<div class="aegis-section-title">Three Distinct Volatility Measures (Never Merged)</div>', unsafe_allow_html=True)
    vol_cards = "".join(
        [
            build_metric_card_html(
                label="1. 20-Day Trailing Realized Volatility",
                value=f"{mean_20d_vol * 100:.2f}%",
                delta=f"Scoped mean (Latest window)",
                caption=(
                    "Measures how much portfolio values swung over the past 20 trading days."
                    if guided_mode
                    else "PortfolioSnapshot.rolling_volatility: trailing 20-trading-day sample volatility."
                ),
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label="2. 60-Day Causal Covariance Volatility",
                value=f"{est_60d_vol * 100:.2f}%",
                delta=f"Inspected account: {inspect_cid}",
                caption=(
                    "Forward-looking risk check used by the Risk Agent before approving rebalance trades."
                    if guided_mode
                    else "RiskManagementAgent causal 60d asset covariance matrix estimate at rebalance review."
                ),
                accent="accent-forest",
            ),
            build_metric_card_html(
                label="3. Full-Horizon Realized Volatility",
                value=f"{avg_vol * 100:.2f}%",
                delta="Complete simulation period",
                caption=(
                    "Overall annual fluctuation across every trading day in the selected period."
                    if guided_mode
                    else "AggregatePerformanceMetrics: full-horizon daily portfolio return volatility."
                ),
                accent="accent-sage",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-3">{vol_cards}</div>', unsafe_allow_html=True)
    if not guided_mode:
        with st.expander("Inspect Volatility Methodology Disclosure", expanded=False):
            st.markdown(bundle.aggregate_metrics.volatility_methodology_note)

    # 3. Portfolio Risk Distribution Charts + Tier Summary
    st.markdown('<div class="aegis-section-title">Portfolio Risk Distribution</div>', unsafe_allow_html=True)
    col_sc, col_exp = st.columns(2)
    with col_sc:
        fig_sc = go.Figure()
        tier_colors = {
            "Conservative": DESIGN_TOKENS["emerald"],
            "Moderate": DESIGN_TOKENS["forest"],
            "Aggressive": DESIGN_TOKENS["attention_fg"],
        }
        for tname, sub in scoped_df.groupby("Risk Tier"):
            fig_sc.add_trace(
                go.Scatter(
                    x=sub["Ann. Volatility"] * 100.0,
                    y=sub["Max Drawdown"] * 100.0,
                    mode="markers",
                    name=str(tname),
                    text=[f"{cid} ({nm})" for cid, nm in zip(sub["Client ID"], sub["Name"])],
                    marker={
                        "size": 10,
                        "color": tier_colors.get(str(tname), DESIGN_TOKENS["sage"]),
                        "opacity": 0.88,
                    },
                    hovertemplate="%{text}<br>Vol: %{x:.2f}%<br>Max DD: %{y:.2f}%<extra></extra>",
                )
            )
        style_institutional_figure(
            fig_sc,
            title="Realized Volatility vs. Maximum Drawdown",
            xaxis_title="Full-Horizon Volatility (%)",
            yaxis_title="Max Drawdown (%)",
            height=340,
        )
        fig_sc.update_xaxes(ticksuffix="%")
        fig_sc.update_yaxes(ticksuffix="%")
        fig_sc.update_layout(hovermode="closest")
        st.plotly_chart(fig_sc, width="stretch")

    with col_exp:
        sorted_risk = scoped_df.sort_values("Risky Weight", ascending=False)
        fig_exp = go.Figure()
        fig_exp.add_trace(
            go.Bar(
                name="Risky Exposure (%)",
                x=sorted_risk["Client ID"],
                y=sorted_risk["Risky Weight"] * 100.0,
                marker_color=DESIGN_TOKENS["forest"],
            )
        )
        fig_exp.add_trace(
            go.Bar(
                name="Cash Reserve (%)",
                x=sorted_risk["Client ID"],
                y=sorted_risk["Cash Weight"] * 100.0,
                marker_color=DESIGN_TOKENS["sage"],
            )
        )
        fig_exp.update_layout(barmode="stack")
        style_institutional_figure(
            fig_exp,
            title="Current Risky Exposure vs. Cash Reserve (%)",
            yaxis_title="Portfolio Share (%)",
            height=340,
        )
        fig_exp.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_exp, width="stretch")

    tier_dist = (
        scoped_df.groupby("Risk Tier", as_index=False)
        .agg(
            Clients=("Client ID", "count"),
            Mean_Vol=("Ann. Volatility", "mean"),
            Worst_MDD=("Max Drawdown", "min"),
            Mean_Risky=("Risky Weight", "mean"),
            Mean_Cash=("Cash Weight", "mean"),
            Total_Drift=("Drift Snapshots", "sum"),
        )
    )
    tier_disp = pd.DataFrame(
        {
            "Risk Tier": tier_dist["Risk Tier"],
            "Accounts": tier_dist["Clients"],
            "Avg Volatility": tier_dist["Mean_Vol"].map(lambda v: f"{v * 100:.2f}%"),
            "Worst Drawdown": tier_dist["Worst_MDD"].map(lambda v: f"{v * 100:.2f}%"),
            "Avg Risky Share": tier_dist["Mean_Risky"].map(lambda v: f"{v * 100:.1f}%"),
            "Avg Cash Share": tier_dist["Mean_Cash"].map(lambda v: f"{v * 100:.1f}%"),
            "Passive Drift Snapshots": tier_dist["Total_Drift"].map(lambda v: f"{int(v):,}"),
        }
    )
    st.dataframe(tier_disp, width="stretch", hide_index=True)

    # 4. Risk Limit Monitoring & Remaining Headroom
    st.markdown('<div class="aegis-section-title">Risk Limit Monitoring &amp; Remaining Headroom</div>', unsafe_allow_html=True)
    status_filter = st.selectbox(
        "Filter Limit Utilization Status",
        ["All Statuses", "Comfortable", "Approaching Limit", "Within Limits (Hist. Drift)", "Passive / Risk Watch", "Breach"],
        key="aegis_risk_util_status",
    )
    vis_util = [r for r in util_rows if status_filter == "All Statuses" or r.status_label == status_filter]
    if vis_util:
        util_table = pd.DataFrame(
            [
                {
                    "Client": f"{r.client_id} · {r.client_name}",
                    "Tier": r.risk_tolerance,
                    "Status": f"{r.status_icon} {r.status_label}",
                    "Single Asset (Obs / Cap)": f"{r.single_obs:.1%} / {r.single_lim:.0%}",
                    "Single Buffer": f"{r.single_headroom * 100:+.1f} pp",
                    "Risky Share (Obs / Cap)": f"{r.risky_obs:.1%} / {r.risky_lim:.0%}",
                    "Risky Buffer": f"{r.risky_headroom * 100:+.1f} pp",
                    "Cash Reserve (Obs / Min)": f"{r.cash_obs:.1%} / {r.cash_lim:.0%}",
                    "Cash Buffer": f"{r.cash_headroom * 100:+.1f} pp",
                    "Vol (Obs / Cap)": f"{r.vol_obs:.1%} / {r.vol_lim:.0%}",
                    "Drawdown (Obs / Lim)": f"{r.dd_obs:.1%} / {r.dd_lim:.0%}",
                }
                for r in vis_util
            ]
        )
        st.dataframe(util_table, width="stretch", hide_index=True)
    else:
        st.info("No client accounts match the selected utilization status.")

    # 5. Exposure Drift Monitoring (Explicit Governance Distinction + Client Drill-Down)
    st.markdown('<div class="aegis-section-title">Exposure Drift Monitoring (0.1 pp Tolerance)</div>', unsafe_allow_html=True)
    col_enf, col_drift = st.columns(2)
    with col_enf:
        st.markdown(
            f"""
            <div class="aegis-panel" style="border-left:4px solid {DESIGN_TOKENS['forest']};">
              <div class="aegis-panel-header">
                <div class="aegis-panel-title">Rebalance-Time Enforcement (Strict Gate)</div>
                {status_badge_html("Independent Hard Check", tone="healthy", icon="✓")}
              </div>
              <ul style="margin:0 0 0 1.1rem;padding:0;font-size:0.84rem;color:var(--aegis-ink-2);line-height:1.5;">
                <li>Risk &amp; Compliance agents independently validate every rebalance proposal.</li>
                <li>Unauthorized, unsuitable, or over-concentrated trades are blocked before execution.</li>
                <li>Trade-time compliance breaches: <strong>{bundle.aggregate_metrics.total_compliance_breaches}</strong>.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_drift:
        st.markdown(
            f"""
            <div class="aegis-panel" style="border-left:4px solid {DESIGN_TOKENS['attention_fg']};">
              <div class="aegis-panel-header">
                <div class="aegis-panel-title">Passive Market-Driven Drift (Monitored Separately)</div>
                {status_badge_html("0.1 pp Tolerance Monitor", tone="attention", icon="⚠")}
              </div>
              <ul style="margin:0 0 0 1.1rem;padding:0;font-size:0.84rem;color:var(--aegis-ink-2);line-height:1.5;">
                <li>Asset prices fluctuate naturally between 21-day scheduled rebalances.</li>
                <li>Weights may drift slightly beyond limits without triggering daily turnover.</li>
                <li><strong>Never classified as a trade-time compliance breach.</strong></li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ed = bundle.exposure_drift
    largest_ex = max(ed.max_single_asset_excess, ed.max_risky_excess, ed.max_cash_shortfall)
    drift_kpis = "".join(
        [
            build_metric_card_html("Snapshots With Drift", f"{ed.total_drift_snapshots:,}", f"Out of {ed.total_snapshots_evaluated:,} client-days", accent="accent-amber"),
            build_metric_card_html("Single-Asset Excursions", f"{ed.single_asset_drift_count:,}", f"Max excess: +{ed.max_single_asset_excess * 100:.2f}%", accent="accent-sage"),
            build_metric_card_html("Risky-Exposure Excursions", f"{ed.risky_exposure_drift_count:,}", f"Max excess: +{ed.max_risky_excess * 100:.2f}%", accent="accent-sage"),
            build_metric_card_html("Cash Shortfalls & Peak", f"{ed.min_cash_drift_count:,}", f"Max shortfall: -{ed.max_cash_shortfall * 100:.2f}% · Peak: {largest_ex * 100:.2f}%", accent="accent-amber"),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{drift_kpis}</div>', unsafe_allow_html=True)

    drift_df = drift_tier_dataframe(ed)
    if not drift_df.empty:
        disp_drift = drift_df.copy()
        for col in ("Max Single", "Max Risky", "Max Cash"):
            disp_drift[col] = disp_drift[col].map(lambda v: f"{v * 100:.2f}%")
        st.dataframe(disp_drift, width="stretch", hide_index=True)

    # Client-Level Drift & Asset Risk Contribution Inspector
    st.markdown('<div class="aegis-section-title">Client Risk Contribution &amp; Drift Drill-Down</div>', unsafe_allow_html=True)
    if single_client_filter is not None:
        c_sel = single_client_filter
        st.caption(f"Inspecting selected client: **{c_sel} — {bundle.clients_by_id[c_sel].full_name}**")
    else:
        if st.session_state.get("aegis_risk_contrib_client_sel") not in scoped_ids:
            st.session_state["aegis_risk_contrib_client_sel"] = scoped_ids[0]
        c_sel = st.selectbox(
            "Select Account for 60-Day Risk Contribution & Drift Drill-Down",
            options=scoped_ids,
            format_func=lambda cid: f"{cid} — {bundle.clients_by_id[cid].full_name} ({bundle.clients_by_id[cid].risk_tolerance.value})",
            key="aegis_risk_contrib_client_sel",
        )
        est_60d_vol, rc_df = DashboardDataService.compute_asset_risk_contributions(
            bundle, c_sel, market_df
        )

    if not rc_df.empty:
        if guided_mode:
            st.caption(
                f"{term_label('risk_contribution', guided=True)}: Shows how much each holding contributes to "
                f"{c_sel}'s overall 60-day estimated portfolio volatility ({est_60d_vol * 100:.2f}% annualized)."
            )
        rc_left, rc_right = st.columns([1.35, 1.0])
        with rc_left:
            fig_rc = go.Figure(
                data=[
                    go.Bar(
                        x=rc_df["Symbol"],
                        y=rc_df["Risk Contribution"] * 100.0,
                        marker_color=DESIGN_TOKENS["emerald"],
                        text=[f"{v * 100:.1f}%" for v in rc_df["Risk Contribution"]],
                        textposition="outside",
                    )
                ]
            )
            style_institutional_figure(
                fig_rc,
                title=f"{c_sel} — Ranked Asset Risk Contributions (%)",
                yaxis_title="Share of Total Risk (%)",
                height=310,
            )
            max_rc = max((float(v) * 100.0 for v in rc_df["Risk Contribution"]), default=20.0)
            fig_rc.update_yaxes(range=[0, max(max_rc * 1.24, 15.0)], ticksuffix="%")
            fig_rc.update_layout(showlegend=False)
            st.plotly_chart(fig_rc, width="stretch")

        with rc_right:
            rc_ranked = rc_df.reset_index(drop=True)
            rc_disp = pd.DataFrame(
                {
                    "Rank": list(range(1, len(rc_ranked) + 1)),
                    "Symbol": rc_ranked["Symbol"],
                    "Asset Name": [
                        ASSET_CATALOG[sym].name if sym in ASSET_CATALOG else sym
                        for sym in rc_ranked["Symbol"]
                    ],
                    "Weight": rc_ranked["Weight"].map(lambda v: f"{v * 100:.2f}%"),
                    "Risk Share": rc_ranked["Risk Contribution"].map(lambda v: f"{v * 100:.2f}%"),
                }
            )
            st.dataframe(rc_disp, width="stretch", hide_index=True)

    client_drift_evs = compute_client_drift_events(bundle, c_sel)
    with st.expander(f"Client-Level Drift Excursions for {c_sel} ({len(client_drift_evs)} snapshot days)", expanded=False):
        if client_drift_evs:
            ev_df = pd.DataFrame(
                [
                    {
                        "Date": ev.snapshot_date,
                        "Excursion Types": ev.drift_types,
                        "Single Excess": f"+{ev.single_excess_pct:.2f}%",
                        "Risky Excess": f"+{ev.risky_excess_pct:.2f}%",
                        "Cash Shortfall": f"-{ev.cash_shortfall_pct:.2f}%",
                    }
                    for ev in client_drift_evs
                ]
            )
            st.dataframe(ev_df, width="stretch", hide_index=True)
        else:
            st.info(f"No passive drift excursions exceeding 0.1 pp were observed for {c_sel}.")

    # 8. Risk Exceptions & History (Filterable by client, date, and status; strictly read-only)
    st.markdown('<div class="aegis-section-title">Risk Exceptions &amp; Governance History (Read-Only)</div>', unsafe_allow_html=True)
    hist_client_opts = ["All Clients"] + scoped_ids
    if st.session_state.get("aegis_risk_hist_client") not in hist_client_opts:
        st.session_state["aegis_risk_hist_client"] = (
            selected_client_scope if selected_client_scope in scoped_ids else "All Clients"
        )

    hc1, hc2, hc3 = st.columns(3)
    with hc1:
        hist_cat = st.selectbox(
            "Event Status / Category",
            ["All Events", "Rejected Rebalance", "Drawdown Alert", "Passive Drift", "Approved Rebalance"],
            key="aegis_risk_hist_cat",
        )
    with hc2:
        hist_client = st.selectbox(
            "Filter History Client",
            hist_client_opts,
            key="aegis_risk_hist_client",
        )

    unfiltered_dates = build_risk_history_records(
        bundle, client_filter=hist_client, category_filter=hist_cat
    )
    date_opts = ["All Dates"] + sorted({r.event_date for r in unfiltered_dates}, reverse=True)
    if st.session_state.get("aegis_risk_hist_date") not in date_opts:
        st.session_state["aegis_risk_hist_date"] = "All Dates"
    with hc3:
        hist_date = st.selectbox(
            "Filter History Date",
            date_opts,
            key="aegis_risk_hist_date",
        )

    history_rows = build_risk_history_records(
        bundle,
        client_filter=hist_client,
        category_filter=hist_cat,
        date_filter=hist_date,
    )
    if history_rows:
        st.caption(f"Showing **{min(len(history_rows), 250):,}** of **{len(history_rows):,}** historical records (most recent first; read-only audit view).")
        hist_df = pd.DataFrame(
            [
                {
                    "Date": r.event_date,
                    "Client": r.client_id,
                    "Category": r.category,
                    "Status": r.status,
                    "Summary": r.summary,
                    "Reasons / Policy Note": r.reasons,
                    "Reference ID": r.reference_id,
                }
                for r in history_rows[:250]
            ]
        )
        st.dataframe(hist_df, width="stretch", hide_index=True)
    else:
        st.info("No risk assessments, rejections, drawdown alerts, or passive drift events match the selected filters.")
