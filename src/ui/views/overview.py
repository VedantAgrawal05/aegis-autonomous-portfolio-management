"""Redesigned Stage 3 Overview Landing Page: Portfolio Command Center & Onboarding."""

from __future__ import annotations

import html
from typing import Callable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.simulation.metrics import compare_strategy_metrics
from src.ui.data_service import (
    RunAnalyticsBundle,
    StrategyInsightSummary,
)
from src.ui.design_system import (
    DESIGN_TOKENS,
    REGIME_COLORS,
    build_hero_kpi_html,
    build_metric_card_html,
    status_badge_html,
    style_institutional_figure,
)
from src.ui.layout import navigate_to, set_onboarding_visible
from src.ui.terminology import term_help, term_label


def _render_onboarding_guide(guided_mode: bool) -> None:
    """Render concise first-time onboarding strip when visible."""
    if not st.session_state.get("aegis_onboarding_visible", True):
        c_spacer, c_show = st.columns([5.2, 1.2], vertical_alignment="center")
        with c_show:
            st.button(
                "Show Welcome Guide",
                icon=":material/help_outline:",
                on_click=set_onboarding_visible,
                args=(True,),
                width="stretch",
                key="aegis_show_onboarding_btn",
            )
        return

    mode_note = (
        "Guided Mode is active: financial metrics appear in plain English alongside technical notes."
        if guided_mode
        else "Advanced Mode is active: institutional financial terminology is displayed."
    )
    st.markdown(
        f"""
        <div class="aegis-onboarding-box">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.35rem;">
            <div class="aegis-onboarding-title">Welcome to AEGIS — First-Time Workspace Guide</div>
            {status_badge_html("Guided Orientation", tone="healthy", icon="✓")}
          </div>
          <div class="aegis-onboarding-lead">
            {html.escape(mode_note)} Use the top navigation bar anytime to inspect accounts, compare strategies, check risk limits, or verify every compliance audit log.
          </div>
          <div class="aegis-onboarding-grid">
            <div class="aegis-onboarding-item">
              <strong>1. What AEGIS Does</strong>
              Monitors 50 simulated client portfolios across changing market conditions using coordinated Market Intelligence, Allocation, Risk, Compliance, and Execution agents.
            </div>
            <div class="aegis-onboarding-item">
              <strong>2. What This Simulation Represents</strong>
              An offline 504-day replay on synthetic market bars with 21-day rebalancing and 10 bps one-way friction. Strict read-only mode: no live brokerage connections or real trades.
            </div>
            <div class="aegis-onboarding-item">
              <strong>3. Where to Begin</strong>
              Start with Portfolio Health &amp; Attention items below, then open <em>Portfolios</em> for individual accounts or <em>Strategy Lab</em> to compare AEGIS against Static SAA.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, col_hide = st.columns([4.2, 1.8])
    with col_hide:
        st.button(
            "Hide Welcome Guide",
            icon=":material/close:",
            on_click=set_onboarding_visible,
            args=(False,),
            width="content",
            key="aegis_hide_onboarding_btn",
        )


def _compute_cohort_condition(bundle: RunAnalyticsBundle) -> tuple[str, str, str, str]:
    """Derive plain-English overall cohort status (label, tone, icon, summary)."""
    agg = bundle.aggregate_metrics
    drift = bundle.exposure_drift
    rejected_workflows = sum(
        1 for a in bundle.workflow_audits if a.execution_status in {"FAILED", "REJECTED"}
    )
    if agg.total_compliance_breaches > 0 or agg.total_unsuitable_trades_executed > 0:
        return (
            "Action Required · Compliance Breach",
            "critical",
            "✕",
            "One or more executed trades breached policy mandates. Review Audit Trail and Risk & Controls.",
        )
    if agg.total_drawdown_breaches > 0 or rejected_workflows > 0:
        return (
            "Review Needed · Risk Safeguards Triggered",
            "attention",
            "⚠",
            f"{agg.total_drawdown_breaches:,} drawdown limit triggers and {rejected_workflows:,} halted workflows require review.",
        )
    if drift.total_drift_snapshots > 0:
        return (
            "Healthy · Passive Drift Monitored",
            "healthy",
            "✓",
            "Zero trade-time compliance breaches. Normal market price drift between rebalances is tracked below.",
        )
    return (
        "Healthy · Policy Compliant",
        "healthy",
        "✓",
        "All monitored accounts remain compliant with zero breaches or passive exposure excursions.",
    )


def _render_hero_command_center(bundle: RunAnalyticsBundle, *, guided_mode: bool) -> None:
    """Render the Command Center hero section explaining AEGIS, scope, and run context."""
    agg = bundle.aggregate_metrics
    strategy_name = (
        "AEGIS Regime-Aware Strategy" if bundle.strategy == "AEGIS" else "Static SAA Baseline Strategy"
    )
    cond_label, cond_tone, cond_icon, cond_summary = _compute_cohort_condition(bundle)
    sim_badge = status_badge_html("Offline Synthetic Simulation · Strictly Read-Only", tone="neutral", icon="◆")
    health_badge = status_badge_html(cond_label, tone=cond_tone, icon=cond_icon)  # type: ignore[arg-type]

    hero_body = (
        f"AEGIS coordinates autonomous portfolio allocation, independent risk checks, and cryptographic compliance verification "
        f"across {agg.num_clients} simulated client accounts. This view summarizes {strategy_name} from "
        f"{agg.start_date.isoformat()} to {agg.end_date.isoformat()} ({agg.num_trading_days:,} trading days). "
        f"{cond_summary}"
    )

    st.markdown(
        f"""
        <div class="aegis-hero-card">
          <div class="aegis-hero-top">
            <div>
              <div class="aegis-hero-eyebrow">Portfolio Command Center · {html.escape(strategy_name)}</div>
              <h1 class="aegis-hero-title">Portfolio Command Center</h1>
              <p class="aegis-hero-desc">{html.escape(hero_body)}</p>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.45rem;">
              {health_badge}
              {sim_badge}
            </div>
          </div>
          <div class="aegis-hero-meta-row">
            <span><strong>Monitored Cohort:</strong> {agg.num_clients} Client Portfolios (Conservative · Moderate · Aggressive)</span>
            <span>·</span>
            <span><strong>Evaluation Window:</strong> {agg.start_date.isoformat()} → {agg.end_date.isoformat()} ({agg.num_trading_days:,} trading days)</span>
            <span>·</span>
            <span><strong>Rebalance Cadence:</strong> Every 21 trading days · Simulated 10 bps one-way cost</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_hierarchy(bundle: RunAnalyticsBundle, *, guided_mode: bool) -> None:
    """Render focused 6-metric KPI hierarchy inside responsive CSS grids."""
    agg = bundle.aggregate_metrics

    ret_tone = "healthy" if agg.aum_weighted_total_return >= 0 else "attention"
    ret_icon = "↗" if agg.aum_weighted_total_return >= 0 else "↘"

    hero_cards_html = "".join(
        [
            build_hero_kpi_html(
                label=term_label("aum", guided=guided_mode),
                value=f"${agg.total_ending_aum:,.0f}",
                delta=f"Initial Capital: ${agg.total_initial_aum:,.0f} across {agg.num_clients} simulated accounts",
                hint=term_help("aum", guided=guided_mode),
                badge_html=status_badge_html("Simulated USD", tone="neutral", icon="$"),
            ),
            build_hero_kpi_html(
                label=term_label("total_return", guided=guided_mode),
                value=f"{agg.aum_weighted_total_return * 100:+.2f}%",
                delta=(
                    f"{term_label('annualized_return', guided=guided_mode)}: "
                    f"{agg.aum_weighted_annualized_return * 100:+.2f}% · Account Mean: {agg.mean_total_return * 100:+.2f}%"
                ),
                hint=term_help("total_return", guided=guided_mode),
                badge_html=status_badge_html("Net of Simulated Costs", tone=ret_tone, icon=ret_icon),  # type: ignore[arg-type]
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-2">{hero_cards_html}</div>', unsafe_allow_html=True)

    breach_tone = "healthy" if agg.total_compliance_breaches == 0 else "critical"
    breach_badge = status_badge_html(
        "Compliant" if agg.total_compliance_breaches == 0 else "Breach",
        tone=breach_tone,  # type: ignore[arg-type]
        icon="✓" if agg.total_compliance_breaches == 0 else "✕",
    )
    secondary_cards_html = "".join(
        [
            build_metric_card_html(
                label=term_label("volatility", guided=guided_mode),
                value=f"{agg.mean_annualized_volatility * 100:.2f}%",
                delta=f"{term_label('sharpe', guided=guided_mode)}: {agg.mean_sharpe_ratio:.2f}",
                caption="Lower volatility means steadier daily values." if guided_mode else f"Median Sharpe: {agg.median_sharpe_ratio:.2f}",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label=term_label("max_drawdown", guided=guided_mode),
                value=f"{agg.worst_max_drawdown * 100:.2f}%",
                delta=f"Cohort Mean Drop: {agg.mean_max_drawdown * 100:.2f}%",
                caption="Worst account decline before recovery." if guided_mode else "Peak-to-trough portfolio NAV fall",
                accent="accent-amber",
            ),
            build_metric_card_html(
                label="Portfolios Monitored",
                value=f"{agg.num_clients} Clients",
                delta=f"{agg.total_executed_trades:,} simulated trades executed",
                caption=(
                    f"Trading Activity: {agg.mean_turnover:.2f}x avg"
                    if guided_mode
                    else f"Mean Turnover: {agg.mean_turnover:.2f}x · Costs ${agg.total_transaction_costs:,.0f}"
                ),
                accent="accent-forest",
            ),
            build_metric_card_html(
                label=term_label("compliance_breaches", guided=guided_mode),
                value=f"{agg.total_compliance_breaches:,}",
                delta=f"Unsuitable trades: {agg.total_unsuitable_trades_executed:,}",
                caption="Independent risk & SHA-256 gate before execution." if guided_mode else "Trade-time mandate check status",
                accent="accent-emerald" if agg.total_compliance_breaches == 0 else "accent-amber",
                badge_html=breach_badge,
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{secondary_cards_html}</div>', unsafe_allow_html=True)


def _render_health_and_attention(bundle: RunAnalyticsBundle, *, guided_mode: bool) -> None:
    """Render Panel A (Portfolio Health) and Panel B (What Needs Attention?)."""
    agg = bundle.aggregate_metrics
    drift = bundle.exposure_drift
    audits = bundle.workflow_audits
    rejected_workflows = sum(1 for a in audits if a.execution_status in {"FAILED", "REJECTED"})
    drift_pct = (
        (drift.total_drift_snapshots / drift.total_snapshots_evaluated) * 100.0
        if drift.total_snapshots_evaluated > 0
        else 0.0
    )

    col_health, col_attn = st.columns([1.25, 1.0])

    with col_health:
        with st.container(border=True):
            st.markdown(
                f'<div class="aegis-panel-header">'
                f'<div class="aegis-panel-title">Portfolio Health &amp; Mandate Mix</div>'
                f'{status_badge_html("Active Policy Enforcement", tone="healthy", icon="✓")}'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Summary across Conservative, Moderate, and Aggressive risk mandates. "
                "Every rebalance order is independently screened against client limits before execution."
            )

            tier_rows = []
            for tier_name, t in agg.tier_breakdown.items():
                tier_share = (t.num_clients / agg.num_clients * 100.0) if agg.num_clients else 0.0
                if guided_mode:
                    tier_rows.append(
                        {
                            "Risk Tier": tier_name,
                            "Accounts": f"{t.num_clients} ({tier_share:.0f}%)",
                            "Total Return": f"{t.mean_total_return * 100:+.2f}%",
                            "Fluctuation": f"{t.mean_annualized_volatility * 100:.2f}%",
                            "Worst Drop": f"{t.worst_max_drawdown * 100:.2f}%",
                            "Trades": f"{t.total_executed_trades:,}",
                        }
                    )
                else:
                    tier_rows.append(
                        {
                            "Risk Tier": tier_name,
                            "Clients": f"{t.num_clients} ({tier_share:.0f}%)",
                            "Mean Return": f"{t.mean_total_return * 100:+.2f}%",
                            "Ann. Vol": f"{t.mean_annualized_volatility * 100:.2f}%",
                            "Sharpe": f"{t.mean_sharpe_ratio:.2f}",
                            "Worst MDD": f"{t.worst_max_drawdown * 100:.2f}%",
                            "Turnover": f"{t.mean_turnover:.2f}x",
                        }
                    )

            st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

            b_port, _ = st.columns([1.5, 1.0])
            with b_port:
                st.button(
                    "Explore Client Portfolios →",
                    on_click=navigate_to,
                    args=("Portfolios",),
                    key="aegis_health_portfolios_btn",
                    width="content",
                )

    with col_attn:
        with st.container(border=True):
            overall_attn_badge = (
                status_badge_html("Drift Monitoring Active", tone="attention", icon="⚠")
                if drift.total_drift_snapshots > 0 or agg.total_risk_rejections > 0 or rejected_workflows > 0
                else status_badge_html("No Active Alerts", tone="healthy", icon="✓")
            )
            st.markdown(
                f'<div class="aegis-panel-header">'
                f'<div class="aegis-panel-title">What Needs Attention?</div>'
                f"{overall_attn_badge}"
                f"</div>",
                unsafe_allow_html=True,
            )

            drift_badge = status_badge_html(
                f"{drift.total_drift_snapshots:,} snapshots" if drift.total_drift_snapshots > 0 else "0 snapshots",
                tone="attention" if drift.total_drift_snapshots > 0 else "healthy",
                icon="⚠" if drift.total_drift_snapshots > 0 else "✓",
            )
            risk_badge = status_badge_html(
                f"{agg.total_risk_rejections + agg.total_drawdown_breaches:,} flags",
                tone="attention" if (agg.total_risk_rejections + agg.total_drawdown_breaches) > 0 else "healthy",
                icon="⚠" if (agg.total_risk_rejections + agg.total_drawdown_breaches) > 0 else "✓",
            )
            wf_badge = status_badge_html(
                f"{rejected_workflows:,} rejected",
                tone="critical" if rejected_workflows > 0 else "healthy",
                icon="✕" if rejected_workflows > 0 else "✓",
            )

            st.markdown(
                f"""
                <div>
                  <div class="aegis-attention-row">
                    <div>
                      <div class="aegis-attention-name">{html.escape(term_label("passive_drift", guided=guided_mode))}</div>
                      <div class="aegis-attention-detail">
                        {drift.total_drift_snapshots:,} of {drift.total_snapshots_evaluated:,} daily checkpoints ({drift_pct:.1f}%) drifted past target bounds (&gt; {drift.tolerance:.1%} tolerance) between 21-day rebalances.
                        <strong>This is passive market-driven movement, NOT a trade-time compliance breach.</strong>
                      </div>
                    </div>
                    <div>{drift_badge}</div>
                  </div>
                  <div class="aegis-attention-row">
                    <div>
                      <div class="aegis-attention-name">Risk Review Checkpoints</div>
                      <div class="aegis-attention-detail">
                        {agg.total_risk_rejections:,} risk gate rejections and {agg.total_drawdown_breaches:,} portfolio drawdown limit alerts logged during rebalance reviews.
                      </div>
                    </div>
                    <div>{risk_badge}</div>
                  </div>
                  <div class="aegis-attention-row">
                    <div>
                      <div class="aegis-attention-name">Rejected Agent Workflows</div>
                      <div class="aegis-attention-detail">
                        {rejected_workflows:,} halted or rejected orchestration runs across {len(audits):,} total rebalance decision cycles.
                      </div>
                    </div>
                    <div>{wf_badge}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            b_risk, b_agent = st.columns(2)
            with b_risk:
                st.button(
                    "Review Risk & Drift →",
                    on_click=navigate_to,
                    args=("Risk & Controls",),
                    key="aegis_attn_risk_btn",
                    width="stretch",
                )
            with b_agent:
                st.button(
                    "Inspect Agent Decisions →",
                    on_click=navigate_to,
                    args=("Agent Activity",),
                    key="aegis_attn_agent_btn",
                    width="stretch",
                )


def _render_strategy_insight_and_charts(
    bundle: RunAnalyticsBundle,
    aegis_summary: Optional[StrategyInsightSummary],
    saa_summary: Optional[StrategyInsightSummary],
    *,
    guided_mode: bool,
) -> None:
    """Render Panel C (Strategy Insight) plus primary AUM and causal regime charts."""
    # Panel C: Strategy Insight (AEGIS vs Static SAA)
    with st.container(border=True):
        st.markdown(
            f'<div class="aegis-panel-header">'
            f'<div class="aegis-panel-title">Strategy Insight · AEGIS vs. Static SAA (Synthetic Simulation)</div>'
            f'{status_badge_html("Controlled Benchmark Comparison", tone="neutral", icon="≡")}'
            f"</div>",
            unsafe_allow_html=True,
        )

        if aegis_summary is not None and saa_summary is not None:
            cmp = compare_strategy_metrics(
                aegis_summary.aggregate_metrics, saa_summary.aggregate_metrics
            )
            a_m = cmp.aegis_metrics
            b_m = cmp.baseline_metrics
            ret_diff_pp = (a_m.aum_weighted_total_return - b_m.aum_weighted_total_return) * 100.0
            vol_diff_pp = (a_m.mean_annualized_volatility - b_m.mean_annualized_volatility) * 100.0
            mdd_diff_pp = (a_m.worst_max_drawdown - b_m.worst_max_drawdown) * 100.0

            vol_verb = "reduced" if vol_diff_pp < 0 else "increased"
            mdd_verb = "cushioned worst-case losses" if mdd_diff_pp > 0 else "widened worst-case losses"
            ret_phrase = (
                f"earned {ret_diff_pp:+.2f} percentage points more total return"
                if ret_diff_pp >= 0
                else f"returned {abs(ret_diff_pp):.2f} percentage points less during sustained market rallies"
            )

            if guided_mode:
                st.markdown(
                    f"In this synthetic benchmark, **AEGIS** {vol_verb} daily value swings and {mdd_verb} "
                    f"compared to **Static SAA**, while it {ret_phrase}. This reflects the real trade-off between "
                    f"defensive protection and staying fully invested (simulated results, not live investment advice)."
                )
            else:
                st.markdown(
                    f"Evaluated on identical synthetic market bars, 50 client mandates, and 21-day rebalance rules: "
                    f"AEGIS {vol_verb} annualized volatility ({a_m.mean_annualized_volatility * 100:.2f}% vs. {b_m.mean_annualized_volatility * 100:.2f}%) "
                    f"and {mdd_verb} ({a_m.worst_max_drawdown * 100:.2f}% vs. {b_m.worst_max_drawdown * 100:.2f}%) through defensive regime tilting, "
                    f"while incurring higher simulated trading costs (${a_m.total_transaction_costs:,.0f} vs. ${b_m.total_transaction_costs:,.0f}) "
                    f"and trailing Static SAA by {abs(ret_diff_pp):.2f} pp ({a_m.aum_weighted_total_return * 100:+.2f}% vs. {b_m.aum_weighted_total_return * 100:+.2f}%). "
                    f"Results apply strictly to offline synthetic data."
                )

            expander_label = (
                "View Detailed Strategy Comparison Statistics"
                if guided_mode
                else "Inspect Strategy Comparison Metrics & Cost Breakdown"
            )
            with st.expander(expander_label, expanded=False):
                comp_rows = [
                    {
                        "Metric": term_label("total_return", guided=guided_mode),
                        "AEGIS": f"{a_m.aum_weighted_total_return * 100:+.2f}%",
                        "Static SAA": f"{b_m.aum_weighted_total_return * 100:+.2f}%",
                        "Difference": f"{ret_diff_pp:+.2f} pp",
                    },
                    {
                        "Metric": term_label("volatility", guided=guided_mode),
                        "AEGIS": f"{a_m.mean_annualized_volatility * 100:.2f}%",
                        "Static SAA": f"{b_m.mean_annualized_volatility * 100:.2f}%",
                        "Difference": f"{vol_diff_pp:+.2f} pp",
                    },
                    {
                        "Metric": term_label("max_drawdown", guided=guided_mode),
                        "AEGIS": f"{a_m.worst_max_drawdown * 100:.2f}%",
                        "Static SAA": f"{b_m.worst_max_drawdown * 100:.2f}%",
                        "Difference": f"{mdd_diff_pp:+.2f} pp",
                    },
                    {
                        "Metric": term_label("sharpe", guided=guided_mode),
                        "AEGIS": f"{a_m.mean_sharpe_ratio:.2f}",
                        "Static SAA": f"{b_m.mean_sharpe_ratio:.2f}",
                        "Difference": f"{a_m.mean_sharpe_ratio - b_m.mean_sharpe_ratio:+.2f}",
                    },
                    {
                        "Metric": "Simulated Transaction Costs (10 bps/trade)",
                        "AEGIS": f"${a_m.total_transaction_costs:,.0f}",
                        "Static SAA": f"${b_m.total_transaction_costs:,.0f}",
                        "Difference": f"${a_m.total_transaction_costs - b_m.total_transaction_costs:+,.0f}",
                    },
                    {
                        "Metric": term_label("passive_drift", guided=guided_mode),
                        "AEGIS": f"{aegis_summary.total_drift_snapshots:,} snapshots",
                        "Static SAA": f"{saa_summary.total_drift_snapshots:,} snapshots",
                        "Difference": (
                            f"{aegis_summary.total_drift_snapshots - saa_summary.total_drift_snapshots:+,} snapshots"
                        ),
                    },
                ]
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        else:
            st.info(
                "A paired Static SAA baseline run was not found alongside this AEGIS run in the current database. "
                "Open Strategy Lab to inspect available strategy details."
            )

        c_btn, _ = st.columns([1.4, 3.0])
        with c_btn:
            st.button(
                "Compare Full Metrics in Strategy Lab →",
                on_click=navigate_to,
                args=("Strategy Lab",),
                key="aegis_insight_strategy_btn",
                width="stretch",
            )

    # Cohort Trajectory & Causal Regime Breakdown
    df_daily = bundle.daily_series
    if not df_daily.empty:
        col_left, col_right = st.columns([3, 2])
        with col_left:
            fig_aum = go.Figure()
            fig_aum.add_trace(
                go.Scatter(
                    x=df_daily["date"],
                    y=df_daily["total_nav"],
                    name=term_label("aum", guided=guided_mode),
                    mode="lines",
                    line={"color": DESIGN_TOKENS["forest"], "width": 2.4},
                    fill="tozeroy",
                    fillcolor="rgba(20, 83, 45, 0.08)",
                    hovertemplate="%{x}<br>Value: $%{y:,.0f}<extra></extra>",
                )
            )
            chart_title = (
                "Combined Portfolio Value Over Time (USD · Simulated)"
                if guided_mode
                else "Aggregate Portfolio AUM Over Time (USD · Simulated)"
            )
            style_institutional_figure(
                fig_aum,
                title=chart_title,
                yaxis_title="Portfolio Value (USD)",
                height=340,
            )
            fig_aum.update_yaxes(tickprefix="$", tickformat=",.0f")
            st.plotly_chart(fig_aum, width="stretch")

        with col_right:
            regime_counts = (
                df_daily.groupby(["regime_id", "regime_label"], as_index=False)
                .size()
                .sort_values("regime_id")
            )
            fig_reg = go.Figure(
                data=[
                    go.Bar(
                        x=regime_counts["regime_label"],
                        y=regime_counts["size"],
                        marker_color=[
                            REGIME_COLORS.get(int(rid), DESIGN_TOKENS["sage"])
                            for rid in regime_counts["regime_id"]
                        ],
                        text=regime_counts["size"],
                        textposition="outside",
                        hovertemplate="%{x}<br>%{y} trading days<extra></extra>",
                    )
                ]
            )
            style_institutional_figure(
                fig_reg,
                title="Causal Market Conditions Detected (Days)",
                yaxis_title="Trading Days",
                height=340,
            )
            max_days = max(regime_counts["size"].tolist()) if not regime_counts.empty else 10
            fig_reg.update_yaxes(range=[0, max_days * 1.28])
            fig_reg.update_layout(showlegend=False, margin={"t": 72, "b": 84})
            st.plotly_chart(fig_reg, width="stretch")
            st.caption(
                "Regimes are classified strictly from historical market returns and realized volatility available on each date (zero lookahead bias)."
            )


def _render_getting_started_steps() -> None:
    """Render Panel D: 4 clear actionable next steps so first-time users know where to go."""
    st.markdown('<div class="aegis-section-title">Getting Started · Recommended Walkthrough</div>', unsafe_allow_html=True)
    steps = [
        (
            "Step 1",
            "Explore Client Portfolios",
            "Browse individual client risk profiles, current holdings, cash reserves, and simulated account performance.",
            "Open Portfolios",
            "Portfolios",
            "gs_portfolios",
        ),
        (
            "Step 2",
            "Understand Strategy Comparison",
            "Compare AEGIS adaptive regime tilting against the Static SAA baseline across return, volatility, and turnover.",
            "Open Strategy Lab",
            "Strategy Lab",
            "gs_strategy",
        ),
        (
            "Step 3",
            "Review Risk & Passive Drift",
            "Separate strict rebalance-time risk gates from passive market-driven exposure drift and asset risk contributions.",
            "Open Risk & Controls",
            "Risk & Controls",
            "gs_risk",
        ),
        (
            "Step 4",
            "Inspect Decisions & Trade History",
            "Trace every 5-agent approval cycle, SHA-256 compliance token, and simulated BUY/SELL execution in the ledger.",
            "Open Agent Activity",
            "Agent Activity",
            "gs_agents",
        ),
    ]

    cols = st.columns(4)
    for col, (num, title, desc, btn_label, target, key_suffix) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="aegis-step-card">
                  <div class="aegis-step-num">{html.escape(num)}</div>
                  <div class="aegis-step-title">{html.escape(title)}</div>
                  <div class="aegis-step-desc">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                btn_label,
                on_click=navigate_to,
                args=(target,),
                key=f"aegis_{key_suffix}_btn",
                width="stretch",
            )


def render_overview(
    bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool = True,
    aegis_comparison_bundle: Optional[RunAnalyticsBundle] = None,
    saa_comparison_bundle: Optional[RunAnalyticsBundle] = None,
    aegis_summary: Optional[StrategyInsightSummary] = None,
    saa_summary: Optional[StrategyInsightSummary] = None,
) -> None:
    """Render the redesigned Stage 3 Portfolio Command Center landing experience."""
    eff_aegis_summary = aegis_summary or (
        StrategyInsightSummary.from_bundle(aegis_comparison_bundle)
        if aegis_comparison_bundle is not None
        else None
    )
    eff_saa_summary = saa_summary or (
        StrategyInsightSummary.from_bundle(saa_comparison_bundle)
        if saa_comparison_bundle is not None
        else None
    )
    _render_onboarding_guide(guided_mode=guided_mode)
    _render_hero_command_center(bundle, guided_mode=guided_mode)
    _render_kpi_hierarchy(bundle, guided_mode=guided_mode)
    _render_health_and_attention(bundle, guided_mode=guided_mode)
    _render_strategy_insight_and_charts(
        bundle,
        eff_aegis_summary,
        eff_saa_summary,
        guided_mode=guided_mode,
    )
    _render_getting_started_steps()
