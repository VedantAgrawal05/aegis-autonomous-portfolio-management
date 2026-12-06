"""Stage 5 Part A: Strategy Lab workspace contrasting AEGIS vs. Static SAA."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.assets import TradeStatus
from src.ui.data_service import DashboardDataService, RunAnalyticsBundle
from src.ui.design_system import (
    DESIGN_TOKENS,
    build_metric_card_html,
    status_badge_html,
    style_institutional_figure,
)
from src.ui.terminology import term_label

AEGIS_COLOR = DESIGN_TOKENS["forest"]       # Forest green
AEGIS_ACCENT = DESIGN_TOKENS["emerald"]     # Emerald accent
SAA_COLOR = "#475569"                       # Slate / charcoal benchmark
SAA_BAR_COLOR = "#64748B"


@dataclass(frozen=True)
class StrategyCostBreakdown:
    """Exact executed-trade activity and linear cost totals for one strategy run."""

    executed_trades: int
    commission_usd: float
    slippage_usd: float
    total_cost_usd: float
    mean_turnover: float


@dataclass(frozen=True)
class PairedClientComparison:
    """Matched AEGIS vs. Static SAA summary for a single shared client mandate."""

    client_id: str
    full_name: str
    risk_tolerance: str
    initial_capital: float
    aegis_ending_nav: float
    saa_ending_nav: float
    aegis_total_return: float
    saa_total_return: float
    aegis_ann_return: float
    saa_ann_return: float
    aegis_volatility: float
    saa_volatility: float
    aegis_max_drawdown: float
    saa_max_drawdown: float
    aegis_turnover: float
    saa_turnover: float
    aegis_costs: float
    saa_costs: float


def compute_strategy_cost_breakdown(bundle: RunAnalyticsBundle) -> StrategyCostBreakdown:
    """Aggregate exact commission, slippage, and trade counts from executed ledger orders."""
    executed = [t for t in bundle.transactions if t.status == TradeStatus.EXECUTED]
    comm = float(sum(t.fee_usd for t in executed))
    slip = float(sum(t.slippage_usd for t in executed))
    return StrategyCostBreakdown(
        executed_trades=len(executed),
        commission_usd=comm,
        slippage_usd=slip,
        total_cost_usd=comm + slip,
        mean_turnover=float(bundle.aggregate_metrics.mean_turnover),
    )


def build_paired_client_comparison(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    client_id: str,
) -> Optional[PairedClientComparison]:
    """Build exact matched comparison metrics for one client across both strategies."""
    client = aegis_bundle.clients_by_id.get(client_id) or baseline_bundle.clients_by_id.get(client_id)
    ae_m = aegis_bundle.client_metrics.get(client_id)
    sa_m = baseline_bundle.client_metrics.get(client_id)
    if client is None or ae_m is None or sa_m is None:
        return None
    ae_snap = aegis_bundle.latest_snapshots_by_client.get(client_id)
    sa_snap = baseline_bundle.latest_snapshots_by_client.get(client_id)
    return PairedClientComparison(
        client_id=client_id,
        full_name=client.full_name,
        risk_tolerance=client.risk_tolerance.value,
        initial_capital=float(client.initial_capital),
        aegis_ending_nav=float(ae_snap.total_nav if ae_snap is not None else ae_m.ending_nav),
        saa_ending_nav=float(sa_snap.total_nav if sa_snap is not None else sa_m.ending_nav),
        aegis_total_return=float(ae_m.total_return),
        saa_total_return=float(sa_m.total_return),
        aegis_ann_return=float(ae_m.annualized_return),
        saa_ann_return=float(sa_m.annualized_return),
        aegis_volatility=float(ae_m.annualized_volatility),
        saa_volatility=float(sa_m.annualized_volatility),
        aegis_max_drawdown=float(ae_m.max_drawdown),
        saa_max_drawdown=float(sa_m.max_drawdown),
        aegis_turnover=float(ae_m.turnover),
        saa_turnover=float(sa_m.turnover),
        aegis_costs=float(ae_m.total_transaction_costs),
        saa_costs=float(sa_m.total_transaction_costs),
    )


def _render_strategy_lab_hero(
    aegis_bundle: Optional[RunAnalyticsBundle],
    baseline_bundle: Optional[RunAnalyticsBundle],
) -> None:
    window_txt = ""
    if aegis_bundle is not None:
        agg = aegis_bundle.aggregate_metrics
        window_txt = (
            f" · Window: {agg.start_date.isoformat()} to {agg.end_date.isoformat()} "
            f"({agg.num_trading_days:,} trading days · {agg.num_clients} paired mandates)"
        )
    st.markdown(
        f"""
        <div class="aegis-hero-card">
          <div class="aegis-hero-top">
            <div>
              <div class="aegis-hero-eyebrow">Strategy Analysis Workspace{html.escape(window_txt)}</div>
              <h1 class="aegis-hero-title">Strategy Lab</h1>
              <p class="aegis-hero-desc">
                Evaluate portfolio strategies, understand their risk-return trade-offs and compare how different allocation approaches behave across market conditions.
              </p>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.4rem;">
              {status_badge_html("Offline Synthetic Simulation", tone="neutral", icon="◆")}
              {status_badge_html("Controlled Benchmark · Read-Only", tone="healthy", icon="✓")}
            </div>
          </div>
          <div class="aegis-hero-meta-row">
            <span><strong>Fairness Controls:</strong> Identical market paths · Identical 50 mandates · 21-day rebalance cadence · 10 bps linear one-way cost</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_strategy_overview_panels(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool,
) -> None:
    ae = aegis_bundle.aggregate_metrics
    sa = baseline_bundle.aggregate_metrics
    cmp_sum = DashboardDataService.build_comparison(aegis_bundle, baseline_bundle)

    col_ae, col_sa = st.columns(2)
    with col_ae:
        st.markdown(
            f"""
            <div class="aegis-kpi-hero" style="border-top-color:{AEGIS_COLOR};">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                <span class="aegis-kpi-label" style="color:{AEGIS_COLOR};">Adaptive Multi-Agent Strategy</span>
                {status_badge_html("AEGIS · Forest Green", tone="healthy", icon="●")}
              </div>
              <div style="font-family:var(--aegis-font-display);font-size:1.25rem;font-weight:800;margin:0.35rem 0 0.4rem 0;color:var(--aegis-ink);">
                AEGIS – Regime-Aware Strategy
              </div>
              <ul style="margin:0 0 0.7rem 1.1rem;padding:0;font-size:0.84rem;color:var(--aegis-ink-2);line-height:1.5;">
                <li>Uses strictly causal detected market regimes (historical returns &amp; volatility).</li>
                <li>Applies dynamic defensive/opportunistic tilts away from strategic weights.</li>
                <li>Operates under identical client-specific risk, compliance &amp; execution gates.</li>
              </ul>
              <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.5rem;padding-top:0.65rem;border-top:1px solid var(--aegis-border);font-variant-numeric:tabular-nums;">
                <div><div class="aegis-kpi-label">Ending Value</div><div class="aegis-num-cell">${ae.total_ending_aum:,.0f}</div><div class="aegis-num-sub">Start: ${ae.total_initial_aum:,.0f}</div></div>
                <div><div class="aegis-kpi-label">Total / Ann. Return</div><div class="aegis-num-cell">{ae.aum_weighted_total_return * 100:+.2f}%</div><div class="aegis-num-sub">Ann: {ae.aum_weighted_annualized_return * 100:+.2f}%</div></div>
                <div><div class="aegis-kpi-label">{html.escape(term_label("volatility", guided=guided_mode))}</div><div class="aegis-num-cell">{ae.mean_annualized_volatility * 100:.2f}%</div><div class="aegis-num-sub">Sharpe: {ae.mean_sharpe_ratio:.2f}</div></div>
                <div><div class="aegis-kpi-label">Worst Drawdown</div><div class="aegis-num-cell">{ae.worst_max_drawdown * 100:.2f}%</div><div class="aegis-num-sub">Mean DD: {ae.mean_max_drawdown * 100:.2f}%</div></div>
                <div><div class="aegis-kpi-label">Mean Turnover</div><div class="aegis-num-cell">{ae.mean_turnover:.2f}x</div><div class="aegis-num-sub">{ae.total_executed_trades:,} trades</div></div>
                <div><div class="aegis-kpi-label">Tx Costs</div><div class="aegis-num-cell">${ae.total_transaction_costs:,.0f}</div><div class="aegis-num-sub">10 bps one-way</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_sa:
        st.markdown(
            f"""
            <div class="aegis-kpi-hero" style="border-top-color:{SAA_COLOR};">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                <span class="aegis-kpi-label" style="color:{SAA_COLOR};">Constant Weight Benchmark</span>
                {status_badge_html("Static SAA · Slate", tone="neutral", icon="◆")}
              </div>
              <div style="font-family:var(--aegis-font-display);font-size:1.25rem;font-weight:800;margin:0.35rem 0 0.4rem 0;color:var(--aegis-ink);">
                Static SAA – Benchmark Strategy
              </div>
              <ul style="margin:0 0 0.7rem 1.1rem;padding:0;font-size:0.84rem;color:var(--aegis-ink-2);line-height:1.5;">
                <li>Uses client-specific Strategic Asset Allocation baseline targets.</li>
                <li>Does not apply market-regime tilts across calm or volatile periods.</li>
                <li>Uses the exact same constraints, risk checks, compliance &amp; execution pipeline.</li>
              </ul>
              <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.5rem;padding-top:0.65rem;border-top:1px solid var(--aegis-border);font-variant-numeric:tabular-nums;">
                <div><div class="aegis-kpi-label">Ending Value</div><div class="aegis-num-cell">${sa.total_ending_aum:,.0f}</div><div class="aegis-num-sub">Start: ${sa.total_initial_aum:,.0f}</div></div>
                <div><div class="aegis-kpi-label">Total / Ann. Return</div><div class="aegis-num-cell">{sa.aum_weighted_total_return * 100:+.2f}%</div><div class="aegis-num-sub">Ann: {sa.aum_weighted_annualized_return * 100:+.2f}%</div></div>
                <div><div class="aegis-kpi-label">{html.escape(term_label("volatility", guided=guided_mode))}</div><div class="aegis-num-cell">{sa.mean_annualized_volatility * 100:.2f}%</div><div class="aegis-num-sub">Sharpe: {sa.mean_sharpe_ratio:.2f}</div></div>
                <div><div class="aegis-kpi-label">Worst Drawdown</div><div class="aegis-num-cell">{sa.worst_max_drawdown * 100:.2f}%</div><div class="aegis-num-sub">Mean DD: {sa.mean_max_drawdown * 100:.2f}%</div></div>
                <div><div class="aegis-kpi-label">Mean Turnover</div><div class="aegis-num-cell">{sa.mean_turnover:.2f}x</div><div class="aegis-num-sub">{sa.total_executed_trades:,} trades</div></div>
                <div><div class="aegis-kpi-label">Tx Costs</div><div class="aegis-num-cell">${sa.total_transaction_costs:,.0f}</div><div class="aegis-num-sub">10 bps one-way</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander(
        "View Complete Side-by-Side Metric Table" if guided_mode else "Inspect Complete Quantitative Benchmark Table",
        expanded=False,
    ):
        summary_rows = [
            {"Metric": "Starting Capital ($)", "AEGIS": f"${ae.total_initial_aum:,.2f}", "Static SAA": f"${sa.total_initial_aum:,.2f}", "Delta": "$0.00"},
            {"Metric": "Ending Portfolio Value ($)", "AEGIS": f"${ae.total_ending_aum:,.2f}", "Static SAA": f"${sa.total_ending_aum:,.2f}", "Delta": f"${ae.total_ending_aum - sa.total_ending_aum:+,.2f}"},
            {"Metric": "Total Return (AUM-Weighted)", "AEGIS": f"{ae.aum_weighted_total_return * 100:+.2f}%", "Static SAA": f"{sa.aum_weighted_total_return * 100:+.2f}%", "Delta": f"{cmp_sum.delta_aum_total_return * 100:+.2f} pp"},
            {"Metric": "Annualized Return (Mean)", "AEGIS": f"{ae.mean_annualized_return * 100:+.2f}%", "Static SAA": f"{sa.mean_annualized_return * 100:+.2f}%", "Delta": f"{cmp_sum.delta_mean_annualized_return * 100:+.2f} pp"},
            {"Metric": "Annualized Volatility (Mean)", "AEGIS": f"{ae.mean_annualized_volatility * 100:.2f}%", "Static SAA": f"{sa.mean_annualized_volatility * 100:.2f}%", "Delta": f"{cmp_sum.delta_mean_volatility * 100:+.2f} pp"},
            {"Metric": "Sharpe Ratio (Mean, rf=0%)", "AEGIS": f"{ae.mean_sharpe_ratio:.3f}", "Static SAA": f"{sa.mean_sharpe_ratio:.3f}", "Delta": f"{cmp_sum.delta_mean_sharpe_ratio:+.3f}"},
            {"Metric": "Mean Max Drawdown", "AEGIS": f"{ae.mean_max_drawdown * 100:.2f}%", "Static SAA": f"{sa.mean_max_drawdown * 100:.2f}%", "Delta": f"{cmp_sum.delta_mean_max_drawdown * 100:+.2f} pp"},
            {"Metric": "Worst Max Drawdown", "AEGIS": f"{ae.worst_max_drawdown * 100:.2f}%", "Static SAA": f"{sa.worst_max_drawdown * 100:.2f}%", "Delta": f"{cmp_sum.delta_worst_max_drawdown * 100:+.2f} pp"},
            {"Metric": "Mean Gross Turnover", "AEGIS": f"{ae.mean_turnover:.2f}x", "Static SAA": f"{sa.mean_turnover:.2f}x", "Delta": f"{cmp_sum.delta_mean_turnover:+.2f}x"},
            {"Metric": "Total Transaction Costs ($)", "AEGIS": f"${ae.total_transaction_costs:,.2f}", "Static SAA": f"${sa.total_transaction_costs:,.2f}", "Delta": f"${cmp_sum.delta_total_transaction_costs:+,.2f}"},
            {"Metric": "Trade-Time Compliance Breaches", "AEGIS": f"{ae.total_compliance_breaches}", "Static SAA": f"{sa.total_compliance_breaches}", "Delta": "0"},
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


def _render_risk_return_interpretation(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool,
) -> None:
    """Plain-English balanced interpretation explaining observed trade-offs without claims of superiority."""
    ae = aegis_bundle.aggregate_metrics
    sa = baseline_bundle.aggregate_metrics

    vol_diff_pp = (ae.mean_annualized_volatility - sa.mean_annualized_volatility) * 100.0
    mdd_diff_pp = (ae.worst_max_drawdown - sa.worst_max_drawdown) * 100.0
    ret_diff_pp = (ae.aum_weighted_total_return - sa.aum_weighted_total_return) * 100.0

    with st.container(border=True):
        st.markdown(
            f'<div class="aegis-panel-header">'
            f'<div class="aegis-panel-title">Risk-Return Trade-Off Interpretation (Synthetic Simulation)</div>'
            f'{status_badge_html("Balanced Trade-Off Analysis", tone="neutral", icon="≡")}'
            f"</div>",
            unsafe_allow_html=True,
        )
        t1, t2 = st.columns(2)
        with t1:
            st.markdown(
                f"""
                - **Lower Volatility with AEGIS:** Daily portfolio swings were **{ae.mean_annualized_volatility * 100:.2f}%** vs. **{sa.mean_annualized_volatility * 100:.2f}%** under Static SAA ({vol_diff_pp:+.2f} pp).
                - **Shallower Worst Drawdown with AEGIS:** The steepest peak-to-trough decline across clients was **{ae.worst_max_drawdown * 100:.2f}%** vs. **{sa.worst_max_drawdown * 100:.2f}%** for Static SAA ({mdd_diff_pp:+.2f} pp shallower).
                """
            )
        with t2:
            st.markdown(
                f"""
                - **Higher Cumulative Return for Static SAA:** Static SAA returned **{sa.aum_weighted_total_return * 100:+.2f}%** vs. **{ae.aum_weighted_total_return * 100:+.2f}%** for AEGIS ({ret_diff_pp:+.2f} pp) by remaining fully invested at static weights during rallies.
                - **Higher Trading Activity & Costs for AEGIS:** Regime adjustments raised mean turnover (**{ae.mean_turnover:.2f}x** vs. **{sa.mean_turnover:.2f}x**) and simulated friction (**${ae.total_transaction_costs:,.2f}** vs. **${sa.total_transaction_costs:,.2f}**).
                """
            )
        st.caption(
            "Neither approach is universally superior: AEGIS emphasizes downside cushioning and steadier returns during turbulent regimes, whereas Static SAA avoids defensive whipsaw and trading friction during sustained rallies. Offline synthetic simulation only."
        )
        if not guided_mode:
            with st.expander("Technical Benchmark Notes & Attribution Formulae", expanded=False):
                st.markdown(
                    "- **Return Delta:** `(AEGIS Ending AUM / Initial - 1) - (Static SAA Ending AUM / Initial - 1)`.\n"
                    "- **Volatility:** Cross-client mean of full-horizon daily-return sample standard deviation multiplied by `sqrt(252)`.\n"
                    "- **Transaction Friction:** Linear 5 bps commission + 5 bps market-impact slippage per executed leg (~20 bps full round trip)."
                )


def _render_performance_charts(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool,
) -> None:
    """Render 5 comparative charts with uniform AEGIS Forest Green & Static SAA Slate."""
    df_a = aegis_bundle.daily_series
    df_b = baseline_bundle.daily_series
    ae = aegis_bundle.aggregate_metrics
    sa = baseline_bundle.aggregate_metrics

    st.markdown('<div class="aegis-section-title">Performance & Risk-Return Visual Comparison</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_ret = go.Figure()
        fig_ret.add_trace(
            go.Scatter(
                x=df_a["date"],
                y=df_a["aum_cum_return"] * 100.0,
                name="AEGIS (Regime-Aware)",
                line={"color": AEGIS_COLOR, "width": 2.5},
                hovertemplate="%{x}<br>AEGIS: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_ret.add_trace(
            go.Scatter(
                x=df_b["date"],
                y=df_b["aum_cum_return"] * 100.0,
                name="Static SAA Baseline",
                line={"color": SAA_COLOR, "width": 2.0, "dash": "dash"},
                hovertemplate="%{x}<br>Static SAA: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_ret.add_hline(y=0.0, line_dash="dot", line_color=DESIGN_TOKENS["border_strong"])
        style_institutional_figure(
            fig_ret,
            title="Cumulative Portfolio Return Over Time (%)",
            yaxis_title="Cumulative Return (%)",
            height=340,
        )
        fig_ret.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_ret, width="stretch")

    with c2:
        fig_aum = go.Figure()
        fig_aum.add_trace(
            go.Scatter(
                x=df_a["date"],
                y=df_a["total_nav"],
                name="AEGIS Value ($)",
                line={"color": AEGIS_COLOR, "width": 2.5},
                hovertemplate="%{x}<br>AEGIS: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_aum.add_trace(
            go.Scatter(
                x=df_b["date"],
                y=df_b["total_nav"],
                name="Static SAA Value ($)",
                line={"color": SAA_COLOR, "width": 2.0, "dash": "dash"},
                hovertemplate="%{x}<br>Static SAA: $%{y:,.0f}<extra></extra>",
            )
        )
        style_institutional_figure(
            fig_aum,
            title="Total Portfolio Value Over Time (USD)",
            yaxis_title="Portfolio Value ($)",
            height=340,
        )
        fig_aum.update_yaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(fig_aum, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=df_a["date"],
                y=df_a["worst_drawdown"] * 100.0,
                name="AEGIS Worst Account DD (%)",
                line={"color": AEGIS_COLOR, "width": 2.3},
                hovertemplate="%{x}<br>AEGIS Worst DD: %{y:.2f}%<extra></extra>",
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=df_b["date"],
                y=df_b["worst_drawdown"] * 100.0,
                name="Static SAA Worst Account DD (%)",
                line={"color": SAA_COLOR, "width": 2.0, "dash": "dash"},
                hovertemplate="%{x}<br>Static SAA Worst DD: %{y:.2f}%<extra></extra>",
            )
        )
        style_institutional_figure(
            fig_dd,
            title="Cohort Worst Drawdown Comparison (%)",
            yaxis_title="Drawdown from Peak (%)",
            height=340,
        )
        fig_dd.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_dd, width="stretch")

    with c4:
        tiers = list(ae.tier_breakdown.keys())
        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Bar(
                name="AEGIS Ann. Volatility (%)",
                x=tiers,
                y=[ae.tier_breakdown[t].mean_annualized_volatility * 100.0 for t in tiers],
                marker_color=AEGIS_COLOR,
                text=[f"{ae.tier_breakdown[t].mean_annualized_volatility * 100:.2f}%" for t in tiers],
                textposition="outside",
            )
        )
        fig_vol.add_trace(
            go.Bar(
                name="Static SAA Ann. Volatility (%)",
                x=tiers,
                y=[sa.tier_breakdown[t].mean_annualized_volatility * 100.0 for t in tiers],
                marker_color=SAA_BAR_COLOR,
                text=[f"{sa.tier_breakdown[t].mean_annualized_volatility * 100:.2f}%" for t in tiers],
                textposition="outside",
            )
        )
        fig_vol.update_layout(barmode="group")
        style_institutional_figure(
            fig_vol,
            title="Annualized Volatility Comparison by Risk Tier (%)",
            yaxis_title="Annualized Volatility (%)",
            height=340,
        )
        max_v = max(
            [ae.tier_breakdown[t].mean_annualized_volatility * 100.0 for t in tiers]
            + [sa.tier_breakdown[t].mean_annualized_volatility * 100.0 for t in tiers],
            default=15.0,
        )
        fig_vol.update_yaxes(range=[0, max_v * 1.24], ticksuffix="%")
        st.plotly_chart(fig_vol, width="stretch")

    # Chart 5: Return vs. Risk Scatter Plot across all client accounts
    ae_pts = list(aegis_bundle.client_metrics.values())
    sa_pts = list(baseline_bundle.client_metrics.values())
    fig_scatter = go.Figure()
    fig_scatter.add_trace(
        go.Scatter(
            x=[m.annualized_volatility * 100.0 for m in ae_pts],
            y=[m.annualized_return * 100.0 for m in ae_pts],
            mode="markers",
            name="AEGIS Clients",
            text=[f"{m.client_id} ({m.risk_tolerance.value})" for m in ae_pts],
            marker={"size": 10, "color": AEGIS_COLOR, "symbol": "circle", "opacity": 0.88},
            hovertemplate="%{text}<br>Vol: %{x:.2f}%<br>Ann Ret: %{y:+.2f}%<extra></extra>",
        )
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=[m.annualized_volatility * 100.0 for m in sa_pts],
            y=[m.annualized_return * 100.0 for m in sa_pts],
            mode="markers",
            name="Static SAA Clients",
            text=[f"{m.client_id} ({m.risk_tolerance.value})" for m in sa_pts],
            marker={"size": 9, "color": SAA_COLOR, "symbol": "diamond", "opacity": 0.78},
            hovertemplate="%{text}<br>Vol: %{x:.2f}%<br>Ann Ret: %{y:+.2f}%<extra></extra>",
        )
    )
    style_institutional_figure(
        fig_scatter,
        title=(
            "Return vs. Volatility Across All 50 Client Portfolios"
            if not guided_mode
            else "Return vs. Value Fluctuation Across All 50 Portfolios"
        ),
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Annualized Return (%)",
        height=350,
    )
    fig_scatter.update_xaxes(ticksuffix="%")
    fig_scatter.update_yaxes(ticksuffix="%")
    fig_scatter.update_layout(hovermode="closest")
    st.plotly_chart(fig_scatter, width="stretch")


def _render_client_level_comparison(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool,
) -> None:
    """Allow inspecting a single client mandate side-by-side across AEGIS and Static SAA."""
    shared_ids = sorted(
        set(aegis_bundle.clients_by_id.keys()) & set(baseline_bundle.clients_by_id.keys())
    )
    if not shared_ids:
        return

    st.markdown('<div class="aegis-section-title">Client-Level Paired Strategy Comparison</div>', unsafe_allow_html=True)
    default_cid = st.session_state.get("aegis_selected_client_id")
    if default_cid not in shared_ids:
        default_cid = shared_ids[0]

    sel_cid = st.selectbox(
        "Select Individual Client Mandate",
        options=shared_ids,
        index=shared_ids.index(default_cid),
        format_func=lambda cid: f"{cid} — {aegis_bundle.clients_by_id[cid].full_name} ({aegis_bundle.clients_by_id[cid].risk_tolerance.value})",
        key="aegis_strat_lab_client_select",
    )
    paired = build_paired_client_comparison(aegis_bundle, baseline_bundle, sel_cid)
    if paired is None:
        return

    cards_html = "".join(
        [
            build_metric_card_html(
                label=f"Ending Value ({paired.client_id})",
                value=f"${paired.aegis_ending_nav:,.2f}",
                delta=f"Static SAA: ${paired.saa_ending_nav:,.2f}",
                caption=f"Initial Capital: ${paired.initial_capital:,.0f} · {paired.risk_tolerance}",
                accent="accent-forest",
            ),
            build_metric_card_html(
                label="Total Return (AEGIS vs. SAA)",
                value=f"{paired.aegis_total_return * 100:+.2f}%",
                delta=f"Static SAA: {paired.saa_total_return * 100:+.2f}% ({(paired.aegis_total_return - paired.saa_total_return) * 100:+.2f} pp)",
                caption=f"Ann. Return: {paired.aegis_ann_return * 100:+.2f}% vs. {paired.saa_ann_return * 100:+.2f}%",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                label=term_label("volatility", guided=guided_mode),
                value=f"{paired.aegis_volatility * 100:.2f}%",
                delta=f"Static SAA: {paired.saa_volatility * 100:.2f}% ({(paired.aegis_volatility - paired.saa_volatility) * 100:+.2f} pp)",
                caption="Lower means steadier simulated value path",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label="Largest Drop from Peak" if guided_mode else "Maximum Drawdown",
                value=f"{paired.aegis_max_drawdown * 100:.2f}%",
                delta=f"Static SAA: {paired.saa_max_drawdown * 100:.2f}% ({(paired.aegis_max_drawdown - paired.saa_max_drawdown) * 100:+.2f} pp)",
                caption=f"Tx Costs: ${paired.aegis_costs:,.2f} vs. ${paired.saa_costs:,.2f}",
                accent="accent-amber",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{cards_html}</div>', unsafe_allow_html=True)

    ae_snaps = sorted([s for s in aegis_bundle.snapshots if s.client_id == sel_cid], key=lambda s: s.snapshot_date)
    sa_snaps = sorted([s for s in baseline_bundle.snapshots if s.client_id == sel_cid], key=lambda s: s.snapshot_date)
    if ae_snaps and sa_snaps:
        col_l, col_r = st.columns(2)
        with col_l:
            fig_cnav = go.Figure()
            fig_cnav.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in ae_snaps],
                    y=[s.total_nav for s in ae_snaps],
                    name=f"AEGIS ({sel_cid})",
                    line={"color": AEGIS_COLOR, "width": 2.4},
                )
            )
            fig_cnav.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in sa_snaps],
                    y=[s.total_nav for s in sa_snaps],
                    name=f"Static SAA ({sel_cid})",
                    line={"color": SAA_COLOR, "width": 2.0, "dash": "dash"},
                )
            )
            style_institutional_figure(
                fig_cnav,
                title=f"{paired.full_name} ({sel_cid}) — Portfolio Value ($)",
                yaxis_title="Portfolio Value ($)",
                height=310,
            )
            fig_cnav.update_yaxes(tickprefix="$", tickformat=",.0f")
            st.plotly_chart(fig_cnav, width="stretch")

        with col_r:
            fig_cdd = go.Figure()
            fig_cdd.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in ae_snaps],
                    y=[s.drawdown * 100.0 for s in ae_snaps],
                    name=f"AEGIS DD ({sel_cid})",
                    line={"color": AEGIS_COLOR, "width": 2.2},
                )
            )
            fig_cdd.add_trace(
                go.Scatter(
                    x=[s.snapshot_date for s in sa_snaps],
                    y=[s.drawdown * 100.0 for s in sa_snaps],
                    name=f"Static SAA DD ({sel_cid})",
                    line={"color": SAA_COLOR, "width": 1.9, "dash": "dash"},
                )
            )
            style_institutional_figure(
                fig_cdd,
                title=f"{paired.full_name} ({sel_cid}) — Drawdown History (%)",
                yaxis_title="Drawdown (%)",
                height=310,
            )
            fig_cdd.update_yaxes(ticksuffix="%")
            st.plotly_chart(fig_cdd, width="stretch")


def _render_risk_tier_analysis(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
    *,
    guided_mode: bool,
) -> None:
    """Section 6: Separate risk-tier comparisons (Conservative, Moderate, Aggressive)."""
    ae = aegis_bundle.aggregate_metrics
    sa = baseline_bundle.aggregate_metrics
    tiers = list(ae.tier_breakdown.keys())

    st.markdown('<div class="aegis-section-title">Risk-Tier Performance & Mandate Comparison</div>', unsafe_allow_html=True)
    rows = []
    for tname in tiers:
        at = ae.tier_breakdown[tname]
        st_m = sa.tier_breakdown[tname]
        rows.append(
            {
                "Risk Tier": tname,
                "Clients": at.num_clients,
                "AEGIS Return": f"{at.mean_total_return * 100:+.2f}%",
                "Static SAA Return": f"{st_m.mean_total_return * 100:+.2f}%",
                "AEGIS Volatility": f"{at.mean_annualized_volatility * 100:.2f}%",
                "Static SAA Volatility": f"{st_m.mean_annualized_volatility * 100:.2f}%",
                "AEGIS Sharpe": f"{at.mean_sharpe_ratio:.2f}",
                "Static SAA Sharpe": f"{st_m.mean_sharpe_ratio:.2f}",
                "AEGIS Worst DD": f"{at.worst_max_drawdown * 100:.2f}%",
                "Static SAA Worst DD": f"{st_m.worst_max_drawdown * 100:.2f}%",
                "AEGIS Turnover": f"{at.mean_turnover:.2f}x",
                "Static SAA Turnover": f"{st_m.mean_turnover:.2f}x",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Bar(
                name="AEGIS Mean Total Return (%)",
                x=tiers,
                y=[ae.tier_breakdown[t].mean_total_return * 100.0 for t in tiers],
                marker_color=AEGIS_COLOR,
            )
        )
        fig_tr.add_trace(
            go.Bar(
                name="Static SAA Mean Total Return (%)",
                x=tiers,
                y=[sa.tier_breakdown[t].mean_total_return * 100.0 for t in tiers],
                marker_color=SAA_BAR_COLOR,
            )
        )
        fig_tr.update_layout(barmode="group")
        style_institutional_figure(fig_tr, title="Total Return by Risk Mandate (%)", yaxis_title="Mean Return (%)", height=310)
        fig_tr.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_tr, width="stretch")

    with c_r:
        fig_tmdd = go.Figure()
        fig_tmdd.add_trace(
            go.Bar(
                name="AEGIS Worst Drawdown (%)",
                x=tiers,
                y=[ae.tier_breakdown[t].worst_max_drawdown * 100.0 for t in tiers],
                marker_color=AEGIS_ACCENT,
            )
        )
        fig_tmdd.add_trace(
            go.Bar(
                name="Static SAA Worst Drawdown (%)",
                x=tiers,
                y=[sa.tier_breakdown[t].worst_max_drawdown * 100.0 for t in tiers],
                marker_color=SAA_BAR_COLOR,
            )
        )
        fig_tmdd.update_layout(barmode="group")
        style_institutional_figure(
            fig_tmdd,
            title="Worst Client Drawdown by Risk Mandate (%)" if not guided_mode else "Largest Drop from Peak by Risk Mandate (%)",
            yaxis_title="Drawdown (%)",
            height=310,
        )
        fig_tmdd.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_tmdd, width="stretch")


def _render_trading_activity_and_costs(
    aegis_bundle: RunAnalyticsBundle,
    baseline_bundle: RunAnalyticsBundle,
) -> None:
    """Section 7: Exact linear commission, slippage, total costs, turnover, and trade counts."""
    ae_c = compute_strategy_cost_breakdown(aegis_bundle)
    sa_c = compute_strategy_cost_breakdown(baseline_bundle)

    st.markdown('<div class="aegis-section-title">Transaction Costs &amp; Trading Activity</div>', unsafe_allow_html=True)
    cost_cards = "".join(
        [
            build_metric_card_html(
                label="Total Trading Costs",
                value=f"${ae_c.total_cost_usd:,.2f}",
                delta=f"Static SAA: ${sa_c.total_cost_usd:,.2f}",
                caption="10 bps combined per one-way executed trade",
                accent="accent-amber",
            ),
            build_metric_card_html(
                label="Commission (5 bps)",
                value=f"${ae_c.commission_usd:,.2f}",
                delta=f"Static SAA: ${sa_c.commission_usd:,.2f}",
                caption="5 bps commission per executed order leg",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label="Slippage (5 bps)",
                value=f"${ae_c.slippage_usd:,.2f}",
                delta=f"Static SAA: ${sa_c.slippage_usd:,.2f}",
                caption="5 bps market-impact slippage per order leg",
                accent="accent-sage",
            ),
            build_metric_card_html(
                label="Gross Turnover & Trades",
                value=f"{ae_c.mean_turnover:.2f}x ({ae_c.executed_trades:,})",
                delta=f"Static SAA: {sa_c.mean_turnover:.2f}x ({sa_c.executed_trades:,})",
                caption="~20 bps impact per full buy/sell round trip",
                accent="accent-forest",
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-4">{cost_cards}</div>', unsafe_allow_html=True)
    st.caption(
        "Cost Model Assumptions: 5 bps commission + 5 bps slippage = 10 bps combined per one-way executed trade "
        "(approximately 20 bps for a full buy/sell round trip across both legs)."
    )


def render_strategy_comparison(
    aegis_bundle: Optional[RunAnalyticsBundle],
    baseline_bundle: Optional[RunAnalyticsBundle],
    *,
    guided_mode: bool = True,
) -> None:
    """Render Stage 5 Strategy Lab workspace contrasting AEGIS vs. Static SAA."""
    _render_strategy_lab_hero(aegis_bundle, baseline_bundle)

    if aegis_bundle is None or baseline_bundle is None:
        st.warning(
            "Both an AEGIS simulation run and a Static SAA baseline run are required in the selected date window. "
            "Adjust the header Strategy Focus or populate paired simulation runs via `python -m src.simulation.cli`."
        )
        return

    _render_strategy_overview_panels(aegis_bundle, baseline_bundle, guided_mode=guided_mode)
    _render_risk_return_interpretation(aegis_bundle, baseline_bundle, guided_mode=guided_mode)
    _render_performance_charts(aegis_bundle, baseline_bundle, guided_mode=guided_mode)
    _render_client_level_comparison(aegis_bundle, baseline_bundle, guided_mode=guided_mode)
    _render_risk_tier_analysis(aegis_bundle, baseline_bundle, guided_mode=guided_mode)
    _render_trading_activity_and_costs(aegis_bundle, baseline_bundle)
