"""Reusable institutional Streamlit UI components for AEGIS."""

from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import streamlit as st

from src.simulation.metrics import ExposureDriftSummary
from src.ui.data_service import RunAnalyticsBundle
from src.ui.styles import render_banner


def render_empty_database_state(message: Optional[str] = None) -> None:
    """Render an informative empty state without exposing raw local filesystem paths."""
    render_banner(
        message
        or (
            "No completed simulation runs are loaded in the active workspace. "
            "Run the offline simulation engine to generate deterministic portfolio data."
        ),
        tone="amber",
    )
    st.markdown(
        """
        **Populate Simulation Workspace (Offline · Deterministic · Zero API Keys):**
        ```bash
        python -m src.simulation.cli
        ```
        This evaluates both **AEGIS** (regime-aware multi-agent management) and the **Static SAA Baseline**
        across **50 simulated client portfolios** over **504 trading days** in strict SQLite read-only analytics mode.
        If your database lives at a custom location, open **Settings → Developer Diagnostics** in the header.
        """
    )


def render_workflow_architecture_strip(bundle: Optional[RunAnalyticsBundle] = None) -> None:
    """Render the visual 5-stage deterministic LangGraph agent workflow."""
    audits = bundle.workflow_audits if bundle is not None else []
    total_cycles = len(audits)
    risk_passed = sum(1 for a in audits if a.risk_approved is True)
    risk_rejected = sum(1 for a in audits if a.risk_approved is False)
    comp_passed = sum(1 for a in audits if a.compliance_approved is True)
    comp_rejected = sum(1 for a in audits if a.compliance_approved is False)
    executed = sum(1 for a in audits if a.execution_status == "EXECUTED")
    no_trades = sum(1 for a in audits if a.execution_status == "NO_TRADES")

    stages = [
        (
            "Stage 1",
            "Market Intelligence",
            "Strictly causal regimes & vol"
            + (f" ({len(bundle.daily_series)} days)" if bundle else ""),
        ),
        (
            "Stage 2",
            "Portfolio Allocation",
            "SAA baseline + regime tilt"
            + (f" ({total_cycles:,} cycles)" if total_cycles else ""),
        ),
        (
            "Stage 3",
            "Risk Management",
            (
                f"{risk_passed:,} approved / {risk_rejected:,} rejected"
                if total_cycles
                else "Vol, drawdown, concentration"
            ),
        ),
        (
            "Stage 4",
            "Compliance Gate",
            (
                f"{comp_passed:,} SHA-256 tokens / {comp_rejected:,} rejected"
                if total_cycles
                else "Independent hard gate"
            ),
        ),
        (
            "Stage 5",
            "Atomic Execution",
            (
                f"{executed:,} executed / {no_trades:,} no-trade"
                if total_cycles
                else "All-or-nothing SQLite ledger"
            ),
        ),
    ]

    cards = "".join(
        f'<div class="aegis-stage-card">'
        f'<div class="aegis-stage-num">{html.escape(num)}</div>'
        f'<div class="aegis-stage-name">{html.escape(name)}</div>'
        f'<div class="aegis-stage-meta">{html.escape(meta)}</div>'
        f"</div>"
        for num, name, meta in stages
    )
    st.markdown(f'<div class="aegis-workflow-strip">{cards}</div>', unsafe_allow_html=True)


def drift_tier_dataframe(drift: ExposureDriftSummary) -> pd.DataFrame:
    """Format risk-tier exposure-drift statistics as a clean DataFrame."""
    rows: list[dict] = []
    for tier_name, tier in drift.tier_breakdown.items():
        rows.append(
            {
                "Risk Tier": tier_name,
                "Clients": tier.num_clients,
                "Drifted": tier.clients_with_drift,
                "Total Drift": tier.total_drift_snapshots,
                "Single Cnt": tier.single_asset_drift_count,
                "Max Single": tier.max_single_asset_excess,
                "Single Date": (
                    tier.max_single_asset_excess_date.isoformat()
                    if tier.max_single_asset_excess_date
                    else "-"
                ),
                "Risky Cnt": tier.risky_exposure_drift_count,
                "Max Risky": tier.max_risky_excess,
                "Risky Date": (
                    tier.max_risky_excess_date.isoformat()
                    if tier.max_risky_excess_date
                    else "-"
                ),
                "Cash Cnt": tier.min_cash_drift_count,
                "Max Cash": tier.max_cash_shortfall,
                "Cash Date": (
                    tier.max_cash_shortfall_date.isoformat()
                    if tier.max_cash_shortfall_date
                    else "-"
                ),
            }
        )
    return pd.DataFrame(rows)
