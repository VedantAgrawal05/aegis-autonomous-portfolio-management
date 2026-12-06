"""Stage 6 Part B: Read-Only Financial Audit Trail, Compliance Ledger & Run Registry."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import streamlit as st

from src.models.assets import TradeStatus
from src.models.domain import ComplianceDecision, SimulationRun, TradeOrder, WorkflowAuditRecord
from src.ui.data_service import (
    DashboardDataService,
    RunAnalyticsBundle,
    _strategy_from_detector_field,
    cached_load_run_bundle,
    cached_run_capital_summaries,
    make_db_token,
)
from src.ui.design_system import (
    DESIGN_TOKENS,
    build_metric_card_html,
    status_badge_html,
)
from src.ui.styles import render_banner

TX_SORT_OPTIONS: tuple[str, ...] = (
    "Date (Newest First)",
    "Date (Oldest First)",
    "Notional (High → Low)",
    "Total Cost (High → Low)",
    "Trade ID (A → Z)",
)


@dataclass(frozen=True)
class LinkedAuditTrailRow:
    """Immutable workflow audit record linked to client, rebalance, compliance, and execution."""

    audit_id: str
    run_id: str
    rebalance_id: str
    as_of_date: str
    client_id: str
    client_name: str
    execution_status: str
    risk_approved: Optional[bool]
    compliance_approved: Optional[bool]
    compliance_log_id: Optional[str]
    compliance_token: Optional[str]
    proposal_fingerprint: Optional[str]
    proposed_trade_count: int
    executed_trade_count: int
    executed_trade_ids: list[str]
    executed_notional: float
    executed_total_cost: float
    rejection_reasons: list[str]


@dataclass(frozen=True)
class SimulationRegistryRow:
    """Strict run-isolated summary row for Simulation Registry display."""

    run_id: str
    strategy: str
    date_range: str
    initial_portfolio_value: Optional[float]
    ending_portfolio_value: Optional[float]
    run_status: str
    num_clients: int
    executed_trades: int
    rejected_trades: int
    compliance_breaches: int


def filter_and_sort_transactions(
    transactions: list[TradeOrder],
    *,
    run_id: Optional[str] = None,
    search_query: str = "",
    client_id: str = "All Clients",
    side: str = "All",
    symbol: str = "All Assets",
    status: str = "All",
    sort_by: str = "Date (Newest First)",
) -> list[TradeOrder]:
    """Filter and sort trade orders strictly isolated to a single run when specified."""
    q = search_query.strip().lower()
    filtered: list[TradeOrder] = []
    for t in transactions:
        if run_id is not None and t.run_id != run_id:
            continue
        if client_id != "All Clients" and t.client_id != client_id:
            continue
        if side != "All" and t.side.value != side:
            continue
        if symbol != "All Assets" and t.symbol != symbol:
            continue
        if status != "All" and t.status.value != status:
            continue
        if q:
            haystack = " ".join(
                [
                    t.trade_id,
                    t.client_id,
                    t.symbol,
                    t.side.value,
                    t.trade_date.isoformat(),
                    t.compliance_token or "",
                ]
            ).lower()
            if q not in haystack:
                continue
        filtered.append(t)

    if sort_by == "Date (Oldest First)":
        filtered.sort(key=lambda t: (t.trade_date, t.trade_id))
    elif sort_by == "Notional (High → Low)":
        filtered.sort(key=lambda t: (t.notional, t.trade_date), reverse=True)
    elif sort_by == "Total Cost (High → Low)":
        filtered.sort(key=lambda t: (t.total_transaction_cost, t.trade_date), reverse=True)
    elif sort_by == "Trade ID (A → Z)":
        filtered.sort(key=lambda t: t.trade_id)
    else:
        filtered.sort(key=lambda t: (t.trade_date, t.trade_id), reverse=True)
    return filtered


def filter_compliance_records(
    compliance_logs: list[ComplianceDecision],
    *,
    run_id: Optional[str] = None,
    client_id: str = "All Clients",
    status: str = "All",
    search_query: str = "",
) -> list[ComplianceDecision]:
    """Filter read-only compliance authorization records strictly inside one simulation run."""
    q = search_query.strip().lower()
    out: list[ComplianceDecision] = []
    for c in compliance_logs:
        if run_id is not None and c.run_id != run_id:
            continue
        if client_id != "All Clients" and c.client_id != client_id:
            continue
        if status != "All" and c.status.value != status:
            continue
        if q:
            haystack = " ".join(
                [
                    c.log_id,
                    c.client_id,
                    c.as_of_date.isoformat(),
                    c.approval_token or "",
                    c.proposal_fingerprint or "",
                    " ".join(c.reason_codes),
                    c.details,
                ]
            ).lower()
            if q not in haystack:
                continue
        out.append(c)
    out.sort(key=lambda c: (c.as_of_date, c.log_id), reverse=True)
    return out


def _match_audit_to_compliance(
    audit: WorkflowAuditRecord,
    comp_by_token: dict[tuple[str, str], ComplianceDecision],
    comp_by_client_date: dict[tuple[str, str], list[ComplianceDecision]],
) -> Optional[ComplianceDecision]:
    if audit.compliance_token:
        hit = comp_by_token.get((audit.client_id, audit.compliance_token))
        if hit is not None:
            return hit
    candidates = comp_by_client_date.get((audit.client_id, audit.as_of_date.isoformat()), [])
    if not candidates:
        return None
    target_ids = sorted(audit.proposed_trade_ids)
    for c in candidates:
        if sorted(c.proposed_trade_ids) == target_ids:
            return c
    return candidates[-1]


def build_linked_audit_trail(
    bundle: RunAnalyticsBundle,
    *,
    client_id: str = "All Clients",
    status: str = "All Statuses",
    search_query: str = "",
) -> list[LinkedAuditTrailRow]:
    """Link immutable WorkflowAuditRecords to client, rebalance cycle, compliance token, and trades."""
    run_id = bundle.run.run_id
    comp_by_token: dict[tuple[str, str], ComplianceDecision] = {}
    comp_by_client_date: dict[tuple[str, str], list[ComplianceDecision]] = {}
    for c in bundle.compliance_logs:
        if c.run_id != run_id:
            continue
        if c.approval_token:
            comp_by_token[(c.client_id, c.approval_token)] = c
        comp_by_client_date.setdefault((c.client_id, c.as_of_date.isoformat()), []).append(c)

    tx_by_id: dict[str, TradeOrder] = {
        t.trade_id: t for t in bundle.transactions if t.run_id == run_id
    }
    q = search_query.strip().lower()
    rows: list[LinkedAuditTrailRow] = []

    ordered_audits = sorted(
        [a for a in bundle.workflow_audits if a.run_id == run_id],
        key=lambda a: (a.as_of_date, a.client_id, a.rebalance_id),
        reverse=True,
    )
    for a in ordered_audits:
        if client_id != "All Clients" and a.client_id != client_id:
            continue
        if status != "All Statuses" and a.execution_status != status:
            continue
        comp = _match_audit_to_compliance(a, comp_by_token, comp_by_client_date)
        exec_orders = [tx_by_id[tid] for tid in a.executed_trade_ids if tid in tx_by_id]
        exec_notional = float(sum(t.notional for t in exec_orders))
        exec_cost = float(sum(t.total_transaction_cost for t in exec_orders))
        cli_profile = bundle.clients_by_id.get(a.client_id)
        cli_name = cli_profile.full_name if cli_profile is not None else a.client_id

        if q:
            haystack = " ".join(
                [
                    a.audit_id,
                    a.rebalance_id,
                    a.client_id,
                    cli_name,
                    a.as_of_date.isoformat(),
                    a.execution_status,
                    a.compliance_token or "",
                    comp.log_id if comp else "",
                    comp.proposal_fingerprint or "" if comp else "",
                    " ".join(a.executed_trade_ids),
                ]
            ).lower()
            if q not in haystack:
                continue

        rows.append(
            LinkedAuditTrailRow(
                audit_id=a.audit_id,
                run_id=a.run_id,
                rebalance_id=a.rebalance_id,
                as_of_date=a.as_of_date.isoformat(),
                client_id=a.client_id,
                client_name=cli_name,
                execution_status=a.execution_status,
                risk_approved=a.risk_approved,
                compliance_approved=a.compliance_approved,
                compliance_log_id=comp.log_id if comp else None,
                compliance_token=a.compliance_token or (comp.approval_token if comp else None),
                proposal_fingerprint=comp.proposal_fingerprint if comp else None,
                proposed_trade_count=len(a.proposed_trade_ids),
                executed_trade_count=len(a.executed_trade_ids),
                executed_trade_ids=list(a.executed_trade_ids),
                executed_notional=exec_notional,
                executed_total_cost=exec_cost,
                rejection_reasons=list(a.rejection_reasons),
            )
        )
    return rows


def build_simulation_registry_rows(
    all_runs: list[SimulationRun],
    capital_summaries: Optional[dict[str, tuple[float, float]]] = None,
) -> list[SimulationRegistryRow]:
    """Assemble run-isolated registry rows with initial/ending portfolio value metadata."""
    caps = capital_summaries or {}
    rows: list[SimulationRegistryRow] = []
    for r in all_runs:
        strat_code = _strategy_from_detector_field(r.detector_method)
        detector = r.detector_method.split(":", 1)[1].strip() if ":" in r.detector_method else r.detector_method
        strat_display = f"{strat_code} ({detector})"
        init_val, end_val = caps.get(r.run_id, (None, None))
        rows.append(
            SimulationRegistryRow(
                run_id=r.run_id,
                strategy=strat_display,
                date_range=f"{r.start_date.isoformat()} → {r.end_date.isoformat()}",
                initial_portfolio_value=init_val,
                ending_portfolio_value=end_val,
                run_status=r.status,
                num_clients=r.num_clients,
                executed_trades=r.total_trades_executed,
                rejected_trades=r.total_trades_rejected,
                compliance_breaches=r.compliance_breaches,
            )
        )
    return rows


def _render_audit_trail_hero(bundle: RunAnalyticsBundle, total_runs: int, *, guided_mode: bool) -> None:
    ro_badge = status_badge_html("STRICT SQLITE READ-ONLY", tone="healthy", icon="✓")
    iso_badge = status_badge_html(f"Isolated Run · {bundle.run.run_id}", tone="neutral", icon="◆")
    strat_txt = "AEGIS Regime-Aware Strategy" if bundle.strategy == "AEGIS" else "Static SAA Benchmark"
    desc = (
        "Inspect immutable execution records, linear transaction cost breakdowns, SHA-256 compliance "
        "authorization tokens, linked rebalance workflow audits, and isolated historical simulation runs."
        if guided_mode
        else "Cryptographic read-only financial audit ledger uniting executed TradeOrders, SHA-256 "
        "ComplianceDecision fingerprints, WorkflowAuditRecord lineage, and run-isolated registry records."
    )
    st.markdown(
        f'<div class="aegis-hero-card">'
        f'<div class="aegis-hero-top">'
        f'<div>'
        f'<div class="aegis-hero-eyebrow">IMMUTABLE FINANCIAL AUDIT WORKSPACE · {html.escape(strat_txt.upper())}</div>'
        f'<h1 class="aegis-hero-title">Audit Trail</h1>'
        f'<p class="aegis-hero-desc">{html.escape(desc)}</p>'
        f"</div>"
        f'<div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.35rem;">{ro_badge}{iso_badge}</div>'
        f"</div>"
        f'<div class="aegis-hero-meta-row">'
        f"<span><strong>Active Ledger Run:</strong> {html.escape(bundle.run.run_id)}</span>"
        f"<span>•</span>"
        f"<span><strong>Registry Runs Persisted:</strong> {total_runs:,}</span>"
        f"<span>•</span>"
        f"<span><strong>Integrity Mode:</strong> Immutable · Strictly Read-Only (?mode=ro)</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_transactions_audit(
    bundle: Optional[RunAnalyticsBundle],
    all_runs: list[SimulationRun],
    *,
    service: Optional[DashboardDataService] = None,
    guided_mode: bool = True,
) -> None:
    """Render Stage 6 Part B read-only Transaction Ledger, Compliance Records, Audit Lineage, and Run Registry."""
    if bundle is None:
        st.warning("No completed simulation run is available to display the Audit Trail.")
        return

    completed_runs = [r for r in all_runs if r.status == "COMPLETED"] or [bundle.run]
    run_opts = [bundle.run.run_id] + [
        r.run_id for r in completed_runs if r.run_id != bundle.run.run_id
    ]
    run_labels = {
        r.run_id: f"{r.run_id} ({_strategy_from_detector_field(r.detector_method)} · {r.start_date.isoformat()} → {r.end_date.isoformat()})"
        for r in completed_runs
    }
    run_labels.setdefault(bundle.run.run_id, bundle.run.run_id)

    if st.session_state.get("_aegis_aud_last_global_run") != bundle.run.run_id:
        st.session_state["_aegis_aud_last_global_run"] = bundle.run.run_id
        st.session_state["aegis_aud_run_id"] = bundle.run.run_id
    elif st.session_state.get("aegis_aud_run_id") not in run_opts:
        st.session_state["aegis_aud_run_id"] = bundle.run.run_id

    chosen_run_id = st.session_state["aegis_aud_run_id"]
    active_bundle = bundle
    if chosen_run_id != bundle.run.run_id and service is not None:
        loaded = cached_load_run_bundle(
            make_db_token(service.db_path),
            chosen_run_id,
            None,
            None,
        )
        if loaded is not None:
            active_bundle = loaded

    _render_audit_trail_hero(active_bundle, len(all_runs), guided_mode=guided_mode)

    top_col, _ = st.columns([2.25, 1.75])
    with top_col:
        new_run_id = st.selectbox(
            "Audit Inspection Run (Strict Isolation)",
            options=run_opts,
            format_func=lambda rid: run_labels.get(rid, rid),
            key="aegis_aud_run_id",
        )
    if new_run_id != chosen_run_id and service is not None:
        st.rerun()

    run_id = active_bundle.run.run_id
    txs = [t for t in active_bundle.transactions if t.run_id == run_id]
    comp_logs = [c for c in active_bundle.compliance_logs if c.run_id == run_id]

    # ------------------------------------------------------------------
    # Section 1: Transaction Ledger
    # ------------------------------------------------------------------
    st.markdown('<div class="aegis-section-title">Transaction Ledger</div>', unsafe_allow_html=True)

    client_opts = ["All Clients"] + sorted(active_bundle.clients_by_id.keys())
    if st.session_state.get("aegis_tx_client") not in client_opts:
        st.session_state["aegis_tx_client"] = "All Clients"

    asset_opts = ["All Assets"] + sorted({t.symbol for t in txs})
    if st.session_state.get("aegis_tx_symbol") not in asset_opts:
        st.session_state["aegis_tx_symbol"] = "All Assets"

    status_opts = ["All"] + sorted({t.status.value for t in txs})
    if st.session_state.get("aegis_tx_status") not in status_opts:
        st.session_state["aegis_tx_status"] = "All"

    f_search, f_cli, f_side, f_sym, f_st, f_sort = st.columns([1.4, 1.15, 0.75, 0.85, 0.9, 1.15])
    with f_search:
        tx_search = st.text_input(
            "Search Ledger",
            placeholder="Trade ID, Client, Asset, Token, Date...",
            key="aegis_tx_search",
        )
    with f_cli:
        tx_client = st.selectbox(
            "Client",
            options=client_opts,
            format_func=lambda cid: (
                "All Clients"
                if cid == "All Clients"
                else f"{cid} — {active_bundle.clients_by_id[cid].full_name}"
            ),
            key="aegis_tx_client",
        )
    with f_side:
        tx_side = st.selectbox("BUY / SELL", ["All", "BUY", "SELL"], key="aegis_tx_side")
    with f_sym:
        tx_symbol = st.selectbox("Asset", options=asset_opts, key="aegis_tx_symbol")
    with f_st:
        tx_status = st.selectbox("Status", options=status_opts, key="aegis_tx_status")
    with f_sort:
        tx_sort = st.selectbox("Sort Ledger", options=list(TX_SORT_OPTIONS), key="aegis_tx_sort")

    filtered_txs = filter_and_sort_transactions(
        txs,
        run_id=run_id,
        search_query=tx_search,
        client_id=tx_client,
        side=tx_side,
        symbol=tx_symbol,
        status=tx_status,
        sort_by=tx_sort,
    )

    executed_f = [t for t in filtered_txs if t.status == TradeStatus.EXECUTED]
    total_notional = sum(t.notional for t in executed_f)
    total_comm = sum(t.fee_usd for t in executed_f)
    total_slip = sum(t.slippage_usd for t in executed_f)
    total_cost = total_comm + total_slip

    kpi_html = "".join(
        [
            build_metric_card_html(
                "Matching Trades",
                f"{len(filtered_txs):,}",
                f"Executed: {len(executed_f):,}",
                accent="accent-forest",
            ),
            build_metric_card_html(
                "Gross Notional",
                f"${total_notional:,.2f}",
                "Executed volume",
                accent="accent-emerald",
            ),
            build_metric_card_html(
                "Commission (5 bps)",
                f"${total_comm:,.2f}",
                "Linear fee leg",
                accent="accent-sage",
            ),
            build_metric_card_html(
                "Slippage (5 bps)",
                f"${total_slip:,.2f}",
                "Market impact leg",
                accent="accent-sage",
            ),
            build_metric_card_html(
                "Total Costs",
                f"${total_cost:,.2f}",
                "10 bps one-way",
                accent="accent-amber",
            ),
        ]
    )
    st.markdown(
        f'<div class="aegis-kpi-grid-5">{kpi_html}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Linear transaction cost model: 5 bps commission + 5 bps slippage = 10 bps combined per one-way executed trade "
        "(approximately 20 bps for a full buy/sell round trip across both legs)."
    )

    if filtered_txs:
        tx_limit = 500
        shown_txs = filtered_txs[:tx_limit]
        if len(filtered_txs) > tx_limit:
            st.caption(
                f"Showing {tx_limit:,} orders out of {len(filtered_txs):,} matching ledger rows. Use search or filters to narrow."
            )
        tx_df = pd.DataFrame(
            [
                {
                    "Date": t.trade_date.isoformat(),
                    "Client": t.client_id,
                    "Trade ID": t.trade_id,
                    "BUY/SELL": t.side.value,
                    "Asset": t.symbol,
                    "Quantity": round(t.quantity, 4),
                    "Execution Price ($)": round(t.unit_price, 4),
                    "Notional ($)": round(t.notional, 2),
                    "Commission ($)": round(t.fee_usd, 4),
                    "Slippage ($)": round(t.slippage_usd, 4),
                    "Total Cost ($)": round(t.total_transaction_cost, 4),
                    "Execution Status": t.status.value,
                    "Compliance Token": t.compliance_token or "-",
                }
                for t in shown_txs
            ]
        )
        st.dataframe(tx_df, width="stretch", hide_index=True)
    else:
        render_banner("No transaction ledger rows match the current search and filters.", tone="amber")

    # ------------------------------------------------------------------
    # Section 2: Compliance Records
    # ------------------------------------------------------------------
    st.markdown('<div class="aegis-section-title">Compliance Records & Cryptographic Authorizations</div>', unsafe_allow_html=True)

    c_search_col, c_cli_col, c_st_col = st.columns([1.6, 1.2, 1.0])
    comp_status_opts = ["All"] + sorted({c.status.value for c in comp_logs})
    if st.session_state.get("aegis_cmp_client") not in client_opts:
        st.session_state["aegis_cmp_client"] = "All Clients"
    if st.session_state.get("aegis_cmp_status") not in comp_status_opts:
        st.session_state["aegis_cmp_status"] = "All"

    with c_search_col:
        cmp_search = st.text_input(
            "Search Compliance Logs",
            placeholder="Log ID, Approval Token (CMP-...), SHA-256 fingerprint...",
            key="aegis_cmp_search",
        )
    with c_cli_col:
        cmp_client = st.selectbox(
            "Compliance Client",
            options=client_opts,
            format_func=lambda cid: (
                "All Clients"
                if cid == "All Clients"
                else f"{cid} — {active_bundle.clients_by_id[cid].full_name}"
            ),
            key="aegis_cmp_client",
        )
    with c_st_col:
        cmp_status = st.selectbox("Decision Status", options=comp_status_opts, key="aegis_cmp_status")

    filtered_comp = filter_compliance_records(
        comp_logs,
        run_id=run_id,
        client_id=cmp_client,
        status=cmp_status,
        search_query=cmp_search,
    )

    if filtered_comp:
        cmp_limit = 250
        comp_df = pd.DataFrame(
            [
                {
                    "Approval Date": c.as_of_date.isoformat(),
                    "Log ID": c.log_id,
                    "Client": c.client_id,
                    "Run ID": c.run_id,
                    "Decision": c.status.value,
                    "Authorization Token": c.approval_token or "-",
                    "SHA-256 Proposal Fingerprint": (
                        c.proposal_fingerprint
                        if (not guided_mode and c.proposal_fingerprint)
                        else (f"{c.proposal_fingerprint[:18]}..." if c.proposal_fingerprint else "-")
                    ),
                    "Bound Trades": len(c.trade_fingerprints),
                    "Checks Passed": len(c.checks_passed),
                    "Checks Failed": len(c.checks_failed),
                    "Rejection Reasons": ", ".join(c.reason_codes) if c.reason_codes else "-",
                }
                for c in filtered_comp[:cmp_limit]
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        comp_pick_map = {
            f"{c.as_of_date.isoformat()} · {c.log_id} · {c.client_id} · {c.status.value} ({c.approval_token or 'No Token'})": c
            for c in filtered_comp[:cmp_limit]
        }
        comp_pick_keys = list(comp_pick_map.keys())
        if st.session_state.get("aegis_cmp_inspect") not in comp_pick_map:
            st.session_state["aegis_cmp_inspect"] = comp_pick_keys[0]

        sel_comp_key = st.selectbox(
            "Inspect Compliance Authorization Record",
            options=comp_pick_keys,
            key="aegis_cmp_inspect",
        )
        picked_comp = comp_pick_map[sel_comp_key]
        tx_lookup = {t.trade_id: t for t in txs}

        with st.expander("Cryptographic Compliance Verification & Trade Fingerprints", expanded=not guided_mode):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(f"- **Verdict:** `{picked_comp.status.value}` (`approved={picked_comp.approved}`)")
                st.markdown(f"- **Authorization Token:** `{picked_comp.approval_token or 'None Issued'}`")
                st.markdown(f"- **Client:** `{picked_comp.client_id}` · **Run ID:** `{picked_comp.run_id}`")
                st.markdown(f"- **Approval Date:** `{picked_comp.as_of_date.isoformat()}`")
                st.markdown(f"- **Log ID:** `{picked_comp.log_id}`")
            with d2:
                fp_val = html.escape(picked_comp.proposal_fingerprint or "Not recorded")
                st.markdown(
                    f'<ul><li><strong>SHA-256 Proposal Fingerprint:</strong> '
                    f'<code style="word-break:break-all;overflow-wrap:anywhere;">{fp_val}</code></li></ul>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"- **Validation Checks Passed ({len(picked_comp.checks_passed)}):**")
                st.code(
                    ", ".join(picked_comp.checks_passed) if picked_comp.checks_passed else "None",
                    language="text",
                    wrap_lines=True,
                )
                if picked_comp.checks_failed or picked_comp.reason_codes:
                    st.error(
                        f"Checks Failed: {', '.join(picked_comp.checks_failed)} | "
                        f"Reason Codes: {', '.join(picked_comp.reason_codes)}"
                    )
                else:
                    st.markdown("- **Rejection Reasons:** `None (0 failures)`")
            st.caption(picked_comp.details)

            if picked_comp.trade_fingerprints:
                tfp_rows = []
                for tid, tfp in sorted(picked_comp.trade_fingerprints.items()):
                    order = tx_lookup.get(tid)
                    tfp_rows.append(
                        {
                            "Trade ID": tid,
                            "Side": order.side.value if order else "-",
                            "Asset": order.symbol if order else "-",
                            "Notional ($)": round(order.notional, 2) if order else "-",
                            "SHA-256 Trade Fingerprint": tfp,
                        }
                    )
                st.dataframe(pd.DataFrame(tfp_rows), width="stretch", hide_index=True)
            else:
                st.info("No candidate trades were attached to this compliance evaluation (0 trade fingerprints).")
    else:
        render_banner("No compliance authorization records match the active filters.", tone="amber")

    # ------------------------------------------------------------------
    # Section 3: Workflow Audit History (Immutable Linkage)
    # ------------------------------------------------------------------
    st.markdown('<div class="aegis-section-title">Workflow Audit History & End-to-End Lineage</div>', unsafe_allow_html=True)

    w_search_col, w_cli_col, w_st_col = st.columns([1.6, 1.2, 1.0])
    audit_status_opts = ["All Statuses"] + sorted({a.execution_status for a in active_bundle.workflow_audits})
    if st.session_state.get("aegis_aud_hist_client") not in client_opts:
        st.session_state["aegis_aud_hist_client"] = "All Clients"
    if st.session_state.get("aegis_aud_hist_status") not in audit_status_opts:
        st.session_state["aegis_aud_hist_status"] = "All Statuses"

    with w_search_col:
        aud_search = st.text_input(
            "Search Linked Audit Lineage",
            placeholder="Audit ID, Rebalance ID, Client, Token, Trade ID...",
            key="aegis_aud_hist_search",
        )
    with w_cli_col:
        aud_client = st.selectbox(
            "Audit Client",
            options=client_opts,
            format_func=lambda cid: (
                "All Clients"
                if cid == "All Clients"
                else f"{cid} — {active_bundle.clients_by_id[cid].full_name}"
            ),
            key="aegis_aud_hist_client",
        )
    with w_st_col:
        aud_status = st.selectbox("Audit Execution Status", options=audit_status_opts, key="aegis_aud_hist_status")

    linked_rows = build_linked_audit_trail(
        active_bundle,
        client_id=aud_client,
        status=aud_status,
        search_query=aud_search,
    )

    if linked_rows:
        aud_limit = 250
        shown_links = linked_rows[:aud_limit]
        lineage_df = pd.DataFrame(
            [
                {
                    "Date": row.as_of_date,
                    "Audit ID": row.audit_id,
                    "Client": row.client_id,
                    "Rebalance Cycle": row.rebalance_id,
                    "Compliance Log": row.compliance_log_id or "-",
                    "Token": row.compliance_token or "-",
                    "Outcome": row.execution_status,
                    "Proposed": row.proposed_trade_count,
                    "Executed": row.executed_trade_count,
                    "Executed Notional ($)": round(row.executed_notional, 2),
                    "Total Cost ($)": round(row.executed_total_cost, 2),
                    "Rejections": "; ".join(row.rejection_reasons) if row.rejection_reasons else "-",
                }
                for row in shown_links
            ]
        )
        st.dataframe(lineage_df, width="stretch", hide_index=True)

        link_pick_map = {
            f"{r.as_of_date} · {r.audit_id} · {r.client_id} · {r.rebalance_id} ({r.execution_status})": r
            for r in shown_links
        }
        link_keys = list(link_pick_map.keys())
        if st.session_state.get("aegis_aud_lineage_pick") not in link_pick_map:
            st.session_state["aegis_aud_lineage_pick"] = link_keys[0]

        sel_link_key = st.selectbox(
            "Inspect Immutable End-to-End Audit Linkage",
            options=link_keys,
            key="aegis_aud_lineage_pick",
        )
        chosen_link = link_pick_map[sel_link_key]
        st.markdown(
            f'<div class="aegis-panel">'
            f'<div style="font-size:0.86rem;color:{DESIGN_TOKENS["text_primary"]};line-height:1.55;">'
            f'<strong>Chain of Custody ({html.escape(chosen_link.as_of_date)}):</strong> '
            f'Client <code>{html.escape(chosen_link.client_id)}</code> ({html.escape(chosen_link.client_name)}) → '
            f'Cycle <code>{html.escape(chosen_link.rebalance_id)}</code> → '
            f'Workflow Audit <code>{html.escape(chosen_link.audit_id)}</code> → '
            f'Compliance <code>{html.escape(chosen_link.compliance_log_id or "None")}</code> '
            f'(Token: <code>{html.escape(chosen_link.compliance_token or "None")}</code>) → '
            f'Execution <strong>{html.escape(chosen_link.execution_status)}</strong> '
            f'({chosen_link.executed_trade_count} settled trades, <code>${chosen_link.executed_notional:,.2f}</code> notional).'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        render_banner("No workflow audit history records match the active filters.", tone="amber")

    # ------------------------------------------------------------------
    # Section 4: Simulation Registry
    # ------------------------------------------------------------------
    st.markdown('<div class="aegis-section-title">Simulation Registry (Strict Run Isolation)</div>', unsafe_allow_html=True)
    cap_summaries = (
        cached_run_capital_summaries(make_db_token(service.db_path))
        if service is not None
        else {active_bundle.run.run_id: (active_bundle.aggregate_metrics.total_initial_aum, active_bundle.aggregate_metrics.total_ending_aum)}
    )
    reg_rows = build_simulation_registry_rows(all_runs, capital_summaries=cap_summaries)
    if reg_rows:
        reg_df = pd.DataFrame(
            [
                {
                    "Run ID": r.run_id,
                    "Strategy": r.strategy,
                    "Date Range": r.date_range,
                    "Initial Portfolio Value ($)": (
                        round(r.initial_portfolio_value, 2) if r.initial_portfolio_value is not None else None
                    ),
                    "Ending Portfolio Value ($)": (
                        round(r.ending_portfolio_value, 2) if r.ending_portfolio_value is not None else None
                    ),
                    "Run Status": r.run_status,
                    "Clients": r.num_clients,
                    "Executed Trades": r.executed_trades,
                    "Rejected Trades": r.rejected_trades,
                    "Compliance Breaches": r.compliance_breaches,
                }
                for r in reg_rows
            ]
        )
        st.dataframe(reg_df, width="stretch", hide_index=True)
        st.caption(
            "Strict run isolation: every ledger order, compliance token, workflow audit, and NAV snapshot is "
            "partitioned by its immutable `run_id`."
        )
    else:
        render_banner("No simulation runs recorded in the registry.", tone="amber")
