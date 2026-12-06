"""Comprehensive Phase 4 tests for Compliance, Execution, and LangGraph Orchestration."""

from datetime import date
import sqlite3
import pytest

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent, ExecutionRejectedError
from src.agents.graph import PortfolioOrchestrator
from src.agents.market_intelligence import MarketIntelligenceAgent
from src.agents.portfolio_allocation import PortfolioAllocationAgent
from src.agents.risk_management import RiskManagementAgent
from src.core.config import ASSET_CATALOG, COMMISSION_BPS, RISKY_ASSET_CLASSES, SLIPPAGE_BPS
from src.data.client_seeder import seed_database
from src.data.database import DatabaseManager
from src.data.market_loader import get_prices_on_date, get_simulation_dates, load_synthetic_market_data
from src.models.assets import ComplianceStatus, RiskTolerance, TradeSide, TradeStatus
from src.models.domain import (
    AllocationProposal,
    ComplianceDecision,
    PortfolioState,
    RiskAssessment,
    TradeOrder,
    compute_proposal_fingerprint,
    compute_trade_fingerprint,
)


def _approved_risk(client, as_of_date: date) -> RiskAssessment:
    return RiskAssessment(
        client_id=client.client_id,
        as_of_date=as_of_date,
        approved=True,
        post_trade_max_single_weight=0.25,
        post_trade_risky_exposure=0.35,
        post_trade_cash_weight=0.15,
        concentration_hhi=0.20,
        estimated_portfolio_vol=0.08,
        current_drawdown=0.0,
        breaches=[],
        warnings=[],
    )


def _setup_env(tmp_path):
    db = DatabaseManager(tmp_path / "phase4.db")
    clients = seed_database(db, seed=42, reset=True)
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    return db, clients, market_df, sim_dates


def _make_buy(
    trade_id: str,
    run_id: str,
    client_id: str,
    trade_date: date,
    symbol: str,
    qty: float,
    price: float,
) -> TradeOrder:
    notional = round(qty * price, 4)
    fee = round(notional * (COMMISSION_BPS / 10_000.0), 4)
    slip = round(notional * (SLIPPAGE_BPS / 10_000.0), 4)
    return TradeOrder(
        trade_id=trade_id,
        run_id=run_id,
        client_id=client_id,
        trade_date=trade_date,
        symbol=symbol,
        side=TradeSide.BUY,
        quantity=qty,
        unit_price=price,
        notional=notional,
        fee_usd=fee,
        slippage_usd=slip,
        status=TradeStatus.PROPOSED,
    )


def test_compliance_approval_and_atomic_execution_with_costs(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    client = clients[0]
    initial_cash = db.get_cash_balance(client.client_id)

    portfolio = db.get_portfolio_state(client.client_id, as_of, prices)
    insight = MarketIntelligenceAgent("volatility_regime").analyze(market_df, as_of)
    proposal = PortfolioAllocationAgent().propose(
        run_id="RUN-DIRECT",
        rebalance_id="REB-1",
        client=client,
        market_insight=insight,
        current_portfolio=portfolio,
    )

    risk_eval = RiskManagementAgent().evaluate(
        client=client,
        proposal=proposal,
        market_df=market_df,
        as_of_date=as_of,
    )
    assert risk_eval.approved is True

    comp = ComplianceAgent().evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=risk_eval,
    )
    assert comp.approved is True
    assert comp.approval_token is not None

    exec_res = ExecutionAgent().execute(
        db=db,
        client=client,
        proposal=proposal,
        compliance_decision=comp,
        as_of_date=as_of,
        prices=prices,
    )
    assert exec_res.status == "EXECUTED"
    assert len(exec_res.executed_trades) == len(proposal.proposed_trades)

    total_outflow = sum(-t.cash_impact for t in exec_res.executed_trades)
    assert db.get_cash_balance(client.client_id) == pytest.approx(initial_cash - total_outflow, abs=1e-2)
    assert exec_res.total_fees_usd > 0.0
    assert exec_res.total_slippage_usd > 0.0

    # Holdings cost basis matches execution price
    holdings = db.get_holdings(client.client_id)
    for t in exec_res.executed_trades:
        assert holdings[t.symbol].quantity == pytest.approx(t.quantity)
        assert holdings[t.symbol].avg_cost_basis == pytest.approx(t.unit_price)


def test_execution_cannot_be_invoked_without_approval_and_blocks_bad_tokens(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    c1 = next(c for c in clients if c.client_id == "AEGIS-001")
    c2 = next(c for c in clients if c.client_id == "AEGIS-002")
    initial_cash = db.get_cash_balance(c1.client_id)

    trade = _make_buy("T-AUTH-1", "RUN-A", c1.client_id, as_of, "SHY", 10.0, prices["SHY"])
    proposal = AllocationProposal(
        run_id="RUN-A",
        rebalance_id="REB-1",
        client_id=c1.client_id,
        as_of_date=as_of,
        target_weights={"SHY": 0.15, "CASH": 0.85},
        proposed_trades=[trade],
    )
    exec_agent = ExecutionAgent()

    # 1. Rejected compliance decision cannot execute
    rejected_decision = ComplianceDecision(
        log_id="LOG-REJ-01",
        run_id="RUN-A",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.REJECTED,
        approved=False,
        approval_token=None,
        reason_codes=["ERR_TEST"],
        proposed_trade_ids=[trade.trade_id],
    )
    with pytest.raises(ExecutionRejectedError, match="not APPROVED"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=rejected_decision, as_of_date=as_of, prices=prices
        )

    # 2. Fake compliance token not in compliance_logs rejected
    fake_decision = ComplianceDecision(
        log_id="LOG-FAKE",
        run_id="RUN-A",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-FABRICATED-TOKEN",
        proposed_trade_ids=[trade.trade_id],
    )
    with pytest.raises(ExecutionRejectedError, match="does not exist in database"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=fake_decision, as_of_date=as_of, prices=prices
        )

    # 3. Token belonging to different client rejected
    c2_dec = ComplianceDecision(
        log_id="LOG-C2",
        run_id="RUN-A",
        client_id=c2.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-FOR-C2",
        proposed_trade_ids=[trade.trade_id],
    )
    db.record_compliance_log(c2_dec)
    with pytest.raises(ExecutionRejectedError, match="Client ID mismatch"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=c2_dec, as_of_date=as_of, prices=prices
        )

    # 4. Token belonging to different run_id rejected
    other_run_dec = ComplianceDecision(
        log_id="LOG-OTHER-RUN",
        run_id="RUN-OTHER",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-OTHER-RUN",
        proposed_trade_ids=[trade.trade_id],
    )
    db.record_compliance_log(other_run_dec)
    with pytest.raises(ExecutionRejectedError, match="Run ID mismatch"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=other_run_dec, as_of_date=as_of, prices=prices
        )

    # 5. Token missing trade_id association rejected
    wrong_trade_dec = ComplianceDecision(
        log_id="LOG-WRONG-TRADE",
        run_id="RUN-A",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-WRONG-TRADE",
        proposed_trade_ids=["T-SOME-OTHER-TRADE"],
        proposal_fingerprint=compute_proposal_fingerprint(proposal),
    )
    db.record_compliance_log(wrong_trade_dec)
    with pytest.raises(ExecutionRejectedError, match="not authorized in compliance log"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=wrong_trade_dec, as_of_date=as_of, prices=prices
        )

    # 6. Stale authorization (compliance date != execution date) rejected
    stale_dec = ComplianceDecision(
        log_id="LOG-STALE",
        run_id="RUN-A",
        client_id=c1.client_id,
        as_of_date=sim_dates[9],
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-STALE-DATE",
        proposed_trade_ids=[trade.trade_id],
    )
    db.record_compliance_log(stale_dec)
    with pytest.raises(ExecutionRejectedError, match="Stale authorization rejected"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal, compliance_decision=stale_dec, as_of_date=as_of, prices=prices
        )

    # Verify zero mutations to cash or holdings
    assert db.get_cash_balance(c1.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(c1.client_id) == {}
    # Rejected trade attempt was recorded (not EXECUTED)
    txs = db.get_transactions(client_id=c1.client_id)
    assert len(txs) >= 1
    assert all(t.status == TradeStatus.REJECTED for t in txs)


def test_duplicate_execution_and_already_used_token_blocked(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    c1 = next(c for c in clients if c.client_id == "AEGIS-001")

    t1 = _make_buy("T-ONCE-1", "RUN-DUP", c1.client_id, as_of, "SHY", 10.0, prices["SHY"])
    t2 = _make_buy("T-ONCE-2", "RUN-DUP", c1.client_id, as_of, "IEF", 5.0, prices["IEF"])
    proposal_1 = AllocationProposal(
        run_id="RUN-DUP",
        rebalance_id="REB-1",
        client_id=c1.client_id,
        as_of_date=as_of,
        target_weights={"SHY": 0.15, "IEF": 0.10, "CASH": 0.75},
        proposed_trades=[t1],
    )
    dec = ComplianceDecision(
        log_id="LOG-ONCE",
        run_id="RUN-DUP",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-SINGLE-USE",
        proposed_trade_ids=[t1.trade_id],
        proposal_fingerprint=compute_proposal_fingerprint(proposal_1),
        trade_fingerprints={t1.trade_id: compute_trade_fingerprint(t1)},
    )
    db.record_compliance_log(dec)

    exec_agent = ExecutionAgent()
    res = exec_agent.execute(
        db=db, client=c1, proposal=proposal_1, compliance_decision=dec, as_of_date=as_of, prices=prices
    )
    assert res.status == "EXECUTED"
    cash_after_1 = db.get_cash_balance(c1.client_id)

    # Reusing the same token (even for t2) must fail as already-used authorization
    proposal_2 = proposal_1.model_copy(update={"proposed_trades": [t2]})
    with pytest.raises(ExecutionRejectedError, match="already been used"):
        exec_agent.execute(
            db=db, client=c1, proposal=proposal_2, compliance_decision=dec, as_of_date=as_of, prices=prices
        )

    assert db.get_cash_balance(c1.client_id) == pytest.approx(cash_after_1)
    assert set(db.get_holdings(c1.client_id).keys()) == {"SHY"}


def test_compliance_rejects_insufficient_cash_holdings_and_suitability(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    cons = next(c for c in clients if c.risk_tolerance == RiskTolerance.CONSERVATIVE)
    portfolio = db.get_portfolio_state(cons.client_id, as_of, prices)
    cmp_agent = ComplianceAgent()

    # 1. Insufficient cash for BUY
    huge_qty = round((cons.initial_capital * 1.5) / prices["SHY"], 4)
    buy_too_much = _make_buy("T-NO-CASH", "RUN-C", cons.client_id, as_of, "SHY", huge_qty, prices["SHY"])
    prop_cash = AllocationProposal(
        run_id="RUN-C",
        rebalance_id="REB-1",
        client_id=cons.client_id,
        as_of_date=as_of,
        target_weights={"SHY": 0.20, "CASH": 0.80},
        proposed_trades=[buy_too_much],
    )
    dec_cash = cmp_agent.evaluate(
        client=cons,
        proposal=prop_cash,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=_approved_risk(cons, as_of),
    )
    assert dec_cash.approved is False
    assert dec_cash.approval_token is None
    assert "ERR_INSUFFICIENT_CASH" in dec_cash.reason_codes

    # 2. Insufficient holdings for SELL
    sell_not_held = TradeOrder(
        trade_id="T-NO-HOLD",
        run_id="RUN-C",
        client_id=cons.client_id,
        trade_date=as_of,
        symbol="SHY",
        side=TradeSide.SELL,
        quantity=10.0,
        unit_price=prices["SHY"],
        notional=round(10.0 * prices["SHY"], 4),
    )
    prop_hold = AllocationProposal(
        run_id="RUN-C",
        rebalance_id="REB-2",
        client_id=cons.client_id,
        as_of_date=as_of,
        target_weights={"SHY": 0.0, "CASH": 1.0},
        proposed_trades=[sell_not_held],
    )
    dec_hold = cmp_agent.evaluate(
        client=cons,
        proposal=prop_hold,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=_approved_risk(cons, as_of),
    )
    assert dec_hold.approved is False
    assert "ERR_INSUFFICIENT_HOLDINGS" in dec_hold.reason_codes

    # 3. Unsuitable asset (BTC_PROXY for Conservative)
    bad_trade = _make_buy("T-BAD-BTC", "RUN-C", cons.client_id, as_of, "BTC_PROXY", 0.1, prices["BTC_PROXY"])
    prop_suit = AllocationProposal(
        run_id="RUN-C",
        rebalance_id="REB-3",
        client_id=cons.client_id,
        as_of_date=as_of,
        target_weights={"BTC_PROXY": 0.05, "SHY": 0.20, "CASH": 0.75},
        proposed_trades=[bad_trade],
    )
    dec_suit = cmp_agent.evaluate(
        client=cons,
        proposal=prop_suit,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=_approved_risk(cons, as_of),
    )
    assert dec_suit.approved is False
    assert any(code in dec_suit.reason_codes for code in ("ERR_UNPERMITTED_ASSET", "ERR_UNSUITABLE_ASSET"))


def test_atomic_batch_rollback_when_second_trade_fails(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    c1 = next(c for c in clients if c.client_id == "AEGIS-001")

    # Drain cash to $1,500 so trade 1 ($820) fits, but trade 1 + trade 2 ($820 + $960) fails!
    db.set_cash_balance(c1.client_id, 1_500.0)

    t1 = _make_buy("T-BATCH-1", "RUN-BATCH", c1.client_id, as_of, "SHY", 10.0, prices["SHY"])
    t2 = _make_buy("T-BATCH-2", "RUN-BATCH", c1.client_id, as_of, "IEF", 10.0, prices["IEF"])
    proposal = AllocationProposal(
        run_id="RUN-BATCH",
        rebalance_id="REB-B",
        client_id=c1.client_id,
        as_of_date=as_of,
        target_weights={"SHY": 0.20, "IEF": 0.20, "CASH": 0.60},
        proposed_trades=[t1, t2],
    )
    # Manually record approval to test ExecutionAgent + SQLite batch rollback directly
    dec = ComplianceDecision(
        log_id="LOG-BATCH",
        run_id="RUN-BATCH",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-BATCH-FAIL",
        proposed_trade_ids=[t1.trade_id, t2.trade_id],
        proposal_fingerprint=compute_proposal_fingerprint(proposal),
        trade_fingerprints={
            t.trade_id: compute_trade_fingerprint(t) for t in proposal.proposed_trades
        },
    )
    db.record_compliance_log(dec)

    with pytest.raises(ExecutionRejectedError, match="Insufficient cash"):
        ExecutionAgent().execute(
            db=db, client=c1, proposal=proposal, compliance_decision=dec, as_of_date=as_of, prices=prices
        )

    # Also test DB-level atomic batch rollback where trade 1 is valid and trade 2 has duplicate trade_id
    db.set_cash_balance(c1.client_id, 50_000.0)
    t_dup = _make_buy("T-EXISTING", "RUN-BATCH", c1.client_id, as_of, "IEF", 5.0, prices["IEF"])
    db.record_transaction(t_dup.model_copy(update={"status": TradeStatus.PROPOSED}))

    t_ok = _make_buy("T-BATCH-OK", "RUN-BATCH", c1.client_id, as_of, "SHY", 5.0, prices["SHY"])
    proposal_2 = proposal.model_copy(update={"proposed_trades": [t_ok, t_dup]})
    dec2 = ComplianceDecision(
        log_id="LOG-BATCH-2",
        run_id="RUN-BATCH",
        client_id=c1.client_id,
        as_of_date=as_of,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="CMP-BATCH-ROLLBACK",
        proposed_trade_ids=[t_ok.trade_id, t_dup.trade_id],
        proposal_fingerprint=compute_proposal_fingerprint(proposal_2),
        trade_fingerprints={
            t.trade_id: compute_trade_fingerprint(t) for t in proposal_2.proposed_trades
        },
    )
    db.record_compliance_log(dec2)

    with pytest.raises(ExecutionRejectedError, match="already exists|Duplicate"):
        ExecutionAgent().execute(
            db=db,
            client=c1,
            proposal=proposal_2,
            compliance_decision=dec2,
            as_of_date=as_of,
            prices=prices,
        )

    # Zero partial execution: cash is untouched and SHY was NOT bought!
    assert db.get_cash_balance(c1.client_id) == pytest.approx(50_000.0)
    assert db.get_holdings(c1.client_id) == {}


def test_langgraph_risk_and_compliance_rejection_paths_prevent_execution(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[20]
    cons = next(c for c in clients if c.risk_tolerance == RiskTolerance.CONSERVATIVE)
    initial_cash = db.get_cash_balance(cons.client_id)

    orchestrator = PortfolioOrchestrator(db)

    # 1. Risk rejection via drawdown breach -> compliance and execution MUST NOT run
    risk_rej_state = orchestrator.run_client_cycle(
        run_id="RUN-WF-RISK-REJ",
        rebalance_id="REB-1",
        client=cons,
        as_of_date=as_of,
        market_df=market_df,
        current_nav=cons.initial_capital * 0.85,
        peak_nav=cons.initial_capital,  # -15% drawdown breaches Conservative -8%
    )
    assert risk_rej_state["audit_status"] == "REJECTED_RISK"
    assert risk_rej_state["node_trace"] == [
        "market_intelligence",
        "portfolio_allocation",
        "risk_management",
        "rejection_audit",
    ]
    assert "compliance" not in risk_rej_state["node_trace"]
    assert "execution" not in risk_rej_state["node_trace"]
    assert risk_rej_state.get("compliance_decision") is None
    assert risk_rej_state.get("execution_result") is None
    assert db.get_cash_balance(cons.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(cons.client_id) == {}

    # 2. Compliance rejection via custom allocator proposing duplicate trade_id -> execution MUST NOT run
    prices = get_prices_on_date(market_df, as_of)
    existing_trade = _make_buy(
        "RUN-WF-CMP-REJ_REB-2_AEGIS-001_SHY_BUY",
        "RUN-WF-CMP-REJ",
        cons.client_id,
        as_of,
        "SHY",
        10.0,
        prices["SHY"],
    )
    db.record_transaction(existing_trade.model_copy(update={"status": TradeStatus.PROPOSED}))

    class DuplicateTradeAllocator(PortfolioAllocationAgent):
        def propose(self, *, run_id, rebalance_id, client, market_insight, current_portfolio=None):
            base = super().propose(
                run_id=run_id,
                rebalance_id=rebalance_id,
                client=client,
                market_insight=market_insight,
                current_portfolio=current_portfolio,
            )
            dup = _make_buy(
                existing_trade.trade_id,
                run_id,
                client.client_id,
                market_insight.as_of_date,
                "SHY",
                10.0,
                prices["SHY"],
            )
            return base.model_copy(update={"proposed_trades": [dup]})

    cmp_rej_orch = PortfolioOrchestrator(db, allocation_agent=DuplicateTradeAllocator())
    cmp_rej_state = cmp_rej_orch.run_client_cycle(
        run_id="RUN-WF-CMP-REJ",
        rebalance_id="REB-2",
        client=cons,
        as_of_date=as_of,
        market_df=market_df,
    )
    assert cmp_rej_state["audit_status"] == "REJECTED_COMPLIANCE"
    assert cmp_rej_state["node_trace"] == [
        "market_intelligence",
        "portfolio_allocation",
        "risk_management",
        "compliance",
        "rejection_audit",
    ]
    assert "execution" not in cmp_rej_state["node_trace"]
    assert "ERR_DUPLICATE_TRADE_ID" in cmp_rej_state["compliance_decision"].reason_codes
    assert db.get_cash_balance(cons.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(cons.client_id) == {}


def test_langgraph_execution_failure_routes_safely_to_audit(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[25]
    client = clients[0]

    class SabotagedExecutionAgent(ExecutionAgent):
        def execute(self, **kwargs):
            raise ExecutionRejectedError("Simulated settlement outage")

    orch = PortfolioOrchestrator(db, execution_agent=SabotagedExecutionAgent())
    state = orch.run_client_cycle(
        run_id="RUN-EXEC-FAIL",
        rebalance_id="REB-1",
        client=client,
        as_of_date=as_of,
        market_df=market_df,
    )
    assert state["audit_status"] == "EXECUTION_FAILED"
    assert state["node_trace"] == [
        "market_intelligence",
        "portfolio_allocation",
        "risk_management",
        "compliance",
        "execution",
        "rejection_audit",
    ]
    audits = db.get_workflow_audits(run_id="RUN-EXEC-FAIL", client_id=client.client_id)
    assert len(audits) == 1
    assert audits[0].execution_status == "EXECUTION_FAILED"
    assert audits[0].executed_trade_ids == []
    assert db.get_cash_balance(client.client_id) == pytest.approx(client.initial_capital)


def test_langgraph_end_to_end_multi_client_rebalance_and_audit_immutability(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    cons = next(c for c in clients if c.risk_tolerance == RiskTolerance.CONSERVATIVE)
    mod = next(c for c in clients if c.risk_tolerance == RiskTolerance.MODERATE)
    agg = next(c for c in clients if c.risk_tolerance == RiskTolerance.AGGRESSIVE)
    selected = [cons, mod, agg]

    orch = PortfolioOrchestrator(db)
    d1 = sim_dates[10]
    d2 = sim_dates[52]  # Later rebalance date -> triggers SELL & BUY adjustments

    for c in selected:
        s1 = orch.run_client_cycle(
            run_id="RUN-E2E",
            rebalance_id="REB-01",
            client=c,
            as_of_date=d1,
            market_df=market_df,
        )
        assert s1["audit_status"] == "EXECUTED"
        assert s1["node_trace"] == [
            "market_intelligence",
            "portfolio_allocation",
            "risk_management",
            "compliance",
            "execution",
            "success_audit",
        ]
        assert s1["compliance_decision"].approved is True

        s2 = orch.run_client_cycle(
            run_id="RUN-E2E",
            rebalance_id="REB-02",
            client=c,
            as_of_date=d2,
            market_df=market_df,
        )
        assert s2["audit_status"] in {"EXECUTED", "NO_TRADES"}

        # Verify post-rebalance invariants
        prices_2 = get_prices_on_date(market_df, d2)
        p_state = db.get_portfolio_state(c.client_id, d2, prices_2)
        weights = p_state.weights()
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
        assert p_state.cash_balance >= 0.0
        assert weights["CASH"] >= c.min_cash_reserve - 1e-3

        for sym, w in weights.items():
            if sym != "CASH":
                assert sym in c.permitted_assets
                assert sym not in c.restricted_assets
                assert w <= c.max_asset_exposure + 1e-3

        risky_w = sum(
            w
            for sym, w in weights.items()
            if sym != "CASH" and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
        )
        assert risky_w <= c.max_risky_exposure + 1e-3

    # Verify audit records exist and workflow_audit_logs is immutable
    audits = db.get_workflow_audits(run_id="RUN-E2E")
    assert len(audits) == 6
    with pytest.raises(sqlite3.DatabaseError, match="cannot be updated"):
        with db.connection() as conn:
            conn.execute(
                "UPDATE workflow_audit_logs SET execution_status = 'TAMPERED' WHERE audit_id = ?",
                (audits[0].audit_id,),
            )
    with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
        with db.connection() as conn:
            conn.execute(
                "DELETE FROM workflow_audit_logs WHERE audit_id = ?",
                (audits[0].audit_id,),
            )


def test_compliance_requires_valid_risk_assessment(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[10]
    prices = get_prices_on_date(market_df, as_of)
    client = clients[0]
    other_client = clients[1]
    portfolio = db.get_portfolio_state(client.client_id, as_of, prices)
    insight = MarketIntelligenceAgent("volatility_regime").analyze(market_df, as_of)
    proposal = PortfolioAllocationAgent().propose(
        run_id="RUN-RISK-REQ",
        rebalance_id="REB-1",
        client=client,
        market_insight=insight,
        current_portfolio=portfolio,
    )
    cmp_agent = ComplianceAgent()

    # 1. Missing risk assessment must reject and never issue a token
    dec_missing = cmp_agent.evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=None,
    )
    assert dec_missing.approved is False
    assert dec_missing.status == ComplianceStatus.REJECTED
    assert dec_missing.approval_token is None
    assert "ERR_MISSING_RISK_ASSESSMENT" in dec_missing.reason_codes

    # 2. Rejected risk assessment must reject and never issue a token
    rejected_risk = _approved_risk(client, as_of).model_copy(
        update={"approved": False, "breaches": ["MAX_DRAWDOWN_BREACH"]}
    )
    dec_rej_risk = cmp_agent.evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=rejected_risk,
    )
    assert dec_rej_risk.approved is False
    assert dec_rej_risk.approval_token is None
    assert "ERR_RISK_NOT_APPROVED" in dec_rej_risk.reason_codes

    # 3. Mismatched client_id on risk assessment must reject
    wrong_client_risk = _approved_risk(other_client, as_of)
    dec_wrong_client = cmp_agent.evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=wrong_client_risk,
    )
    assert dec_wrong_client.approved is False
    assert dec_wrong_client.approval_token is None
    assert "ERR_RISK_METADATA_MISMATCH" in dec_wrong_client.reason_codes

    # 4. Mismatched evaluation date on risk assessment must reject
    wrong_date_risk = _approved_risk(client, sim_dates[9])
    dec_wrong_date = cmp_agent.evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=wrong_date_risk,
    )
    assert dec_wrong_date.approved is False
    assert dec_wrong_date.approval_token is None
    assert "ERR_RISK_METADATA_MISMATCH" in dec_wrong_date.reason_codes

    # 5. Valid approved risk assessment matching client & date succeeds with fingerprints
    valid_risk = RiskManagementAgent().evaluate(
        client=client,
        proposal=proposal,
        market_df=market_df,
        as_of_date=as_of,
    )
    assert valid_risk.approved is True
    dec_ok = cmp_agent.evaluate(
        client=client,
        proposal=proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=valid_risk,
    )
    assert dec_ok.approved is True
    assert dec_ok.status == ComplianceStatus.APPROVED
    assert dec_ok.approval_token is not None
    assert dec_ok.proposal_fingerprint == compute_proposal_fingerprint(proposal)
    assert dec_ok.trade_fingerprints == {
        t.trade_id: compute_trade_fingerprint(t) for t in proposal.proposed_trades
    }


def test_proposal_fingerprint_blocks_tampering_and_permits_unchanged(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[15]
    prices = get_prices_on_date(market_df, as_of)
    cons = next(c for c in clients if c.risk_tolerance == RiskTolerance.CONSERVATIVE)
    initial_cash = db.get_cash_balance(cons.client_id)
    portfolio = db.get_portfolio_state(cons.client_id, as_of, prices)

    # Build a 2-trade proposal approved by both RiskManagementAgent and ComplianceAgent
    t1 = _make_buy("T-FP-1", "RUN-FP", cons.client_id, as_of, "SHY", 25.0, prices["SHY"])
    t2 = _make_buy("T-FP-2", "RUN-FP", cons.client_id, as_of, "IEF", 15.0, prices["IEF"])
    w_shy = round((25.0 * prices["SHY"]) / cons.initial_capital, 4)
    w_ief = round((15.0 * prices["IEF"]) / cons.initial_capital, 4)
    w_cash = round(1.0 - w_shy - w_ief, 4)
    approved_proposal = AllocationProposal(
        run_id="RUN-FP",
        rebalance_id="REB-FP",
        client_id=cons.client_id,
        as_of_date=as_of,
        target_weights={"SHY": w_shy, "IEF": w_ief, "CASH": w_cash},
        proposed_trades=[t1, t2],
    )

    risk_eval = RiskManagementAgent().evaluate(
        client=cons,
        proposal=approved_proposal,
        market_df=market_df,
        as_of_date=as_of,
    )
    assert risk_eval.approved is True

    comp = ComplianceAgent().evaluate(
        client=cons,
        proposal=approved_proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=risk_eval,
    )
    assert comp.approved is True
    assert comp.approval_token is not None
    assert comp.proposal_fingerprint is not None

    exec_agent = ExecutionAgent()

    # 1. Altered trade quantity rejected
    tampered_qty_t1 = _make_buy(
        t1.trade_id, "RUN-FP", cons.client_id, as_of, t1.symbol, t1.quantity + 5.0, t1.unit_price
    )
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"proposed_trades": [tampered_qty_t1, t2]}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 2. Altered trade price rejected
    tampered_price_t1 = _make_buy(
        t1.trade_id, "RUN-FP", cons.client_id, as_of, t1.symbol, t1.quantity, round(t1.unit_price + 1.0, 4)
    )
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"proposed_trades": [tampered_price_t1, t2]}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 3. Altered trade side rejected
    tampered_side_t1 = t1.model_copy(update={"side": TradeSide.SELL})
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"proposed_trades": [tampered_side_t1, t2]}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 4. Altered target weights rejected even when trades are unchanged
    tampered_weights = {"SHY": round(w_shy + 0.02, 4), "IEF": w_ief, "CASH": round(w_cash - 0.02, 4)}
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"target_weights": tampered_weights}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 5. Omitted approved trade rejected
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"proposed_trades": [t1]}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 6. Extra unauthorized trade appended rejected
    t_extra = _make_buy("T-FP-EXTRA", "RUN-FP", cons.client_id, as_of, "SHY", 5.0, prices["SHY"])
    with pytest.raises(ExecutionRejectedError, match="proposal_fingerprint mismatch"):
        exec_agent.execute(
            db=db,
            client=cons,
            proposal=approved_proposal.model_copy(update={"proposed_trades": [t1, t2, t_extra]}),
            compliance_decision=comp,
            as_of_date=as_of,
            prices=prices,
        )

    # 7. Direct DB execution rejects single-trade bypass on fingerprint-bound log and
    #    rejects tampered trade/proposal contents inside batch transactions
    altered_exec_t1 = tampered_qty_t1.model_copy(
        update={"status": TradeStatus.EXECUTED, "compliance_token": comp.approval_token}
    )
    altered_cash = initial_cash + altered_exec_t1.cash_impact
    with pytest.raises(ValueError, match="execute_trades_batch_atomically"):
        db.execute_trade_atomically(
            order=altered_exec_t1,
            new_cash_balance=altered_cash,
            new_holding_quantity=altered_exec_t1.quantity,
            new_avg_cost_basis=altered_exec_t1.unit_price,
            expected_as_of_date=as_of,
        )

    exec_t1 = t1.model_copy(
        update={"status": TradeStatus.EXECUTED, "compliance_token": comp.approval_token}
    )
    exec_t2 = t2.model_copy(
        update={"status": TradeStatus.EXECUTED, "compliance_token": comp.approval_token}
    )
    with pytest.raises(ValueError, match="trade fingerprint"):
        db.execute_trades_batch_atomically(
            execution_items=[
                (altered_exec_t1, altered_cash, altered_exec_t1.quantity, altered_exec_t1.unit_price),
                (
                    exec_t2,
                    altered_cash + exec_t2.cash_impact,
                    exec_t2.quantity,
                    exec_t2.unit_price,
                ),
            ],
            expected_as_of_date=as_of,
            proposal=approved_proposal,
        )
    with pytest.raises(ValueError, match="proposal_fingerprint mismatch"):
        db.execute_trades_batch_atomically(
            execution_items=[
                (exec_t1, initial_cash + exec_t1.cash_impact, exec_t1.quantity, exec_t1.unit_price),
                (
                    exec_t2,
                    initial_cash + exec_t1.cash_impact + exec_t2.cash_impact,
                    exec_t2.quantity,
                    exec_t2.unit_price,
                ),
            ],
            expected_as_of_date=as_of,
            proposal=approved_proposal.model_copy(update={"target_weights": tampered_weights}),
        )

    # Zero mutations from any tampered attempt
    assert db.get_cash_balance(cons.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(cons.client_id) == {}

    # 8. Unchanged approved proposal with fresh trade IDs succeeds cleanly
    clean_t1 = _make_buy("T-FP-OK-1", "RUN-FP-OK", cons.client_id, as_of, "SHY", 25.0, prices["SHY"])
    clean_t2 = _make_buy("T-FP-OK-2", "RUN-FP-OK", cons.client_id, as_of, "IEF", 15.0, prices["IEF"])
    clean_proposal = AllocationProposal(
        run_id="RUN-FP-OK",
        rebalance_id="REB-FP-OK",
        client_id=cons.client_id,
        as_of_date=as_of,
        target_weights={"SHY": w_shy, "IEF": w_ief, "CASH": w_cash},
        proposed_trades=[clean_t1, clean_t2],
    )
    clean_risk = RiskManagementAgent().evaluate(
        client=cons,
        proposal=clean_proposal,
        market_df=market_df,
        as_of_date=as_of,
    )
    assert clean_risk.approved is True
    clean_comp = ComplianceAgent().evaluate(
        client=cons,
        proposal=clean_proposal,
        current_portfolio=portfolio,
        db=db,
        as_of_date=as_of,
        risk_assessment=clean_risk,
    )
    assert clean_comp.approved is True

    res = exec_agent.execute(
        db=db,
        client=cons,
        proposal=clean_proposal,
        compliance_decision=clean_comp,
        as_of_date=as_of,
        prices=prices,
    )
    assert res.status == "EXECUTED"
    assert len(res.executed_trades) == 2
    assert set(db.get_holdings(cons.client_id).keys()) == {"SHY", "IEF"}


def test_langgraph_catches_market_intelligence_and_compliance_exceptions(tmp_path):
    db, clients, market_df, sim_dates = _setup_env(tmp_path)
    as_of = sim_dates[25]
    c1 = next(c for c in clients if c.client_id == "AEGIS-001")
    initial_cash = db.get_cash_balance(c1.client_id)

    # 1. Unexpected exception in MarketIntelligenceAgent
    class BrokenMarketAgent(MarketIntelligenceAgent):
        def analyze(self, market_df, as_of_date):
            raise RuntimeError("Simulated market data corruption")

    orch_mi = PortfolioOrchestrator(db, market_agent=BrokenMarketAgent("volatility_regime"))
    state_mi = orch_mi.run_client_cycle(
        run_id="RUN-FAIL-MI",
        rebalance_id="REB-1",
        client=c1,
        as_of_date=as_of,
        market_df=market_df,
    )
    assert state_mi["audit_status"] == "FAILED_MARKET_INTELLIGENCE"
    assert state_mi["node_trace"] == ["market_intelligence", "rejection_audit"]
    assert "execution" not in state_mi["node_trace"]
    assert "Simulated market data corruption" in (state_mi["error_message"] or "")
    assert any("Simulated market data corruption" in r for r in state_mi["rejection_reasons"])

    mi_audits = db.get_workflow_audits(run_id="RUN-FAIL-MI", client_id=c1.client_id)
    assert len(mi_audits) == 1
    assert mi_audits[0].execution_status == "FAILED_MARKET_INTELLIGENCE"
    assert db.get_cash_balance(c1.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(c1.client_id) == {}

    # 2. Unexpected exception in ComplianceAgent
    class BrokenComplianceAgent(ComplianceAgent):
        def evaluate(self, **kwargs):
            raise RuntimeError("Simulated compliance service outage")

    orch_cmp = PortfolioOrchestrator(db, compliance_agent=BrokenComplianceAgent())
    state_cmp = orch_cmp.run_client_cycle(
        run_id="RUN-FAIL-CMP",
        rebalance_id="REB-1",
        client=c1,
        as_of_date=as_of,
        market_df=market_df,
    )
    assert state_cmp["audit_status"] == "FAILED_COMPLIANCE"
    assert state_cmp["node_trace"] == [
        "market_intelligence",
        "portfolio_allocation",
        "risk_management",
        "compliance",
        "rejection_audit",
    ]
    assert "execution" not in state_cmp["node_trace"]
    assert "Simulated compliance service outage" in (state_cmp["error_message"] or "")
    assert any("Simulated compliance service outage" in r for r in state_cmp["rejection_reasons"])

    cmp_audits = db.get_workflow_audits(run_id="RUN-FAIL-CMP", client_id=c1.client_id)
    assert len(cmp_audits) == 1
    assert cmp_audits[0].execution_status == "FAILED_COMPLIANCE"
    assert db.get_cash_balance(c1.client_id) == pytest.approx(initial_cash)
    assert db.get_holdings(c1.client_id) == {}
