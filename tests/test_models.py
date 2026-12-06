"""Unit tests for AEGIS Pydantic domain models."""

from datetime import date
import pytest
from pydantic import ValidationError

from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    ComplianceDecision,
    ComplianceStatus,
    MarketInsight,
    MarketRegime,
    PortfolioSnapshot,
    PortfolioState,
    RiskAssessment,
    RiskTolerance,
    TradeOrder,
    TradeSide,
)


def _valid_client_kwargs() -> dict:
    return {
        "client_id": "AEGIS-TEST-001",
        "full_name": "Test Client",
        "risk_tolerance": RiskTolerance.MODERATE,
        "investment_objective": "Balanced Growth",
        "initial_capital": 100_000.0,
        "permitted_assets": ["shy", "ief", "spy", "cash"],
        "restricted_assets": ["btc_proxy"],
        "max_asset_exposure": 0.25,
        "max_risky_exposure": 0.65,
        "min_cash_reserve": 0.05,
        "max_annualized_volatility": 0.16,
        "max_drawdown_limit": -0.15,
    }


def test_client_profile_normalizes_symbols():
    client = ClientProfile(**_valid_client_kwargs())
    assert client.permitted_assets == ["SHY", "IEF", "SPY", "CASH"]
    assert client.restricted_assets == ["BTC_PROXY"]


def test_client_profile_requires_cash_in_permitted():
    kwargs = _valid_client_kwargs()
    kwargs["permitted_assets"] = ["SHY", "SPY"]
    with pytest.raises(ValidationError, match="CASH must always be included"):
        ClientProfile(**kwargs)


def test_client_profile_forbids_overlap_between_permitted_and_restricted():
    kwargs = _valid_client_kwargs()
    kwargs["restricted_assets"] = ["SPY"]
    with pytest.raises(ValidationError, match="both permitted and restricted"):
        ClientProfile(**kwargs)


def test_client_profile_forbids_infeasible_cash_and_exposure_sum():
    kwargs = _valid_client_kwargs()
    kwargs["min_cash_reserve"] = 0.60
    kwargs["max_asset_exposure"] = 0.50
    with pytest.raises(ValidationError, match="cannot exceed 100%"):
        ClientProfile(**kwargs)


def test_portfolio_state_weights_include_cash_and_sum_to_one():
    state = PortfolioState(
        client_id="AEGIS-001",
        as_of_date=date(2025, 1, 15),
        cash_balance=20_000.0,
        holdings={"SPY": 100.0, "IEF": 300.0},
        prices={"SPY": 500.0, "IEF": 100.0},
    )
    assert state.holdings_value() == pytest.approx(80_000.0)
    assert state.total_nav() == pytest.approx(100_000.0)
    weights = state.weights()
    assert weights["SPY"] == pytest.approx(0.50)
    assert weights["IEF"] == pytest.approx(0.30)
    assert weights["CASH"] == pytest.approx(0.20)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_portfolio_state_rejects_negative_holding_or_cash_in_holdings():
    with pytest.raises(ValidationError):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"SPY": -5.0},
            prices={"SPY": 500.0},
        )
    with pytest.raises(ValidationError, match="CASH cannot be used"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"CASH": 100.0},
            prices={"SPY": 500.0},
        )


def test_trade_order_cash_impact_and_cash_rejection():
    buy = TradeOrder(
        trade_id="T-001",
        run_id="RUN-1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
    )
    assert buy.cash_impact == pytest.approx(-5_005.0)

    sell = TradeOrder(
        trade_id="T-002",
        run_id="RUN-1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
    )
    assert sell.cash_impact == pytest.approx(4_995.0)

    with pytest.raises(ValidationError, match="CASH cannot be used"):
        TradeOrder(
            trade_id="T-003",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="CASH",
            side=TradeSide.BUY,
            quantity=100.0,
            unit_price=1.0,
            notional=100.0,
        )


def test_allocation_proposal_requires_weights_sum_to_one_with_cash():
    proposal = AllocationProposal(
        run_id="RUN-1",
        rebalance_id="REB-1",
        client_id="AEGIS-001",
        as_of_date=date(2025, 1, 15),
        target_weights={"SPY": 0.40, "IEF": 0.45, "CASH": 0.15},
    )
    assert sum(proposal.target_weights.values()) == pytest.approx(1.0)

    with pytest.raises(ValidationError, match="must sum to 1.0"):
        AllocationProposal(
            run_id="RUN-1",
            rebalance_id="REB-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            target_weights={"SPY": 0.40, "IEF": 0.40, "CASH": 0.10},
        )


def test_compliance_decision_token_invariant():
    ok = ComplianceDecision(
        log_id="LOG-1",
        run_id="RUN-1",
        client_id="AEGIS-001",
        as_of_date=date(2025, 1, 15),
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="TOK-123",
    )
    assert ok.approved is True

    with pytest.raises(ValidationError, match="must carry an approval_token"):
        ComplianceDecision(
            log_id="LOG-2",
            run_id="RUN-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            status=ComplianceStatus.APPROVED,
            approved=True,
            approval_token=None,
        )

    with pytest.raises(ValidationError, match="must not issue an approval_token"):
        ComplianceDecision(
            log_id="LOG-3",
            run_id="RUN-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            status=ComplianceStatus.REJECTED,
            approved=False,
            approval_token="TOK-BAD",
        )


def test_client_profile_rejects_unknown_asset_symbols():
    kwargs_perm = _valid_client_kwargs()
    kwargs_perm["permitted_assets"] = ["SHY", "FAKE_ETF", "CASH"]
    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        ClientProfile(**kwargs_perm)

    kwargs_rest = _valid_client_kwargs()
    kwargs_rest["restricted_assets"] = ["UNKNOWN_XYZ"]
    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        ClientProfile(**kwargs_rest)


def test_client_profile_rejects_unsuitable_assets_for_risk_tolerance():
    cons_kwargs = _valid_client_kwargs()
    cons_kwargs["risk_tolerance"] = RiskTolerance.CONSERVATIVE
    cons_kwargs["max_risky_exposure"] = 0.35
    cons_kwargs["max_annualized_volatility"] = 0.10
    cons_kwargs["max_drawdown_limit"] = -0.08
    cons_kwargs["permitted_assets"] = ["SHY", "QQQ", "CASH"]
    with pytest.raises(ValidationError, match="not suitable for risk tolerance"):
        ClientProfile(**cons_kwargs)

    mod_kwargs = _valid_client_kwargs()
    mod_kwargs["permitted_assets"] = ["SHY", "SPY", "BTC_PROXY", "CASH"]
    mod_kwargs["restricted_assets"] = []
    with pytest.raises(ValidationError, match="not suitable for risk tolerance"):
        ClientProfile(**mod_kwargs)

    # Explicitly listing a known high-risk asset in restricted_assets is allowed
    cons_kwargs["permitted_assets"] = ["SHY", "SPY", "CASH"]
    cons_kwargs["restricted_assets"] = ["BTC_PROXY"]
    valid_cons = ClientProfile(**cons_kwargs)
    assert "BTC_PROXY" in valid_cons.restricted_assets


def test_trade_order_notional_consistency_and_finite_validation():
    # Penny-rounded notional within $0.01 tolerance passes
    rounded = TradeOrder(
        trade_id="T-ROUND",
        run_id="RUN-1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.1234,
        unit_price=500.25,
        notional=5064.23,
    )
    assert rounded.notional == pytest.approx(5064.23)

    # Mismatched notional fails validation
    with pytest.raises(ValidationError, match="Inconsistent trade notional"):
        TradeOrder(
            trade_id="T-MISMATCH",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=10.0,
            unit_price=500.0,
            notional=5005.0,
        )

    # Non-finite values (inf and nan) fail validation
    with pytest.raises(ValidationError, match="must be finite"):
        TradeOrder(
            trade_id="T-INF",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=float("inf"),
            unit_price=500.0,
            notional=5000.0,
        )

    with pytest.raises(ValidationError, match="must be finite"):
        TradeOrder(
            trade_id="T-NAN",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=float("nan"),
            unit_price=500.0,
            notional=5000.0,
        )

    with pytest.raises(ValidationError, match="must be finite"):
        TradeOrder(
            trade_id="T-NEG-INF",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=10.0,
            unit_price=500.0,
            notional=5000.0,
            fee_usd=float("-inf"),
        )


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_finite_number_validation_across_all_domain_models(bad_num):
    # ClientProfile
    client_kwargs = _valid_client_kwargs()
    client_kwargs["initial_capital"] = bad_num
    with pytest.raises(ValidationError, match="must be finite"):
        ClientProfile(**client_kwargs)

    # PortfolioState (cash, holding quantity, price)
    with pytest.raises(ValidationError, match="must be finite"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=bad_num,
            holdings={"SPY": 10.0},
            prices={"SPY": 500.0},
        )
    with pytest.raises(ValidationError, match="must be finite"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"SPY": bad_num},
            prices={"SPY": 500.0},
        )
    with pytest.raises(ValidationError, match="must be finite"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"SPY": 10.0},
            prices={"SPY": bad_num},
        )

    # AllocationProposal weights
    with pytest.raises(ValidationError, match="must be finite"):
        AllocationProposal(
            run_id="RUN-1",
            rebalance_id="REB-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            target_weights={"SPY": bad_num, "CASH": 0.5},
        )

    # MarketInsight metrics and regime probabilities
    with pytest.raises(ValidationError, match="must be finite"):
        MarketInsight(
            as_of_date=date(2025, 1, 15),
            regime_id=MarketRegime.NORMAL,
            regime_label="Normal",
            regime_probabilities={"0": 0.2, "1": 0.6, "2": 0.1, "3": 0.1},
            confidence=0.6,
            market_volatility_20d=bad_num,
            market_trend_20d=0.01,
            market_drawdown_60d=-0.02,
            detector_method="volatility_regime",
        )
    with pytest.raises(ValidationError, match="must be finite"):
        MarketInsight(
            as_of_date=date(2025, 1, 15),
            regime_id=MarketRegime.NORMAL,
            regime_label="Normal",
            regime_probabilities={"0": bad_num, "1": 0.6, "2": 0.2, "3": 0.2},
            confidence=0.6,
            market_volatility_20d=0.12,
            market_trend_20d=0.01,
            market_drawdown_60d=-0.02,
            detector_method="volatility_regime",
        )

    # RiskAssessment
    with pytest.raises(ValidationError, match="must be finite"):
        RiskAssessment(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            approved=True,
            post_trade_max_single_weight=0.25,
            post_trade_risky_exposure=0.50,
            post_trade_cash_weight=0.10,
            concentration_hhi=0.20,
            estimated_portfolio_vol=bad_num,
            current_drawdown=-0.03,
        )

    # PortfolioSnapshot
    with pytest.raises(ValidationError, match="must be finite"):
        PortfolioSnapshot(
            run_id="RUN-1",
            client_id="AEGIS-001",
            snapshot_date=date(2025, 1, 15),
            cash_balance=50_000.0,
            holdings_value=50_000.0,
            total_nav=bad_num,
            weights={"SPY": 0.5, "CASH": 0.5},
        )


def test_market_insight_and_allocation_bounds():
    with pytest.raises(ValidationError, match="in \\[0, 1\\]"):
        MarketInsight(
            as_of_date=date(2025, 1, 15),
            regime_id=MarketRegime.NORMAL,
            regime_label="Normal",
            regime_probabilities={"0": -0.1, "1": 0.9, "2": 0.1, "3": 0.1},
            confidence=0.9,
            market_volatility_20d=0.12,
            market_trend_20d=0.01,
            market_drawdown_60d=-0.02,
            detector_method="volatility_regime",
        )

    with pytest.raises(ValidationError, match="must sum to 1.0"):
        MarketInsight(
            as_of_date=date(2025, 1, 15),
            regime_id=MarketRegime.NORMAL,
            regime_label="Normal",
            regime_probabilities={"0": 0.2, "1": 0.2, "2": 0.2, "3": 0.2},
            confidence=0.2,
            market_volatility_20d=0.12,
            market_trend_20d=0.01,
            market_drawdown_60d=-0.02,
            detector_method="volatility_regime",
        )

    with pytest.raises(ValidationError, match="in \\[0, 1\\]"):
        AllocationProposal(
            run_id="RUN-1",
            rebalance_id="REB-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            target_weights={"SPY": -0.05, "IEF": 0.55, "CASH": 0.50},
        )


def test_catalog_symbol_validation_on_trade_portfolio_and_allocation():
    # Unknown symbols rejected in TradeOrder, PortfolioState, AllocationProposal
    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        TradeOrder(
            trade_id="T-BAD-SYM",
            run_id="RUN-1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 15),
            symbol="FAKE_TICKER",
            side=TradeSide.BUY,
            quantity=10.0,
            unit_price=100.0,
            notional=1000.0,
        )

    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"FAKE_TICKER": 5.0},
            prices={"SPY": 500.0},
        )

    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        PortfolioState(
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            cash_balance=10_000.0,
            holdings={"SPY": 5.0},
            prices={"FAKE_TICKER": 500.0},
        )

    with pytest.raises(ValidationError, match="Unknown asset symbol"):
        AllocationProposal(
            run_id="RUN-1",
            rebalance_id="REB-1",
            client_id="AEGIS-001",
            as_of_date=date(2025, 1, 15),
            target_weights={"FAKE_TICKER": 0.50, "CASH": 0.50},
        )

    # Valid catalog asset (e.g. BTC_PROXY) is accepted by domain objects; client suitability
    # is enforced in ClientProfile/Compliance rather than blocking valid catalog orders.
    btc_order = TradeOrder(
        trade_id="T-BTC-OK",
        run_id="RUN-1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="btc_proxy",
        side=TradeSide.BUY,
        quantity=1.0,
        unit_price=100.0,
        notional=100.0,
    )
    assert btc_order.symbol == "BTC_PROXY"
