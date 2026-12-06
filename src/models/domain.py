"""Strict Pydantic domain models for AEGIS portfolio management."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timezone
from typing import Annotated, Optional

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from src.models.assets import (
    REGIME_LABELS,
    Asset,
    AssetClass,
    AssetRiskTier,
    ComplianceStatus,
    MarketRegime,
    RiskTolerance,
    TradeSide,
    TradeStatus,
)
from src.models.catalog import ASSET_CATALOG


def _ensure_finite_input(value: object) -> object:
    """Reject NaN and +/-Infinity on numeric inputs before range checks."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid finite numeric value.")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"Numeric field must be finite, got {value}.")
        return value
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return value
        if not math.isfinite(parsed):
            raise ValueError(f"Numeric field must be finite, got {value}.")
    return value


FiniteFloat = Annotated[float, BeforeValidator(_ensure_finite_input)]


def _validate_catalog_symbol(symbol: str, *, allow_cash: bool = True) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("Asset symbol cannot be blank.")
    if not allow_cash and cleaned == "CASH":
        raise ValueError("CASH cannot be used as a security holding or trade order.")
    if cleaned not in ASSET_CATALOG:
        raise ValueError(f"Unknown asset symbol '{cleaned}' not in ASSET_CATALOG.")
    return cleaned


class ClientProfile(BaseModel):
    """Simulated wealth-management client mandate and constraints."""

    client_id: str = Field(..., min_length=3, max_length=32)
    full_name: str = Field(..., min_length=2, max_length=120)
    risk_tolerance: RiskTolerance
    investment_objective: str = Field(..., min_length=3)
    initial_capital: FiniteFloat = Field(..., gt=0.0)
    permitted_assets: list[str] = Field(..., min_length=1)
    restricted_assets: list[str] = Field(default_factory=list)
    max_asset_exposure: FiniteFloat = Field(..., gt=0.0, le=1.0)
    max_risky_exposure: FiniteFloat = Field(..., ge=0.0, le=1.0)
    min_cash_reserve: FiniteFloat = Field(..., ge=0.0, lt=1.0)
    max_annualized_volatility: FiniteFloat = Field(..., gt=0.0, le=1.0)
    max_drawdown_limit: FiniteFloat = Field(..., lt=0.0, gt=-1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("permitted_assets", "restricted_assets")
    @classmethod
    def normalize_and_validate_known_symbols(cls, values: list[str]) -> list[str]:
        seen: list[str] = []
        unknown: list[str] = []
        for item in values:
            sym = item.strip().upper()
            if not sym:
                continue
            if sym not in ASSET_CATALOG:
                unknown.append(sym)
            if sym not in seen:
                seen.append(sym)
        if unknown:
            raise ValueError(
                f"Unknown asset symbol(s) not in ASSET_CATALOG: {sorted(set(unknown))}"
            )
        return seen

    @model_validator(mode="after")
    def validate_mandate_consistency(self) -> "ClientProfile":
        if "CASH" not in self.permitted_assets:
            raise ValueError("CASH must always be included in permitted_assets.")
        if "CASH" in self.restricted_assets:
            raise ValueError("CASH cannot be placed in restricted_assets.")
        overlap = set(self.permitted_assets) & set(self.restricted_assets)
        if overlap:
            raise ValueError(
                f"Assets cannot be both permitted and restricted: {sorted(overlap)}"
            )
        unsuitable = [
            sym
            for sym in self.permitted_assets
            if self.risk_tolerance not in ASSET_CATALOG[sym].allowed_tolerances
        ]
        if unsuitable:
            raise ValueError(
                f"Asset(s) {unsuitable} are not suitable for risk tolerance "
                f"'{self.risk_tolerance.value}'."
            )
        if self.min_cash_reserve + self.max_asset_exposure > 1.0 + 1e-9:
            raise ValueError(
                "min_cash_reserve + max_asset_exposure cannot exceed 100%."
            )
        investable_count = len([s for s in self.permitted_assets if s != "CASH"])
        if investable_count == 0:
            raise ValueError("Client must permit at least one non-cash asset.")
        return self


class PortfolioHolding(BaseModel):
    """Individual non-cash asset holding row for persistence and UI reporting."""

    client_id: str
    symbol: str
    quantity: FiniteFloat = Field(..., ge=0.0)
    avg_cost_basis: FiniteFloat = Field(default=0.0, ge=0.0)
    updated_at: Optional[datetime] = None

    @field_validator("symbol")
    @classmethod
    def validate_holding_symbol(cls, value: str) -> str:
        return _validate_catalog_symbol(value, allow_cash=False)


class PortfolioState(BaseModel):
    """Point-in-time cash and asset holdings for a single isolated client."""

    client_id: str
    as_of_date: date
    cash_balance: FiniteFloat = Field(..., ge=0.0)
    holdings: dict[str, FiniteFloat] = Field(default_factory=dict)
    prices: dict[str, FiniteFloat] = Field(default_factory=dict)

    @field_validator("holdings")
    @classmethod
    def validate_holdings(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for symbol, qty in value.items():
            sym = _validate_catalog_symbol(symbol, allow_cash=False)
            if not math.isfinite(qty):
                raise ValueError(f"Holding quantity for {sym} must be finite, got {qty}.")
            if qty < -1e-9:
                raise ValueError(f"Negative holding quantity not allowed for {sym}: {qty}")
            if qty > 1e-9:
                cleaned[sym] = float(qty)
        return cleaned

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for symbol, price in value.items():
            sym = _validate_catalog_symbol(symbol, allow_cash=True)
            if not math.isfinite(price):
                raise ValueError(f"Price for {sym} must be finite, got {price}.")
            if price <= 0.0:
                raise ValueError(f"Price for {sym} must be positive, got {price}")
            cleaned[sym] = float(price)
        cleaned["CASH"] = 1.0
        return cleaned

    def holdings_value(self) -> float:
        total = 0.0
        for sym, qty in self.holdings.items():
            if qty <= 0.0:
                continue
            if sym not in self.prices:
                raise KeyError(f"Missing market price for held symbol '{sym}'.")
            total += qty * self.prices[sym]
        return float(total)

    def total_nav(self) -> float:
        return float(self.cash_balance + self.holdings_value())

    def weights(self) -> dict[str, float]:
        """Return portfolio weights including CASH, summing to 1.0 when NAV > 0."""
        nav = self.total_nav()
        if nav <= 0.0:
            return {"CASH": 0.0}
        result: dict[str, float] = {}
        for sym, qty in self.holdings.items():
            if qty > 0.0:
                result[sym] = float((qty * self.prices[sym]) / nav)
        result["CASH"] = float(self.cash_balance / nav)
        return result


class TradeOrder(BaseModel):
    """Single simulated buy or sell order with full cost breakdown and idempotency key."""

    trade_id: str = Field(..., min_length=4)
    run_id: str = Field(..., min_length=1)
    client_id: str = Field(..., min_length=3)
    trade_date: date
    symbol: str = Field(..., min_length=1)
    side: TradeSide
    quantity: FiniteFloat = Field(..., gt=0.0)
    unit_price: FiniteFloat = Field(..., gt=0.0)
    notional: FiniteFloat = Field(..., gt=0.0)
    fee_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    slippage_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    status: TradeStatus = TradeStatus.PROPOSED
    compliance_token: Optional[str] = None
    reason: str = ""

    @field_validator("symbol")
    @classmethod
    def validate_tradable_symbol(cls, value: str) -> str:
        return _validate_catalog_symbol(value, allow_cash=False)

    @model_validator(mode="after")
    def validate_notional_consistency(self) -> "TradeOrder":
        expected_notional = self.quantity * self.unit_price
        if not math.isclose(
            self.notional, expected_notional, rel_tol=1e-6, abs_tol=0.01
        ):
            raise ValueError(
                f"Inconsistent trade notional: expected quantity * unit_price "
                f"= {expected_notional:.6f}, got {self.notional:.6f}."
            )
        return self

    @property
    def total_transaction_cost(self) -> float:
        return float(self.fee_usd + self.slippage_usd)

    @property
    def cash_impact(self) -> float:
        """Signed change to client cash balance on execution."""
        if self.side == TradeSide.BUY:
            return -(self.notional + self.total_transaction_cost)
        return self.notional - self.total_transaction_cost


class MarketInsight(BaseModel):
    """Structured output of Market Intelligence Agent (strictly causal <= as_of_date)."""

    as_of_date: date
    regime_id: MarketRegime
    regime_label: str
    regime_probabilities: dict[str, FiniteFloat]
    confidence: FiniteFloat = Field(..., ge=0.0, le=1.0)
    market_volatility_20d: FiniteFloat = Field(..., ge=0.0)
    market_trend_20d: FiniteFloat
    market_drawdown_60d: FiniteFloat = Field(..., le=0.0)
    detector_method: str
    asset_volatilities: dict[str, FiniteFloat] = Field(default_factory=dict)
    asset_momentum: dict[str, FiniteFloat] = Field(default_factory=dict)
    notes: str = ""

    @model_validator(mode="after")
    def check_probabilities_and_metrics(self) -> "MarketInsight":
        if not self.regime_probabilities:
            raise ValueError("regime_probabilities cannot be empty.")
        for label, prob in self.regime_probabilities.items():
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise ValueError(
                    f"Regime probability for '{label}' must be finite and in [0, 1], got {prob}."
                )
        total = sum(self.regime_probabilities.values())
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"Regime probabilities must sum to 1.0, got {total:.6f}")

        for sym, vol in self.asset_volatilities.items():
            if not math.isfinite(vol) or vol < 0.0:
                raise ValueError(
                    f"Asset volatility for '{sym}' must be finite and >= 0, got {vol}."
                )
        for sym, mom in self.asset_momentum.items():
            if not math.isfinite(mom):
                raise ValueError(
                    f"Asset momentum for '{sym}' must be finite, got {mom}."
                )
        return self


class AllocationProposal(BaseModel):
    """Output of Portfolio Allocation Agent before Risk and Compliance gates."""

    run_id: str
    rebalance_id: str
    client_id: str
    as_of_date: date
    target_weights: dict[str, FiniteFloat]
    proposed_trades: list[TradeOrder] = Field(default_factory=list)
    rationale: str = ""

    @model_validator(mode="after")
    def validate_target_weights(self) -> "AllocationProposal":
        normalized: dict[str, float] = {}
        for raw_sym, w in self.target_weights.items():
            sym = _validate_catalog_symbol(raw_sym, allow_cash=True)
            if not math.isfinite(w) or w < 0.0 or w > 1.0:
                raise ValueError(
                    f"Invalid target weight for {sym}: must be finite and in [0, 1], got {w}."
                )
            normalized[sym] = float(w)
        self.target_weights = normalized

        if "CASH" not in self.target_weights:
            raise ValueError("target_weights must explicitly include 'CASH'.")
        total = sum(self.target_weights.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"target_weights must sum to 1.0 (100%), got {total:.6f}")
        return self


class RiskAssessment(BaseModel):
    """Output of Risk Management Agent."""

    client_id: str
    as_of_date: date
    approved: bool
    requires_adjustment: bool = False
    recommended_action: str = "APPROVE"
    post_trade_max_single_weight: FiniteFloat = Field(..., ge=0.0, le=1.0)
    post_trade_risky_exposure: FiniteFloat = Field(..., ge=0.0, le=1.0)
    post_trade_cash_weight: FiniteFloat = Field(..., ge=0.0, le=1.0)
    concentration_hhi: FiniteFloat = Field(..., ge=0.0, le=1.0)
    estimated_portfolio_vol: FiniteFloat = Field(..., ge=0.0)
    current_drawdown: FiniteFloat = Field(..., le=0.0)
    risk_contributions: dict[str, FiniteFloat] = Field(default_factory=dict)
    breaches: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ComplianceDecision(BaseModel):
    """Auditable deterministic decision from the Compliance Agent."""

    log_id: str
    run_id: str
    client_id: str
    as_of_date: date
    status: ComplianceStatus
    approved: bool
    approval_token: Optional[str] = None
    proposal_fingerprint: Optional[str] = None
    trade_fingerprints: dict[str, str] = Field(default_factory=dict)
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    details: str = ""
    proposed_trade_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_token_consistency(self) -> "ComplianceDecision":
        if self.approved:
            if self.status != ComplianceStatus.APPROVED:
                raise ValueError("Approved compliance decision must have status APPROVED.")
            if not self.approval_token:
                raise ValueError("Approved compliance decision must carry an approval_token.")
        else:
            if self.status != ComplianceStatus.REJECTED:
                raise ValueError("Rejected compliance decision must have status REJECTED.")
            if self.approval_token is not None:
                raise ValueError("Rejected compliance decision must not issue an approval_token.")
        return self


class PortfolioSnapshot(BaseModel):
    """Daily or periodic portfolio valuation record."""

    run_id: str
    client_id: str
    snapshot_date: date
    cash_balance: FiniteFloat = Field(..., ge=0.0)
    holdings_value: FiniteFloat = Field(..., ge=0.0)
    total_nav: FiniteFloat = Field(..., ge=0.0)
    daily_return: FiniteFloat = 0.0
    cumulative_return: FiniteFloat = 0.0
    drawdown: FiniteFloat = Field(default=0.0, le=0.0)
    rolling_volatility: FiniteFloat = Field(default=0.0, ge=0.0)
    regime_id: int = Field(default=1, ge=0, le=3)
    regime_label: str = ""
    weights: dict[str, FiniteFloat] = Field(default_factory=dict)

    @field_validator("weights")
    @classmethod
    def validate_snapshot_weights(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for raw_sym, w in value.items():
            sym = _validate_catalog_symbol(raw_sym, allow_cash=True)
            if not math.isfinite(w) or w < 0.0 or w > 1.0:
                raise ValueError(
                    f"Snapshot weight for {sym} must be finite and in [0, 1], got {w}."
                )
            cleaned[sym] = float(w)
        return cleaned


class SimulationRun(BaseModel):
    """Metadata and aggregate status of a simulation run."""

    run_id: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    start_date: date
    end_date: date
    num_clients: int = Field(..., ge=1)
    detector_method: str = "volatility_regime"
    status: str = "RUNNING"
    compliance_breaches: int = Field(default=0, ge=0)
    total_trades_executed: int = Field(default=0, ge=0)
    total_trades_rejected: int = Field(default=0, ge=0)
    notes: str = ""


class ExecutionResult(BaseModel):
    """Structured output of ExecutionAgent after atomic batch processing."""

    run_id: str
    client_id: str
    as_of_date: date
    status: str  # EXECUTED | NO_TRADES | REJECTED
    compliance_token: Optional[str] = None
    executed_trades: list[TradeOrder] = Field(default_factory=list)
    rejected_trades: list[TradeOrder] = Field(default_factory=list)
    updated_portfolio: Optional[PortfolioState] = None
    total_fees_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    total_slippage_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    error_message: str = ""


class WorkflowAuditRecord(BaseModel):
    """Immutable audit record of a single client portfolio LangGraph workflow run."""

    audit_id: str
    run_id: str
    rebalance_id: str
    client_id: str
    as_of_date: date
    execution_status: str  # EXECUTED | NO_TRADES | REJECTED_RISK | REJECTED_COMPLIANCE | EXECUTION_FAILED
    risk_approved: Optional[bool] = None
    compliance_approved: Optional[bool] = None
    compliance_token: Optional[str] = None
    rejection_reasons: list[str] = Field(default_factory=list)
    proposed_trade_ids: list[str] = Field(default_factory=list)
    executed_trade_ids: list[str] = Field(default_factory=list)
    agent_decisions: dict[str, object] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _canonical_trade_payload(order: TradeOrder) -> dict[str, str]:
    """Build deterministic canonical dictionary representing an order's immutable financial terms."""
    return {
        "client_id": order.client_id,
        "fee_usd": f"{float(order.fee_usd):.4f}",
        "notional": f"{float(order.notional):.4f}",
        "quantity": f"{float(order.quantity):.6f}",
        "run_id": order.run_id,
        "side": order.side.value,
        "slippage_usd": f"{float(order.slippage_usd):.4f}",
        "symbol": order.symbol,
        "trade_date": order.trade_date.isoformat(),
        "trade_id": order.trade_id,
        "unit_price": f"{float(order.unit_price):.6f}",
    }


def compute_trade_fingerprint(order: TradeOrder) -> str:
    """Compute canonical SHA-256 digest of a single TradeOrder's financial terms."""
    serialized = json.dumps(_canonical_trade_payload(order), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def compute_proposal_fingerprint(proposal: AllocationProposal) -> str:
    """Compute canonical SHA-256 fingerprint binding target weights and all proposed trades."""
    canonical_weights = {
        sym: f"{float(proposal.target_weights[sym]):.8f}"
        for sym in sorted(proposal.target_weights.keys())
    }
    ordered_trades = sorted(
        proposal.proposed_trades,
        key=lambda t: (t.trade_id, t.symbol, t.side.value),
    )
    payload = {
        "as_of_date": proposal.as_of_date.isoformat(),
        "client_id": proposal.client_id,
        "proposed_trades": [_canonical_trade_payload(t) for t in ordered_trades],
        "rebalance_id": proposal.rebalance_id,
        "run_id": proposal.run_id,
        "target_weights": canonical_weights,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


__all__ = [
    "AllocationProposal",
    "Asset",
    "AssetClass",
    "AssetRiskTier",
    "ClientProfile",
    "ComplianceDecision",
    "ComplianceStatus",
    "ExecutionResult",
    "FiniteFloat",
    "MarketInsight",
    "MarketRegime",
    "PortfolioHolding",
    "PortfolioSnapshot",
    "PortfolioState",
    "REGIME_LABELS",
    "RiskAssessment",
    "RiskTolerance",
    "SimulationRun",
    "TradeOrder",
    "TradeSide",
    "TradeStatus",
    "WorkflowAuditRecord",
    "compute_proposal_fingerprint",
    "compute_trade_fingerprint",
]
