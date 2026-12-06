"""Independent Risk Management Agent for AEGIS."""

from __future__ import annotations

import logging
import math
from datetime import date
from typing import Optional

import pandas as pd

from src.core.config import ASSET_CATALOG, RISK_TIER_LIMITS, WEIGHT_TOLERANCE
from src.models.domain import AllocationProposal, ClientProfile, RiskAssessment
from src.utils.finance_math import (
    CausalCovarianceMatrix,
    compute_annualized_covariance,
    compute_exposure_and_concentration,
    compute_portfolio_drawdown,
    compute_portfolio_volatility_and_risk_contributions,
    validate_covariance_matrix,
)

log = logging.getLogger(__name__)


class RiskManagementAgent:
    """Evaluates proposed allocations against portfolio volatility, concentration, and drawdown limits."""

    def __init__(self, cov_window: int = 60) -> None:
        if cov_window < 2:
            raise ValueError(f"cov_window must be >= 2, got {cov_window}.")
        self.cov_window = int(cov_window)

    def evaluate(
        self,
        *,
        client: ClientProfile,
        proposal: AllocationProposal,
        market_df: pd.DataFrame,
        as_of_date: date,
        current_nav: Optional[float] = None,
        peak_nav: Optional[float] = None,
        cov_matrix: Optional[CausalCovarianceMatrix] = None,
    ) -> RiskAssessment:
        """Independently compute portfolio risk metrics and validate client limits.

        Never modifies `client`, `proposal`, or `market_df`.
        """
        if proposal.client_id != client.client_id:
            raise ValueError(
                f"Proposal client_id '{proposal.client_id}' does not match '{client.client_id}'."
            )

        if proposal.as_of_date != as_of_date:
            raise ValueError(
                f"Evaluation date mismatch: proposal.as_of_date ({proposal.as_of_date}) "
                f"!= evaluation as_of_date ({as_of_date})."
            )

        weights = dict(proposal.target_weights)
        breaches: list[str] = []
        warnings: list[str] = []

        # 1. Validate weight integrity, catalog membership, and independent suitability
        for sym, val in weights.items():
            if not math.isfinite(float(val)) or float(val) < -1e-9 or float(val) > 1.0 + 1e-9:
                raise ValueError(f"Invalid non-finite or out-of-range weight for '{sym}': {val}")
            if sym not in ASSET_CATALOG:
                raise ValueError(f"Unknown symbol '{sym}' in proposed weights.")

            if sym != "CASH" and float(val) > 0.0:
                if sym in client.restricted_assets:
                    breaches.append(
                        f"RESTRICTED_ASSET: symbol '{sym}' is explicitly restricted for "
                        f"client '{client.client_id}'."
                    )
                elif sym not in client.permitted_assets:
                    breaches.append(
                        f"UNPERMITTED_ASSET: symbol '{sym}' is not in client "
                        f"'{client.client_id}' permitted_assets."
                    )
                elif client.risk_tolerance not in ASSET_CATALOG[sym].allowed_tolerances:
                    breaches.append(
                        f"UNSUITABLE_ASSET: symbol '{sym}' is not suitable for risk "
                        f"tolerance '{client.risk_tolerance.value}'."
                    )

        total_weight = sum(weights.values())
        if abs(total_weight - 1.0) > WEIGHT_TOLERANCE:
            breaches.append(
                f"WEIGHT_SUM_INVARIANT: target weights sum to {total_weight:.6f}, expected 1.0."
            )

        # 2. Exposure & concentration metrics
        exp = compute_exposure_and_concentration(weights)
        max_single = exp["max_single_weight"]
        risky_exp = exp["risky_exposure"]
        cash_w = exp["cash_weight"]
        hhi = exp["concentration_hhi"]

        tier_limits = RISK_TIER_LIMITS[client.risk_tolerance]
        effective_max_risky = min(client.max_risky_exposure, tier_limits["max_risky_exposure"])
        effective_max_vol = min(
            client.max_annualized_volatility, tier_limits["max_annualized_volatility"]
        )
        effective_max_dd = max(client.max_drawdown_limit, tier_limits["max_drawdown_limit"])

        if max_single > client.max_asset_exposure + 1e-6:
            breaches.append(
                f"MAX_SINGLE_ASSET_BREACH: max single-asset weight {max_single:.2%} "
                f"exceeds limit {client.max_asset_exposure:.2%}."
            )

        if risky_exp > effective_max_risky + 1e-6:
            breaches.append(
                f"MAX_RISKY_EXPOSURE_BREACH: risky exposure {risky_exp:.2%} "
                f"exceeds limit {effective_max_risky:.2%}."
            )

        if cash_w < client.min_cash_reserve - 1e-6:
            breaches.append(
                f"MIN_CASH_BREACH: cash reserve {cash_w:.2%} is below "
                f"minimum {client.min_cash_reserve:.2%}."
            )

        # 3. Causal covariance-based expected portfolio volatility & risk contributions
        non_cash_syms = [s for s, w in weights.items() if s != "CASH" and w > 0.0]
        if cov_matrix is not None:
            validated_cov = validate_covariance_matrix(
                cov_matrix, non_cash_syms, evaluation_date=as_of_date
            )
            if non_cash_syms:
                est_vol, risk_contribs = compute_portfolio_volatility_and_risk_contributions(
                    weights, validated_cov
                )
            else:
                est_vol, risk_contribs = 0.0, {}
        elif non_cash_syms:
            cov = compute_annualized_covariance(
                market_df, non_cash_syms, as_of_date=as_of_date, window=self.cov_window
            )
            est_vol, risk_contribs = compute_portfolio_volatility_and_risk_contributions(
                weights, cov
            )
        else:
            est_vol, risk_contribs = 0.0, {}

        if est_vol > effective_max_vol + 1e-6:
            breaches.append(
                f"MAX_VOLATILITY_BREACH: expected annualized volatility {est_vol:.2%} "
                f"exceeds limit {effective_max_vol:.2%}."
            )
        elif est_vol > 0.85 * effective_max_vol:
            warnings.append(
                f"NEAR_VOLATILITY_LIMIT: expected volatility {est_vol:.2%} is above "
                f"85% of ceiling ({effective_max_vol:.2%})."
            )

        # 4. Drawdown limit check
        nav_val = client.initial_capital if current_nav is None else float(current_nav)
        peak_val = max(nav_val, client.initial_capital) if peak_nav is None else float(peak_nav)
        current_dd = compute_portfolio_drawdown(nav_val, peak_val)

        if current_dd < effective_max_dd - 1e-6:
            breaches.append(
                f"DRAWDOWN_LIMIT_BREACH: current drawdown {current_dd:.2%} "
                f"exceeded threshold {effective_max_dd:.2%}."
            )
        elif current_dd < 0.75 * effective_max_dd:
            warnings.append(
                f"DRAWDOWN_ELEVATED: drawdown {current_dd:.2%} approaching limit {effective_max_dd:.2%}."
            )

        if hhi > 0.35:
            warnings.append(f"CONCENTRATION_NOTICE: non-cash HHI is elevated ({hhi:.3f}).")

        approved = len(breaches) == 0
        recommended_action = "APPROVE" if approved else "REDUCE_RISK"

        if not approved:
            log.info(
                "RiskManagementAgent rejected proposal for %s on %s: %s",
                client.client_id,
                as_of_date,
                "; ".join(breaches),
            )

        return RiskAssessment(
            client_id=client.client_id,
            as_of_date=as_of_date,
            approved=approved,
            requires_adjustment=not approved,
            recommended_action=recommended_action,
            post_trade_max_single_weight=min(1.0, max_single),
            post_trade_risky_exposure=min(1.0, risky_exp),
            post_trade_cash_weight=min(1.0, cash_w),
            concentration_hhi=hhi,
            estimated_portfolio_vol=est_vol,
            current_drawdown=current_dd,
            risk_contributions=risk_contribs,
            breaches=breaches,
            warnings=warnings,
        )
