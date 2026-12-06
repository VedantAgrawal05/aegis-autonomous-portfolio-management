"""Deterministic allocation constraint projection engine for AEGIS.

Projects raw candidate portfolio weights onto a client's mandatory mandate
constraints without ever silently relaxing any limit:
  1. Only permitted, non-restricted assets receive positive weight.
  2. Every non-cash asset satisfies 0.0 <= w_i <= client.max_asset_exposure.
  3. Total risky exposure (Equity + Real Asset + Alternative) <= client.max_risky_exposure.
  4. Cash weight >= client.min_cash_reserve.
  5. Sum of all weights (including CASH) == 1.0 within float64 precision.

If the constraints are mathematically infeasible or inputs are invalid (NaN, Inf,
negative weights, empty investable universe), InfeasibleAllocationError is raised.
"""

from __future__ import annotations

import math

from src.core.config import ASSET_CATALOG, RISKY_ASSET_CLASSES, WEIGHT_TOLERANCE
from src.models.domain import ClientProfile


class InfeasibleAllocationError(ValueError):
    """Raised when portfolio weights cannot satisfy all mandatory constraints."""


def _waterfill_cap(
    weights: dict[str, float],
    target_total: float,
    max_cap: float,
) -> tuple[dict[str, float], float]:
    """Scale `weights` to `target_total` while capping every entry at `max_cap`.

    Returns (capped_weights, unallocated_overflow). Overflow occurs only when
    `len(weights) * max_cap < target_total`.
    """
    if target_total <= 1e-12 or not weights:
        return {k: 0.0 for k in weights}, max(0.0, target_total)

    max_possible = len(weights) * max_cap
    effective_target = min(target_total, max_possible)
    overflow = max(0.0, target_total - max_possible)

    result = {k: 0.0 for k in weights}
    remaining_keys = list(weights.keys())
    remaining_budget = effective_target

    for _ in range(len(weights) + 1):
        if not remaining_keys or remaining_budget <= 1e-12:
            break
        raw_sub = sum(weights[k] for k in remaining_keys)
        if raw_sub <= 1e-12:
            equal_share = remaining_budget / len(remaining_keys)
            proposed = {k: equal_share for k in remaining_keys}
        else:
            scale = remaining_budget / raw_sub
            proposed = {k: weights[k] * scale for k in remaining_keys}

        over_cap = [k for k, val in proposed.items() if val > max_cap + 1e-12]
        if not over_cap:
            for k, val in proposed.items():
                result[k] = val
            remaining_budget = 0.0
            break

        for k in over_cap:
            result[k] = max_cap
            remaining_budget -= max_cap
        remaining_keys = [k for k in remaining_keys if k not in over_cap]

    return result, overflow


def project_weights_to_constraints(
    raw_weights: dict[str, float],
    client: ClientProfile,
    *,
    allow_excess_cash: bool = True,
) -> dict[str, float]:
    """Deterministically project raw weights onto `client` mandate constraints.

    Parameters
    ----------
    raw_weights:
        Candidate weights keyed by symbol (may or may not include 'CASH').
    client:
        ClientProfile specifying permitted/restricted assets and exposure limits.
    allow_excess_cash:
        If True (default), any capacity left over when risky/defensive caps bind
        flows safely into CASH (since min_cash_reserve is a floor). If False,
        raises InfeasibleAllocationError when non-cash capacity cannot absorb
        `1.0 - max(min_cash_reserve, raw_cash)`.
    """
    if not raw_weights:
        raise InfeasibleAllocationError("Candidate weights dictionary cannot be empty.")

    for sym, val in raw_weights.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise InfeasibleAllocationError(
                f"Weight for '{sym}' must be finite, got {val!r}."
            )
        if float(val) < -1e-9:
            raise InfeasibleAllocationError(
                f"Weight for '{sym}' cannot be negative: {val}."
            )
        cleaned_sym = sym.strip().upper()
        if cleaned_sym not in ASSET_CATALOG:
            raise InfeasibleAllocationError(
                f"Unknown asset symbol '{cleaned_sym}' not in ASSET_CATALOG."
            )

    normalized_input = {
        sym.strip().upper(): max(0.0, float(val)) for sym, val in raw_weights.items()
    }

    permitted_investable = [
        sym
        for sym in client.permitted_assets
        if sym != "CASH" and sym not in client.restricted_assets
    ]
    if not permitted_investable:
        raise InfeasibleAllocationError(
            f"Client '{client.client_id}' has no permitted investable assets."
        )

    risky_syms = [
        s for s in permitted_investable if ASSET_CATALOG[s].asset_class in RISKY_ASSET_CLASSES
    ]
    defensive_syms = [
        s for s in permitted_investable if ASSET_CATALOG[s].asset_class not in RISKY_ASSET_CLASSES
    ]

    max_single = float(client.max_asset_exposure)
    max_risky = float(client.max_risky_exposure)
    min_cash = float(client.min_cash_reserve)

    if max_single <= 0.0 or min_cash < 0.0 or min_cash >= 1.0:
        raise InfeasibleAllocationError("Invalid client exposure or cash reserve bounds.")

    # Filter input weights strictly to permitted non-restricted assets + CASH
    raw_risky = {s: normalized_input.get(s, 0.0) for s in risky_syms}
    raw_defensive = {s: normalized_input.get(s, 0.0) for s in defensive_syms}
    raw_cash = normalized_input.get("CASH", 0.0)

    total_raw_non_cash = sum(raw_risky.values()) + sum(raw_defensive.values())
    total_raw_eligible = total_raw_non_cash + raw_cash
    if total_raw_eligible <= 1e-12:
        raise InfeasibleAllocationError(
            f"No positive weight remains after filtering to permitted assets for '{client.client_id}'."
        )

    # Normalize raw eligible weights so we preserve intended cash vs invested ratio
    scale_in = 1.0 / total_raw_eligible
    risky_scaled = {s: w * scale_in for s, w in raw_risky.items()}
    defensive_scaled = {s: w * scale_in for s, w in raw_defensive.items()}
    cash_target = max(min_cash, raw_cash * scale_in)

    non_cash_target = max(0.0, 1.0 - cash_target)
    if total_raw_non_cash <= 1e-12:
        if not allow_excess_cash:
            raise InfeasibleAllocationError(
                f"All non-cash weights were zero/restricted for '{client.client_id}'."
            )
        return _finalize_weights({}, {}, 1.0, client)

    # Scale non-cash weights to `non_cash_target`
    non_cash_scale = non_cash_target / (total_raw_non_cash * scale_in)
    risky_desired = {s: w * non_cash_scale for s, w in risky_scaled.items()}
    defensive_desired = {s: w * non_cash_scale for s, w in defensive_scaled.items()}

    # 1. Enforce max_risky_exposure and max_asset_exposure on risky sleeve
    desired_risky_total = sum(risky_desired.values())
    capped_risky_total = min(desired_risky_total, max_risky)
    risky_proj, risky_overflow = _waterfill_cap(risky_desired, capped_risky_total, max_single)
    risky_excess = (desired_risky_total - sum(risky_proj.values()))

    # 2. Route any trimmed risky weight into defensive assets up to defensive capacity
    desired_defensive_total = sum(defensive_desired.values()) + risky_excess
    defensive_proj, defensive_overflow = _waterfill_cap(
        defensive_desired, desired_defensive_total, max_single
    )

    # 3. Remaining unabsorbable overflow stays in CASH (above min_cash_reserve)
    invested_total = sum(risky_proj.values()) + sum(defensive_proj.values())
    final_cash = 1.0 - invested_total

    if final_cash < min_cash - 1e-9:
        raise InfeasibleAllocationError(
            f"Projected cash {final_cash:.6f} violates min_cash_reserve {min_cash:.6f}."
        )
    if not allow_excess_cash and final_cash > cash_target + 1e-6:
        raise InfeasibleAllocationError(
            f"Permitted asset capacity ({invested_total:.4f}) cannot absorb target "
            f"non-cash allocation ({non_cash_target:.4f}) without exceeding cash target."
        )

    return _finalize_weights(risky_proj, defensive_proj, final_cash, client)


def _finalize_weights(
    risky_proj: dict[str, float],
    defensive_proj: dict[str, float],
    final_cash: float,
    client: ClientProfile,
) -> dict[str, float]:
    """Floor non-cash weights cleanly to 6 decimals so caps and min_cash never round-breach."""
    combined: dict[str, float] = {}
    for sym, w in {**risky_proj, **defensive_proj}.items():
        # Floor to 6 decimal places so rounding never pushes an asset or risky total over limit,
        # nor pushes CASH below client.min_cash_reserve.
        floored = math.floor(float(w) * 1_000_000.0 + 1e-12) / 1_000_000.0
        if floored > 0.0:
            if floored > client.max_asset_exposure:
                floored = math.floor(client.max_asset_exposure * 1_000_000.0 + 1e-12) / 1_000_000.0
            combined[sym] = round(floored, 6)

    cash_rounded = round(1.0 - sum(combined.values()), 6)
    if cash_rounded < client.min_cash_reserve - 1e-9:
        raise InfeasibleAllocationError(
            f"Final cash {cash_rounded:.6f} below min_cash_reserve {client.min_cash_reserve:.6f}."
        )
    combined["CASH"] = max(0.0, cash_rounded)

    total = sum(combined.values())
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise InfeasibleAllocationError(f"Final weights sum to {total:.6f}, expected 1.0.")

    risky_sum = sum(
        w
        for s, w in combined.items()
        if s != "CASH" and ASSET_CATALOG[s].asset_class in RISKY_ASSET_CLASSES
    )
    if risky_sum > client.max_risky_exposure + 1e-9:
        raise InfeasibleAllocationError(
            f"Final risky exposure {risky_sum:.6f} exceeds max_risky_exposure {client.max_risky_exposure:.6f}."
        )

    return combined
