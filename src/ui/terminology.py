"""Guided vs. Advanced financial terminology translator for the AEGIS UI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TermDefinition:
    """Plain-English and institutional definitions for a financial metric."""

    guided_label: str
    advanced_label: str
    guided_explanation: str
    technical_reference: str


TERMINOLOGY: dict[str, TermDefinition] = {
    "nav": TermDefinition(
        guided_label="Portfolio Value",
        advanced_label="Net Asset Value (NAV)",
        guided_explanation="Total cash plus the current market value of all investments held.",
        technical_reference="NAV = Cash Balance + Sum(Asset Quantity * Market Price).",
    ),
    "aum": TermDefinition(
        guided_label="Total Assets Managed",
        advanced_label="Total Ending AUM",
        guided_explanation="Combined portfolio value across all client accounts in this simulation run.",
        technical_reference="Assets Under Management (AUM): aggregate ending NAV across all accounts.",
    ),
    "total_return": TermDefinition(
        guided_label="Total Return",
        advanced_label="AUM-Weighted Total Return",
        guided_explanation="Percentage gain or loss in combined portfolio value from start to end after costs.",
        technical_reference="(Ending AUM - Initial AUM) / Initial AUM, net of 10 bps linear trade costs.",
    ),
    "annualized_return": TermDefinition(
        guided_label="Annualized Return",
        advanced_label="Annualized Return",
        guided_explanation="Average yearly rate of return over the simulated trading horizon.",
        technical_reference="Compounded 252-trading-day equivalent return rate.",
    ),
    "volatility": TermDefinition(
        guided_label="Value Fluctuation (Volatility)",
        advanced_label="Annualized Volatility",
        guided_explanation="Measures how widely daily portfolio values swing up and down over a year.",
        technical_reference="Sample standard deviation of daily portfolio returns * sqrt(252).",
    ),
    "max_drawdown": TermDefinition(
        guided_label="Largest Drop from Peak",
        advanced_label="Worst Client Max Drawdown",
        guided_explanation="The biggest percentage fall any portfolio experienced from a prior high point.",
        technical_reference="Maximum Drawdown (MDD): min((NAV_t - Running_Peak_t) / Running_Peak_t).",
    ),
    "sharpe": TermDefinition(
        guided_label="Return per Unit of Risk",
        advanced_label="Mean Sharpe Ratio",
        guided_explanation="Compares return earned against the amount of value fluctuation taken.",
        technical_reference="Sharpe Ratio (rf = 0.0%): annualized return divided by annualized volatility.",
    ),
    "turnover": TermDefinition(
        guided_label="Trading Activity (Turnover)",
        advanced_label="Mean Gross Turnover",
        guided_explanation="How frequently holdings were bought and sold relative to average portfolio size.",
        technical_reference="Cumulative traded notional divided by average portfolio NAV.",
    ),
    "risk_contribution": TermDefinition(
        guided_label="Share of Portfolio Risk",
        advanced_label="Component Risk Contribution",
        guided_explanation="How much each holding contributes to total portfolio value fluctuations.",
        technical_reference="Euler decomposition of portfolio variance using causal 60-day covariance.",
    ),
    "exposure": TermDefinition(
        guided_label="Portfolio Share Invested",
        advanced_label="Asset / Risky Exposure",
        guided_explanation="Percentage of a portfolio invested in risky assets or any single security.",
        technical_reference="Asset market value / Total Portfolio NAV constrained by mandate limits.",
    ),
    "passive_drift": TermDefinition(
        guided_label="Price Drift Between Rebalances",
        advanced_label="Passive Market-Driven Drift",
        guided_explanation=(
            "Natural weight shifts between 21-day rebalances caused by market price moves, "
            "not by new trades."
        ),
        technical_reference="Daily post-close weights outside mandate limits beyond 0.1 pp tolerance.",
    ),
    "compliance_breaches": TermDefinition(
        guided_label="Trade-Time Rule Violations",
        advanced_label="Trade-Time Compliance Breaches",
        guided_explanation="Trades executed outside client rules or without valid risk & compliance sign-off.",
        technical_reference="Post-trade limit, suitability, or authorization violations enforced by ComplianceAgent.",
    ),
}


def term_label(key: str, *, guided: bool = True) -> str:
    """Return the label matching Guided or Advanced terminology mode."""
    entry = TERMINOLOGY[key]
    return entry.guided_label if guided else entry.advanced_label


def term_help(key: str, *, guided: bool = True) -> str:
    """Return concise explanatory tooltip combining plain English and technical notation."""
    entry = TERMINOLOGY[key]
    if guided:
        return f"{entry.guided_explanation} Technical term ({entry.advanced_label}): {entry.technical_reference}"
    return f"{entry.technical_reference} Plain English: {entry.guided_explanation}"
