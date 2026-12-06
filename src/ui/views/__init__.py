"""Modular Streamlit dashboard views."""

from src.ui.views.agent_activity import render_agent_activity
from src.ui.views.client_portfolios import render_client_portfolios
from src.ui.views.overview import render_overview
from src.ui.views.risk_analytics import render_risk_analytics
from src.ui.views.strategy_comparison import render_strategy_comparison
from src.ui.views.transactions_audit import render_transactions_audit

__all__ = [
    "render_agent_activity",
    "render_client_portfolios",
    "render_overview",
    "render_risk_analytics",
    "render_strategy_comparison",
    "render_transactions_audit",
]
