"""Comprehensive Phase 6 tests for the read-only AEGIS Streamlit Dashboard."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data.client_seeder import generate_50_clients
from src.data.database import DatabaseManager
from src.data.market_loader import load_synthetic_market_data
from src.models.assets import RiskTolerance
from src.simulation.engine import run_benchmark_comparison
from src.ui.components import drift_tier_dataframe
from src.ui.data_service import DashboardDataService
from src.ui.views.agent_activity import (
    build_five_agent_stage_cards,
    build_workflow_decision_detail,
    compute_workflow_overview_counts,
    filter_workflow_audits,
    render_agent_activity,
)
from src.ui.views.client_portfolios import (
    build_client_directory_entries,
    filter_and_sort_directory_entries,
)
from src.ui.views.risk_analytics import (
    build_risk_history_records,
    compute_client_drift_events,
    compute_risk_limit_utilization,
)
from src.ui.views.strategy_comparison import (
    build_paired_client_comparison,
    compute_strategy_cost_breakdown,
    render_strategy_comparison,
)
from src.ui.views.transactions_audit import (
    build_linked_audit_trail,
    build_simulation_registry_rows,
    filter_and_sort_transactions,
    filter_compliance_records,
    render_transactions_audit,
)


def _snapshot_db_counts_and_balances(db_path: Path) -> dict:
    db = DatabaseManager(db_path)
    with db.connection() as conn:
        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in (
                "clients",
                "cash_accounts",
                "holdings",
                "transactions",
                "compliance_logs",
                "portfolio_snapshots",
                "simulation_runs",
                "workflow_audit_logs",
            )
        }
        cash_rows = [
            (r["client_id"], float(r["cash_balance"]))
            for r in conn.execute(
                "SELECT client_id, cash_balance FROM cash_accounts ORDER BY client_id"
            ).fetchall()
        ]
        holding_rows = [
            (r["client_id"], r["symbol"], float(r["quantity"]))
            for r in conn.execute(
                "SELECT client_id, symbol, quantity FROM holdings ORDER BY client_id, symbol"
            ).fetchall()
        ]
    return {"counts": counts, "cash": cash_rows, "holdings": holding_rows}


@pytest.fixture
def populated_sim_db(tmp_path):
    """Create a small two-strategy SQLite DB (10 clients x 25 days) for fast UI testing."""
    db_path = tmp_path / "ui_test.db"
    db = DatabaseManager(db_path)
    clients = generate_50_clients(seed=42)[:10]
    market_df = load_synthetic_market_data()
    aegis_res, base_res, cmp_sum = run_benchmark_comparison(
        db,
        market_df=market_df,
        clients=clients,
        aegis_run_id="UI-AEGIS-RUN",
        baseline_run_id="UI-SAA-RUN",
        max_simulation_days=25,
    )
    with db.connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    db.close()
    return db_path, clients, aegis_res, base_res, cmp_sum


def test_dashboard_handles_missing_and_empty_databases_without_mutations(tmp_path):
    """Missing DB files and empty schemas return clean empty results without writing to disk."""
    missing_path = tmp_path / "does_not_exist.db"
    svc_missing = DashboardDataService(missing_path)
    assert svc_missing.database_exists() is False
    assert svc_missing.list_simulation_runs() == []
    assert svc_missing.load_clients() == []
    assert svc_missing.load_run_bundle("ANY-RUN") is None
    assert not missing_path.exists()

    # Empty initialized DB (tables exist, zero simulation runs)
    empty_db_path = tmp_path / "empty_schema.db"
    DatabaseManager(empty_db_path).init_schema()
    svc_empty = DashboardDataService(empty_db_path)
    assert svc_empty.database_exists() is True
    assert svc_empty.list_simulation_runs() == []
    assert svc_empty.load_run_bundle("MISSING-RUN") is None

    # 0-byte empty file without schema must also not crash
    zero_byte = tmp_path / "zero.db"
    zero_byte.write_bytes(b"")
    svc_zero = DashboardDataService(zero_byte)
    assert svc_zero.list_simulation_runs() == []
    assert svc_zero.load_clients() == []


def test_dashboard_read_isolation_client_filtering_comparison_and_drift(populated_sim_db):
    """Verify run isolation, tier filtering, strategy comparison, drift formatting, and read-only safety."""
    db_path, clients, aegis_res, base_res, cmp_sum = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)

    svc = DashboardDataService(db_path)
    runs = svc.list_simulation_runs()
    assert {r.run_id for r in runs} == {"UI-AEGIS-RUN", "UI-SAA-RUN"}
    assert svc.load_run_bundle("NON-EXISTENT-RUN") is None

    # Risk-tolerance client filtering
    cons = svc.load_clients(RiskTolerance.CONSERVATIVE)
    mod = svc.load_clients(RiskTolerance.MODERATE)
    agg = svc.load_clients(RiskTolerance.AGGRESSIVE)
    assert len(cons) + len(mod) + len(agg) == len(clients)
    assert all(c.risk_tolerance == RiskTolerance.CONSERVATIVE for c in cons)
    assert all(c.risk_tolerance == RiskTolerance.MODERATE for c in mod)
    assert all(c.risk_tolerance == RiskTolerance.AGGRESSIVE for c in agg)

    # Run-scoped bundle loading and isolation
    b_aegis = svc.load_run_bundle("UI-AEGIS-RUN")
    b_saa = svc.load_run_bundle("UI-SAA-RUN")
    assert b_aegis is not None and b_saa is not None
    assert b_aegis.strategy == "AEGIS"
    assert b_saa.strategy == "STATIC_SAA"
    assert len(b_aegis.snapshots) == len(clients) * 25
    assert len(b_saa.snapshots) == len(clients) * 25
    assert all(t.run_id == "UI-AEGIS-RUN" for t in b_aegis.transactions)
    assert all(t.run_id == "UI-SAA-RUN" for t in b_saa.transactions)
    assert all(c.run_id == "UI-AEGIS-RUN" for c in b_aegis.compliance_logs)

    # Reconstructed run-isolated holdings sum closely to snapshot holdings_value
    cid = clients[0].client_id
    pos_aegis = svc.get_client_holdings_for_run(b_aegis, cid)
    snap_aegis = b_aegis.latest_snapshots_by_client[cid]
    assert sum(p.market_value_usd for p in pos_aegis) == pytest.approx(
        snap_aegis.holdings_value, abs=5.0
    )

    # Strategy comparison helper aligns identically with engine output
    ui_cmp = svc.build_comparison(b_aegis, b_saa)
    assert ui_cmp.aegis_metrics.total_ending_aum == pytest.approx(
        aegis_res.aggregate_metrics.total_ending_aum, abs=1e-2
    )
    assert ui_cmp.baseline_metrics.total_ending_aum == pytest.approx(
        base_res.aggregate_metrics.total_ending_aum, abs=1e-2
    )

    # Drift tier table & asset risk contribution calculation
    drift_df = drift_tier_dataframe(b_aegis.exposure_drift)
    assert not drift_df.empty
    assert set(drift_df["Risk Tier"]) == {"Conservative", "Moderate", "Aggressive"}

    market_df = load_synthetic_market_data()
    est_vol, rc_df = svc.compute_asset_risk_contributions(b_aegis, cid, market_df)
    assert est_vol > 0.0
    assert not rc_df.empty

    # Attempted write on readonly connection must fail cleanly at SQLite layer
    conn = svc._connect_readonly()
    assert conn is not None
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM cash_accounts")
    finally:
        conn.close()

    # Dashboard operations must leave every table and ledger row completely untouched
    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_streamlit_app_renders_empty_state_and_all_six_sections_read_only(
    populated_sim_db, monkeypatch, tmp_path
):
    """Boot the real Streamlit app via AppTest across Stages 1-3, all 6 nav items, and read-only safety."""
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    # 1. Missing DB renders clean empty state without exposing raw filesystem paths
    missing_db = tmp_path / "secret_local_path" / "unpopulated.db"
    monkeypatch.setenv("AEGIS_DB_PATH", str(missing_db))
    at_empty = AppTest.from_file(app_path, default_timeout=20)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.sidebar) == 0 or not at_empty.sidebar.radio
    all_empty_text = " ".join(
        str(getattr(m, "value", "")) for m in at_empty.markdown
    )
    assert "secret_local_path" not in all_empty_text

    # 2. Populated DB renders global header, 6 unnumbered workspaces, Overview Command Center & onboarding
    db_path, _, _, _, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))

    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Sidebar radio navigation has been removed
    assert not at.sidebar.radio

    # Top horizontal navigation has exact 6 clean section labels (no numeric prefixes)
    nav_ctrl = at.get_by_key("aegis_active_nav")
    expected_nav = [
        "Overview",
        "Portfolios",
        "Strategy Lab",
        "Risk & Controls",
        "Agent Activity",
        "Audit Trail",
    ]
    display_labels = [opt.split(" ", 1)[1] for opt in nav_ctrl.options]
    assert display_labels == expected_nav
    assert at.session_state["aegis_active_nav"] == "Overview"

    # Onboarding welcome guide renders cleanly and can be dismissed
    overview_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "Portfolio Command Center" in overview_markdown
    assert "Welcome to AEGIS" in overview_markdown
    assert "SIMULATION · READ-ONLY" in overview_markdown
    assert "Portfolio Health" in overview_markdown
    assert "What Needs Attention?" in overview_markdown
    assert "Strategy Insight" in overview_markdown
    # Raw filesystem path must NOT be leaked in regular user UI when diagnostics are off
    assert str(db_path) not in overview_markdown

    # Default Guided mode shows plain-English terminology; switching to Advanced shows institutional terms
    assert "Total Assets Managed" in overview_markdown
    mode_ctrl = at.get_by_key("aegis_terminology_mode")
    assert mode_ctrl.value == "Guided"
    mode_ctrl.set_value("Advanced").run()
    assert not at.exception
    advanced_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "Total Ending AUM" in advanced_markdown

    # Toggle back to Guided and confirm single Hide Welcome Guide button
    at.get_by_key("aegis_terminology_mode").set_value("Guided").run()
    assert len([b for b in at.button if "Hide Welcome Guide" in str(b.label)]) == 1
    at.get_by_key("aegis_hide_onboarding_btn").click().run()
    assert not at.exception
    assert "Welcome to AEGIS" not in " ".join(str(m.value) for m in at.markdown)

    # Strategy Insight comparison table expander exists cleanly in Guided mode
    assert any(
        "View Detailed Strategy Comparison Statistics" in str(exp.label)
        for exp in at.expander
    )

    # Interactive Getting Started CTA navigates cleanly to Portfolios
    at.get_by_key("aegis_gs_portfolios_btn").click().run()
    assert not at.exception
    assert at.session_state["aegis_active_nav"] == "Portfolios"

    # Navigate across all 6 workspaces via global header navigation cleanly
    for formatted_opt, raw_id in zip(list(nav_ctrl.options), expected_nav):
        at.get_by_key("aegis_active_nav").set_value(formatted_opt).run()
        assert not at.exception, f"Exception while rendering section '{raw_id}': {at.exception}"
        assert at.session_state["aegis_active_nav"] == raw_id

    # Developer diagnostics toggle reveals read-only DB diagnostics on demand
    at.get_by_key("aegis_active_nav").set_value(nav_ctrl.options[0]).run()
    at.get_by_key("aegis_dev_diag_enabled").set_value(True).run()
    assert not at.exception
    assert any("SQLITE_RO" in str(c.value) for c in at.code)

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_stage4_all_50_clients_directory_search_filter_and_sort(tmp_path):
    """Verify all 50 seeded clients appear in directory and support search, tier, status, and sorting."""
    from src.simulation.engine import SimulationConfig, SimulationEngine

    db_path = tmp_path / "dir_50.db"
    db = DatabaseManager(db_path)
    clients = generate_50_clients(seed=42)
    market_df = load_synthetic_market_data()
    SimulationEngine(db).run(
        market_df=market_df,
        clients=clients,
        run_id="DIR50-AEGIS",
        config=SimulationConfig(max_simulation_days=5),
    )
    with db.connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    db.close()

    svc = DashboardDataService(db_path)
    bundle = svc.load_run_bundle("DIR50-AEGIS")
    assert bundle is not None

    entries = build_client_directory_entries(bundle)
    assert len(entries) == 50

    # Search by ID and by client name
    id_matches = filter_and_sort_directory_entries(entries, search_query="AEGIS-042")
    assert len(id_matches) == 1
    assert id_matches[0].client_id == "AEGIS-042"

    first_name = entries[0].full_name.split()[0]
    name_matches = filter_and_sort_directory_entries(entries, search_query=first_name)
    assert any(e.client_id == entries[0].client_id for e in name_matches)

    # Filter across all three risk tiers (must partition all 50 accounts)
    cons = filter_and_sort_directory_entries(entries, risk_tier="Conservative")
    mod = filter_and_sort_directory_entries(entries, risk_tier="Moderate")
    aggr = filter_and_sort_directory_entries(entries, risk_tier="Aggressive")
    assert len(cons) == 18 and len(mod) == 20 and len(aggr) == 12
    assert len(cons) + len(mod) + len(aggr) == 50

    # Status filtering across partitions sums back to 50
    s_healthy = filter_and_sort_directory_entries(entries, status_filter="Healthy")
    s_drift = filter_and_sort_directory_entries(entries, status_filter="Passive Drift")
    s_alert = filter_and_sort_directory_entries(entries, status_filter="Risk / Policy Alert")
    assert len(s_healthy) + len(s_drift) + len(s_alert) == 50

    # Sort modes order values properly
    by_val_desc = filter_and_sort_directory_entries(entries, sort_by="Portfolio Value (High → Low)")
    assert [e.portfolio_value for e in by_val_desc] == sorted(
        (e.portfolio_value for e in entries), reverse=True
    )
    by_ret_desc = filter_and_sort_directory_entries(entries, sort_by="Total Return (High → Low)")
    assert [e.total_return for e in by_ret_desc] == sorted(
        (e.total_return for e in entries), reverse=True
    )
    by_mdd_deep = filter_and_sort_directory_entries(entries, sort_by="Largest Drop (Deepest First)")
    assert [e.max_drawdown for e in by_mdd_deep] == sorted(e.max_drawdown for e in entries)
    by_tier = filter_and_sort_directory_entries(entries, sort_by="Risk Tier (Conservative → Aggressive)")
    tier_rank = {"Conservative": 0, "Moderate": 1, "Aggressive": 2}
    assert [tier_rank[e.risk_tolerance] for e in by_tier] == sorted(
        tier_rank[e.risk_tolerance] for e in entries
    )


def test_stage4_client_workspace_and_five_sub_sections_read_only(
    populated_sim_db, monkeypatch
):
    """Verify Client Directory filtering, opening workspace, switching accounts, and all 5 sub-tabs."""
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    db_path, clients, _, _, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))

    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate to Portfolios directory
    nav_ctrl = at.get_by_key("aegis_active_nav")
    at.get_by_key("aegis_active_nav").set_value(nav_ctrl.options[1]).run()
    assert not at.exception
    dir_md = " ".join(str(m.value) for m in at.markdown)
    assert "Client Portfolios" in dir_md
    assert "Monitor individual client accounts" in dir_md

    # Search for a specific client and open its detailed workspace
    target_client = clients[1]
    at.get_by_key("aegis_dir_search").set_value(target_client.client_id).run()
    assert not at.exception
    at.get_by_key(f"aegis_open_client_{target_client.client_id}").click().run()
    assert not at.exception
    assert at.session_state["aegis_portfolios_mode"] == "workspace"
    assert at.session_state["aegis_selected_client_id"] == target_client.client_id

    ws_md = " ".join(str(m.value) for m in at.markdown)
    assert target_client.full_name in ws_md
    assert target_client.client_id in ws_md
    assert "Max Single Asset" in ws_md

    # Traverse all 5 contextual sub-sections while selected client remains persistent
    subnav = at.get_by_key("aegis_client_subnav")
    sub_labels = [opt.split(" ", 1)[1] for opt in subnav.options]
    assert sub_labels == ["Overview", "Holdings", "Performance", "Risk", "Activity"]

    for opt, label in zip(list(subnav.options), sub_labels):
        at.get_by_key("aegis_client_subnav").set_value(opt).run()
        assert not at.exception, f"Exception in Client sub-section '{label}': {at.exception}"
        assert at.session_state["aegis_selected_client_id"] == target_client.client_id
        if label == "Holdings":
            captions = " ".join(str(c.value) for c in at.caption)
            assert "Implied Price ($)" in captions
        elif label == "Risk":
            infos = " ".join(str(i.value) for i in at.info)
            assert "never classified as a compliance violation" in infos

    # Switch between client accounts inside Workspace using the quick selector
    next_client = clients[4]
    at.get_by_key("aegis_workspace_client_select").set_value(next_client.client_id).run()
    assert not at.exception
    assert at.session_state["aegis_selected_client_id"] == next_client.client_id
    assert next_client.full_name in " ".join(str(m.value) for m in at.markdown)

    # Toggle Advanced mode inside Client Workspace cleanly
    at.get_by_key("aegis_terminology_mode").set_value("Advanced").run()
    assert not at.exception

    # Return to directory cleanly
    at.get_by_key("aegis_back_to_dir_btn").click().run()
    assert not at.exception
    assert at.session_state["aegis_portfolios_mode"] == "directory"

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_stage5_strategy_lab_comparison_and_paired_client_consistency(populated_sim_db, monkeypatch):
    """Verify Strategy Lab metrics, exact transaction cost breakdown, same-client pairing, and missing-data safety."""
    db_path, clients, aegis_res, base_res, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)

    svc = DashboardDataService(db_path)
    b_ae = svc.load_run_bundle("UI-AEGIS-RUN")
    b_sa = svc.load_run_bundle("UI-SAA-RUN")
    assert b_ae is not None and b_sa is not None

    # Cost breakdown matches engine aggregate exactly (5 bps commission + 5 bps slippage)
    c_ae = compute_strategy_cost_breakdown(b_ae)
    c_sa = compute_strategy_cost_breakdown(b_sa)
    assert c_ae.total_cost_usd == pytest.approx(aegis_res.aggregate_metrics.total_transaction_costs, abs=1e-2)
    assert c_sa.total_cost_usd == pytest.approx(base_res.aggregate_metrics.total_transaction_costs, abs=1e-2)
    assert c_ae.commission_usd == pytest.approx(c_ae.slippage_usd, abs=1e-2)

    # Same-client paired comparison matches exact client ID across runs
    cid = clients[0].client_id
    paired = build_paired_client_comparison(b_ae, b_sa, cid)
    assert paired is not None
    assert paired.client_id == cid
    assert paired.aegis_ending_nav == pytest.approx(aegis_res.client_metrics[cid].ending_nav, abs=1e-2)
    assert paired.saa_ending_nav == pytest.approx(base_res.client_metrics[cid].ending_nav, abs=1e-2)

    # Missing paired benchmark handled gracefully via AppTest when only single strategy exists
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    nav = at.get_by_key("aegis_active_nav")
    at.get_by_key("aegis_active_nav").set_value(nav.options[2]).run()  # Strategy Lab
    assert not at.exception
    strat_md = " ".join(str(m.value) for m in at.markdown)
    assert "Strategy Lab" in strat_md
    assert "AEGIS – Regime-Aware Strategy" in strat_md
    assert "Static SAA – Benchmark Strategy" in strat_md
    assert "Risk-Return Trade-Off Interpretation" in strat_md

    # Switch paired client in Strategy Lab and toggle Advanced mode cleanly
    at.get_by_key("aegis_strat_lab_client_select").set_value(clients[2].client_id).run()
    assert not at.exception
    assert clients[2].client_id in " ".join(str(m.value) for m in at.markdown)
    at.get_by_key("aegis_terminology_mode").set_value("Advanced").run()
    assert not at.exception

    # Direct missing-data guard for render_strategy_comparison(None, None) via AppTest.from_function
    def _empty_strat_check():
        from src.ui.views.strategy_comparison import render_strategy_comparison
        render_strategy_comparison(None, None, guided_mode=True)

    at_missing = AppTest.from_function(_empty_strat_check)
    at_missing.run()
    assert not at_missing.exception
    assert any("Both an AEGIS simulation run and a Static SAA baseline run are required" in str(w.value) for w in at_missing.warning)

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_stage5_risk_controls_limits_drift_vol_separation_and_read_only(populated_sim_db, monkeypatch):
    """Verify Risk & Controls limit utilization, passive drift classification, 3 separate volatilities, and filters."""
    db_path, clients, _, _, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)

    svc = DashboardDataService(db_path)
    b_ae = svc.load_run_bundle("UI-AEGIS-RUN")
    assert b_ae is not None

    # Risk limit utilization computes exact headroom and valid status labels across all clients
    util_all = compute_risk_limit_utilization(b_ae)
    assert len(util_all) == len(clients)
    for row in util_all:
        assert row.single_headroom == pytest.approx(row.single_lim - row.single_obs, abs=1e-9)
        assert row.risky_headroom == pytest.approx(row.risky_lim - row.risky_obs, abs=1e-9)
        assert row.cash_headroom == pytest.approx(row.cash_obs - row.cash_lim, abs=1e-9)
        assert row.compliance_breaches == 0
        assert row.status_label != "Breach"

    # Tier filtering scopes utilization strictly to matching mandates
    util_cons = compute_risk_limit_utilization(b_ae, risk_filter=RiskTolerance.CONSERVATIVE)
    assert all(r.risk_tolerance == "Conservative" for r in util_cons)

    # Governance history records classify passive drift separately and include rebalance assessments
    hist_all = build_risk_history_records(b_ae)
    assert any(r.category == "Approved Rebalance" for r in hist_all)
    for drift_rec in [r for r in hist_all if r.category == "Passive Drift"]:
        assert "not a compliance breach" in drift_rec.reasons.lower()

    # AppTest traversal of Risk & Controls across tier filter, client scope, category filter, and Advanced mode
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    nav = at.get_by_key("aegis_active_nav")
    at.get_by_key("aegis_active_nav").set_value(nav.options[3]).run()  # Risk & Controls
    assert not at.exception

    risk_md = " ".join(str(m.value) for m in at.markdown)
    assert "Risk &amp; Controls" in risk_md or "Risk & Controls" in risk_md
    assert "Three Distinct Volatility Measures" in risk_md
    assert "20-Day Trailing Realized Volatility" in risk_md
    assert "60-Day Causal Covariance Volatility" in risk_md
    assert "Full-Horizon Realized Volatility" in risk_md
    assert "Never classified as a trade-time compliance breach" in risk_md

    # Filter by tier, select a specific client, filter exceptions category, and toggle Advanced mode
    at.get_by_key("aegis_risk_tier_scope").set_value("Moderate").run()
    assert not at.exception
    mod_clients = [c.client_id for c in clients if c.risk_tolerance == RiskTolerance.MODERATE]
    at.get_by_key("aegis_risk_client_scope").set_value(mod_clients[0]).run()
    assert not at.exception
    at.get_by_key("aegis_risk_hist_cat").set_value("Approved Rebalance").run()
    assert not at.exception
    at.get_by_key("aegis_terminology_mode").set_value("Advanced").run()
    assert not at.exception

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_stage6_agent_activity_workflow_filtering_isolation_and_details(populated_sim_db, monkeypatch):
    """Verify Stage 6 Agent Activity filtering, strict run isolation, 5-agent cards, decision timeline, and empty states."""
    db_path, clients, _, _, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)

    svc = DashboardDataService(db_path)
    b_ae = svc.load_run_bundle("UI-AEGIS-RUN")
    b_sa = svc.load_run_bundle("UI-SAA-RUN")
    assert b_ae is not None and b_sa is not None
    market_df = load_synthetic_market_data()

    # Overview counts equal exact sum of workflow audits partitioned across outcomes
    counts = compute_workflow_overview_counts(b_ae.workflow_audits)
    assert counts.total_cycles == len(b_ae.workflow_audits)
    assert (
        counts.executed_cycles
        + counts.no_trade_cycles
        + counts.risk_rejections
        + counts.compliance_rejections
        + counts.execution_failures
        == counts.total_cycles
    )

    # Workflow filtering by client, status, date, and detected regime
    target_cid = clients[0].client_id
    f_cli = filter_workflow_audits(b_ae.workflow_audits, client_id=target_cid)
    assert f_cli and all(a.client_id == target_cid for a in f_cli)

    first_audit = f_cli[0]
    first_regime = str(first_audit.agent_decisions.get("market_regime"))
    f_exact = filter_workflow_audits(
        b_ae.workflow_audits,
        client_id=target_cid,
        status=first_audit.execution_status,
        rebalance_date=first_audit.as_of_date.isoformat(),
        regime=first_regime,
    )
    assert any(a.audit_id == first_audit.audit_id for a in f_exact)

    # Filtering with non-existent combination yields clean empty list
    assert filter_workflow_audits(b_ae.workflow_audits, client_id="AEGIS-999") == []

    # Strict run isolation check raises cleanly if mismatched run audit passed
    saa_audit = b_sa.workflow_audits[0]
    with pytest.raises(ValueError, match="Run isolation violation"):
        build_workflow_decision_detail(saa_audit, b_ae, market_df=market_df)

    # Decision detail and 5-agent cards populate real causal insight, token, fingerprint & trades
    detail = build_workflow_decision_detail(first_audit, b_ae, market_df=market_df)
    assert detail.audit.audit_id == first_audit.audit_id
    assert detail.compliance is not None
    assert detail.compliance.approval_token == first_audit.compliance_token
    assert detail.compliance.proposal_fingerprint is not None and len(detail.compliance.proposal_fingerprint) == 64
    assert detail.market_insight is not None
    assert detail.market_insight.confidence > 0.0

    stage_cards = build_five_agent_stage_cards(detail, counts, b_ae.strategy, guided_mode=True)
    assert [c.agent_name for c in stage_cards] == [
        "Market Intelligence",
        "Portfolio Allocation",
        "Risk Management",
        "Compliance",
        "Atomic Execution",
    ]
    empty_cards = build_five_agent_stage_cards(None, counts, b_ae.strategy, guided_mode=False)
    assert all(c.status_label == "No Cycle Selected" for c in empty_cards)

    # AppTest traversal of Agent Activity filters, run switching, Advanced mode & empty state
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    nav = at.get_by_key("aegis_active_nav")
    at.get_by_key("aegis_active_nav").set_value(nav.options[4]).run()  # Agent Activity
    assert not at.exception

    act_md = " ".join(str(m.value) for m in at.markdown)
    assert "Agent Activity" in act_md
    assert "Five-Agent Decision Pipeline" in act_md
    assert "Authorization Token" in act_md
    assert "Proposal Fingerprint" in act_md

    # Filter client, toggle Advanced mode, and verify no exceptions or DB mutations
    at.get_by_key("aegis_act_client").set_value(target_cid).run()
    assert not at.exception
    at.get_by_key("aegis_act_run_id").set_value("UI-SAA-RUN").run()
    assert not at.exception
    assert "UI-SAA-RUN" in " ".join(str(m.value) for m in at.markdown)
    at.get_by_key("aegis_terminology_mode").set_value("Advanced").run()
    assert not at.exception

    def _empty_act_check():
        from src.ui.views.agent_activity import render_agent_activity
        render_agent_activity(None, guided_mode=True)

    at_empty = AppTest.from_function(_empty_act_check)
    at_empty.run()
    assert not at_empty.exception
    assert any("No completed simulation run" in str(w.value) for w in at_empty.warning)

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state


def test_stage6_audit_trail_ledger_compliance_linkage_and_registry_read_only(populated_sim_db, monkeypatch):
    """Verify Stage 6 Audit Trail search/sort/filter, SHA-256 compliance inspection, linkage, registry & zero mutations."""
    db_path, clients, aegis_res, base_res, _ = populated_sim_db
    before_state = _snapshot_db_counts_and_balances(db_path)

    svc = DashboardDataService(db_path)
    runs = svc.list_simulation_runs()
    b_ae = svc.load_run_bundle("UI-AEGIS-RUN")
    assert b_ae is not None

    # 1. Transaction search, filtering, sorting, and strict run isolation
    all_tx = filter_and_sort_transactions(b_ae.transactions, run_id="UI-AEGIS-RUN")
    assert len(all_tx) == len(b_ae.transactions)
    assert filter_and_sort_transactions(b_ae.transactions, run_id="UI-SAA-RUN") == []

    sample_tx = all_tx[0]
    by_id = filter_and_sort_transactions(b_ae.transactions, search_query=sample_tx.trade_id)
    assert [t.trade_id for t in by_id] == [sample_tx.trade_id]

    buy_sorted = filter_and_sort_transactions(
        b_ae.transactions,
        side="BUY",
        sort_by="Notional (High → Low)",
    )
    assert all(t.side.value == "BUY" for t in buy_sorted)
    assert [t.notional for t in buy_sorted] == sorted((t.notional for t in buy_sorted), reverse=True)

    # 2. Compliance log search and fingerprint inspection
    sample_comp = b_ae.compliance_logs[0]
    assert sample_comp.approval_token is not None
    assert sample_comp.proposal_fingerprint is not None
    by_token = filter_compliance_records(b_ae.compliance_logs, search_query=sample_comp.approval_token)
    assert any(c.log_id == sample_comp.log_id for c in by_token)
    by_fp = filter_compliance_records(
        b_ae.compliance_logs, search_query=sample_comp.proposal_fingerprint[:16]
    )
    assert any(c.log_id == sample_comp.log_id for c in by_fp)

    # 3. End-to-end audit linkage across WorkflowAuditRecord -> ComplianceDecision -> TradeOrders
    linked_rows = build_linked_audit_trail(b_ae, client_id=clients[0].client_id)
    assert linked_rows
    for row in linked_rows:
        assert row.run_id == "UI-AEGIS-RUN"
        assert row.client_id == clients[0].client_id
        assert row.compliance_log_id is not None
        assert row.compliance_token is not None
        assert row.proposal_fingerprint is not None and len(row.proposal_fingerprint) == 64
        if row.execution_status == "EXECUTED":
            assert row.executed_trade_count > 0
            assert row.executed_notional > 0.0

    # 4. Simulation registry capital summaries match aggregate AUMs under strict isolation
    caps = svc.get_run_capital_summaries()
    assert caps["UI-AEGIS-RUN"][0] == pytest.approx(aegis_res.aggregate_metrics.total_initial_aum, abs=1e-2)
    assert caps["UI-AEGIS-RUN"][1] == pytest.approx(aegis_res.aggregate_metrics.total_ending_aum, abs=1e-2)
    assert caps["UI-SAA-RUN"][0] == pytest.approx(base_res.aggregate_metrics.total_initial_aum, abs=1e-2)
    assert caps["UI-SAA-RUN"][1] == pytest.approx(base_res.aggregate_metrics.total_ending_aum, abs=1e-2)

    reg_rows = build_simulation_registry_rows(runs, capital_summaries=caps)
    assert {r.run_id for r in reg_rows} == {"UI-AEGIS-RUN", "UI-SAA-RUN"}
    assert all(r.initial_portfolio_value and r.ending_portfolio_value for r in reg_rows)

    # 5. Live AppTest traversal of Audit Trail search, filters, Advanced mode & empty states
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.setenv("AEGIS_DB_PATH", str(db_path))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    nav = at.get_by_key("aegis_active_nav")
    at.get_by_key("aegis_active_nav").set_value(nav.options[5]).run()  # Audit Trail
    assert not at.exception

    aud_md = " ".join(str(m.value) for m in at.markdown)
    assert "Audit Trail" in aud_md
    assert "Transaction Ledger" in aud_md
    assert "Compliance Records" in aud_md
    assert "Workflow Audit History" in aud_md
    assert "Simulation Registry" in aud_md
    assert "STRICT SQLITE READ-ONLY" in aud_md

    # Search ledger for nonexistent query -> empty banner safely without exception
    at.get_by_key("aegis_tx_search").set_value("DOES_NOT_EXIST_XYZ").run()
    assert not at.exception
    assert "No transaction ledger rows match" in " ".join(str(m.value) for m in at.markdown)

    # Clear search, verify compliance token/fingerprint inspection in Advanced mode
    at.get_by_key("aegis_tx_search").set_value("").run()
    at.get_by_key("aegis_terminology_mode").set_value("Advanced").run()
    assert not at.exception
    adv_md = " ".join(str(m.value) for m in at.markdown)
    assert sample_comp.approval_token in adv_md or "Authorization Token" in adv_md

    def _empty_aud_check():
        from src.ui.views.transactions_audit import render_transactions_audit
        render_transactions_audit(None, [], guided_mode=True)

    at_empty = AppTest.from_function(_empty_aud_check)
    at_empty.run()
    assert not at_empty.exception
    assert any("No completed simulation run" in str(w.value) for w in at_empty.warning)

    after_state = _snapshot_db_counts_and_balances(db_path)
    assert after_state == before_state
