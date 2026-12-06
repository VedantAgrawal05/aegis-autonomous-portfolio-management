#!/usr/bin/env bash
set -euo pipefail

DB_PATH="${AEGIS_DB_PATH:-/app/data/aegis_portfolio.db}"
mkdir -p "$(dirname "$DB_PATH")"

echo "[AEGIS] Checking simulation database at: ${DB_PATH}"

NEEDS_SEED="0"
if [ ! -f "$DB_PATH" ]; then
    NEEDS_SEED="1"
else
    NEEDS_SEED="$(python -c "
import sqlite3, sys
path = sys.argv[1]
try:
    conn = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    row = conn.execute(\"SELECT COUNT(*) FROM simulation_runs WHERE status = 'COMPLETED'\").fetchone()
    conn.close()
    print('0' if row and row[0] >= 2 else '1')
except Exception:
    print('1')
" "$DB_PATH")"
fi

if [ "$NEEDS_SEED" = "1" ]; then
    echo "[AEGIS] Running deterministic 50-client x 504-day simulation & Static SAA benchmark..."
    python -m src.simulation.cli --db-path "$DB_PATH"
    echo "[AEGIS] Simulation database ready."
else
    echo "[AEGIS] Existing completed simulation runs detected; skipping seed."
fi

APP_PORT="${PORT:-${STREAMLIT_SERVER_PORT:-8501}}"
export STREAMLIT_SERVER_PORT="${APP_PORT}"

echo "[AEGIS] Starting read-only Streamlit dashboard on port ${APP_PORT}..."
exec streamlit run app.py \
    --server.port="${APP_PORT}" \
    --server.address="${STREAMLIT_SERVER_ADDRESS:-0.0.0.0}" \
    --server.headless=true
