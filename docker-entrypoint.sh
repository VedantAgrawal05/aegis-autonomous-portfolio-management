#!/usr/bin/env bash
set -euo pipefail

DB_PATH="${AEGIS_DB_PATH:-/app/data/aegis_portfolio.db}"
echo "[AEGIS] Validating pre-generated simulation database at: ${DB_PATH}"

if [ ! -f "$DB_PATH" ]; then
    echo "[AEGIS] ERROR: Pre-generated SQLite database not found at '${DB_PATH}'." >&2
    echo "[AEGIS] Please rebuild the Docker image (docker build -t aegis .) so build-time simulation completes." >&2
    exit 1
fi

COMPLETED_COUNT="$(python -c "
import sqlite3, sys
path = sys.argv[1]
try:
    conn = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    row = conn.execute(\"SELECT COUNT(*) FROM simulation_runs WHERE status = 'COMPLETED'\").fetchone()
    conn.close()
    print(int(row[0]) if row else 0)
except Exception as exc:
    print(f'ERROR:{exc}', file=sys.stderr)
    print(-1)
" "$DB_PATH")"

if [ "${COMPLETED_COUNT}" -lt 2 ]; then
    echo "[AEGIS] ERROR: Database '${DB_PATH}' has ${COMPLETED_COUNT} completed simulation runs (expected >= 2)." >&2
    echo "[AEGIS] Please rebuild the Docker image (docker build -t aegis .) to regenerate valid simulation runs." >&2
    exit 1
fi

echo "[AEGIS] Validated ${COMPLETED_COUNT} completed simulation runs; skipping startup simulation."

APP_PORT="${PORT:-${STREAMLIT_SERVER_PORT:-8501}}"
export STREAMLIT_SERVER_PORT="${APP_PORT}"

echo "[AEGIS] Starting read-only Streamlit dashboard on 0.0.0.0:${APP_PORT}..."
exec streamlit run app.py \
    --server.port="${APP_PORT}" \
    --server.address="${STREAMLIT_SERVER_ADDRESS:-0.0.0.0}" \
    --server.headless=true
