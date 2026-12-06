FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AEGIS_DB_PATH=/app/data/aegis_portfolio.db \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Create isolated non-root runtime user and separate data directory
RUN useradd --create-home --shell /bin/bash aegis \
    && mkdir -p /app/data \
    && chown -R aegis:aegis /app

# Install exact pinned dependencies first to maximize layer caching
COPY --chown=aegis:aegis requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy modular application, configuration, datasets, and test suite
COPY --chown=aegis:aegis app.py pytest.ini /app/
COPY --chown=aegis:aegis .streamlit /app/.streamlit
COPY --chown=aegis:aegis datasets /app/datasets
COPY --chown=aegis:aegis src /app/src
COPY --chown=aegis:aegis tests /app/tests
COPY --chown=aegis:aegis docker-entrypoint.sh /app/docker-entrypoint.sh

RUN sed -i 's/\r$//' /app/docker-entrypoint.sh \
    && chmod +x /app/docker-entrypoint.sh \
    && chown -R aegis:aegis /app

USER aegis

# Pre-generate the deterministic 50-client x 504-day simulation database at build time
RUN python -m src.simulation.cli --db-path /app/data/aegis_portfolio.db

EXPOSE 8501 10000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('STREAMLIT_SERVER_PORT') or '8501'; urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=3)" || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
