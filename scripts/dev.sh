#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

case "${1:-check}" in
  backend)
    uv run uvicorn eaap.main:app --reload --app-dir src --host 127.0.0.1 --port 8000
    ;;
  frontend)
    uv run streamlit run frontend/app.py
    ;;
  demo)
    uv run python scripts/run_demo.py
    ;;
  check)
    uv run ruff check src tests frontend scripts
    uv run mypy src
    uv run pytest --cov=eaap --cov-report=term-missing
    ;;
  *)
    echo "Usage: $0 {backend|frontend|demo|check}"
    exit 1
    ;;
esac
