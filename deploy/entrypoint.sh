#!/bin/sh
set -eu
ROLE="${ROLE:-api}"
case "$ROLE" in
  api)
    exec uvicorn app.api.server:app --host 0.0.0.0 --port "${PORT:-8010}" --workers 1
    ;;
  worker)
    exec python scripts/worker.py
    ;;
  *)
    echo "unknown ROLE: $ROLE" >&2
    exit 1
    ;;
esac
