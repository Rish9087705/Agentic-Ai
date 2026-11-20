#!/usr/bin/env bash
# One-click launcher: installs on first run, then starts the app.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    PY=$(command -v python3 || command -v python)
    "$PY" install.py
fi
exec .venv/bin/python main.py "$@"
