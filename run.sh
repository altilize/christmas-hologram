#!/usr/bin/env bash
# Create the virtual environment on first run, then start the app.
cd "$(dirname "$0")" || exit 1
if ! .venv/bin/python -c 'import mediapipe, moderngl, pygame' 2>/dev/null; then
  echo "Setting up the virtual environment (first run only)..."
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt || exit 1
fi
exec .venv/bin/python main.py "$@"
