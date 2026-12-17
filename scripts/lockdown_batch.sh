#!/usr/bin/env bash
set -euo pipefail
cd "$1"
exec "${LOCKDOWN_PYTHON:-.venv-lockdown/bin/python}" scripts/capacity.py execute "$2"
