#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-help}" in
 prover-capacity) shift; exec "${LOCKDOWN_PYTHON:-.venv-lockdown/bin/python}" scripts/prover_capacity.py "$@" ;;
 prepare-qwen) exec "${LOCKDOWN_PYTHON:-.venv-lockdown/bin/python}" scripts/qwen_lockdown.py prepare "${2:-configs/lockdown-qwen.json}" ;;
 submit-capacity) shift; exec python3 scripts/capacity.py submit "$@" ;;
 status) shift; exec python3 scripts/capacity.py status "$@" ;;
 install) "${LOCKDOWN_PYTHON:-python3}" -m venv .venv-lockdown; .venv-lockdown/bin/pip install -r scripts/requirements-lockdown.txt ;;
 run|pace) exec "${LOCKDOWN_PYTHON:-.venv-lockdown/bin/python}" scripts/lockdown.py "$1" "${2:-configs/lockdown.json}" ;;
 summary) if [[ -f "${2:?Missing run directory}/submission.json" ]]; then exec python3 scripts/capacity.py summary "$2"; else exec python3 scripts/lockdown.py summary "$2"; fi ;;
 *) echo 'Usage: bash scripts/lockdown.sh install | run [CONFIG] | pace [CONFIG] | summary RUN_DIRECTORY'; exit 2 ;;
esac
