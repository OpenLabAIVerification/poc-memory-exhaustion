#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-help}" in
 install) "${QWEN_PYTHON:-python3}" -m venv .venv-qwen; .venv-qwen/bin/pip install -r scripts/requirements-qwen.txt ;;
 prepare|compare|calibrate|train|report|summary) shift_command=$1; shift; exec .venv-qwen/bin/python scripts/qwen.py "$shift_command" "$@" ;;
 *) echo 'Usage: bash scripts/qwen.sh install | prepare | compare | calibrate | train | report RESULTS_DIRECTORY | summary RESULTS_DIRECTORY'; exit 2 ;;
esac
