#!/usr/bin/env bash
# 실행 화면을 띄운다. 저장소 어디에서 불러도 된다.
#
#   bash scripts/ui.sh            이 컴퓨터에서만 열림: http://127.0.0.1:8000
#   bash scripts/ui.sh --lan      집 안의 다른 컴퓨터에서도 열림
#   bash scripts/ui.sh --port 8080
#
# 끄려면 Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=src exec .venv/bin/python -m kmec.serve "$@"
