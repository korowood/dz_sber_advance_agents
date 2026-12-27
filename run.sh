#!/usr/bin/env bash
# Воспроизводимый запуск: сценарии без сети либо живой GigaChat.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  rm -rf .venv
  if ! python3 -m venv .venv; then
    rm -rf .venv
    python3 -m venv --without-pip .venv
  fi
fi

if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
fi

if ! .venv/bin/python -c "import langchain_core, pytest" >/dev/null 2>&1; then
  .venv/bin/python -m pip install -q -r requirements.txt
fi

# shellcheck disable=SC1091
source .venv/bin/activate
export PYTHONPATH=src

cmd="${1:-scenarios}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$cmd" in
  scenarios)
    python -m scout_agent.scenarios "$@"
    ;;
  demo)
    python -m scout_agent.cli demo "$@"
    ;;
  test)
    python -m pytest -q "$@"
    ;;
  *)
    echo "Использование: ./run.sh [scenarios|demo|test]" >&2
    exit 2
    ;;
esac
