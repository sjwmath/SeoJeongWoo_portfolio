#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

MODEL_PATH="$(.venv/bin/python -c 'import flyvis; print(flyvis.results_dir / "flow/0000/000")')"
if [[ ! -d "$MODEL_PATH" ]]; then
  .venv/bin/flyvis download-pretrained
fi

.venv/bin/python -m src.full_train_main "$@"
