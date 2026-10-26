#!/bin/zsh
set -e
cd "$(dirname "$0")"

if curl -fsS -o /dev/null http://127.0.0.1:8765/; then
  open http://127.0.0.1:8765
  exit 0
fi

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi

if ! .venv/bin/python -c 'import fastapi, uvicorn, multipart, psutil, importlib.util; assert importlib.util.find_spec("mlx_lm") and importlib.util.find_spec("datasets") and importlib.util.find_spec("minisweagent") and importlib.util.find_spec("swebench")' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi

.venv/bin/python -m uvicorn server:app --app-dir . --host 127.0.0.1 --port 8765 &
server_pid=$!
sleep 1
open http://127.0.0.1:8765
wait "$server_pid"
