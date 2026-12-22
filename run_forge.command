#!/bin/zsh
# Forge launcher: double-click on macOS (Apple silicon, Python 3.11+).
set -e
cd "$(dirname "$0")"
URL="http://127.0.0.1:8765"

fail() {
  echo ""
  echo "Forge could not start: $1"
  read -r "?Press Return to close this window. "
  exit 1
}

PY="${PYTHON:-python3}"

# Reuse the port only when its status endpoint identifies this exact Persistent app.
if curl -fsS -o /dev/null --max-time 2 "$URL/" 2>/dev/null; then
  status_response="$(curl -fsS --max-time 2 "$URL/api/status" 2>/dev/null)" \
    || fail "Port 8765 is occupied by a service that does not identify itself as Forge Persistent. Stop that service and retry."
  if printf '%s' "$status_response" | "$PY" -c 'import json,sys; data=json.load(sys.stdin); sys.exit(0 if data.get("app") == sys.argv[1] else 1)' "Forge — Persistent"; then
    open "$URL"
    exit 0
  fi
  fail "Port 8765 is occupied by a different application, not Forge Persistent. Stop that service and retry."
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || fail "Python 3.11 or later is required. Install it with: brew install python@3.11"
"$PY" -c 'import lzma' 2>/dev/null \
  || fail "This Python was built without lzma support, which datasets needs. Reinstall Python with: brew install xz && brew reinstall python@3.11"

if [[ ! -x .venv/bin/python ]]; then
  "$PY" -m venv .venv || fail "Could not create the local Python environment in .venv."
fi

if ! .venv/bin/python -c 'import fastapi, uvicorn, multipart, psutil, datasets, importlib.util as u; assert u.find_spec("mlx_lm") and u.find_spec("minisweagent") and u.find_spec("swebench")' >/dev/null 2>&1; then
  echo "Installing Forge dependencies (first run only, this can take a few minutes)…"
  .venv/bin/python -m pip install --upgrade pip --quiet
  .venv/bin/python -m pip install -r requirements.txt || fail "Dependency installation failed. See the messages above."
fi

.venv/bin/python -m uvicorn forge_app:app --app-dir . --host 127.0.0.1 --port 8765 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null' EXIT INT TERM

# Wait until the server answers before opening the browser.
for _ in {1..60}; do
  curl -fsS -o /dev/null "$URL/" 2>/dev/null && break
  kill -0 "$server_pid" 2>/dev/null || fail "The Forge server exited during startup."
  sleep 0.5
done
open "$URL"
wait "$server_pid"
