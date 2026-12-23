# Forge MCP: connect Claude desktop to Forge

`forge_mcp.py` is a local MCP server. Claude desktop launches it on your Mac and it controls Forge
through Forge's own localhost API (`http://127.0.0.1:8765`). It does not change `server.py` or
`forge_app.py`.

## 1. Install the MCP dependencies

From the repo folder, in the same virtual environment `run_forge.command` uses:

```bash
.venv/bin/python -m pip install -r requirements-mcp.txt
```

## 2. Start Forge

```bash
./run_forge.command
```

Forge must be running for the tools to work.

## 3. Add the server to Claude desktop

Open `~/Library/Application Support/Claude/claude_desktop_config.json` (create it if missing) and add
the `forge` entry. Replace `/ABSOLUTE/PATH/TO/forge-persistent` with the real path:

```json
{
  "mcpServers": {
    "forge": {
      "command": "/ABSOLUTE/PATH/TO/forge-persistent/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/forge-persistent/forge_mcp.py"],
      "env": { "FORGE_URL": "http://127.0.0.1:8765" }
    }
  }
}
```

Quit and reopen Claude desktop. The `forge` tools should appear in the tools menu.

## 4. Grant Screen Recording (for `forge_screenshot`)

System Settings > Privacy & Security > Screen & System Audio Recording: allow **Claude**. Restart
Claude after granting it.

## Tools

| Tool | What it does | Needs `confirm=true`? |
| --- | --- | --- |
| `forge_status` | Health and status | No |
| `forge_routes` | Lists every endpoint from the live schema; takes a filter | No |
| `forge_call` | Calls any `/api/` endpoint | Yes, for POST, PUT, PATCH, DELETE |
| `forge_list_jobs` / `forge_get_job` | Job list and details, with logs | No |
| `forge_control_job` | Pause or resume; cancel | Cancel only |
| `forge_wait_job` | Waits for a job to finish, up to 30 minutes per call | No |
| `forge_start_training` | Starts a training run | Yes |
| `forge_start_export` | Starts an export | Yes |
| `forge_screenshot` | Captures the Mac screen (macOS only) | No |

## Safety rules

- Forge listens only on 127.0.0.1 and the MCP talks to Claude over stdio, so nothing is exposed to the network.
- Every change needs `confirm=true`. Claude must ask you before it sets that flag.
- These endpoints are blocked for MCP access. Use the app for them:
  - `/api/update/*` (replaces Forge's code)
  - `/api/setup/install*` and `/api/deps/install*` (installs software)
  - `/api/compute/ssh-setup` (opens SSH access)
- The MCP does not store Hugging Face or other tokens. Any token you pass goes to Forge in that request only.

Responses over 40,000 characters are cut and marked `truncated`. Set `FORGE_MCP_MAX_CHARS` to change the limit.

## Tests

```bash
.venv/bin/python -m unittest tests.test_forge_mcp -v
```

The tests use a mock Forge, so they run without MLX or the Forge app.
