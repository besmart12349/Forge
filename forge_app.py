"""Forge entry point: the existing app plus the first-run setup menu.

Run with: uvicorn forge_app:app. server.py is unchanged; this module adds the setup API,
serves setup.js, and injects it into the page so the menu appears until setup is completed.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse

from server import app
from setup_api import router

ROOT = Path(__file__).resolve().parent
_TAG = '<script src="/setup.js" defer></script>'


def index() -> HTMLResponse:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    if "/setup.js" not in html:
        html, count = re.subn(r"(?i)</body>", lambda m: _TAG + m.group(0), html, count=1)
        if not count:
            html += _TAG
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


def setup_script() -> FileResponse:
    return FileResponse(ROOT / "setup.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})


# Register ahead of anything server.py defined, including a possible catch-all static mount.
_before = len(app.router.routes)
app.include_router(router)
app.add_api_route("/", index, methods=["GET"], include_in_schema=False)
app.add_api_route("/setup.js", setup_script, methods=["GET"], include_in_schema=False)
_new = app.router.routes[_before:]
del app.router.routes[_before:]
app.router.routes[0:0] = _new
