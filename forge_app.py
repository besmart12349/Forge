"""Forge entry point: the existing app plus the first-run setup menu.

Run with: uvicorn forge_app:app. server.py is unchanged; this module adds the setup, installer, and
profile-picture APIs, serves setup.js, and injects it into the page so the menu appears until setup is completed.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse

from server import app
from setup_api import router as setup_router
from setup_avatar import router as avatar_router
from setup_install import router as install_router
from deps import router as deps_router

ROOT = Path(__file__).resolve().parent
# Scripts injected into the page, in order. Each is served from the project folder with no-store caching.
_SCRIPTS = ("setup.js", "deps_notice.js", "training_ui.js")
_TAGS = "".join('<script src="/%s" defer></script>' % name for name in _SCRIPTS)


def index() -> HTMLResponse:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    if "/setup.js" not in html:
        html, count = re.subn(r"(?i)</body>", lambda m: _TAGS + m.group(0), html, count=1)
        if not count:
            html += _TAGS
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


def _script(name: str):
    def serve() -> FileResponse:
        return FileResponse(ROOT / name, media_type="text/javascript", headers={"Cache-Control": "no-store"})
    serve.__name__ = "script_" + name.replace(".", "_")
    return serve


# Register ahead of anything server.py defined, including a possible catch-all static mount.
_before = len(app.router.routes)
for _router in (setup_router, install_router, avatar_router, deps_router):
    app.include_router(_router)
app.add_api_route("/", index, methods=["GET"], include_in_schema=False)
for _name in _SCRIPTS:
    app.add_api_route("/" + _name, _script(_name), methods=["GET"], include_in_schema=False)
_new = app.router.routes[_before:]
del app.router.routes[_before:]
app.router.routes[0:0] = _new
