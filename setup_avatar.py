"""Profile picture storage: one image at forge-data/avatar.bin, validated by file signature."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

import setup_profile as sp

router = APIRouter()
AVATAR_PATH = sp.ROOT / "forge-data" / "avatar.bin"
MAX_BYTES = 1_500_000


def detect_type(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def save_avatar(data: bytes, path: Path | None = None) -> str:
    path = path or AVATAR_PATH
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Picture must be an image under 1.5 MB.")
    kind = detect_type(data)
    if kind is None:
        raise ValueError("Use a PNG, JPEG, or WebP image.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return kind


@router.get("/api/profile/avatar")
def get_avatar() -> Response:
    try:
        data = AVATAR_PATH.read_bytes()
    except OSError:
        # No picture is a normal state, not an error: 204 keeps the browser console clean,
        # and the UI falls back to initials when the image does not load.
        return Response(status_code=204, headers={"Cache-Control": "no-cache"})
    return Response(data, media_type=detect_type(data) or "application/octet-stream",
                    headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})


@router.post("/api/profile/avatar")
async def set_avatar(request: Request) -> dict[str, bool]:
    # Enforce the limit on actual bytes, even if the client omits Content-Length.
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError as exc:
        raise HTTPException(400, "Content-Length must be a number.") from exc
    if declared > MAX_BYTES:
        raise HTTPException(413, "Picture must be under 1.5 MB.")
    data = await request.body()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Picture must be under 1.5 MB.")
    try:
        save_avatar(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"ok": True}


@router.delete("/api/profile/avatar")
def delete_avatar() -> dict[str, bool]:
    AVATAR_PATH.unlink(missing_ok=True)
    return {"ok": True}
