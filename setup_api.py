"""HTTP routes for first-run setup, mounted onto the existing Forge app by forge_app.py."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import setup_profile as sp

router = APIRouter()


class SetupRequest(BaseModel):
    display_name: str = Field(default="", max_length=80)
    email: str = Field(default="", max_length=200)
    hf_username: str = Field(default="", max_length=80)
    runtime: str = Field(max_length=40)
    runtime_choice: str = Field(default="", max_length=40)
    endpoint: str | None = Field(default=None, max_length=500)
    model: str = Field(default="", max_length=240)
    ssh_host: str = Field(default="", max_length=255)


@router.get("/api/setup")
def get_setup() -> dict[str, Any]:
    profile = sp.load_profile()
    detected = sp.detect_all()
    return {"completed": profile is not None, "profile": profile, "detected": detected}


@router.post("/api/setup")
def save_setup(body: SetupRequest) -> dict[str, Any]:
    try:
        profile = sp.save_profile(body.model_dump(), sp.detect_all())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"completed": True, "profile": profile}


@router.delete("/api/setup")
def reset_setup() -> dict[str, bool]:
    sp.reset_profile()
    return {"completed": False}
