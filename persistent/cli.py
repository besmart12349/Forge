from __future__ import annotations

import argparse
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .config import PersistentSettings, default_home
from .providers import ProviderError, ProviderRegistry

ROOT = Path(__file__).resolve().parent.parent
MODELFILE = ROOT / "persistent" / "Modelfile"
SERVICE_LABEL = "com.persistent.continuum-runtime"
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,239}$")


def install_model(base: str, tag: str) -> int:
    ollama = shutil.which("ollama")
    if not ollama:
        print("Ollama is not installed or not on PATH.")
        return 2
    if not MODEL_ID_RE.fullmatch(base) or not MODEL_ID_RE.fullmatch(tag):
        print("Invalid model identifier.")
        return 2
    print(f"Pulling base model: {base}")
    pulled = subprocess.run([ollama, "pull", base], check=False)
    if pulled.returncode:
        return pulled.returncode
    source = MODELFILE.read_text(encoding="utf-8")
    source = re.sub(r"(?m)^FROM\s+\S+\s*$", f"FROM {base}", source, count=1)
    home = default_home()
    model_dir = home / "Modelfiles"
    model_dir.mkdir(parents=True, exist_ok=True)
    definition = model_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", tag) + ".Modelfile")
    definition.write_text(source, encoding="utf-8")
    try:
        os.chmod(definition, 0o600)
    except OSError:
        pass
    print(f"Creating Recursive model profile: {tag}")
    created = subprocess.run([ollama, "create", tag, "-f", str(definition)], check=False)
    if created.returncode:
        return created.returncode
    registry = ProviderRegistry(home / "providers.json")
    profile = registry.get("ollama-local")
    profile["default_model"] = tag
    registry.upsert(profile, make_default=False)
    registry.set_default("ollama-local")
    settings = PersistentSettings.load(home / "settings.json")
    settings.update({"provider_id": "ollama-local", "model": tag}).save(home / "settings.json")
    print(f"Installed {tag}. Select it through the Continuum provider settings.")
    return 0


def doctor() -> int:
    settings = PersistentSettings.load(default_home() / "settings.json")
    registry = ProviderRegistry(default_home() / "providers.json")
    try:
        profile = registry.get(settings.provider_id)
        client = registry.client(settings.provider_id)
        models = client.list_models()
        model = settings.model or client.model
    except (ProviderError, ValueError) as exc:
        print(json.dumps({"provider_id": settings.provider_id, "error": str(exc)}, indent=2))
        return 1
    model_ready = bool(model) and (
        model in models or (not model.endswith(":latest") and model + ":latest" in models)
    )
    result = {
        "company": "Persistent",
        "model_family": "Recursive",
        "architecture": "Continuum",
        "provider_id": settings.provider_id,
        "provider_type": profile["type"],
        "connected": True,
        "model": model,
        "model_ready": model_ready,
        "available_models": len(models),
        "timezone": settings.timezone,
        "settings_home": str(default_home()),
    }
    print(json.dumps(result, indent=2))
    return 0 if model_ready else 1


def list_providers() -> int:
    registry = ProviderRegistry(default_home() / "providers.json")
    print(json.dumps(registry.list(), indent=2))
    return 0


def select_provider(provider_id: str, model: str | None) -> int:
    registry = ProviderRegistry(default_home() / "providers.json")
    try:
        registry.set_default(provider_id)
        settings = PersistentSettings.load(default_home() / "settings.json")
        settings.update({"provider_id": provider_id, "model": model or ""}).save(default_home() / "settings.json")
    except (ValueError, ProviderError) as exc:
        print(str(exc))
        return 2
    print(f"Default Continuum provider set to {provider_id}.")
    return 0


def set_timezone(name: str) -> int:
    path = default_home() / "settings.json"
    try:
        updated = PersistentSettings.load(path).update({"timezone": name})
    except ValueError as exc:
        print(str(exc))
        return 2
    updated.save(path)
    print(f"Continuum timezone set to {updated.timezone}.")
    return 0


def install_service() -> int:
    if platform.system() != "Darwin":
        print("Automatic login service installation is currently supported on macOS only.")
        return 2
    launchctl = shutil.which("launchctl")
    if not launchctl:
        print("launchctl is unavailable on this macOS installation.")
        return 2
    agents = Path.home() / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    home = default_home()
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    plist_path = agents / (SERVICE_LABEL + ".plist")
    payload = {
        "Label": SERVICE_LABEL,
        "ProgramArguments": [sys.executable, "-m", "persistent", "serve"],
        "WorkingDirectory": str(ROOT),
        "RunAtLoad": True,
        "KeepAlive": True,
        "EnvironmentVariables": {"PERSISTENT_HOME": str(home)},
        "StandardOutPath": str(logs / "continuum.log"),
        "StandardErrorPath": str(logs / "continuum-error.log"),
    }
    with plist_path.open("wb") as stream:
        plistlib.dump(payload, stream)
    try:
        os.chmod(plist_path, 0o600)
    except OSError:
        pass
    domain = f"gui/{os.getuid()}"
    subprocess.run([launchctl, "bootout", domain, str(plist_path)], capture_output=True, check=False)
    loaded = subprocess.run([launchctl, "bootstrap", domain, str(plist_path)], capture_output=True, text=True)
    if loaded.returncode:
        print(f"LaunchAgent file created at {plist_path}, but launchctl could not load it: {loaded.stderr.strip()}")
        return 1
    print(f"Continuum will start at login. LaunchAgent: {plist_path}")
    return 0


def uninstall_service() -> int:
    if platform.system() != "Darwin":
        print("Automatic login service removal is currently supported on macOS only.")
        return 2
    launchctl = shutil.which("launchctl")
    plist_path = Path.home() / "Library" / "LaunchAgents" / (SERVICE_LABEL + ".plist")
    if launchctl and plist_path.exists():
        subprocess.run([launchctl, "bootout", f"gui/{os.getuid()}", str(plist_path)], capture_output=True, check=False)
    if plist_path.exists():
        plist_path.unlink()
    print("Continuum login service removed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="persistent", description="Continuum runtime for Recursive models.")
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install-model", help="Install a base model as a Recursive Ollama model profile.")
    install.add_argument("--base", default="gemma4:e2b", help="Any model tag already supported by Ollama.")
    install.add_argument("--tag", default="recursive-gemma4-e2b", help="Name for the resulting Recursive model tag.")
    commands.add_parser("serve", help="Start Continuum and its always-on workflow scheduler.")
    commands.add_parser("doctor", help="Check the active model provider and model.")
    commands.add_parser("providers", help="List configured model provider profiles.")
    select = commands.add_parser("select-provider", help="Set the active model provider and optional model.")
    select.add_argument("provider_id")
    select.add_argument("--model", default=None)
    commands.add_parser("install-service", help="Start Continuum automatically at macOS user login.")
    commands.add_parser("uninstall-service", help="Remove Continuum's macOS login service.")
    timezone_parser = commands.add_parser("set-timezone", help="Set the IANA timezone used by Continuum.")
    timezone_parser.add_argument("timezone")
    args = parser.parse_args()

    if args.command == "install-model":
        return install_model(args.base, args.tag)
    if args.command == "doctor":
        return doctor()
    if args.command == "providers":
        return list_providers()
    if args.command == "select-provider":
        return select_provider(args.provider_id, args.model)
    if args.command == "install-service":
        return install_service()
    if args.command == "uninstall-service":
        return uninstall_service()
    if args.command == "set-timezone":
        return set_timezone(args.timezone)
    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("uvicorn is required. Install Forge's Python requirements first.")
            return 2
        uvicorn.run("persistent.api:app", host="127.0.0.1", port=8766, log_level="info")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
