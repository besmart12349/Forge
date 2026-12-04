"""Export identity metadata without corrupting model architecture or provenance."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


_HF_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            result.append(text)
    return result


def _safe_source(source_model: str | None) -> tuple[str | None, str]:
    source = str(source_model or "").strip()
    if not source:
        return None, "Not supplied"
    if _HF_ID.fullmatch(source):
        return source, source
    # Never leak a local machine path into a public model card.
    name = Path(source).name or "local checkpoint"
    return None, f"Local checkpoint ({name}; local path omitted)"


def _architecture(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "model_type", "architectures", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "vocab_size",
        "max_position_embeddings", "tie_word_embeddings",
    )
    return {key: config[key] for key in keys if key in config}


def _yaml_value(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _render_card(metadata: dict[str, Any], source_label: str, source_id: str | None,
                 architecture: dict[str, Any]) -> str:
    lines = ["---"]
    if metadata.get("license"):
        lines.append("license: " + _yaml_value(metadata["license"]))
    if metadata.get("pipeline_tag"):
        lines.append("pipeline_tag: " + _yaml_value(metadata["pipeline_tag"]))
    if metadata.get("languages"):
        lines.append("language:")
        lines.extend("- " + _yaml_value(item) for item in metadata["languages"])
    if source_id:
        lines.append("base_model: " + _yaml_value(source_id))
    if metadata.get("tags"):
        lines.append("tags:")
        lines.extend("- " + _yaml_value(item) for item in metadata["tags"])
    lines.extend(["---", "", "# " + metadata["name"], ""])
    if metadata.get("description"):
        lines.extend([metadata["description"], ""])
    lines.extend(["## Model details", ""])
    if metadata.get("author"):
        lines.append("- **Creator:** " + metadata["author"])
    if metadata.get("version"):
        lines.append("- **Version:** " + metadata["version"])
    if metadata.get("pipeline_tag"):
        lines.append("- **Task:** " + metadata["pipeline_tag"])
    if metadata.get("license"):
        lines.append("- **License:** " + metadata["license"])
    if metadata.get("website"):
        lines.append("- **Project:** " + metadata["website"])
    if metadata.get("languages"):
        lines.append("- **Languages:** " + ", ".join(metadata["languages"]))
    lines.extend(["", "## Architecture", ""])
    if architecture:
        for key, value in architecture.items():
            lines.append("- **" + key + ":** " + json.dumps(value, ensure_ascii=False))
        lines.append("")
        lines.append("Architecture and tokenizer compatibility fields are retained from the source checkpoint.")
    else:
        lines.append("Architecture details were not available in the exported model config.")
    lines.extend(["", "## Base model and provenance", "",
                  "Source checkpoint: **" + source_label + "**.",
                  "This export retains the source checkpoint's architecture and records its lineage. "
                  "A new display name or model card does not make the underlying weights independently trained.",
                  ""])
    if metadata.get("system_prompt"):
        lines.extend([
            "## Recommended default system prompt",
            "",
            "The following prompt is included as Forge metadata for clients that choose to read and apply it. "
            "It is not embedded into the model weights and is not automatically enforced by every inference runtime.",
            "",
            *["    " + line for line in metadata["system_prompt"].splitlines()],
            "",
        ])
    if metadata.get("notes"):
        lines.extend(["## Additional notes", "", metadata["notes"], ""])
    if metadata.get("tags"):
        lines.extend(["## Tags", "", ", ".join(metadata["tags"]), ""])
    lines.append("## Exported with Forge")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def apply_export_metadata(target_path: str | Path, metadata: dict[str, Any],
                          source_model: str | None = None, repo_id: str | None = None,
                          output_format: str = "mlx",
                          source_type: str = "base_model") -> dict[str, Any]:
    """Write a model manifest/card and sanitize local source paths in config metadata.

    Model architecture fields (model_type, architectures, dimensions, tokenizer
    data, and weights) are deliberately not rewritten.
    """
    target = Path(target_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Export output does not exist: {target}")

    name = str(metadata.get("name") or "Forge model").strip() or "Forge model"
    clean = {
        "name": name,
        "description": str(metadata.get("description") or "").strip(),
        "author": str(metadata.get("author") or "").strip(),
        "version": str(metadata.get("version") or "").strip(),
        "license": str(metadata.get("license") or "").strip(),
        "pipeline_tag": str(metadata.get("pipeline_tag") or "").strip(),
        "languages": _as_list(metadata.get("languages")),
        "tags": _as_list(metadata.get("tags")),
        "website": str(metadata.get("website") or "").strip(),
        "system_prompt": str(metadata.get("system_prompt") or "").strip(),
        "notes": str(metadata.get("notes") or "").strip(),
    }
    if clean["website"] and not clean["website"].startswith(("https://", "http://")):
        raise ValueError("Project URL must begin with https:// or http://.")

    source_id, source_label = _safe_source(source_model)
    is_directory = target.is_dir()
    if is_directory:
        model_dir = target
        metadata_path = model_dir / "forge_model_metadata.json"
        card_path = model_dir / "README.md"
    else:
        metadata_path = target.with_name(target.name + ".metadata.json")
        card_path = target.with_name(target.name + ".README.md")

    config: dict[str, Any] = {}
    config_path = model_dir / "config.json" if is_directory else None
    if config_path and config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Exported config.json could not be read for metadata finalization.") from exc
        if not isinstance(loaded, dict):
            raise ValueError("Exported config.json must contain a JSON object.")
        config = loaded
        # Replace cache/local paths used as display identity, not architecture.
        config["_name_or_path"] = repo_id or name
        if "name_or_path" in config:
            config["name_or_path"] = repo_id or name
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    architecture = _architecture(config)
    manifest = {
        "schema_version": 1,
        "identity": clean,
        "provenance": {
            "source_model": source_id,
            "source_label": source_label,
            "source_type": source_type,
            "base_model": source_id,
            "destination_repo": repo_id,
        },
        "architecture": architecture,
        "export": {"format": output_format},
        "system_prompt": {
            "value": clean["system_prompt"],
            "application": "Client-side recommendation; runtimes must explicitly apply this prompt.",
        },
    }
    metadata_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    card_path.write_text(_render_card(clean, source_label, source_id, architecture), encoding="utf-8")
    return {
        "metadata_path": str(metadata_path),
        "model_card_path": str(card_path),
        "architecture": architecture,
        "base_model": source_id,
    }


def publish_to_hub(model_dir: str | Path, repo_id: str, token: str | None = None) -> str:
    """Publish a fully finalized directory, including its model card, to the Hub."""
    directory = Path(model_dir).expanduser().resolve()
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ValueError("The finalized Hugging Face export directory is missing config.json.")
    if not _HF_ID.fullmatch(repo_id):
        raise ValueError("Hugging Face repository must be account/model.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Hugging Face publishing requires huggingface_hub in Forge's environment.") from exc
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(directory),
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message=f"Publish {directory.name} with Forge model metadata",
    )
    return "https://huggingface.co/" + repo_id
