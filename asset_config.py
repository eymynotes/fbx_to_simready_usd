"""Shared per-asset config: <asset>\\analysis\\asset_config.json holds the physics and semantics settings and one reviewed flag."""
from __future__ import annotations

import json
import re
from pathlib import Path

CONFIG_NAME = "asset_config.json"


def write_json(path: Path, data: dict) -> None:
    """Write JSON through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def config_path(usd: Path) -> Path:
    """Config file of one asset."""
    return usd.parent / "analysis" / CONFIG_NAME


def default_semantics(usd: Path) -> dict:
    """Default semantics section: the class is the asset name until the user sets the category."""
    return {"_help": "Set class to the object category (lowercase, _ only), e.g. cup.",
            "class": re.sub(r"[^a-z0-9_]+", "_", usd.stem.lower())}


def _legacy(usd: Path) -> dict | None:
    """Build a config from the old physics_config.json / semantics_config.json files, if they exist."""
    old_physics = usd.parent / "physics_analysis" / "physics_config.json"
    old_semantics = usd.parent / "semantics_analysis" / "semantics_config.json"
    if not old_physics.is_file() and not old_semantics.is_file():
        return None
    config = {"asset": usd.name, "reviewed": True, "physics": None, "semantics": default_semantics(usd)}
    if old_physics.is_file():
        physics = json.loads(old_physics.read_text(encoding="utf-8"))
        config["reviewed"] &= physics.get("reviewed") is True
        for item in physics.get("rigid_bodies", []) + physics.get("colliders", []):
            item.pop("review_required", None)
        config["physics"] = {k: v for k, v in physics.items() if k not in ("schema_version", "asset", "reviewed")}
    else:
        config["reviewed"] = False
    if old_semantics.is_file():
        semantics = json.loads(old_semantics.read_text(encoding="utf-8"))
        config["reviewed"] &= semantics.get("reviewed") is True
        config["semantics"]["class"] = semantics.get("class", config["semantics"]["class"])
    else:
        config["reviewed"] = False
    return config


def read(usd: Path) -> dict:
    """Read the asset config; falls back to the old per-tool files, then to an empty default (not written)."""
    for path in (config_path(usd), usd.parent / CONFIG_NAME):  # the second is where earlier versions put it
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return _legacy(usd) or {"asset": usd.name, "reviewed": False, "physics": None, "semantics": default_semantics(usd)}


def write(usd: Path, config: dict) -> None:
    """Save the asset config."""
    write_json(config_path(usd), config)
