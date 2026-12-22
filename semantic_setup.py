#!/usr/bin/env python3
"""Class semantic labels for converted assets (Isaac Sim).

  py -3.10 semantic_setup.py config   <asset.usda | folder> ...   then edit <asset>/analysis/asset_config.json
  py -3.10 semantic_setup.py build    <asset.usda | folder> ...
  py -3.10 semantic_setup.py validate <asset.usda | folder> ...

Writes semantics.usda and adds it as a sublayer of the main asset.
Requires usd-core with UsdSemantics. Keep physics_setup.py in the same folder.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pxr import Sdf, Usd, UsdSemantics

import asset_config
from physics_setup import find_assets, open_asset

TAXONOMY = "class"
LABEL_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


def make_config(usd: Path, reset: bool) -> None:
    """Create asset_config.json if missing; reset replaces the semantics section and clears reviewed."""
    full = asset_config.read(usd)
    if asset_config.config_path(usd).is_file() and not reset:
        return
    if reset:
        full["semantics"], full["reviewed"] = asset_config.default_semantics(usd), False
    asset_config.write(usd, full)


def load_label(usd: Path) -> str:
    """Read and check the reviewed class label."""
    full = asset_config.read(usd)
    if full.get("reviewed") is not True:
        raise ValueError("reviewed is not true")
    label = full.get("semantics", {}).get("class")
    if not isinstance(label, str) or not LABEL_PATTERN.fullmatch(label):
        raise ValueError(f"invalid class label: {label!r}")
    return label


def build(usd: Path) -> None:
    """Regenerate semantics.usda and sublayer it into the asset."""
    label = load_label(usd)
    _, root = open_asset(usd)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage = Usd.Stage.Open(layer)
    prim = stage.OverridePrim(root.GetPath())
    UsdSemantics.LabelsAPI.Apply(prim, TAXONOMY).CreateLabelsAttr([label])
    output = usd.parent / "semantics.usda"
    layer.Export(str(output))
    loaded = Sdf.Layer.Find(str(output))
    if loaded:
        loaded.Reload(force=True)
    main_layer = Sdf.Layer.FindOrOpen(str(usd))
    if "./semantics.usda" not in main_layer.subLayerPaths:
        main_layer.subLayerPaths.append("./semantics.usda")
        main_layer.Save()


def validate(usd: Path) -> None:
    """Check the composed label against the config."""
    label = load_label(usd)
    _, root = open_asset(usd)
    attr = UsdSemantics.LabelsAPI(root, TAXONOMY).GetLabelsAttr()
    found = list(attr.Get() or []) if attr else []
    if not root.HasAPI(UsdSemantics.LabelsAPI, TAXONOMY) or found != [label]:
        raise ValueError(f"expected class '{label}', found {found}; run build")


def main() -> int:
    """Parse arguments and process every asset, continuing past failures."""
    parser = argparse.ArgumentParser(description="Class semantic labels for converted assets.")
    parser.add_argument("command", choices=["config", "build", "validate"])
    parser.add_argument("assets", nargs="+", type=Path, help="asset .usda files or folders")
    parser.add_argument("--reset", action="store_true", help="config: replace the existing config")
    args = parser.parse_args()
    try:
        assets = find_assets(args.assets)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 2
    failed = 0
    for usd in assets:
        try:
            if args.command == "config":
                make_config(usd, args.reset)
            elif args.command == "build":
                build(usd)
            else:
                validate(usd)
            print(f"OK   {args.command} {usd.name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {args.command} {usd.name}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
