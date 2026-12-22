#!/usr/bin/env python3
"""FBX to finished USD asset in two steps.

  py -3.10 convert_fbx.py convert <fbx file | folder> <output folder> [fbx_to_usd options]
      Converts FBX to USD and creates <asset>\\analysis\\asset_config.json (physics + semantics) for each asset.
  (edit each asset_config.json, then set "reviewed": true)
  py -3.10 convert_fbx.py build <output folder | asset.usda> ... [--class-list class_list.json] [--strict]
      Builds physics.usda and semantics.usda, then validates the asset. Nothing is written if reviewed is not true.

Extra options after the output folder, such as --recursive or --no-instancing, go to fbx_to_usd.py.
Keep fbx_to_usd.py, fbx_ingest_audit.py, physics_setup.py, semantic_setup.py, asset_validation.py and asset_config.py in one folder.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import asset_validation
import physics_setup
import semantic_setup
from physics_setup import find_assets


def make_configs(output: Path) -> int:
    """Create or update asset_config.json for every asset in the output folder; returns the failure count."""
    failed = 0
    for usd in find_assets([output]):
        try:
            physics_setup.run("config", usd, False)
            semantic_setup.make_config(usd, False)
            print(f"OK   config {usd.parent.name}\\analysis\\asset_config.json")
        except Exception as exc:
            failed += 1
            print(f"FAIL config {usd.name}: {exc}")
    return failed


def convert(args: argparse.Namespace, extra: list) -> int:
    """Run the FBX converter, then create the asset configs."""
    import fbx_to_usd  # imported here so build works without the FBX SDK

    code = fbx_to_usd.main([str(args.input), "--output", str(args.output)] + extra)
    if "--dry-run" in extra:
        return code
    try:
        failed = make_configs(args.output)
    except FileNotFoundError:
        print("ERROR: no converted assets found")
        return max(code, 2)
    print("\nNext: edit each asset_config.json (mass, friction, class), set reviewed to true, then run build.")
    return 2 if failed else (0 if code <= 1 else code)


def build(args: argparse.Namespace) -> int:
    """Build physics and semantics for each asset, then validate it."""
    try:
        assets = find_assets(args.assets)
        class_list = asset_validation.load_class_list(args.class_list)
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}")
        return 2
    bad = False
    for usd in assets:
        print(f"\n{usd.name}")
        try:
            physics_setup.build(usd)
            semantic_setup.build(usd)
        except Exception as exc:
            bad = True
            print("  FAIL build - " + str(exc).replace("\n", "\n  "))
            continue
        print("  PASS build - physics.usda and semantics.usda written")
        results = asset_validation.run_checks(usd, class_list)
        for name, status, message in results:
            print(f"  {status} {name} - {message}")
        failed = any(s == asset_validation.FAIL or (args.strict and s == asset_validation.WARN) for _, s, _ in results)
        bad |= failed
        print(f"  RESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if bad else 0


def main() -> int:
    """Parse arguments and run the chosen step."""
    parser = argparse.ArgumentParser(description="FBX to finished USD asset: convert, then build.")
    sub = parser.add_subparsers(dest="command", required=True)
    conv = sub.add_parser("convert", help="FBX to USD, then create asset_config.json")
    conv.add_argument("input", type=Path, help="FBX file or folder")
    conv.add_argument("output", type=Path, help="output folder")
    built = sub.add_parser("build", help="build physics and semantics, then validate")
    built.add_argument("assets", nargs="+", type=Path, help="output folder or asset .usda files")
    built.add_argument("--class-list", type=Path, help="JSON list of allowed class labels")
    built.add_argument("--strict", action="store_true", help="treat WARN as FAIL")
    args, extra = parser.parse_known_args()
    if args.command == "convert":
        return convert(args, extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
