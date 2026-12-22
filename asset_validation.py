#!/usr/bin/env python3
"""Read-only validation of a finished USD asset (structure, naming, geometry, materials, physics, semantics).

  py -3.10 asset_validation.py <asset.usda | folder> ... [--class-list class_list.json] [--strict]

PASS / WARN / FAIL per check. Exit code: 0 = no FAIL, 1 = FAIL (or WARN with --strict), 2 = usage error.
Results are printed only; no files are written. Keep physics_setup.py in the same folder.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade, UsdUtils

from physics_setup import find_assets

ALLOWED_UP_AXES = ("Y", "Z")
EXPECTED_METERS_PER_UNIT = 1.0
ASSET_NAME = re.compile(r"[a-z][a-z0-9_]*")
CLASS_NAME = re.compile(r"[a-z][a-z0-9_]*")
DEFAULT_MESH_NAME = re.compile(r"(?i)(cube|sphere|plane|cylinder|cone|torus|object|pcube|psphere|pcylinder)_?\d*")
LOCAL_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:(\\|/(?!/))|/Users/|/home/|file://")
NOT_FOR_DYNAMIC = {"none", "meshSimplification"}
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


class Asset:
    """An opened asset with its meshes and physics prims collected once."""

    def __init__(self, path: Path, class_list: list | None) -> None:
        """Open the stage and collect meshes and bodies."""
        self.path, self.class_list = path, class_list
        self.stage = Usd.Stage.Open(str(path))
        self.root = self.stage.GetDefaultPrim()
        self.meshes, self.bodies = [], []
        if self.root:
            for prim in Usd.PrimRange(self.root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh) and not prim.GetPath().HasPrefix(self.root.GetPath().AppendPath("geo/prototypes")):
                    self.meshes.append(prim)  # prototype meshes are reached through their instances
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.bodies.append(prim)
        self.proxies = [m for m in self.meshes if UsdGeom.Imageable(m).ComputePurpose() == "proxy"]
        self.renders = [m for m in self.meshes if m not in self.proxies]
        self.colliders = [m for m in self.meshes if m.HasAPI(UsdPhysics.CollisionAPI)]


def joined(items: list, limit: int = 4) -> str:
    """Comma-join the first few items."""
    shown = [str(i) for i in items[:limit]]
    return ", ".join(shown) + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def check_default_prim(a: Asset) -> tuple:
    """defaultPrim exists and is a component."""
    if not a.root:
        return FAIL, "no valid defaultPrim"
    if Usd.ModelAPI(a.root).GetKind() != "component":
        return WARN, f"{a.root.GetPath()} kind is not 'component'"
    return PASS, f"defaultPrim is {a.root.GetPath()}, kind component"


def check_units(a: Asset) -> tuple:
    """metersPerUnit and upAxis are authored and expected."""
    problems = []
    if not a.stage.HasAuthoredMetadata("metersPerUnit"):
        problems.append("metersPerUnit not authored")
    elif UsdGeom.GetStageMetersPerUnit(a.stage) != EXPECTED_METERS_PER_UNIT:
        problems.append(f"metersPerUnit is {UsdGeom.GetStageMetersPerUnit(a.stage)}")
    if not a.stage.HasAuthoredMetadata("upAxis"):
        problems.append("upAxis not authored")
    elif UsdGeom.GetStageUpAxis(a.stage) not in ALLOWED_UP_AXES:
        problems.append(f"upAxis is {UsdGeom.GetStageUpAxis(a.stage)}")
    if problems:
        return FAIL, "; ".join(problems)
    return PASS, f"{EXPECTED_METERS_PER_UNIT} m per unit, up axis {UsdGeom.GetStageUpAxis(a.stage)}"


def check_naming(a: Asset) -> tuple:
    """Asset, collision and mesh names follow the convention."""
    if not a.root:
        return FAIL, "no defaultPrim"
    name, fails, warns = a.root.GetName(), [], []
    if not ASSET_NAME.fullmatch(name):
        fails.append(f"asset name '{name}' must be lowercase snake_case")
    if name != a.path.stem or name != a.path.parent.name:
        fails.append(f"asset name '{name}' must match file '{a.path.stem}' and folder '{a.path.parent.name}'")
    for mesh in a.meshes:
        parts = mesh.GetPath().pathString.split("/")[2:]
        marked = any(p.lower().endswith("_col") for p in parts)
        if marked and mesh not in a.proxies:
            fails.append(f"{mesh.GetPath()} is named *_col but is not proxy purpose")
        elif mesh in a.proxies and not marked:
            warns.append(f"{mesh.GetPath()} is proxy but not named *_col")
        if DEFAULT_MESH_NAME.fullmatch(mesh.GetName()):
            warns.append(f"{mesh.GetPath()} has a default name")
    if fails:
        return FAIL, "; ".join(fails + warns[:2])
    if warns:
        return WARN, "; ".join(warns[:4])
    return PASS, f"names follow the convention ({len(a.meshes)} meshes)"


def check_files(a: Asset) -> tuple:
    """All layers, payloads and textures resolve, and no local paths are stored."""
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(a.path))
    if unresolved:
        return FAIL, "unresolved: " + joined(list(unresolved))
    leaks = []
    for layer in a.stage.GetUsedLayers():
        if not layer.anonymous and LOCAL_PATH.search(layer.ExportToString()):
            leaks.append(Path(layer.realPath).name)
    if leaks:
        return FAIL, "local file paths stored in: " + joined(leaks)
    return PASS, f"{len(a.stage.GetUsedLayers())} layers resolve; no local paths"


def check_geometry(a: Asset) -> tuple:
    """Every mesh has points and an extent that matches them; the root has an extentsHint."""
    if not a.meshes:
        return FAIL, "no meshes"
    problems = []
    for prim in a.meshes:
        mesh = UsdGeom.Mesh(prim)
        points, extent = mesh.GetPointsAttr().Get(), mesh.GetExtentAttr().Get()
        path = prim.GetPath()
        if not points or not mesh.GetFaceVertexCountsAttr().Get():
            problems.append(f"{path}: empty mesh")
        elif extent is None or len(extent) != 2:
            problems.append(f"{path}: missing extent")
        elif not all(math.isfinite(v) for c in extent for v in c):
            problems.append(f"{path}: non-finite extent")
        elif any(min(p[i] for p in points) < extent[0][i] - 1e-5 or max(p[i] for p in points) > extent[1][i] + 1e-5
                 for i in range(3)):
            problems.append(f"{path}: points outside extent")
    if problems:
        return FAIL, joined(problems)
    hint = UsdGeom.ModelAPI(a.root).GetExtentsHint() or []
    if not any(all(hint[2 * k][i] <= hint[2 * k + 1][i] for i in range(3)) for k in range(len(hint) // 2)):
        return WARN, "root extentsHint missing or empty"
    return PASS, f"{len(a.meshes)} meshes have valid extents"


def check_purposes(a: Asset) -> tuple:
    """There is visible render geometry."""
    if not a.renders:
        return FAIL, "no render (non-proxy) geometry"
    guides = [m for m in a.meshes if UsdGeom.Imageable(m).ComputePurpose() == "guide"]
    return (WARN, f"{len(guides)} guide meshes") if guides else (PASS, f"{len(a.renders)} render and {len(a.proxies)} proxy meshes")


def check_materials(a: Asset) -> tuple:
    """Render meshes have a bound material and texture files exist."""
    problems = []
    for prim in a.renders:
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        subsets = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))
        if not bound and not (subsets and all(UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0] for s in subsets)):
            problems.append(f"{prim.GetPath()}: no material")
    for prim in Usd.PrimRange(a.root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdShade.Shader):
            for inp in UsdShade.Shader(prim).GetInputs():
                value = inp.Get()
                if isinstance(value, Sdf.AssetPath) and value.path and not value.resolvedPath:
                    problems.append(f"{prim.GetPath()}: texture '{value.path}' not found")
    return (FAIL, joined(problems)) if problems else (PASS, f"{len(a.renders)} render meshes have materials")


def check_physics(a: Asset) -> tuple:
    """Rigid body, mass, colliders and physics materials are consistent."""
    fails, warns = [], []
    if not a.colliders:
        return FAIL, "no colliders"
    bodies = {b.GetPath().pathString: b for b in a.bodies}
    dynamic = [b for b in a.bodies if not UsdPhysics.RigidBodyAPI(b).GetKinematicEnabledAttr().Get()]
    if not bodies:
        warns.append("no RigidBodyAPI (static asset)")
    for b in dynamic:
        mass = UsdPhysics.MassAPI(b).GetMassAttr().Get() if b.HasAPI(UsdPhysics.MassAPI) else None
        if not mass or mass <= 0:
            fails.append(f"{b.GetPath()}: dynamic body needs mass above 0")
    for proxy in a.proxies:
        if proxy not in a.colliders:
            fails.append(f"{proxy.GetPath()}: proxy mesh has no CollisionAPI")
    if a.proxies:
        fails += [f"{m.GetPath()}: render mesh has CollisionAPI" for m in a.colliders if m not in a.proxies]
    for col in a.colliders:
        path = col.GetPath().pathString
        owners = [p for p in bodies if path.startswith(p + "/")]
        if bodies and not owners:
            fails.append(f"{path}: not under a rigid body")
        if any(o in [d.GetPath().pathString for d in dynamic] for o in owners) and \
                UsdPhysics.MeshCollisionAPI(col).GetApproximationAttr().Get() in NOT_FOR_DYNAMIC:
            fails.append(f"{path}: triangle-mesh collider on a dynamic body")
        material = UsdShade.MaterialBindingAPI(col).ComputeBoundMaterial("physics")[0]
        if not material or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            warns.append(f"{path}: no physics material (simulator defaults)")
            continue
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        values = {k: g().Get() for k, g in (("static", api.GetStaticFrictionAttr), ("dynamic", api.GetDynamicFrictionAttr),
                                            ("restitution", api.GetRestitutionAttr))}
        if any(v is None for v in values.values()) or min(values.values()) < 0 or values["restitution"] > 1:
            fails.append(f"{path}: invalid physics material values {values}")
    if any(p.IsA(UsdPhysics.Scene) for p in a.stage.Traverse()):
        warns.append("asset contains a PhysicsScene (the scene should provide it)")
    if fails:
        return FAIL, joined(fails + warns)
    if warns:
        return WARN, joined(warns)
    return PASS, f"{len(bodies)} rigid body, {len(a.colliders)} collision meshes with CollisionAPI, physics materials valid"


def check_semantics(a: Asset) -> tuple:
    """The root has exactly one valid class label."""
    if not a.root or not a.root.HasAPI(UsdSemantics.LabelsAPI, "class"):
        return FAIL, "root has no class label"
    labels = list(UsdSemantics.LabelsAPI(a.root, "class").GetLabelsAttr().Get() or [])
    if len(labels) != 1 or not CLASS_NAME.fullmatch(labels[0]):
        return FAIL, f"expected one lowercase snake_case label, found {labels}"
    if a.class_list is not None and labels[0] not in a.class_list:
        return FAIL, f"class '{labels[0]}' is not in the class list"
    return PASS, f"class '{labels[0]}'" + ("" if a.class_list is not None else " (no class list given)")


CHECKS = [("default_prim_kind", check_default_prim), ("units", check_units), ("naming", check_naming), ("files", check_files),
          ("geometry_extents", check_geometry), ("purposes", check_purposes), ("materials", check_materials),
          ("physics_collision", check_physics), ("semantics", check_semantics)]


def run_checks(path: Path, class_list: list | None) -> list:
    """Run every check; a crashing check is reported as FAIL."""
    try:
        asset = Asset(path, class_list)
    except Exception as exc:
        return [("open", FAIL, f"could not open: {exc}")]
    results = []
    for name, check in CHECKS:
        try:
            status, message = check(asset)
        except Exception as exc:
            status, message = FAIL, f"check crashed: {exc}"
        results.append((name, status, message))
    return results


def load_class_list(path: Path | None) -> list | None:
    """Read a JSON list of class names (or {"classes": [...]})."""
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["classes"] if isinstance(data, dict) else data


def main() -> int:
    """Validate every asset and print results."""
    parser = argparse.ArgumentParser(description="Validate finished USD assets (read-only).")
    parser.add_argument("assets", nargs="+", type=Path, help="asset .usda files or folders")
    parser.add_argument("--class-list", type=Path, help="JSON list of allowed class labels")
    parser.add_argument("--strict", action="store_true", help="treat WARN as FAIL")
    args = parser.parse_args()
    try:
        assets, class_list = find_assets(args.assets), load_class_list(args.class_list)
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}")
        return 2
    bad = False
    for path in assets:
        results = run_checks(path, class_list)
        print(f"\n{path.name}")
        for name, status, message in results:
            print(f"  {status} {name} - {message}")
        failed = any(s == FAIL or (args.strict and s == WARN) for _, s, _ in results)
        bad |= failed
        print(f"  RESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
