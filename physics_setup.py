#!/usr/bin/env python3
"""USD Physics setup for converted assets (Isaac Sim).

  py -3.10 physics_setup.py analyze  <asset.usda | folder> ...
  py -3.10 physics_setup.py config   <asset.usda | folder> ...   then edit <asset>/analysis/asset_config.json
  py -3.10 physics_setup.py build    <asset.usda | folder> ...
  py -3.10 physics_setup.py validate <asset.usda | folder> ...

A folder means <folder>/<folder>.usda, or every <folder>/<asset>/<asset>.usda.
Colliders are meshes with purpose "proxy" or under a *_col name. geometry.usda and material.usda are never edited.
Requires usd-core.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import asset_config
from asset_config import write_json
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

VERSION = "0.3.0"
APPROXIMATIONS = {"none", "convexHull", "convexDecomposition", "meshSimplification", "boundingCube", "boundingSphere"}
NOT_FOR_DYNAMIC = {"none", "meshSimplification"}  # triangle meshes cannot collide on a dynamic PhysX body
BODY_TYPES = {"dynamic", "kinematic", "static"}
MATERIAL_ATTRS = ("static_friction", "dynamic_friction", "restitution")


def analysis_dir(usd: Path) -> Path:
    """Folder holding the analysis and config JSON of one asset."""
    return usd.parent / "analysis"


def find_assets(inputs: list) -> list:
    """Expand files and folders into main asset USD files."""
    found = []
    for item in inputs:
        if item.is_file():
            found.append(item)
            continue
        own = item / f"{item.resolve().name}.usda"
        matches = [own] if own.is_file() else sorted(
            d / f"{d.name}.usda" for d in item.glob("*") if (d / f"{d.name}.usda").is_file())
        if not matches:
            raise FileNotFoundError(f"No asset USD found at: {item}")
        found += matches
    return found


def open_asset(usd: Path, mute_physics: bool = False) -> tuple:
    """Open an asset and return (stage, root prim)."""
    stage = Usd.Stage.Open(str(usd))
    if mute_physics and (usd.parent / "physics.usda").is_file():
        stage.MuteLayer(str((usd.parent / "physics.usda").resolve()))
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError(f"{usd.name}: no defaultPrim")
    return stage, root


def is_convex(mesh: UsdGeom.Mesh) -> bool:
    """True if every point lies behind every face plane (skipped as False for very dense meshes)."""
    points = [Gf.Vec3d(p) for p in (mesh.GetPointsAttr().Get() or [])]
    counts = mesh.GetFaceVertexCountsAttr().Get() or []
    indices = mesh.GetFaceVertexIndicesAttr().Get() or []
    if not points or not counts or len(points) * len(counts) > 2_000_000:
        return False
    tolerance = 1e-4 * max((p - points[0]).GetLength() for p in points)
    sides, start = set(), 0
    for n in counts:
        a, b, c = (points[i] for i in indices[start:start + 3])
        start += n
        normal = Gf.Cross(b - a, c - a)
        if normal.GetLength() == 0:
            continue
        normal.Normalize()
        for p in points:
            d = Gf.Dot(normal, p - a)
            if abs(d) > tolerance:
                sides.add(d > 0)
        if len(sides) > 1:
            return False
    return True


def inspect_asset(usd: Path) -> dict:
    """List meshes and pick collider candidates."""
    stage, root = open_asset(usd)
    root_path = str(root.GetPath())
    meshes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or path.startswith(f"{root_path}/geo/prototypes/"):
            continue
        purpose = str(UsdGeom.Imageable(prim).ComputePurpose())
        if purpose == "guide":
            continue
        below_root = path[len(root_path) + 1:].split("/")
        meshes.append({
            "path": path,
            "purpose": purpose,
            "is_collider": purpose == "proxy" or any(name.lower().endswith("_col") for name in below_root),
            "convex": is_convex(UsdGeom.Mesh(prim)),
        })
    size = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(root)
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    return {"tool_version": VERSION, "asset": usd.name, "asset_root": root_path,
            "size_meters": [round(v * scale, 4) for v in size.ComputeAlignedRange().GetSize()], "meshes": meshes}


def seed_config(analysis: dict) -> dict:
    """Default config. Values the user must measure or choose are left null."""
    candidates = [m for m in analysis["meshes"] if m["is_collider"]]
    fallback = not candidates  # no proxy geometry: offer the other meshes, disabled
    return {
        "asset": analysis["asset"],
        "reviewed": False,
        "_help": ["Set reviewed to true after checking this asset.",
                  "rigid body type: dynamic (needs mass_kg), kinematic, or static.",
                  "approximation: " + ", ".join(sorted(APPROXIMATIONS)),
                  "Fill in the material values, or set a collider's material to null."],
        "rigid_bodies": [{"prim_path": analysis["asset_root"], "type": "dynamic", "mass_kg": None,
                          "center_of_mass": None, "diagonal_inertia": None, "principal_axes": None}],
        "physics_materials": [{"name": "default", **{k: None for k in MATERIAL_ATTRS}}],
        "colliders": [{"prim_path": m["path"], "enabled": not fallback, "material": "default",
                       "approximation": "convexHull" if m["convex"] else "convexDecomposition"} for m in (candidates or analysis["meshes"])],
    }


def merge_config(old: dict, new: dict) -> dict:
    """Keep the user's entries and append newly found colliders."""
    old.setdefault("_help", new["_help"])
    known = {c["prim_path"] for c in old["colliders"]}
    added = [c for c in new["colliders"] if c["prim_path"] not in known]
    if added:
        old["colliders"] += added
        old["reviewed"] = False
        print(f"NEW  {old['asset']}: reviewed reset to false for " + ", ".join(c["prim_path"] for c in added))
    return old


def load_config(usd: Path) -> dict:
    """Physics settings of one asset, plus the asset's reviewed flag."""
    full = asset_config.read(usd)
    if not full.get("physics"):
        raise FileNotFoundError(f"no physics config for {usd.name}; run the config (or convert) command first")
    return {**full["physics"], "asset": full["asset"], "reviewed": full["reviewed"]}


def store_config(usd: Path, physics: dict) -> None:
    """Save physics settings and the reviewed flag into the asset config."""
    full = asset_config.read(usd)
    full["reviewed"] = physics["reviewed"]
    full["physics"] = {k: v for k, v in physics.items() if k not in ("asset", "reviewed")}
    asset_config.write(usd, full)


def is_number(value, low: float, high: float = math.inf) -> bool:
    """Finite number within [low, high]."""
    return isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high


def check_config(stage: Usd.Stage, config: dict) -> list:
    """All problems that must be fixed before building."""
    errors = []
    bodies = config.get("rigid_bodies", [])
    colliders = [c for c in config.get("colliders", []) if c.get("enabled", True)]
    materials = {m["name"]: m for m in config.get("physics_materials", [])}
    if not bodies:
        errors.append("rigid_bodies is empty (use type 'static' for fixed objects)")
    if not colliders:
        errors.append("no enabled colliders")
    if config.get("reviewed") is not True:
        errors.append("reviewed is not true")
    for item in bodies + colliders:
        if not stage.GetPrimAtPath(item["prim_path"]):
            errors.append(f"{item['prim_path']}: prim not found")
    for body in bodies:
        path, kind = body["prim_path"], body.get("type")
        if kind not in BODY_TYPES:
            errors.append(f"{path}: type must be one of {sorted(BODY_TYPES)}")
        mass = body.get("mass_kg")
        if (kind == "dynamic" or mass is not None) and not is_number(mass, 1e-9):
            errors.append(f"{path}: mass_kg must be a number above 0")
    for col in colliders:
        path = col["prim_path"]
        prim = stage.GetPrimAtPath(path)
        if prim and not prim.IsA(UsdGeom.Mesh):
            errors.append(f"{path}: not a mesh")
        owners = [b for b in bodies if path == b["prim_path"] or path.startswith(b["prim_path"] + "/")]
        if not owners:
            errors.append(f"{path}: not under any rigid body")
        if col.get("approximation") not in APPROXIMATIONS:
            errors.append(f"{path}: unknown approximation '{col.get('approximation')}'")
        elif col["approximation"] in NOT_FOR_DYNAMIC and any(b.get("type") == "dynamic" for b in owners):
            errors.append(f"{path}: '{col['approximation']}' cannot be used on a dynamic body")
        if col.get("material") is not None and col["material"] not in materials:
            errors.append(f"{path}: unknown material '{col['material']}'")
    for name in sorted({c["material"] for c in colliders if c.get("material") in materials}):
        if not Sdf.Path.IsValidIdentifier(name):
            errors.append(f"material '{name}': use letters, digits and _ only")
        for key in MATERIAL_ATTRS:
            if not is_number(materials[name].get(key), 0, 1 if key == "restitution" else math.inf):
                errors.append(f"material '{name}': set a valid {key}")
    return errors


def author_material(stage: Usd.Stage, root_path: str, spec: dict) -> UsdShade.Material:
    """Create one physics material under the asset root."""
    UsdGeom.Scope.Define(stage, f"{root_path}/physics_materials")
    material = UsdShade.Material.Define(stage, f"{root_path}/physics_materials/{spec['name']}")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(spec["static_friction"]))
    api.CreateDynamicFrictionAttr(float(spec["dynamic_friction"]))
    api.CreateRestitutionAttr(float(spec["restitution"]))
    return material


def build(usd: Path) -> None:
    """Regenerate physics.usda from the config and sublayer it into the asset."""
    config = load_config(usd)
    source, root = open_asset(usd, mute_physics=True)  # read the asset as it is without old physics
    errors = check_config(source, config)
    if errors:
        raise ValueError("fix the config:\n  " + "\n  ".join(errors))
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage = Usd.Stage.Open(layer)
    root_path = str(root.GetPath())
    stage.OverridePrim(root_path)
    specs = {m["name"]: m for m in config.get("physics_materials", [])}
    materials = {}
    for col in config["colliders"]:
        if not col.get("enabled", True):
            continue
        parent = source.GetPrimAtPath(col["prim_path"])
        while parent != root:  # instance proxies cannot be edited, so un-instance their owner
            if parent.IsInstance():
                stage.OverridePrim(parent.GetPath()).SetInstanceable(False)
            parent = parent.GetParent()
        prim = stage.OverridePrim(col["prim_path"])
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(col["approximation"])
        name = col.get("material")
        if name is not None:
            if name not in materials:
                materials[name] = author_material(stage, root_path, specs[name])
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[name], materialPurpose="physics")
    for body in config["rigid_bodies"]:
        if body["type"] == "static":
            continue  # a static collider has no rigid body
        prim = stage.OverridePrim(body["prim_path"])
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(body["type"] == "kinematic")
        mass = UsdPhysics.MassAPI.Apply(prim)
        if body.get("mass_kg") is not None:
            mass.CreateMassAttr(float(body["mass_kg"]))
        if body.get("center_of_mass") is not None:
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*body["center_of_mass"]))
        if body.get("diagonal_inertia") is not None:
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*body["diagonal_inertia"]))
        if body.get("principal_axes") is not None:
            w, x, y, z = body["principal_axes"]
            mass.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    output = usd.parent / "physics.usda"
    layer.Export(str(output))
    loaded = Sdf.Layer.Find(str(output))
    if loaded:
        loaded.Reload(force=True)
    main_layer = Sdf.Layer.FindOrOpen(str(usd))
    if "./physics.usda" not in main_layer.subLayerPaths:
        main_layer.subLayerPaths.insert(0, "./physics.usda")
        main_layer.Save()


def validate(usd: Path) -> None:
    """Check the composed asset against the config."""
    config = load_config(usd)
    stage, _ = open_asset(usd)
    errors = check_config(stage, config)
    for col in config["colliders"]:
        prim = stage.GetPrimAtPath(col["prim_path"])
        if not col.get("enabled", True) or not prim:
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            errors.append(f"{col['prim_path']}: CollisionAPI missing")
        elif UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != col["approximation"]:
            errors.append(f"{col['prim_path']}: approximation differs from config; rebuild")
        if col.get("material") is not None:
            bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding("physics").GetMaterialPath()
            if bound.name != col["material"]:
                errors.append(f"{col['prim_path']}: physics material not bound")
    for body in config["rigid_bodies"]:
        prim = stage.GetPrimAtPath(body["prim_path"])
        if not prim or body["type"] == "static":
            continue
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            errors.append(f"{body['prim_path']}: RigidBodyAPI missing")
        mass = body.get("mass_kg")
        if mass is not None and not math.isclose(UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0, mass, rel_tol=1e-5):
            errors.append(f"{body['prim_path']}: mass differs from config; rebuild")
    if errors:
        raise ValueError("validation failed:\n  " + "\n  ".join(errors))


def run(command: str, usd: Path, reset: bool) -> None:
    """Run one command on one asset."""
    if command == "analyze":
        write_json(analysis_dir(usd) / "asset_analysis.json", inspect_asset(usd))
    elif command == "config":
        analysis = inspect_asset(usd)
        write_json(analysis_dir(usd) / "asset_analysis.json", analysis)
        config = seed_config(analysis)
        if asset_config.read(usd).get("physics") and not reset:
            config = merge_config(load_config(usd), config)
        store_config(usd, config)
    elif command == "build":
        build(usd)
    else:
        validate(usd)


def main() -> int:
    """Parse arguments and process every asset, continuing past failures."""
    parser = argparse.ArgumentParser(description="USD Physics setup for converted assets.")
    parser.add_argument("command", choices=["analyze", "config", "build", "validate"])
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
            run(args.command, usd, args.reset)
            print(f"OK   {args.command} {usd.name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {args.command} {usd.name}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
