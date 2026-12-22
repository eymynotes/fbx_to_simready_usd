#!/usr/bin/env python3
"""FBX to USD converter built on fbx_ingest_audit.

One FBX load feeds both the audit and the conversion. The audit gates the conversion (BLOCKED files are
skipped unless --force), supplies texture resolution and statistics, and is used to cross-check the output.
The audit report is written next to the result when requested (--audit-report) but is never read back.

Output (per FBX, <asset> = --asset-name or the source file name, both converted to lowercase snake_case):
    <out>/<asset>/<asset>.usda       main file: /<asset> root (defaultPrim, kind=component, extentsHint)
    <out>/<asset>/geometry.usda      geometry, loaded as a payload at /<asset>/geo
    <out>/<asset>/material.usda      materials, referenced at /<asset>/mtl
    <out>/<asset>/textures/

Layout: /<asset>/geo/render holds the FBX hierarchy (Xform groups, geometry as Mesh prims), /<asset>/geo/prototypes the
shared prototypes for native instancing (Xform with a Mesh child, in an invisible Scope; instances are Xforms that reference
them with instanceable=true), /<asset>/mtl the UsdPreviewSurface materials. Material bindings are authored in
the main file as overrides so the geometry payload stays standalone. Z-up, 1.0 meters per unit, asset recentered so its
bounding-box bottom center sits at the origin, camera and light nodes removed together with their whole subtree. Physics, collision and semantic labels are
intentionally not authored.

usdPurpose: an FBX custom property "usdPurpose" (render, proxy, guide, or default = inherit) is authored as USD purpose
on that prim only. Top-level proxy nodes go under /<asset>/geo/proxy. Proxy/guide geometry does not affect bounds or recentering.

Examples:
    py -3.10 fbx_to_usd.py asset.fbx --output .\\usd_output
    py -3.10 fbx_to_usd.py .\\sources --output .\\usd_output --recursive
    py -3.10 fbx_to_usd.py asset.fbx --dry-run
"""
from __future__ import annotations

import argparse
import logging
import math
import platform
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import fbx_ingest_audit as fa

CONVERTER_NAME = "fbx_to_usd"
CONVERTER_VERSION = "1.0.0"
EXIT_OK, EXIT_WARNING, EXIT_FAILED, EXIT_ERROR = 0, 1, 2, 3
LOG = logging.getLogger(CONVERTER_NAME)

SUPPORTED_TEXTURE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".exr", ".tga", ".tif", ".tiff"}
TEXTURE_INPUTS = {  # FBX material property -> (UsdPreviewSurface input, color space)
    "DiffuseColor": ("diffuseColor", "sRGB"),
    "EmissiveColor": ("emissiveColor", "sRGB"),
    "NormalMap": ("normal", "raw"),
}
DEFAULT_TEXTURE_MAP = {"SpecularFactor": "roughness", "ReflectionFactor": "metallic"}  # Blender: Specular IOR Level, Metallic
MAPPABLE_INPUTS = ("roughness", "metallic")  # inputs a texture slot can be mapped to with --map-texture (red channel is used)
SOURCE_ROTATIONS = {  # row-vector 3x3 rotating a source up axis onto +Z
    "X": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "Y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "Z": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
NEGATIVE_UP_FLIP = {"X": [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], "Y": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                    "Z": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
IDENT_TOL = 1e-9
DROPPED_ATTRIBUTE_TYPES = {"Camera", "CameraStereo", "CameraSwitcher", "Light"}  # removed from the output
PURPOSE_PROPERTY = "usdpurpose"  # compared case-insensitively
PURPOSE_VALUES = {"default", "render", "proxy", "guide"}
HELPER_PURPOSES = {"proxy", "guide"}  # excluded from asset bounds


class UsdDependencyError(RuntimeError):
    """Raised when the USD Python modules (pxr) cannot be imported."""


@dataclass
class ConvertOptions:
    """Conversion settings."""

    instancing: bool = True
    recenter: bool = True
    force: bool = False
    dry_run: bool = False
    write_audit: bool = False
    asset_name: Optional[str] = None  # root prim / file base name (lowercase snake_case); default: source file name
    texture_map: dict = field(default_factory=lambda: dict(DEFAULT_TEXTURE_MAP))  # FBX texture slot -> roughness | metallic


# --------------------------------------------------------------------------- #
# Small math helpers (pure Python, row-vector convention like FBX and USD)
# --------------------------------------------------------------------------- #
def _clean(m: list, eps: float = 1e-10) -> list:
    """Round tiny matrix values to exact zero to keep authored transforms tidy."""
    return [[0.0 if abs(v) < eps else float(v) for v in row] for row in m]


def _is_identity(m: list, tol: float = IDENT_TOL) -> bool:
    """True if a 4x4 matrix equals the identity within tolerance."""
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) <= tol for i in range(4) for j in range(4))


def _norm3(v: list) -> float:
    """Euclidean length of a 3-vector."""
    return math.sqrt(sum(x * x for x in v))


def _pad4(r3: list, scale: float = 1.0) -> list:
    """Embed a 3x3 rotation (optionally scaled) in a 4x4 matrix with no translation."""
    m = [[r3[i][j] * scale for j in range(3)] + [0.0] for i in range(3)]
    return m + [[0.0, 0.0, 0.0, 1.0]]


def quat_to_rows(q: tuple) -> list:
    """Row-vector 3x3 rotation matrix of quaternion (w, x, y, z)."""
    w, x, y, z = q
    c = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return [[c[j][i] for j in range(3)] for i in range(3)]


def decompose_trs(m: list, tol: float = 1e-6) -> Optional[dict]:
    """Split a 4x4 into translate / orient (w,x,y,z) / scale. None if it has shear, mirroring or projection."""
    if any(abs(m[i][3]) > tol for i in range(3)) or abs(m[3][3] - 1.0) > tol:
        return None
    rows = [m[i][:3] for i in range(3)]
    scale = [_norm3(r) for r in rows]
    if min(scale) < 1e-12:
        return None
    rot = [[rows[i][j] / scale[i] for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(rot[i][k] * rot[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > tol:
                return None
    det = (rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
           - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
           + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0]))
    if det < 0:
        return None
    c = [[rot[j][i] for j in range(3)] for i in range(3)]  # column-vector form
    tr = c[0][0] + c[1][1] + c[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = s / 4, (c[2][1] - c[1][2]) / s, (c[0][2] - c[2][0]) / s, (c[1][0] - c[0][1]) / s
    elif c[0][0] > c[1][1] and c[0][0] > c[2][2]:
        s = math.sqrt(1.0 + c[0][0] - c[1][1] - c[2][2]) * 2
        w, x, y, z = (c[2][1] - c[1][2]) / s, s / 4, (c[0][1] + c[1][0]) / s, (c[0][2] + c[2][0]) / s
    elif c[1][1] > c[2][2]:
        s = math.sqrt(1.0 + c[1][1] - c[0][0] - c[2][2]) * 2
        w, x, y, z = (c[0][2] - c[2][0]) / s, (c[0][1] + c[1][0]) / s, s / 4, (c[1][2] + c[2][1]) / s
    else:
        s = math.sqrt(1.0 + c[2][2] - c[0][0] - c[1][1]) * 2
        w, x, y, z = (c[1][0] - c[0][1]) / s, (c[0][2] + c[2][0]) / s, (c[1][2] + c[2][1]) / s, s / 4
    return {"translate": [m[3][0], m[3][1], m[3][2]], "orient": (w, x, y, z), "scale": scale}


# --------------------------------------------------------------------------- #
# Naming
# --------------------------------------------------------------------------- #
def sanitize_name(name: Optional[str], fallback: str = "Prim") -> str:
    """Valid USD prim name ([A-Za-z_][A-Za-z0-9_]*). Invalid character runs become one underscore."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name or "").strip("_")
    if not s:
        return fallback
    return "_" + s if s[0].isdigit() else s


def asset_name_from(name: Optional[str]) -> str:
    """Lowercase snake_case asset name: RedCup -> red_cup, 'My Table-2' -> my_table_2, '3d_cup' -> asset_3d_cup."""
    s = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name or "")
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    if not s:
        return "asset"
    return "asset_" + s if s[0].isdigit() else s


class NameAllocator:
    """Hands out unique child names per parent path (suffix _1, _2, ...)."""

    def __init__(self) -> None:
        """Start with no names claimed under any parent."""
        self.used: dict = defaultdict(set)

    def reserve(self, parent: str, name: str) -> None:
        """Mark a child name under a parent as taken so it is never handed out."""
        self.used[parent].add(name)

    def claim(self, parent: str, base: str) -> str:
        """Return a unique child name under a parent, adding _1, _2, ... if needed."""
        name, i = base, 0
        while name in self.used[parent]:
            i += 1
            name = f"{base}_{i}"
        self.used[parent].add(name)
        return name


# --------------------------------------------------------------------------- #
# Conversion planning (pure Python; no FBX SDK or pxr needed)
# --------------------------------------------------------------------------- #
def conversion_matrix(sd: dict) -> tuple:
    """Return (C, info, warnings). C maps source world space to Z-up meters (row vectors)."""
    g = sd["global_settings"]
    ax, un = g["axis"], g["unit"]
    warnings: list = []
    up = fa.UP_AXES.get(abs(ax["up_vector_raw"])) if ax.get("up_vector_raw") else None
    sign = ax.get("up_sign") or 1
    if up is None:
        warnings.append("Source up axis unknown; assumed Y-up (FBX default).")
        up, sign = "Y", 1
    scale_cm = un.get("scale_factor_cm")
    if not scale_cm:
        warnings.append("Source unit unknown; assumed centimeters (FBX default).")
        scale_cm = 1.0
    if fa.HANDEDNESS.get(ax.get("coord_system_raw")) == "left":
        warnings.append("Source coordinate system is left-handed; mirroring is not applied.")
    rot = SOURCE_ROTATIONS[up]
    if sign < 0:
        flip = NEGATIVE_UP_FLIP[up]
        rot = [[sum(flip[i][k] * rot[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        warnings.append("Source up axis has a negative sign; handled with a 180 degree rotation. Verify orientation.")
    meters = scale_cm / 100.0
    info = {"source_up_axis": ("-" if sign < 0 else "+") + up, "target_up_axis": "+Z",
            "source_meters_per_unit": meters, "target_meters_per_unit": 1.0, "uniform_scale": meters}
    return _pad4(rot, meters), info, warnings


def geometric_from_trs(t: dict) -> Optional[list]:
    """Fallback geometric matrix from stored TRS (XYZ Euler degrees), used when the SDK matrix is unavailable."""
    tr, rot, sc = t.get("geometric_translation"), t.get("geometric_rotation"), t.get("geometric_scaling")
    if all(v is None for v in (tr, rot, sc)) or (fa._is_zero(tr) and fa._is_zero(rot) and fa._is_one(sc)):
        return None
    tr, rot, sc = tr or [0, 0, 0], rot or [0, 0, 0], sc or [1, 1, 1]
    ax, ay, az = (math.radians(a) for a in rot)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = [[1, 0, 0, 0], [0, cx, sx, 0], [0, -sx, cx, 0], [0, 0, 0, 1]]
    ry = [[cy, 0, -sy, 0], [0, 1, 0, 0], [sy, 0, cy, 0], [0, 0, 0, 1]]
    rz = [[cz, sz, 0, 0], [-sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    s = [[sc[0], 0, 0, 0], [0, sc[1], 0, 0], [0, 0, sc[2], 0], [0, 0, 0, 1]]
    tm = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [tr[0], tr[1], tr[2], 1]]
    out = s
    for m in (rx, ry, rz, tm):
        out = fa.mat_mul(out, m)
    return out


def _normal_matrix(m: list) -> Optional[list]:
    """Matrix that transforms normals for point matrix m (inverse transpose of its 3x3), or None if singular."""
    inv = fa.mat_inv(m)
    if inv is None:
        return None
    return [[inv[j][i] for j in range(3)] for i in range(3)]  # transpose of inverse 3x3


def bake_mesh(geom: dict, m: list, name: str) -> dict:
    """Bake matrix m (geometric transform * conversion) into points and normals."""
    points = [fa.transform_point(p, m) for p in geom["points"]]
    normals = None
    if geom.get("normals"):
        nm = _normal_matrix(m)
        cache: dict = {}
        normals = []
        for n in geom["normals"]:
            if n not in cache:
                if nm is None:
                    cache[n] = n
                else:
                    x = n[0] * nm[0][0] + n[1] * nm[1][0] + n[2] * nm[2][0]
                    y = n[0] * nm[0][1] + n[1] * nm[1][1] + n[2] * nm[2][1]
                    z = n[0] * nm[0][2] + n[1] * nm[1][2] + n[2] * nm[2][2]
                    ln = math.sqrt(x * x + y * y + z * z)
                    cache[n] = (x / ln, y / ln, z / ln) if ln > 1e-12 else (0.0, 0.0, 1.0)
            normals.append(cache[n])
    det = fa._det3(m)
    ext = None
    if points:
        ext = ([min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)])
    return {"name": name, "points": points, "counts": geom["face_vertex_counts"], "indices": geom["face_vertex_indices"],
            "normals": normals, "uv_sets": [u for u in geom["uv_sets"] if u.get("values")],
            "colors": geom.get("vertex_colors"), "polygon_slots": geom.get("material_polygon_slots"),
            "left_handed": bool(det is not None and det < 0), "extent": ext}


def _color(v: Any, factor: Any = None) -> Optional[list]:
    """Validate an RGB list and multiply it by an optional factor, clamped to 0-1; None if invalid."""
    if not isinstance(v, list) or len(v) != 3 or any(x is None for x in v):
        return None
    f = 1.0 if factor is None else float(factor)
    return [max(0.0, min(1.0, x * f)) for x in v]


def plan_material(mat: dict, textures_by_id: dict, tex_dest: dict, name: str, path: str, warnings: list, loss: list,
                  texture_map: Optional[dict] = None) -> dict:
    """Map FBX material parameters and texture slots to UsdPreviewSurface inputs."""
    p = mat.get("parameters") or {}
    approx = []
    diffuse = _color(p.get("diffuse_color"), p.get("diffuse_factor")) or [0.8, 0.8, 0.8]
    emissive = _color(p.get("emissive_color"), p.get("emissive_factor"))
    if emissive is not None and not any(emissive):
        emissive = None
    opacity = 1.0
    if p.get("transparency_factor") is not None:
        opacity = max(0.0, min(1.0, 1.0 - float(p["transparency_factor"])))
    roughness = 0.5
    shin = p.get("shininess")
    if shin is not None and float(shin) > 0:
        roughness = max(0.05, min(1.0, math.sqrt(2.0 / (float(shin) + 2.0))))
        approx.append("roughness derived from Phong shininess (approximation)")
    tex_inputs: dict = {}
    for c in mat["texture_connections"]:
        slot = c["material_property"]
        t = textures_by_id.get(c["texture_id"])
        extra = (texture_map or {}).get(slot)
        if slot not in TEXTURE_INPUTS and not extra:
            loss.append({"category": "materials", "severity": "info", "item": f"{mat['name']}: texture slot '{slot}'",
                         "description": "Texture slot has no UsdPreviewSurface mapping and was not transferred."})
            continue
        if t is None or not t["exists"]:
            warnings.append(f"Material '{mat['name']}': texture for '{slot}' not found; using constant value.")
            continue
        usd_input, space = (extra, "raw") if extra else TEXTURE_INPUTS[slot]
        dest = tex_dest(t["resolved_path"])
        if Path(dest).suffix.lower() not in SUPPORTED_TEXTURE_EXTS:
            warnings.append(f"Texture '{dest}' has a format some USD renderers cannot read; consider converting to png/jpg.")
        tex_inputs[usd_input] = {"texture_id": t["id"], "source": t["resolved_path"], "dest": dest, "color_space": space}
        if extra:
            tex_inputs[usd_input].update(channel="r", slot=slot)
    return {"id": mat["id"], "fbx_name": mat["name"], "name": path.rsplit("/", 1)[-1], "path": path, "diffuse": diffuse,
            "emissive": emissive, "opacity": opacity, "roughness": roughness, "metallic": 0.0,
            "textures": tex_inputs, "approximations": approx, "shading_model": mat.get("shading_model")}


def _binding_plan(g: dict, materials: dict) -> dict:
    """How a mesh group binds materials: none, one material on the mesh, or GeomSubsets per slot."""
    paths = [materials[x]["path"] if x in materials else None for x in g["material_ids"]]
    bound = [p for p in paths if p]
    if not bound:
        return {"mode": "none"}
    slots = g["baked"]["polygon_slots"]
    if len(paths) > 1 and slots:
        by_slot: dict = defaultdict(list)
        for face, slot in enumerate(slots[:len(g["baked"]["counts"])]):
            by_slot[slot if 0 <= slot < len(paths) else 0].append(face)
        used: set = set()
        subsets = []
        for slot, faces in sorted(by_slot.items()):
            mp = paths[slot]
            if not mp:
                continue
            base = "Mat_" + mp.rsplit("/", 1)[-1]
            name, i = base, 0
            while name in used:
                i += 1
                name = f"{base}_{i}"
            used.add(name)
            subsets.append({"name": name, "faces": faces, "material": mp})
        return {"mode": "subsets", "subsets": subsets} if subsets else {"mode": "none"}
    return {"mode": "single", "material": bound[0]}


def read_purpose(node: dict, warnings: list) -> Optional[str]:
    """Explicit purpose from the node's usdPurpose custom property; None means inherit."""
    for p in node["user_properties"]:
        if p["name"].lower() != PURPOSE_PROPERTY:
            continue
        value = str(p["value"]).strip().lower() if p.get("parsed") and p["value"] is not None else None
        if value not in PURPOSE_VALUES:
            warnings.append(f"Node '{node['name']}': invalid usdPurpose value {p.get('value')!r}; ignored.")
            return None
        return None if value == "default" else value
    return None


def build_plan(sd: dict, audit_report: dict, options: ConvertOptions, source_name: str = "asset") -> dict:
    """Build the full conversion plan: prims per layer, baked meshes, materials, textures, bbox, warnings and loss.

    Layout: /<asset> (main file) -> geo (payload: geometry.usda) -> render / prototypes, and mtl (reference: material.usda).
    """
    warnings: list = []
    loss: list = []
    asset = asset_name_from(options.asset_name or source_name)
    paths = {"root": f"/{asset}", "geo": f"/{asset}/geo", "render": f"/{asset}/geo/render",
             "prototypes": f"/{asset}/geo/prototypes",
             "proxy": f"/{asset}/geo/proxy", "mtl": f"/{asset}/mtl"}
    files = {"main": f"{asset}.usda", "geo": "geometry.usda", "mtl": "material.usda"}  # one folder per asset, so fixed names cannot collide
    nodes = sd["nodes"]
    conv, conv_info, w = conversion_matrix(sd)
    warnings.extend(w)
    conv_inv = fa.mat_inv(conv)

    # cameras and lights are removed together with their whole subtree; nothing is re-parented
    by_id = {n["id"]: n for n in nodes}
    children_of: dict = defaultdict(list)
    for n in nodes:
        children_of[n["parent_id"]].append(n["id"])
    stack = [n["id"] for n in nodes if any(t in DROPPED_ATTRIBUTE_TYPES for t in n["attribute_types"])]
    dropped: set = set()
    while stack:
        nid = stack.pop()
        if nid not in dropped:
            dropped.add(nid)
            stack.extend(children_of[nid])
    removed = [{"path": n["path"], "type": n["type"]} for n in nodes if n["id"] in dropped]
    removed_polygons = 0
    for n in nodes:
        mesh = sd["meshes"].get(n["mesh_id"]) if n["id"] in dropped else None
        geom = mesh.get("geometry") if mesh else None
        if geom and geom["face_vertex_counts"]:
            removed_polygons += len(geom["face_vertex_counts"])
            loss.append({"category": "removed", "severity": "warning", "item": n["path"],
                         "description": f"Geometry '{n['path']}' is inside a camera/light subtree and was removed."})

    kept = [n for n in nodes if n["id"] not in dropped]
    has_kept_children = {n["parent_id"] for n in kept if n["parent_id"] is not None}

    # explicit purpose per node, and the computed (inherited) purpose
    explicit = {n["id"]: read_purpose(n, warnings) for n in kept}
    computed: dict = {}

    def computed_purpose(nid: int) -> str:
        """Purpose of a node after inheritance from its kept ancestors."""
        if nid not in computed:
            kp = by_id[nid]["parent_id"]
            computed[nid] = explicit[nid] or ("render" if kp is None else computed_purpose(kp))  # top level inherits geo/render
        return computed[nid]

    # world matrices (source space) and conjugated local matrices (target space)
    world: dict = {}
    for n in nodes:
        t = n["transform"]
        wm = t.get("world_matrix")
        if wm is None or any(v is None for row in wm for v in row):
            parent = world.get(n["parent_id"], fa.mat_identity())
            wm = fa.mat_mul(t.get("local_matrix") or fa.mat_identity(), parent)
            warnings.append(f"Node '{n['name']}': world matrix unavailable; rebuilt from local transform.")
        world[n["id"]] = wm
    local_target: dict = {}
    for n in kept:
        wm = world[n["id"]]
        kp = n["parent_id"]
        if kp is None:
            loc = wm
        else:
            pinv = fa.mat_inv(world[kp])
            if pinv is None:
                loc = n["transform"].get("local_matrix") or fa.mat_identity()
                warnings.append(f"Node '{n['name']}': parent transform is singular; used FBX local matrix.")
            else:
                loc = fa.mat_mul(wm, pinv)
        local_target[n["id"]] = _clean(fa.mat_mul(fa.mat_mul(conv_inv, loc), conv))

    # instancing groups: same mesh + same materials + same geometric transform
    groups: dict = {}
    order: list = []
    node_group: dict = {}
    for n in kept:
        mid = n["mesh_id"]
        if mid is None:
            continue
        mesh = sd["meshes"].get(mid)
        geom = mesh.get("geometry") if mesh else None
        if not geom or not geom["face_vertex_counts"] or not geom["points"]:
            loss.append({"category": "geometry", "severity": "warning", "item": n["path"],
                         "description": "Mesh is empty or geometry was not extracted; node kept as an empty Xform."})
            continue
        geo = n["transform"].get("geometric_matrix")
        if geo is None:
            geo = geometric_from_trs(n["transform"])
            if geo is not None:
                warnings.append(f"Node '{n['name']}': geometric matrix unavailable from the SDK; rebuilt from stored translation/rotation/scale.")
        geo = geo or fa.mat_identity()
        key = (mid, tuple(n["material_ids"]), tuple(round(v, 6) for row in geo for v in row))
        if key not in groups:
            groups[key] = {"id": f"geo{len(groups)}", "mesh_id": mid, "material_ids": list(n["material_ids"]), "geo": geo, "nodes": []}
            order.append(key)
        groups[key]["nodes"].append(n["id"])
        node_group[n["id"]] = key

    for key in order:
        g = groups[key]
        g["instanced"] = options.instancing and len(g["nodes"]) > 1
        g["baked"] = bake_mesh(sd["meshes"][g["mesh_id"]]["geometry"], fa.mat_mul(g["geo"], conv), sd["meshes"][g["mesh_id"]]["name"])

    # materials actually used by meshes
    used_mat_ids: list = []
    for key in order:
        for mid in groups[key]["material_ids"]:
            if mid not in used_mat_ids and mid in sd["materials"]:
                used_mat_ids.append(mid)
    alloc = NameAllocator()
    alloc.reserve(paths["root"], "geo")
    alloc.reserve(paths["root"], "mtl")
    alloc.reserve(paths["geo"], "render")
    alloc.reserve(paths["geo"], "prototypes")
    alloc.reserve(paths["geo"], "proxy")
    textures_by_id = {t["id"]: t for t in audit_report.get("textures", [])}
    tex_names: dict = {}
    taken: dict = {}

    def tex_dest(src: str) -> str:
        """Destination file name in textures/ for a source texture, unique per source file."""
        if src in tex_names:
            return tex_names[src]
        base = Path(src).name
        name, i = base, 0
        while name in taken and taken[name] != src:
            i += 1
            name = f"{Path(base).stem}_{i}{Path(base).suffix}"
        taken[name] = src
        tex_names[src] = name
        return name

    materials: dict = {}
    for mid in used_mat_ids:
        m = sd["materials"][mid]
        mname = alloc.claim(paths["mtl"], sanitize_name(m["name"], "Material"))
        materials[mid] = plan_material(m, textures_by_id, tex_dest, mname, f"{paths['mtl']}/{mname}", warnings, loss,
                                       options.texture_map)
    unused = [m["name"] for mid, m in sd["materials"].items() if mid not in materials]
    if unused:
        loss.append({"category": "materials", "severity": "info", "item": ", ".join(unused[:10]),
                     "description": "Materials not assigned to any converted mesh were not written."})

    # prims (each record says which file/layer it is authored in)
    prims: list = []

    def add(path: str, type_: str, layer: str, role: str, **extra: Any) -> dict:
        """Append a prim record (path, type, file layer, role plus extra fields) to the plan and return it."""
        rec = {"path": path, "name": path.rsplit("/", 1)[-1], "type": type_, "parent": path.rsplit("/", 1)[0] or None,
               "layer": layer, "role": role}
        rec.update(extra)
        prims.append(rec)
        return rec

    add(paths["root"], "Xform", "main", "root")
    add(paths["geo"], "Scope", "main", "scope", payload=files["geo"])
    add(paths["render"], "Scope", "geo", "scope", purpose="render")
    if any(explicit[n["id"]] == "proxy" and n["parent_id"] is None for n in kept):
        add(paths["proxy"], "Scope", "geo", "scope", purpose="proxy")
    protos = [k for k in order if groups[k]["instanced"]]
    if protos:
        add(paths["prototypes"], "Scope", "geo", "scope", visible=False)  # keeps prototypes from rendering at the origin
    add(paths["mtl"], "Scope", "main", "scope", reference=files["mtl"])
    for m in materials.values():
        add(m["path"], "Material", "mtl", "material", fbx_name=m["fbx_name"])
    for k in protos:
        g = groups[k]
        g["binding"] = _binding_plan(g, materials)
        pname = alloc.claim(paths["prototypes"], sanitize_name(g["baked"]["name"], "Prototype"))
        g["proto_path"] = f"{paths['prototypes']}/{pname}"
        add(g["proto_path"], "Xform", "geo", "prototype", group=g["id"])
        add(g["proto_path"] + "/Mesh", "Mesh", "geo", "prototype_mesh", group=g["id"], binding=g["binding"])
    for k in order:
        if not groups[k]["instanced"]:
            groups[k]["binding"] = _binding_plan(groups[k], materials)

    revit = {e["node_id"]: e["element_id"] for e in audit_report.get("revit_metadata", {}).get("elements", [])}
    path_of: dict = {}
    for n in kept:
        kp = n["parent_id"]
        if kp is not None:
            parent = path_of[kp]
        else:
            parent = paths["proxy"] if explicit[n["id"]] == "proxy" else paths["render"]
        name = alloc.claim(parent, sanitize_name(n["name"], "Node"))
        path = f"{parent}/{name}"
        path_of[n["id"]] = path
        props = {re.sub(r"[:\s]+", "_", p["name"]): p["value"] for p in n["user_properties"] if p["parsed"] and p["value"] is not None}
        fbx_meta = {"originalName": n["name"], "originalPath": n["path"], "nodeId": str(n["id"]), "nodeType": n["type"]}
        if props:
            fbx_meta["userProperties"] = props
        if n["id"] in revit:
            fbx_meta["revitElementId"] = revit[n["id"]]
        common = {"node_id": n["id"], "matrix": local_target[n["id"]], "top_level": kp is None,
                  "visible": n["visibility"] is not False and n["show"] is not False, "custom": {"fbx": fbx_meta},
                  "renamed": name != n["name"], "original_name": n["name"],
                  "purpose": explicit[n["id"]], "computed_purpose": computed_purpose(n["id"])}
        key = node_group.get(n["id"])
        if key is None:
            add(path, "Xform", "geo", "node", **common)
            continue
        g = groups[key]
        if g["instanced"]:
            # instance = Xform that references the prototype Xform (which holds the Mesh); instanceable prims cannot carry children
            if n["id"] in has_kept_children:
                add(path, "Xform", "geo", "node", **common)
                alloc.reserve(path, "Geo")
                add(path + "/Geo", "Xform", "geo", "instance", group=g["id"], reference=g["proto_path"], matrix=fa.mat_identity(),
                    computed_purpose=computed_purpose(n["id"]), top_level=False, visible=True, custom={}, renamed=False, original_name=n["name"])
            else:
                add(path, "Xform", "geo", "instance", group=g["id"], reference=g["proto_path"], **common)
        elif n["id"] in has_kept_children:  # geometry plus child nodes: Xform group with a Mesh child
            add(path, "Xform", "geo", "node", **common)
            alloc.reserve(path, "Mesh")
            add(path + "/Mesh", "Mesh", "geo", "mesh", group=g["id"], matrix=fa.mat_identity(), top_level=False, visible=True,
                computed_purpose=computed_purpose(n["id"]), custom={}, renamed=False, original_name=n["name"], binding=g["binding"])
        else:
            add(path, "Mesh", "geo", "mesh", group=g["id"], binding=g["binding"], **common)

    # bounding box over all placements, then recentering (bottom center at origin)
    boxes, all_boxes = [], []
    for key in order:
        g = groups[key]
        ext = g["baked"]["extent"]
        if ext is None:
            continue
        for nid in g["nodes"]:
            wt = fa.mat_mul(fa.mat_mul(conv_inv, world[nid]), conv)
            b = fa.bbox_through_matrix({"min": ext[0], "max": ext[1]}, [wt])
            if b:
                all_boxes.append(b)
                if computed_purpose(nid) not in HELPER_PURPOSES:
                    boxes.append(b)
    bounds_from_helpers = bool(all_boxes) and not boxes
    if bounds_from_helpers:
        warnings.append("All geometry is proxy/guide; bounds and recentering use it.")
        boxes = all_boxes
    bbox_before = bbox_after = offset = None
    if boxes:
        mn = [min(b["min"][i] for b in boxes) for i in range(3)]
        mx = [max(b["max"][i] for b in boxes) for i in range(3)]
        bbox_before = {"min": mn, "max": mx, "units": "meters"}
        offset = [-(mn[0] + mx[0]) / 2, -(mn[1] + mx[1]) / 2, -mn[2]] if options.recenter else [0.0, 0.0, 0.0]
        for rec in prims:
            if rec.get("top_level"):
                for i in range(3):
                    rec["matrix"][3][i] += offset[i]
        bbox_after = {"min": [mn[i] + offset[i] for i in range(3)], "max": [mx[i] + offset[i] for i in range(3)], "units": "meters"}
    else:
        warnings.append("No geometry found; nothing to recenter.")

    return {"asset": asset, "paths": paths, "files": files, "conversion": conv_info, "prims": prims,
            "groups": {groups[k]["id"]: groups[k] for k in order}, "materials": materials,
            "textures": [{"source": s, "dest": d} for s, d in tex_names.items()], "removed_nodes": removed, "removed_polygons": removed_polygons,
            "bbox_before": bbox_before, "bbox_after": bbox_after, "offset": offset,
            "recentered": bool(options.recenter and boxes), "bounds_from_helpers": bounds_from_helpers, "warnings": warnings, "loss": loss}


def build_loss_report(sd: dict, plan: dict) -> list:
    """FBX data that could not be (fully) transferred. Combines plan losses with scene-level findings."""
    loss = list(plan["loss"])
    counts = sd["object_class_counts"]

    def add(category: str, item: str, desc: str, severity: str = "info") -> None:
        """Append one entry to the loss report."""
        loss.append({"category": category, "severity": severity, "item": item, "description": desc})

    if counts.get("FbxAnimStack") or counts.get("FbxAnimCurve"):
        add("animation", f"{counts.get('FbxAnimStack', 0)} stacks, {counts.get('FbxAnimCurve', 0)} curves", "Animation is not converted; static pose at default time is exported.")
    removed = plan.get("removed_nodes", [])
    if removed or counts.get("FbxCamera") or counts.get("FbxLight"):
        add("removed", f"{len(removed)} nodes: " + ", ".join(r["path"] for r in removed[:10]),
            f"Cameras and lights are removed on purpose ({counts.get('FbxCamera', 0)} cameras, {counts.get('FbxLight', 0)} lights); their descendants were removed too.")
    for cls, label in (("FbxSkin", "skinning"), ("FbxBlendShape", "blend shapes")):
        if counts.get(cls):
            add(label, f"{counts[cls]} objects", f"FBX {label} are not converted.", "warning")
    unsupported = [n["path"] for n in sd["nodes"] if n["attribute_types"] and any(t in ("Nurbs", "Patch", "Skeleton", "NurbsSurface", "NurbsCurve", "Line", "SubDiv") for t in n["attribute_types"])]
    if unsupported:
        add("geometry", ", ".join(unsupported[:10]), "Non-mesh geometry (NURBS, patches, skeletons, lines) is not converted; nodes kept as Xforms.", "warning")
    smooth = sum(1 for m in sd["meshes"].values() if m["smoothing"]["layer_count"])
    if smooth:
        add("geometry", f"{smooth} meshes", "FBX smoothing groups are not transferred; normals are used instead.")
    tang = sum(1 for m in sd["meshes"].values() if m["tangent_layer_count"] or m["binormal_layer_count"])
    if tang:
        add("geometry", f"{tang} meshes", "Tangents/binormals are not transferred.")
    no_normals = [m["name"] for m in sd["meshes"].values() if m["normals"]["layer_count"] == 0]
    if no_normals:
        add("geometry", ", ".join(x or "(unnamed)" for x in no_normals[:10]), "No normals in FBX; renderers will derive them.")
    odd_map = [n["path"] for n in sd["nodes"] if n["mesh_id"] in sd["meshes"] and sd["meshes"][n["mesh_id"]]["material_layers"]
               and sd["meshes"][n["mesh_id"]]["material_layers"][0]["mapping_mode"] not in ("ByPolygon", "AllSame")]
    if odd_map:
        add("materials", ", ".join(odd_map[:10]), "Material mapping mode not supported; first material slot used for the whole mesh.", "warning")
    extra_layers = [m["name"] for m in sd["meshes"].values() if len(m["material_layers"]) > 1]
    if extra_layers:
        add("materials", ", ".join(extra_layers[:10]), "Only the first material layer is used.")
    if any(any(not p["parsed"] for p in n["user_properties"]) for n in sd["nodes"]):
        add("metadata", "custom properties", "Some custom properties could not be parsed and were not transferred.")
    if plan["materials"] and any(plan["materials"][m]["textures"] for m in plan["materials"]):
        add("materials", "texture transforms", "FBX texture UV transforms (tiling/offset/rotation) are not read; textures are mapped 1:1 to the first UV set (st).")
    add("scene", "front axis", "FBX front axis is not used; only the up axis and units are converted.")
    add("transforms", "pivots / pre-post rotation / geometric transform", "Baked into node transforms and mesh points (transferred, not preserved as separate data).")
    return loss


def hierarchy_preview(plan: dict) -> list:
    """Text tree of the USD prim structure (and which file each branch lives in)."""
    prims = plan["prims"]
    children: dict = defaultdict(list)
    for p in prims:
        children[p["parent"]].append(p)
    groups = plan["groups"]

    def tag(p: dict) -> str:
        """Suffix showing an explicitly authored purpose."""
        return f'  <{p["purpose"]}>' if p.get("purpose") else ""

    def label(p: dict) -> str:
        """Text label for one prim in the hierarchy preview, depending on its role."""
        role = p["role"]
        if role == "root":
            return f'{p["name"]}  [Xform, kind=component, defaultPrim, file: {plan["files"]["main"]}]'
        if role == "scope":
            if p.get("visible") is False:
                return f'{p["name"]}  [Scope, invisible]'
            if p.get("payload"):
                return f'{p["name"]}  [Scope, payload -> {p["payload"]}]'
            if p.get("reference"):
                return f'{p["name"]}  [Scope, reference -> {p["reference"]}]'
            return f'{p["name"]}  [Scope]'
        if role == "node":
            extra = f'  (FBX name: "{p["original_name"]}")' if p.get("renamed") else ""
            return f'{p["name"]}  [Xform{"" if p["visible"] else ", invisible"}]{extra}'
        if role == "instance":
            extra = f'  (FBX name: "{p["original_name"]}")' if p.get("renamed") else ""
            return f'{p["name"]}  [Xform, instanceable -> {p["reference"]}]{extra}'
        if role == "prototype":
            return f'{p["name"]}  [Xform, prototype for {len(groups[p["group"]]["nodes"])} instances]'
        if role in ("mesh", "prototype_mesh"):
            b = groups[p["group"]]["baked"]
            extra = f'  (FBX name: "{p["original_name"]}")' if p.get("renamed") else ""
            return f'{p["name"]}  [Mesh, {len(b["counts"])} faces, {len(b["points"])} points]{extra}'
        if role == "material":
            return f'{p["name"]}  [Material, UsdPreviewSurface]'
        return f'{p["name"]}  [{p["type"]}]'

    lines: list = []

    def walk(parent: Optional[str], prefix: str) -> None:
        """Recursively append the children of a prim to the preview, drawing the tree branches."""
        kids = children.get(parent, [])
        for i, p in enumerate(kids):
            last = i == len(kids) - 1
            if parent is None:
                lines.append(label(p) + tag(p))
                walk(p["path"], "")
            else:
                lines.append(prefix + ("`-- " if last else "|-- ") + label(p) + tag(p))
                walk(p["path"], prefix + ("    " if last else "|   "))
    walk(None, "")
    return lines


def validate_plan(plan: dict, audit_report: dict) -> list:
    """Checks that need no USD library: geometry validity, polygon totals, scale and texture presence."""
    checks: list = []

    def add(name: str, status: str, detail: str) -> None:
        """Append one validation check (name, pass/warn/fail status, detail)."""
        checks.append({"name": name, "status": status, "detail": detail})

    bad = []
    for gid, g in plan["groups"].items():
        b = g["baked"]
        n_pts, counts, idx = len(b["points"]), b["counts"], b["indices"]
        problems = []
        if sum(counts) != len(idx):
            problems.append("face counts do not sum to index count")
        if idx and (min(idx) < 0 or max(idx) >= n_pts):
            problems.append("vertex index out of range")
        if counts and min(counts) < 3:
            problems.append("face with fewer than 3 vertices")
        if any(not math.isfinite(c) for p in b["points"] for c in p):
            problems.append("non-finite point")
        if b["normals"] is not None and len(b["normals"]) != len(idx):
            problems.append("normals length mismatch")
        for u in b["uv_sets"]:
            if len(u["values"]) != len(idx):
                problems.append(f"uv set '{u['name']}' length mismatch")
        if problems:
            bad.append(f"{b['name'] or gid}: {'; '.join(problems)}")
    add("geometry_validity", "fail" if bad else "pass", "; ".join(bad) if bad else f"{len(plan['groups'])} mesh groups valid")
    degenerate = audit_report.get("geometry_audit", {}).get("summary", {}).get("degenerate_polygon_total")
    if degenerate:
        add("degenerate_polygons", "warn", f"{degenerate} degenerate polygons were kept as-is (audit finding).")
    placed = sum(len(g["baked"]["counts"]) * len(g["nodes"]) for g in plan["groups"].values())
    expected = audit_report.get("statistics", {}).get("polygon_count")
    if expected is not None:
        expected -= plan["removed_polygons"]
        add("polygon_count_matches_audit", "pass" if placed == expected else "fail", f"USD plan {placed} vs audit {expected}")
    if plan["bbox_after"]:
        mn, mx = plan["bbox_after"]["min"], plan["bbox_after"]["max"]
        dims = [mx[i] - mn[i] for i in range(3)]
        big = max(dims)
        if big > 1000 or (0 < big < 0.001):
            add("scale", "warn", f"Largest dimension is {big:.6g} m, which looks unusual. Check source units.")
        else:
            add("scale", "pass", f"Size {dims[0]:.3f} x {dims[1]:.3f} x {dims[2]:.3f} m")
        if plan["recentered"]:
            ok = abs(mn[2]) < 1e-6 and abs(mn[0] + mx[0]) < 1e-6 and abs(mn[1] + mx[1]) < 1e-6
            add("recentered", "pass" if ok else "fail", "bottom center at origin" if ok else f"bbox min {mn}, max {mx}")
    missing = [t for t in audit_report.get("textures", []) if t.get("has_file_reference") and not t["exists"]]
    add("textures", "warn" if missing else "pass",
        f"{len(missing)} missing: " + ", ".join(str(t['file_name'] or t['relative_file_name']) for t in missing[:5]) if missing else "all referenced textures found")
    return checks


# --------------------------------------------------------------------------- #
# USD writing and stage validation (needs pxr)
# --------------------------------------------------------------------------- #
def import_pxr() -> dict:
    """Import pxr modules or raise UsdDependencyError with install guidance."""
    try:
        from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, Vt  # type: ignore
    except ImportError as exc:
        raise UsdDependencyError(
            f"USD Python modules ('pxr') are not importable with {sys.executable}. "
            f"Install them for this interpreter, e.g. 'py -3.10 -m pip install usd-core'. Original error: {exc}") from exc
    return {"Gf": Gf, "Kind": Kind, "Sdf": Sdf, "Usd": Usd, "UsdGeom": UsdGeom, "UsdShade": UsdShade, "Vt": Vt}


def _author_xform(px: dict, prim: Any, matrix: list) -> None:
    """Author translate/orient/scale ops for a 4x4 matrix, or one matrix op if it has shear or mirroring."""
    Gf, UsdGeom = px["Gf"], px["UsdGeom"]
    if _is_identity(matrix, 1e-9):
        return
    xf = UsdGeom.Xformable(prim)
    d = decompose_trs(matrix)
    if d is None:
        xf.AddTransformOp().Set(Gf.Matrix4d(*[v for row in matrix for v in row]))
        return
    t = d["translate"]
    if any(abs(v) > 1e-12 for v in t):
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
    w, x, y, z = d["orient"]
    if abs(abs(w) - 1.0) > 1e-9:
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    if any(abs(s - 1.0) > 1e-9 for s in d["scale"]):
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*d["scale"]))


def _author_material(px: dict, stage: Any, m: dict, base: str) -> None:
    """Author a UsdPreviewSurface material at `base` (a path inside `stage`)."""
    Gf, Sdf, UsdShade = px["Gf"], px["Sdf"], px["UsdShade"]
    mat = UsdShade.Material.Define(stage, base)
    sh = UsdShade.Shader.Define(stage, base + "/PreviewSurface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*m["diffuse"]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(m["roughness"]))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(m["opacity"]))
    if m["emissive"]:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*m["emissive"]))
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    reader = None
    if m["textures"]:
        reader = UsdShade.Shader.Define(stage, base + "/stReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for usd_input, t in m["textures"].items():
        tex = UsdShade.Shader.Define(stage, f"{base}/{usd_input}Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./textures/{t['dest']}"))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(t["color_space"])
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if t.get("channel"):  # single-channel map for a float input (roughness, metallic)
            tex.CreateOutput(t["channel"], Sdf.ValueTypeNames.Float)
            sh.CreateInput(usd_input, Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), t["channel"])
            continue
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        if usd_input == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        else:
            sh.CreateInput(usd_input, Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")


def _author_extent(px: dict, mesh: Any) -> None:
    """Author the local-space extent computed from the mesh's authored points."""
    extent = px["UsdGeom"].PointBased.ComputeExtent(mesh.GetPointsAttr().Get())
    if not extent:
        raise ValueError(f"Could not compute extent for {mesh.GetPath()}")
    mesh.CreateExtentAttr(extent)


def check_extents(px: dict, root: Any) -> dict:
    """Validate the authored extent of every Mesh under `root` against its local-space points."""
    Usd, UsdGeom = px["Usd"], px["UsdGeom"]
    valid, problems = 0, []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points, extent = mesh.GetPointsAttr().Get(), mesh.GetExtentAttr()
        value = extent.Get() if extent.HasAuthoredValue() else None
        path = prim.GetPath().pathString
        if not points:
            problems.append(f"{path}: no points")
        elif value is None or len(value) != 2:
            problems.append(f"{path}: missing extent")
        elif not all(math.isfinite(v) for corner in value for v in corner):
            problems.append(f"{path}: non-finite extent")
        elif any(not value[0][i] <= p[i] <= value[1][i] for p in points for i in range(3)):
            problems.append(f"{path}: points outside extent")
        elif any(abs(value[0][i] - min(p[i] for p in points)) > 1e-5 or abs(value[1][i] - max(p[i] for p in points)) > 1e-5
                 for i in range(3)):
            problems.append(f"{path}: extent does not match points")
        else:
            valid += 1
    return {"meshes_validated": valid, "problems": problems}


def _author_mesh(px: dict, stage: Any, path: str, baked: dict, subsets: list) -> Any:
    """Author a Mesh prim (geometry only; material bindings are authored in the main file)."""
    Gf, Sdf, UsdGeom, Vt = px["Gf"], px["Sdf"], px["UsdGeom"], px["Vt"]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in baked["points"]]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(baked["counts"]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(baked["indices"]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if baked["left_handed"]:
        mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
    if baked["normals"] is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in baked["normals"]]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    api = UsdGeom.PrimvarsAPI(mesh)
    for i, uv in enumerate(baked["uv_sets"]):
        pv = api.CreatePrimvar("st" if i == 0 else f"st{i}", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in uv["values"]]))
    if baked["colors"]:
        pv = api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in baked["colors"]]))
    _author_extent(px, mesh)
    for sub in subsets:
        UsdGeom.Subset.CreateGeomSubset(mesh, sub["name"], UsdGeom.Tokens.face, Vt.IntArray(sub["faces"]),
                                        "materialBind", UsdGeom.Tokens.partition)
    return mesh.GetPrim()


def _author_common(px: dict, prim: Any, rec: dict) -> None:
    """Transform ops, visibility and FBX metadata shared by node, mesh and instance prims."""
    _author_xform(px, prim, rec["matrix"])
    if not rec["visible"]:
        px["UsdGeom"].Imageable(prim).CreateVisibilityAttr(px["UsdGeom"].Tokens.invisible)
    if rec.get("purpose"):
        px["UsdGeom"].Imageable(prim).CreatePurposeAttr(rec["purpose"])
    if rec.get("custom"):
        prim.SetCustomData(_plain(rec["custom"]))


def _layer_local(plan: dict, path: str, layer: str) -> str:
    """Path of a prim inside its own file: geo file root is /geo, mtl file root is /mtl."""
    if layer == "geo":
        return "/geo" + path[len(plan["paths"]["geo"]):]
    if layer == "mtl":
        return "/mtl" + path[len(plan["paths"]["mtl"]):]
    return path


def write_usd(plan: dict, out_dir: Path, source_info: dict) -> dict:
    """Write <asset>.usda (main), geometry.usda (payload), material.usda (reference) and copy textures."""
    px = import_pxr()
    Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, Vt = (px[k] for k in ("Gf", "Kind", "Sdf", "Usd", "UsdGeom", "UsdShade", "Vt"))
    out_dir.mkdir(parents=True, exist_ok=True)
    files, paths, groups = plan["files"], plan["paths"], plan["groups"]
    doc = f"Converted from {source_info['filename']} by {CONVERTER_NAME} {CONVERTER_VERSION}"

    def new_stage(name: str, root_name: Optional[str]) -> Any:
        """Create a Z-up, 1.0 m-per-unit stage file, with an optional default Scope root."""
        st = Usd.Stage.CreateNew(str(out_dir / name))
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        st.GetRootLayer().documentation = doc
        if root_name:
            st.SetDefaultPrim(UsdGeom.Scope.Define(st, "/" + root_name).GetPrim())
        return st

    # geometry payload file
    geo = new_stage(files["geo"], "geo")
    for rec in plan["prims"]:
        if rec["layer"] != "geo":
            continue
        lp, role = _layer_local(plan, rec["path"], "geo"), rec["role"]
        if role == "scope":
            scope = UsdGeom.Scope.Define(geo, lp)
            if rec.get("visible") is False:
                scope.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            if rec.get("purpose"):
                scope.CreatePurposeAttr(rec["purpose"])
        elif role == "node":
            _author_common(px, UsdGeom.Xform.Define(geo, lp).GetPrim(), rec)
        elif role == "mesh":
            prim = _author_mesh(px, geo, lp, groups[rec["group"]]["baked"], rec["binding"].get("subsets", []))
            _author_common(px, prim, rec)
        elif role == "prototype":
            UsdGeom.Xform.Define(geo, lp)
        elif role == "prototype_mesh":
            _author_mesh(px, geo, lp, groups[rec["group"]]["baked"], rec["binding"].get("subsets", []))
        elif role == "instance":
            prim = UsdGeom.Xform.Define(geo, lp).GetPrim()
            prim.GetReferences().AddInternalReference(Sdf.Path(_layer_local(plan, rec["reference"], "geo")))
            prim.SetInstanceable(True)
            _author_common(px, prim, rec)
    geo.GetRootLayer().Save()

    # material file
    mtl = new_stage(files["mtl"], "mtl")
    for rec in plan["prims"]:
        if rec["layer"] == "mtl":
            _author_material(px, mtl, next(m for m in plan["materials"].values() if m["path"] == rec["path"]),
                             _layer_local(plan, rec["path"], "mtl"))
    mtl.GetRootLayer().Save()

    # main file: root prim, payload, reference, bindings (as overrides) and extents hint
    main = new_stage(files["main"], None)
    root = UsdGeom.Xform.Define(main, paths["root"]).GetPrim()
    main.SetDefaultPrim(root)
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    Usd.ModelAPI(root).SetAssetName(plan["asset"])
    root.SetCustomDataByKey("fbx:sourceFilename", source_info["filename"])
    UsdGeom.Scope.Define(main, paths["geo"]).GetPrim().GetPayloads().AddPayload(Sdf.Payload("./" + files["geo"]))
    UsdGeom.Scope.Define(main, paths["mtl"]).GetPrim().GetReferences().AddReference("./" + files["mtl"])

    def bind(path: str, material_path: str) -> None:
        """Bind a material to a prim, creating an override if the prim only exists in the geometry payload."""
        prim = main.GetPrimAtPath(path) or main.OverridePrim(path)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(main.GetPrimAtPath(material_path)))

    for rec in plan["prims"]:
        b = rec.get("binding")
        if rec["role"] not in ("mesh", "prototype_mesh") or not b or b["mode"] == "none":
            continue
        if b["mode"] == "single":
            bind(rec["path"], b["material"])
        else:
            for sub in b["subsets"]:
                bind(f"{rec['path']}/{sub['name']}", sub["material"])
    if plan["bbox_after"]:
        mn, mx = plan["bbox_after"]["min"], plan["bbox_after"]["max"]
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(UsdGeom.Imageable.GetOrderedPurposeTokens()))
        model = UsdGeom.ModelAPI(root)
        model.SetExtentsHint(model.ComputeExtentsHint(cache))  # one min/max pair per purpose
    main.GetRootLayer().customLayerData = _plain({"fbxSource": source_info, "converter": {"name": CONVERTER_NAME, "version": CONVERTER_VERSION}})
    main.GetRootLayer().Save()

    copied = []
    if plan["textures"]:
        tex_dir = out_dir / "textures"
        tex_dir.mkdir(exist_ok=True)
        for t in plan["textures"]:
            shutil.copy2(t["source"], tex_dir / t["dest"])
            copied.append(t["dest"])
    return {"files": [files["main"], files["geo"], files["mtl"]], "textures_copied": copied,
            "usd_version": ".".join(str(v) for v in Usd.GetVersion())}


def _plain(obj: Any) -> Any:
    """Dict/list/str/number/bool only (USD dictionaries reject None and tuples)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj if v is not None]
    if isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def validate_stage(out_dir: Path, plan: dict, audit_report: dict) -> list:
    """Re-open the written asset and verify metadata, layout, mesh types, bindings, instancing, bounds and compliance."""
    px = import_pxr()
    Usd, UsdGeom, UsdShade = px["Usd"], px["UsdGeom"], px["UsdShade"]
    files, paths = plan["files"], plan["paths"]
    main_path = out_dir / files["main"]
    checks: list = []

    def add(name: str, status: str, detail: str) -> None:
        """Append one validation check (name, pass/warn/fail status, detail)."""
        checks.append({"name": name, "status": status, "detail": detail})

    stage = Usd.Stage.Open(str(main_path))
    bad_meta = []
    for fname in files.values():
        st = stage if fname == files["main"] else Usd.Stage.Open(str(out_dir / fname))
        up, mpu = UsdGeom.GetStageUpAxis(st), UsdGeom.GetStageMetersPerUnit(st)
        if up != "Z" or abs(mpu - 1.0) > 1e-12:
            bad_meta.append(f"{fname}: upAxis={up}, metersPerUnit={mpu}")
    add("stage_metadata", "fail" if bad_meta else "pass", "; ".join(bad_meta) if bad_meta else "main, geo and mtl files are Z-up, 1.0 m per unit")
    dp = stage.GetDefaultPrim()
    ok = bool(dp) and dp.GetPath().pathString == paths["root"] and Usd.ModelAPI(dp).GetKind() == "component"
    add("default_prim", "pass" if ok else "fail", f"defaultPrim={dp.GetPath() if dp else None}, kind={Usd.ModelAPI(dp).GetKind() if dp else None}")
    geo_prim, mtl_prim = stage.GetPrimAtPath(paths["geo"]), stage.GetPrimAtPath(paths["mtl"])
    layout_ok = (bool(geo_prim) and geo_prim.HasAuthoredPayloads() and bool(mtl_prim) and mtl_prim.HasAuthoredReferences()
                 and bool(stage.GetPrimAtPath(paths["render"])) and all((out_dir / f).is_file() for f in files.values()))
    add("layout_payload_reference", "pass" if layout_ok else "fail", f"{paths['geo']} payload -> {files['geo']}, {paths['mtl']} reference -> {files['mtl']}")
    wrong = [p.GetPath().pathString for p in Usd.PrimRange(stage.GetPrimAtPath(paths["geo"])) if p.HasAttribute("points") and p.GetTypeName() != "Mesh"]
    n_mesh = sum(1 for scope in (paths["render"], paths["proxy"]) if stage.GetPrimAtPath(scope)
                 for p in Usd.PrimRange(stage.GetPrimAtPath(scope)) if p.GetTypeName() == "Mesh")
    expected_mesh = sum(1 for r in plan["prims"] if r["role"] == "mesh")
    proto_bad = [r["path"] for r in plan["prims"] if r["role"] == "prototype_mesh"
                 and (not stage.GetPrimAtPath(r["path"]) or stage.GetPrimAtPath(r["path"]).GetTypeName() != "Mesh")]
    add("mesh_prim_types", "pass" if not wrong and not proto_bad and n_mesh == expected_mesh else "fail",
        f"{n_mesh} Mesh prims under render/proxy (expected {expected_mesh}), {sum(1 for r in plan['prims'] if r['role'] == 'prototype_mesh')} prototype Meshes"
        + (f"; non-Mesh geometry: {wrong[:3]}" if wrong else "") + (f"; bad prototypes: {proto_bad[:3]}" if proto_bad else ""))
    instances = sum(1 for p in stage.Traverse() if p.IsInstance())
    expected = sum(len(g["nodes"]) for g in plan["groups"].values() if g["instanced"])
    add("instancing", "pass" if instances == expected else "fail", f"{instances} instances (expected {expected})")
    result = check_extents(px, stage.GetPrimAtPath(paths["geo"]))
    bad = result["problems"]
    add("mesh_extents", "fail" if bad else "pass",
        f"{result['meshes_validated']} meshes validated" + (f", {len(bad)} invalid: " + "; ".join(bad) if bad else ""))
    wrong_purpose = []
    for rec in plan["prims"]:
        if "computed_purpose" not in rec:
            continue
        prim = stage.GetPrimAtPath(rec["path"])
        got = UsdGeom.Imageable(prim).ComputePurpose() if prim else None
        if got != rec["computed_purpose"]:
            wrong_purpose.append(f"{rec['path']}: {got} (planned {rec['computed_purpose']})")
    add("purpose", "fail" if wrong_purpose else "pass",
        "; ".join(wrong_purpose[:3]) if wrong_purpose else "computed purposes match the plan")
    failures = []
    for rec in plan["prims"]:
        b = rec.get("binding")
        if rec["role"] not in ("mesh", "prototype_mesh") or not b or b["mode"] == "none":
            continue
        targets = [(rec["path"], b["material"])] if b["mode"] == "single" else [(f"{rec['path']}/{s['name']}", s["material"]) for s in b["subsets"]]
        for path, mat_path in targets:
            prim = stage.GetPrimAtPath(path)
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim else None
            if not bound or bound.GetPath().pathString != mat_path:
                failures.append(f"{path} -> {mat_path}")
    add("material_bindings", "fail" if failures else "pass", "; ".join(failures[:3]) if failures else "all material bindings resolve to the planned materials")
    missing = [t["dest"] for m in plan["materials"].values() for t in m["textures"].values() if not (out_dir / "textures" / t["dest"]).is_file()]
    add("texture_files", "fail" if missing else "pass", ", ".join(missing) if missing else "all referenced texture files present next to the USD")
    if plan["bbox_after"]:
        ordered = list(UsdGeom.Imageable.GetOrderedPurposeTokens())  # default, render, proxy, guide
        purposes = ordered if plan["bounds_from_helpers"] else [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
        rng = cache.ComputeWorldBound(dp).ComputeAlignedRange()
        mn, mx = list(rng.GetMin()), list(rng.GetMax())
        exp = plan["bbox_after"]
        err = max(abs(mn[i] - exp["min"][i]) for i in range(3)) + max(abs(mx[i] - exp["max"][i]) for i in range(3))
        add("bounds_match_plan", "pass" if err < 1e-3 else "fail", f"USD bbox {['%.4f' % v for v in mn]} .. {['%.4f' % v for v in mx]}")
        hint = UsdGeom.ModelAPI(dp).GetExtentsHint() or []
        n_pairs = len(hint) // 2 if plan["bounds_from_helpers"] else min(len(hint) // 2, 2)
        pairs = [(hint[2 * k], hint[2 * k + 1]) for k in range(n_pairs)]
        pairs = [(lo, hi) for lo, hi in pairs if all(lo[i] <= hi[i] for i in range(3))]  # skip empty purposes
        hint_ok = bool(pairs) and all(
            abs(min(lo[i] for lo, _ in pairs) - exp["min"][i]) < 1e-3 and abs(max(hi[i] for _, hi in pairs) - exp["max"][i]) < 1e-3
            for i in range(3))
        add("extents_hint", "pass" if hint_ok else "fail", "root extentsHint matches the asset bounds" if hint_ok else f"extentsHint={hint}")
        # the audit measures all geometry, so compare against every purpose
        full = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ordered).ComputeWorldBound(dp).ComputeAlignedRange()
        mn, mx = list(full.GetMin()), list(full.GetMax())
        ext = audit_report.get("coordinate_system", {}).get("scene_extent")
        if ext and isinstance(ext.get("size_meters"), list) and not plan["removed_polygons"]:
            a = sorted(ext["size_meters"])
            b = sorted(mx[i] - mn[i] for i in range(3))
            rel = max(abs(a[i] - b[i]) / max(abs(a[i]), 1e-9) for i in range(3))
            add("scale_matches_source", "pass" if rel < 1e-3 else "warn", f"source size (m, sorted) {['%.4f' % v for v in a]} vs USD {['%.4f' % v for v in b]}")
    try:
        from pxr import UsdUtils  # type: ignore
        checker = UsdUtils.ComplianceChecker(arkit=False, skipARKitRootLayerCheck=True, rootPackageOnly=False, skipVariants=False, verbose=False)
        checker.CheckCompliance(str(main_path))
        errs, warns = checker.GetErrors(), checker.GetWarnings()
        add("usd_compliance", "fail" if errs else ("warn" if warns else "pass"), f"{len(errs)} errors, {len(warns)} warnings" + (f": {errs[0]}" if errs else ""))
    except Exception as exc:  # noqa: BLE001
        add("usd_compliance", "warn", f"compliance checker unavailable: {type(exc).__name__}: {exc}")
    return checks


# --------------------------------------------------------------------------- #
# Orchestration and CLI
# --------------------------------------------------------------------------- #
def _status_of(checks: list) -> str:
    """Overall status of a list of checks: 'fail' if any failed, else 'warn' if any warned, else 'pass'."""
    states = {c["status"] for c in checks}
    return "fail" if "fail" in states else ("warn" if "warn" in states else "pass")


def new_report(path: Path, options: ConvertOptions) -> dict:
    """Empty conversion report with every top-level key present."""
    return {
        "converter": {"name": CONVERTER_NAME, "version": CONVERTER_VERSION, "python_version": platform.python_version(), "usd_version": None},
        "source": {"filename": path.name, "filepath": str(path.resolve()), "file_size_bytes": None, "sha256": None,
                   "fbx_file_version": None, "authoring_application": None},
        "output": {"usd_path": None, "textures_dir": None, "report_path": None, "audit_report_path": None},
        "status": "failed", "settings": asdict(options), "audit_gate": {}, "conversion": {}, "summary": {},
        "successes": [], "warnings": [], "errors": [], "validation": {"status": "not_run", "checks": []},
        "loss_report": [], "hierarchy_preview": [], "timing_seconds": None,
    }


def convert_file(fbx: Any, manager: Any, path: Path, out_root: Path, options: ConvertOptions) -> dict:
    """Convert one FBX. Never raises for per-file problems; failures are recorded in the report."""
    t0 = time.perf_counter()
    report = new_report(path, options)
    stem = asset_name_from(options.asset_name or path.stem)
    out_dir = out_root / stem
    scene = None
    try:
        report["source"].update(file_size_bytes=path.stat().st_size, sha256=fa._sha256(path))
        scene, info = fa.load_scene(fbx, manager, path)
        report["source"]["fbx_file_version"] = info["fbx_file_version"]
        audit_opts = fa.AuditOptions(include_geometry=True, deep_topology=True)
        sd = fa.extract_scene(fbx, scene, audit_opts)
        fa._safe(scene.Destroy)
        scene = None
        audit = fa.report_skeleton(path, audit_opts)
        audit["source"].update(file_size_bytes=report["source"]["file_size_bytes"], sha256=report["source"]["sha256"],
                               fbx_file_version=info["fbx_file_version"], document_info=sd["document_info"])
        audit["tool"]["fbx_sdk_version"] = fa._safe(lambda: str(manager.GetVersion()))
        audit.update(fa.analyze_scene_data(sd, path, audit_opts))
        audit["audit"]["status"] = "completed"
        report["source"]["authoring_application"] = sd["document_info"].get("Original_ApplicationName")
        readiness = audit["usd_conversion_readiness"]
        blocking = [i for i in readiness["issues"] if i["severity"] == "blocking"]
        report["audit_gate"] = {"readiness": readiness["status"], "issue_counts": readiness.get("issue_counts", {}),
                                "blocking_issues": [i["description"] for i in blocking], "forced": options.force and readiness["status"] == "BLOCKED"}
        if options.write_audit:
            report["output"]["audit_report_path"] = str(out_dir / f"{stem}.audit.json")
            fa.write_json(audit, out_dir / f"{stem}.audit.json", True)
        if readiness["status"] == "BLOCKED" and not options.force:
            report["status"] = "skipped_blocked"
            report["errors"].append("Audit status is BLOCKED; conversion skipped (use --force to convert anyway).")
        else:
            plan = build_plan(sd, audit, options, source_name=path.stem)
            report["warnings"].extend(plan["warnings"])
            report["conversion"] = {**plan["conversion"], "asset_name": plan["asset"], "files": plan["files"], "offset_meters": plan["offset"], "recentered": plan["recentered"],
                                    "bbox_before_recenter": plan["bbox_before"], "bbox_final": plan["bbox_after"]}
            report["loss_report"] = build_loss_report(sd, plan)
            report["hierarchy_preview"] = hierarchy_preview(plan)
            checks = validate_plan(plan, audit)
            roles = Counter(p["role"] for p in plan["prims"])
            report["summary"] = {"prims": len(plan["prims"]), "nodes": roles["node"], "meshes_written": roles["mesh"],
                                 "prototypes": roles["prototype"], "instances": roles["instance"], "removed_cameras_lights": len(plan["removed_nodes"]), "materials": len(plan["materials"]),
                                 "geometry_by_purpose": dict(Counter(p["computed_purpose"] for p in plan["prims"] if p["role"] in ("mesh", "instance"))),
                                 "textures": len(plan["textures"]), "names_sanitized": sum(1 for p in plan["prims"] if p.get("renamed"))}
            report["successes"].append(f"{roles['node']} group nodes converted to Xforms; {roles['mesh'] + roles['instance']} geometry placements as Mesh prims.")
            if plan["removed_nodes"]:
                report["successes"].append(f"{len(plan['removed_nodes'])} camera/light subtree nodes removed.")
            if roles["instance"]:
                report["successes"].append(f"{roles['instance']} native instances share {roles['prototype']} prototypes.")
            if plan["materials"]:
                report["successes"].append(f"{len(plan['materials'])} materials converted to UsdPreviewSurface.")
            for material in plan["materials"].values():
                mapped = [f"{inp} map from {tex['slot']}" for inp, tex in material["textures"].items() if tex.get("slot")]
                if mapped:
                    report["successes"].append(f"{material['name']}: " + ", ".join(mapped) + ".")
            if report["summary"]["names_sanitized"]:
                report["successes"].append(f"{report['summary']['names_sanitized']} prim names sanitized (original names kept in customData).")
            if options.dry_run:
                report["status"] = "dry_run"
            else:
                usd_path = out_dir / plan["files"]["main"]
                source_info = {"filename": path.name, "sha256": report["source"]["sha256"], "sizeBytes": report["source"]["file_size_bytes"],
                               "fbxFileVersion": info["fbx_file_version"], "authoringApplication": report["source"]["authoring_application"]}
                stats = write_usd(plan, out_dir, source_info)
                report["converter"]["usd_version"] = stats["usd_version"]
                report["output"].update(usd_path=str(usd_path), textures_dir=str(out_dir / "textures") if plan["textures"] else None)
                checks += validate_stage(out_dir, plan, audit)
                extents = next(c for c in checks if c["name"] == "mesh_extents")
                report["summary"]["extent_validation"] = extents["detail"]
                report["successes"].append(f"Wrote {', '.join(stats['files'])}; {len(stats['textures_copied'])} textures copied.")
            report["validation"] = {"status": _status_of(checks), "checks": checks}
            report["warnings"].extend(f"{c['name']}: {c['detail']}" for c in checks if c["status"] == "warn")
            report["errors"].extend(f"{c['name']}: {c['detail']}" for c in checks if c["status"] == "fail")
            report["warnings"].extend(w["description"] for w in plan["loss"] if w["severity"] == "warning")
            if report["status"] != "dry_run":
                report["status"] = "failed" if report["errors"] else ("converted_with_warnings" if report["warnings"] else "converted")
    except (fa.FbxLoadError, UsdDependencyError) as exc:
        report["errors"].append(str(exc))
        report["status"] = "error" if isinstance(exc, UsdDependencyError) else "failed"
    except Exception as exc:  # noqa: BLE001
        LOG.debug("Unexpected error", exc_info=True)
        report["errors"].append(f"Unexpected conversion error ({type(exc).__name__}): {exc}")
        report["status"] = "error"
    finally:
        if scene is not None:
            fa._safe(scene.Destroy)
    report["timing_seconds"] = round(time.perf_counter() - t0, 3)
    return report


def exit_code_for(report: dict) -> int:
    """0 converted, 1 converted with warnings (or dry run with warnings), 2 skipped/failed, 3 tool error."""
    s = report["status"]
    if s == "error":
        return EXIT_ERROR
    if s in ("skipped_blocked", "failed"):
        return EXIT_FAILED
    if s == "dry_run":
        return EXIT_WARNING if report["warnings"] else EXIT_OK
    return EXIT_WARNING if s == "converted_with_warnings" else EXIT_OK


def parse_args(argv: Optional[list]) -> argparse.Namespace:
    """Parse command-line arguments for the converter."""
    p = argparse.ArgumentParser(prog=CONVERTER_NAME, description="Convert FBX to USD (Z-up, meters, geo payload + mtl file, instancing).")
    p.add_argument("input", type=Path, help="FBX file or folder")
    p.add_argument("--output", "-o", type=Path, default=Path("usd_output"), help="Output folder (default ./usd_output)")
    p.add_argument("--recursive", action="store_true", help="Search subfolders (folder input)")
    p.add_argument("--asset-name", help="Root prim and file base name (single file input only). Default: source file name. Always converted to lowercase snake_case")
    p.add_argument("--map-texture", action="append", default=[], metavar="SLOT=INPUT",
                   help="Add or change a slot mapping (repeatable). Default: SpecularFactor=roughness ReflectionFactor=metallic")
    p.add_argument("--no-default-texture-map", action="store_true", help="Do not map SpecularFactor to roughness and ReflectionFactor to metallic")
    p.add_argument("--no-instancing", action="store_true", help="Write every mesh placement as its own Mesh (no prototypes)")
    p.add_argument("--no-recenter", action="store_true", help="Keep the source position instead of moving the bbox bottom center to the origin")
    p.add_argument("--force", action="store_true", help="Convert even if the audit status is BLOCKED")
    p.add_argument("--dry-run", action="store_true", help="Plan, validate and print the hierarchy preview without writing USD")
    p.add_argument("--audit-report", action="store_true", help="Also write <name>.audit.json (never read back)")
    p.add_argument("--print-hierarchy", action="store_true", help="Print the prim hierarchy preview (always on for --dry-run)")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--version", action="version", version=f"{CONVERTER_NAME} {CONVERTER_VERSION}")
    return p.parse_args(argv)


def _print_summary(report: dict, show_tree: bool) -> None:
    """Print a short human-readable summary of one conversion to stdout."""
    out = sys.stdout
    out.write(f"\n{report['source']['filename']}: {report['status'].upper()}  (audit: {report['audit_gate'].get('readiness', 'n/a')})\n")
    for line in report["successes"]:
        out.write(f"  ok    {line}\n")
    for line in report["warnings"][:15]:
        out.write(f"  warn  {line}\n")
    for line in report["errors"]:
        out.write(f"  ERROR {line}\n")
    if report["loss_report"]:
        out.write(f"  loss report: {len(report['loss_report'])} items\n")
        for item in report["loss_report"][:15]:
            out.write(f"    [{item.get('severity', '')}] {item.get('item', '')}: {item.get('description', '')}\n")
    if report["validation"]["checks"]:
        out.write("  validation: " + ", ".join(f"{c['name']}={c['status']}" for c in report["validation"]["checks"]) + "\n")
    if show_tree and report["hierarchy_preview"]:
        out.write("  hierarchy preview:\n" + "\n".join("    " + ln for ln in report["hierarchy_preview"]) + "\n")
    if report["output"]["usd_path"]:
        out.write(f"  output: {report['output']['usd_path']}\n")


def main(argv: Optional[list] = None) -> int:
    """CLI entry. Exit codes: 0 ok, 1 warnings, 2 skipped/failed, 3 tool error (worst code across a batch)."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s", stream=sys.stderr)
    if not args.input.exists():
        LOG.error("Input not found: %s", args.input)
        return EXIT_ERROR
    files = fa.collect_inputs(args.input, args.recursive)
    if args.asset_name and args.input.is_dir():
        LOG.error("--asset-name can only be used with a single FBX file, not a folder.")
        return EXIT_ERROR
    if not files:
        LOG.error("No .fbx files found in %s", args.input)
        return EXIT_ERROR
    try:
        fbx = fa.import_fbx()
        if not args.dry_run:
            import_pxr()
    except (fa.DependencyError, UsdDependencyError) as exc:
        LOG.error("%s", exc)
        return EXIT_ERROR
    texture_map = {} if args.no_default_texture_map else dict(DEFAULT_TEXTURE_MAP)
    for item in args.map_texture:
        slot, _, target = item.partition("=")
        if not slot or target not in MAPPABLE_INPUTS:
            LOG.error("--map-texture expects SLOT=INPUT with INPUT one of %s, got '%s'", ", ".join(MAPPABLE_INPUTS), item)
            return EXIT_ERROR
        texture_map[slot] = target
    options = ConvertOptions(instancing=not args.no_instancing, recenter=not args.no_recenter, force=args.force,
                             dry_run=args.dry_run, write_audit=args.audit_report, asset_name=args.asset_name,
                             texture_map=texture_map)
    manager, _ = fa.create_manager(fbx)
    codes: list = []
    summary: list = []
    try:
        for path in files:
            LOG.info("Converting %s", path)
            report = convert_file(fbx, manager, path, args.output, options)
            _print_summary(report, args.dry_run or args.print_hierarchy)
            codes.append(exit_code_for(report))
            summary.append({"source": str(path), "status": report["status"], "usd_path": report["output"]["usd_path"],
                            "errors": len(report["errors"]),
                            "warnings": len(report["warnings"]), "exit_code": codes[-1]})
        if args.input.is_dir():
            fa.write_json({"converter_version": CONVERTER_VERSION, "timestamp": fa._utc_now(), "input": str(args.input.resolve()),
                           "file_count": len(summary), "status_counts": dict(Counter(s["status"] for s in summary)), "files": summary},
                          args.output / "conversion_batch_summary.json", True)
    finally:
        fa._safe(manager.Destroy)
    return max(codes) if codes else EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
