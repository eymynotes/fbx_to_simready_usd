#!/usr/bin/env python3
"""FBX ingest audit: read-only inspection of FBX files before USD conversion.

Extracts scene statistics, naming, materials/textures, grouping and semantic
metadata (including optional Revit IDs), hierarchy and transforms, unit/axis
metadata and geometry details with the Autodesk FBX Python SDK, and writes a
JSON report that a separate FBX-to-USD conversion step can consume.

This tool never converts to USD and never writes to the source FBX.

Examples:
    py -3.10 fbx_ingest_audit.py input.fbx --output audit.json --pretty
    py -3.10 fbx_ingest_audit.py ./sources/ --output ./audit_reports/ --recursive
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

TOOL_NAME = "fbx_ingest_audit"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"

EXIT_READY = 0
EXIT_WARNING = 1
EXIT_BLOCKED = 2
EXIT_ERROR = 3

EPS = 1e-6
AREA_EPS = 1e-12
DEEP_HIERARCHY_THRESHOLD = 10
MAX_EXAMPLES = 10
MAX_AFFECTED = 25

LOG = logging.getLogger(TOOL_NAME)

ROTATION_ORDERS = {0: "XYZ", 1: "XZY", 2: "YZX", 3: "YXZ", 4: "ZXY", 5: "ZYX", 6: "SphericXYZ"}
INHERIT_TYPES = {0: "RrSs", 1: "RSrs", 2: "Rrs"}
MAPPING_MODES = {0: "None", 1: "ByControlPoint", 2: "ByPolygonVertex", 3: "ByPolygon", 4: "ByEdge", 5: "AllSame"}
UP_AXES = {1: "X", 2: "Y", 3: "Z"}
HANDEDNESS = {0: "right", 1: "left"}
# FBX front axis is defined by parity relative to the up axis.
FRONT_FROM_PARITY = {("X", 1): "Y", ("X", 2): "Z", ("Y", 1): "X", ("Y", 2): "Z", ("Z", 1): "X", ("Z", 2): "Y"}
AXIS_PRESETS = ("MayaYUp", "MayaZUp", "Max", "Motionbuilder", "OpenGL", "DirectX", "Lightwave")
UNIT_PRESETS = ("mm", "cm", "dm", "m", "km", "Inch", "Foot", "Yard", "Mile")
ATTRIBUTE_TYPE_NAMES = (
    "eUnknown", "eNull", "eMarker", "eSkeleton", "eMesh", "eNurbs", "ePatch", "eCamera",
    "eCameraStereo", "eCameraSwitcher", "eLight", "eOpticalReference", "eOpticalMarker",
    "eNurbsCurve", "eTrimNurbsSurface", "eBoundary", "eNurbsSurface", "eShape", "eLODGroup",
    "eSubDiv", "eCachedEffect", "eLine",
)
OUT_OF_SCOPE_CLASSES = ("FbxSkin", "FbxBlendShape", "FbxAnimStack", "FbxAnimLayer", "FbxAnimCurve", "FbxCamera", "FbxLight")

PROVENANCE_LEGEND = {
    "raw": "Value read directly from the FBX file via the FBX SDK, unmodified.",
    "calculated": "Deterministically computed from raw values (counts, flags, bounding boxes, hashes).",
    "inferred": "Heuristic interpretation (naming patterns, categories, Revit IDs from names). Marked with 'inferred': true and 'inferred_from'.",
}


class DependencyError(RuntimeError):
    """Raised when the FBX SDK cannot be imported."""


class FbxLoadError(RuntimeError):
    """Raised when an FBX file cannot be opened or imported."""


@dataclass
class AuditOptions:
    """Options controlling audit depth and output size."""

    summary_only: bool = False
    deep_topology: bool = True
    hash_source: bool = True
    include_geometry: bool = False  # keep points/faces/normals/UVs in extracted data (used by fbx_to_usd.py)


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _safe(fn: Callable[[], Any], default: Any = None) -> Any:
    """Call fn and return default on any exception (SDK raises varied types)."""
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def _num(x: Any) -> Optional[float]:
    """Convert to a finite float or None."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _vec(v: Any, n: int = 3) -> Optional[list]:
    """Convert an FBX vector/double3 to a list of floats."""
    try:
        return [_num(v[i]) for i in range(n)]
    except Exception:  # noqa: BLE001
        return None


def _matrix(m: Any) -> Optional[list]:
    """Convert an FbxAMatrix to a 4x4 nested list (FBX row layout)."""
    getters = (lambda r, c: m.Get(r, c), lambda r, c: m.GetRow(r)[c], lambda r, c: m[r][c])
    for get in getters:
        try:
            return [[_num(get(r, c)) for c in range(4)] for r in range(4)]
        except Exception:  # noqa: BLE001
            continue
    return None


def _resolve_attr(root: Any, paths: list, member: str) -> Any:
    """Find an enum/member that SIP may expose at different nesting levels."""
    for dotted in paths:
        obj = root
        for part in dotted.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, member):
            return getattr(obj, member)
    return None


def _fbx_enum(fbx: Any, name: str) -> Any:
    """Find an EFbxType member: module level in some SDK builds, under EFbxType in others."""
    val = getattr(fbx, name, None)
    if val is None:
        val = _resolve_attr(fbx, ["EFbxType", "FbxType"], name)
    return val


def _unpack_signed(raw: Any) -> tuple:
    """FBX Python returns (value, sign) for call-by-reference getters."""
    if raw is None:
        return None, None
    if isinstance(raw, (tuple, list)) and raw:
        return _safe(lambda: _as_int(raw[0])), (_safe(lambda: _as_int(raw[1])) if len(raw) > 1 else None)
    return _safe(lambda: _as_int(raw)), None


def _as_int(x: Any) -> Optional[int]:
    """Integer value of an SDK enum. SIP enums are Python Enums that int() may reject; use .value."""
    try:
        return int(x)
    except (TypeError, ValueError):
        v = getattr(x, "value", None)
        return int(v) if v is not None else None


def _class_name(obj: Any) -> str:
    """Name of an FBX object's class (for example 'FbxMesh'), falling back to the Python type name."""
    return _safe(lambda: str(obj.GetClassId().GetName()), type(obj).__name__)


def _uid(obj: Any) -> int:
    """Unique ID of an FBX object as a Python int."""
    return int(obj.GetUniqueID())


def _basename_any(p: str) -> str:
    """File name from a Windows or POSIX path string, whichever separator it uses."""
    return re.split(r"[\\/]", p)[-1] if p else ""


def _utc_now() -> str:
    """Current UTC time as an ISO 8601 string (seconds precision)."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _is_zero(v: Optional[list]) -> bool:
    """True if every component is zero within EPS (or the value is missing)."""
    return v is None or all(x is None or abs(x) < EPS for x in v)


def _is_one(v: Optional[list]) -> bool:
    """True if every component is one within EPS (or the value is missing)."""
    return v is None or all(x is None or abs(x - 1.0) < EPS for x in v)


def _det3(m: Optional[list]) -> Optional[float]:
    """Determinant of the upper-left 3x3 of a 4x4 matrix (negative means mirrored), or None if unavailable."""
    if not m:
        return None
    try:
        a = [[m[r][c] for c in range(3)] for r in range(3)]
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    except (TypeError, IndexError):
        return None


def _polygon_area(positions: list, idx: list) -> float:
    """Newell-method polygon area; 0.0 for invalid indices."""
    try:
        pts = [positions[i] for i in idx]
    except (IndexError, TypeError):
        return 0.0
    nx = ny = nz = 0.0
    for i, (x1, y1, z1) in enumerate(pts):
        x2, y2, z2 = pts[(i + 1) % len(pts)]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def mat_identity() -> list:
    """4x4 identity (row-vector convention, translation in row 3)."""
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mat_mul(a: list, b: list) -> list:
    """Row-vector matrix product: apply a first, then b."""
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mat_inv(m: list) -> Optional[list]:
    """General 4x4 inverse (Gauss-Jordan). None if singular."""
    n = 4
    a = [list(map(float, m[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [v / d for v in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0.0:
                f = a[r][c]
                a[r] = [rv - f * cv for rv, cv in zip(a[r], a[c])]
    return [row[n:] for row in a]


def transform_point(p: tuple, m: list) -> tuple:
    """Row-vector point transform p * m."""
    x, y, z = p
    return (x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0],
            x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1],
            x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2])


def bbox_through_matrix(bbox: Optional[dict], matrices: list) -> Optional[dict]:
    """Transform the 8 corners of a bbox by a chain of matrices (applied in order); return the new AABB."""
    if not bbox or any(m is None for m in matrices):
        return None
    total = mat_identity()
    for m in matrices:
        total = mat_mul(total, m)
    mn, mx = bbox["min"], bbox["max"]
    pts = [transform_point((x, y, z), total) for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]
    return {"min": [min(p[i] for p in pts) for i in range(3)], "max": [max(p[i] for p in pts) for i in range(3)],
            "units": "scene_units"}


def sanitize_json(obj: Any) -> Any:
    """Make data JSON-safe: finite floats, string keys, lists for tuples/sets."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, set):
        return [sanitize_json(v) for v in sorted(obj, key=str)]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


# --------------------------------------------------------------------------- #
# FBX SDK access (extraction)
# --------------------------------------------------------------------------- #
def import_fbx() -> Any:
    """Import the FBX SDK module or raise DependencyError with guidance."""
    try:
        import fbx  # type: ignore
    except ImportError as exc:
        raise DependencyError(
            f"Autodesk FBX Python SDK ('fbx' module) is not importable with {sys.executable} "
            f"(Python {platform.python_version()}). Install the FBX SDK wheel built for this "
            f"interpreter, or run with the interpreter that has it (e.g. 'py -3.10'). "
            f"Original error: {exc}"
        ) from exc
    return fbx


def create_manager(fbx: Any) -> tuple:
    """Create an FbxManager with IO settings.

    Returns (manager, warnings). If the SDK build exposes the import option to skip embedded-media
    extraction it is used; the Python bindings often do not, so audit_file() reports any '<name>.fbm'
    folder the SDK creates next to a source file.
    """
    manager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(manager, getattr(fbx, "IOSROOT", "IOSRoot"))
    manager.SetIOSettings(ios)
    key = getattr(fbx, "IMP_FBX_EXTRACT_EMBEDDED_DATA", None)
    if key is not None:
        _safe(lambda: ios.SetBoolProp(key, False))
    return manager, []


def load_scene(fbx: Any, manager: Any, path: Path) -> tuple:
    """Import an FBX file into a new scene (read-only). Returns (scene, load_info)."""
    importer = fbx.FbxImporter.Create(manager, "")
    try:
        if not importer.Initialize(str(path), -1, manager.GetIOSettings()):
            msg = _safe(lambda: str(importer.GetStatus().GetErrorString()), "unknown error")
            raise FbxLoadError(f"FBX importer could not open '{path}': {msg}")
        info: dict = {"fbx_file_version": None}
        ver = _safe(importer.GetFileVersion)
        if isinstance(ver, (tuple, list)) and len(ver) >= 3:
            info["fbx_file_version"] = ".".join(str(v) for v in ver[:3])
        scene = fbx.FbxScene.Create(manager, path.stem)
        if not importer.Import(scene):
            msg = _safe(lambda: str(importer.GetStatus().GetErrorString()), "unknown error")
            _safe(scene.Destroy)
            raise FbxLoadError(f"FBX import failed for '{path}': {msg}")
        return scene, info
    finally:
        _safe(importer.Destroy)


_PROP_READERS = (
    ("eFbxBool", "FbxPropertyBool1", bool),
    ("eFbxInt", "FbxPropertyInteger1", int),
    ("eFbxEnum", "FbxPropertyInteger1", int),
    ("eFbxFloat", "FbxPropertyFloat1", _num),
    ("eFbxDouble", "FbxPropertyDouble1", _num),
    ("eFbxDouble3", "FbxPropertyDouble3", lambda v: _vec(v, 3)),
    ("eFbxDouble4", "FbxPropertyDouble4", lambda v: _vec(v, 4)),
    ("eFbxString", "FbxPropertyString", str),
    ("eFbxLongLong", "FbxPropertyLongLong1", int),
)


def read_property(fbx: Any, prop: Any) -> dict:
    """Read an FbxProperty into {name, data_type, value, parsed}. Unreadable values stay parsed=False."""
    dtype = _safe(prop.GetPropertyDataType)
    entry = {
        "name": _safe(lambda: str(prop.GetName()), ""),
        "data_type": _safe(lambda: str(dtype.GetName()), "unknown") if dtype is not None else "unknown",
        "value": None,
        "parsed": False,
    }
    type_enum = _safe(lambda: _as_int(dtype.GetType())) if dtype is not None else None
    if type_enum is None:
        return entry
    for enum_name, cls_name, conv in _PROP_READERS:
        enum_val, cls = _fbx_enum(fbx, enum_name), getattr(fbx, cls_name, None)
        if enum_val is None or cls is None or _safe(lambda: _as_int(enum_val)) != type_enum:
            continue
        value = _safe(lambda: conv(cls(prop).Get()))
        if value is not None:
            entry["value"], entry["parsed"] = value, True
        break
    return entry


def _iter_properties(obj: Any) -> Iterator[Any]:
    """Yield every FbxProperty of an FBX object, guarding against runaway iteration."""
    prop = _safe(obj.GetFirstProperty)
    count = 0
    while prop is not None and _safe(prop.IsValid, False) and count < 100_000:
        yield prop
        count += 1
        prop = _safe(lambda p=prop: obj.GetNextProperty(p))


def read_user_properties(fbx: Any, obj: Any, user_flag: Any) -> list:
    """Return all user-defined (custom) properties of an FBX object."""
    if user_flag is None:
        return []
    return [read_property(fbx, p) for p in _iter_properties(obj) if _safe(lambda p=p: bool(p.GetFlag(user_flag)), False)]


def _find_property_value(fbx: Any, obj: Any, name: str) -> Any:
    """Look up a property by name and return its parsed value, or None if missing or unreadable."""
    prop = _safe(lambda: obj.FindProperty(name))
    if prop is None or not _safe(prop.IsValid, False):
        return None
    return read_property(fbx, prop)["value"]


def _attribute_type_map(fbx: Any) -> dict:
    """Map FbxNodeAttribute type enum values to readable names (for example 2 -> 'Mesh') for this SDK build."""
    out = {}
    for name in ATTRIBUTE_TYPE_NAMES:
        val = _resolve_attr(fbx, ["FbxNodeAttribute", "FbxNodeAttribute.EType"], name)
        iv = _safe(lambda: _as_int(val)) if val is not None else None
        if iv is not None:
            out[iv] = name[1:]
    return out


def extract_document_info(scene: Any) -> dict:
    """Read scene/document info (originating application etc.)."""
    info = _safe(scene.GetSceneInfo)
    out: dict = {}
    if info is None:
        return out
    for attr in ("Original_ApplicationVendor", "Original_ApplicationName", "Original_ApplicationVersion",
                 "Original_FileName", "LastSaved_ApplicationVendor", "LastSaved_ApplicationName",
                 "LastSaved_ApplicationVersion"):
        val = _safe(lambda: getattr(info, attr).Get())
        out[attr] = str(val) if val is not None else None
    for attr in ("mTitle", "mSubject", "mAuthor", "mKeywords", "mRevision", "mComment"):
        val = _safe(lambda: getattr(info, attr))
        out[attr[1:].lower()] = str(val) if val not in (None, "") else None
    return out


def extract_global_settings(fbx: Any, scene: Any) -> dict:
    """Read axis system and units exactly as declared in the file."""
    gs = scene.GetGlobalSettings()
    axis = _safe(gs.GetAxisSystem)
    up_val, up_sign = _unpack_signed(_safe(axis.GetUpVector) if axis is not None else None)
    front_val, front_sign = _unpack_signed(_safe(axis.GetFrontVector) if axis is not None else None)
    coord = _safe(lambda: _as_int(axis.GetCoorSystem())) if axis is not None else None
    axis_presets = []
    for name in AXIS_PRESETS:
        preset = getattr(fbx.FbxAxisSystem, name, None)
        if preset is not None and axis is not None and _safe(lambda: bool(axis == preset), False):
            axis_presets.append(name)

    def unit_info(unit: Any) -> dict:
        """Read scale factor, multiplier, label and matching presets from an FbxSystemUnit."""
        if unit is None:
            return {"scale_factor_cm": None, "multiplier": None, "label": None, "matches_presets": []}
        presets = []
        for name in UNIT_PRESETS:
            ref = getattr(fbx.FbxSystemUnit, name, None)
            if ref is not None and _safe(lambda: bool(unit == ref), False):
                presets.append(name)
        return {
            "scale_factor_cm": _num(_safe(unit.GetScaleFactor)),
            "multiplier": _num(_safe(unit.GetMultiplier)),
            "label": _safe(lambda: str(unit.GetScaleFactorAsString(False))),
            "matches_presets": presets,
        }

    return {
        "axis": {
            "up_vector_raw": up_val, "up_sign": up_sign,
            "front_vector_raw": front_val, "front_sign": front_sign,
            "coord_system_raw": coord, "matches_presets": axis_presets,
        },
        "unit": unit_info(_safe(gs.GetSystemUnit)),
        "original_unit": unit_info(_safe(gs.GetOriginalSystemUnit)),
        "original_up_axis_raw": _safe(lambda: _as_int(gs.GetOriginalUpAxis())),
    }


def extract_transform(node: Any, fbx: Any = None) -> dict:
    """Read the full FBX transform stack of a node (no evaluation of animation)."""
    def p3(attr: str) -> Optional[list]:
        """Read a node's double3 property (for example LclTranslation) as a list of floats."""
        return _safe(lambda: _vec(getattr(node, attr).Get()))

    def penum(attr: str, table: dict) -> dict:
        """Read an enum property (rotation order, inherit type) as {raw, name}."""
        raw = _safe(lambda: _as_int(getattr(node, attr).Get()))
        return {"raw": raw, "name": table.get(raw, "unknown") if raw is not None else "unknown"}

    def geometric_matrix() -> Optional[list]:
        """Build the node's geometric transform as a 4x4 matrix using the SDK."""
        if fbx is None:
            return None
        gt, gr, gs = (_vec(getattr(node, a).Get()) for a in ("GeometricTranslation", "GeometricRotation", "GeometricScaling"))
        m = fbx.FbxAMatrix()
        m.SetTRS(fbx.FbxVector4(gt[0], gt[1], gt[2], 1.0), fbx.FbxVector4(gr[0], gr[1], gr[2], 0.0),
                 fbx.FbxVector4(gs[0], gs[1], gs[2], 1.0))
        return _matrix(m)

    return {
        "local_translation": p3("LclTranslation"),
        "local_rotation": p3("LclRotation"),
        "local_scale": p3("LclScaling"),
        "rotation_order": penum("RotationOrder", ROTATION_ORDERS),
        "rotation_active": _safe(lambda: bool(node.RotationActive.Get())),
        "pre_rotation": p3("PreRotation"),
        "post_rotation": p3("PostRotation"),
        "rotation_pivot": p3("RotationPivot"),
        "rotation_offset": p3("RotationOffset"),
        "scaling_pivot": p3("ScalingPivot"),
        "scaling_offset": p3("ScalingOffset"),
        "geometric_translation": p3("GeometricTranslation"),
        "geometric_rotation": p3("GeometricRotation"),
        "geometric_scaling": p3("GeometricScaling"),
        "inherit_type": penum("InheritType", INHERIT_TYPES),
        "local_matrix": _safe(lambda: _matrix(node.EvaluateLocalTransform())),
        "world_matrix": _safe(lambda: _matrix(node.EvaluateGlobalTransform())),
        "geometric_matrix": _safe(geometric_matrix),
    }


def _layer_corner_values(element: Any, to_value: Callable[[Any], Any], counts: list, indices: list) -> Optional[list]:
    """Expand an FBX layer element to one value per polygon corner. None if unsupported/unreadable."""
    def build() -> Optional[list]:
        """Expand the layer element to one value per polygon corner (None if the mapping mode is unsupported)."""
        mode = MAPPING_MODES.get(_as_int(element.GetMappingMode()), "unknown")
        ref = _as_int(element.GetReferenceMode())
        direct = element.GetDirectArray()
        values = [to_value(direct.GetAt(i)) for i in range(direct.GetCount())]
        idx = None
        if ref in (1, 2):  # eIndex, eIndexToDirect
            arr = element.GetIndexArray()
            idx = [int(arr.GetAt(i)) for i in range(arr.GetCount())]

        def val(i: int) -> Any:
            """Value for index i, going through the index array when the layer uses indexed references."""
            return values[idx[i] if idx is not None else i]

        if mode == "ByPolygonVertex":
            return [val(c) for c in range(len(indices))]
        if mode == "ByControlPoint":
            return [val(v) for v in indices]
        if mode == "ByPolygon":
            out: list = []
            for p, size in enumerate(counts):
                out.extend([val(p)] * size)
            return out
        if mode == "AllSame":
            return [val(0)] * len(indices)
        return None
    return _safe(build)


def extract_mesh(mesh: Any, deep: bool, geometry: bool = False) -> dict:
    """Read mesh topology and layer information. Never modifies the mesh."""
    positions = []
    for p in _safe(mesh.GetControlPoints, []) or []:
        positions.append((float(p[0]), float(p[1]), float(p[2])))
    n_poly = _safe(mesh.GetPolygonCount, 0) or 0
    sizes: Counter = Counter()
    tri_total = degenerate = 0
    degenerate_examples: list = []
    hasher = hashlib.sha1(f"{len(positions)}:{n_poly};".encode()) if deep else None
    face_counts: list = []
    face_indices: list = []
    for pi in range(n_poly):
        size = mesh.GetPolygonSize(pi)
        sizes[size] += 1
        if size >= 3:
            tri_total += size - 2
        idx = [mesh.GetPolygonVertex(pi, k) for k in range(size)] if (deep or geometry) else None
        if geometry:
            face_counts.append(size)
            face_indices.extend(idx)
        if deep:
            hasher.update((",".join(map(str, idx)) + ";").encode())
            if size < 3 or min(idx, default=-1) < 0 or len(set(idx)) < size or _polygon_area(positions, idx) < AREA_EPS:
                degenerate += 1
                if len(degenerate_examples) < MAX_EXAMPLES:
                    degenerate_examples.append(pi)
    if hasher is not None:
        for x, y, z in positions:
            hasher.update(f"{x:.5f},{y:.5f},{z:.5f};".encode())

    def layer_names(count_fn: str, get_fn: str) -> list:
        """Names of every layer element of one kind (for example UV sets) on the mesh."""
        n = _safe(getattr(mesh, count_fn), 0) or 0
        return [_safe(lambda i=i: str(getattr(mesh, get_fn)(i).GetName()), "") for i in range(n)]

    def layer_mapping(count_fn: str, get_fn: str) -> dict:
        """Layer count and mapping mode of the first layer element of one kind (for example normals)."""
        n = _safe(getattr(mesh, count_fn), 0) or 0
        mode = _safe(lambda: _as_int(getattr(mesh, get_fn)(0).GetMappingMode())) if n else None
        return {"layer_count": n, "mapping_mode": MAPPING_MODES.get(mode, "unknown") if n else None}

    material_layers = []
    polygon_slots = None
    for e in range(_safe(mesh.GetElementMaterialCount, 0) or 0):
        el = mesh.GetElementMaterial(e)
        mode = MAPPING_MODES.get(_safe(lambda: _as_int(el.GetMappingMode())), "unknown")
        arr = _safe(el.GetIndexArray)
        n = _safe(arr.GetCount, 0) if arr is not None else 0
        if mode == "ByPolygon":
            usage = Counter(int(arr.GetAt(i)) for i in range(n))
        elif n:
            usage = Counter({int(arr.GetAt(0)): n_poly})
        else:
            usage = Counter()
        if geometry and e == 0 and mode == "ByPolygon":
            polygon_slots = [int(arr.GetAt(i)) for i in range(n)]
        material_layers.append({"layer": e, "mapping_mode": mode,
                                "slot_polygon_counts": {str(k): v for k, v in sorted(usage.items())}})

    geometry_data = None
    if geometry:
        vec3 = lambda v: (float(v[0]), float(v[1]), float(v[2]))  # noqa: E731
        normals = (_layer_corner_values(mesh.GetElementNormal(0), vec3, face_counts, face_indices)
                   if (_safe(mesh.GetElementNormalCount, 0) or 0) else None)
        uv_sets = []
        for i in range(_safe(mesh.GetElementUVCount, 0) or 0):
            el = mesh.GetElementUV(i)
            vals = _layer_corner_values(el, lambda v: (float(v[0]), float(v[1])), face_counts, face_indices)
            uv_sets.append({"name": _safe(lambda: str(el.GetName()), f"uv{i}"), "values": vals})
        colors = (_layer_corner_values(mesh.GetElementVertexColor(0), lambda c: (float(c.mRed), float(c.mGreen), float(c.mBlue)),
                                       face_counts, face_indices)
                  if (_safe(mesh.GetElementVertexColorCount, 0) or 0) else None)
        geometry_data = {"points": positions, "face_vertex_counts": face_counts, "face_vertex_indices": face_indices,
                         "normals": normals, "uv_sets": uv_sets, "vertex_colors": colors,
                         "material_polygon_slots": polygon_slots}

    bbox = None
    if positions:
        bbox = {"min": [min(p[i] for p in positions) for i in range(3)],
                "max": [max(p[i] for p in positions) for i in range(3)], "units": "scene_units"}
    return {
        "id": _uid(mesh),
        "name": _safe(lambda: str(mesh.GetName()), ""),
        "control_point_count": len(positions),
        "polygon_count": n_poly,
        "triangle_count": tri_total,
        "polygon_size_counts": {str(k): v for k, v in sorted(sizes.items())},
        "degenerate_polygon_count": degenerate if deep else None,
        "degenerate_polygon_examples": degenerate_examples if deep else None,
        "geometry_hash": hasher.hexdigest() if hasher is not None else None,
        "normals": layer_mapping("GetElementNormalCount", "GetElementNormal"),
        "smoothing": layer_mapping("GetElementSmoothingCount", "GetElementSmoothing"),
        "uv_sets": layer_names("GetElementUVCount", "GetElementUV"),
        "vertex_color_sets": layer_names("GetElementVertexColorCount", "GetElementVertexColor"),
        "tangent_layer_count": _safe(mesh.GetElementTangentCount, 0) or 0,
        "binormal_layer_count": _safe(mesh.GetElementBinormalCount, 0) or 0,
        "material_layers": material_layers,
        "deformer_count": _safe(mesh.GetDeformerCount, 0) or 0,
        "local_bbox": bbox,
        "geometry": geometry_data,
    }


def extract_materials(fbx: Any, scene: Any, user_flag: Any) -> dict:
    """Read materials and their texture connections (per material property)."""
    mats = {}
    for i in range(_safe(scene.GetMaterialCount, 0) or 0):
        m = scene.GetMaterial(i)
        connections = []
        for prop in _iter_properties(m):
            pname = _safe(lambda: str(prop.GetName()), "")
            for j in range(_safe(prop.GetSrcObjectCount, 0) or 0):
                obj = _safe(lambda j=j: prop.GetSrcObject(j))
                cls = _class_name(obj) if obj is not None else ""
                if "Texture" not in cls:
                    continue
                connections.append({"material_property": pname, "texture_id": _uid(obj), "texture_class": cls, "layer_parent_id": None})
                if cls == "FbxLayeredTexture":
                    for k in range(_safe(obj.GetSrcObjectCount, 0) or 0):
                        sub = _safe(lambda k=k: obj.GetSrcObject(k))
                        if sub is not None and "Texture" in _class_name(sub):
                            connections.append({"material_property": pname, "texture_id": _uid(sub),
                                                "texture_class": _class_name(sub), "layer_parent_id": _uid(obj)})
        mats[_uid(m)] = {
            "id": _uid(m),
            "name": _safe(lambda: str(m.GetName()), ""),
            "class": _class_name(m),
            "shading_model": _safe(lambda: str(m.ShadingModel.Get())),
            "parameters": {
                key: _find_property_value(fbx, m, prop) for key, prop in (
                    ("diffuse_color", "DiffuseColor"), ("diffuse_factor", "DiffuseFactor"),
                    ("emissive_color", "EmissiveColor"), ("emissive_factor", "EmissiveFactor"),
                    ("ambient_color", "AmbientColor"), ("transparent_color", "TransparentColor"),
                    ("transparency_factor", "TransparencyFactor"), ("specular_color", "SpecularColor"),
                    ("specular_factor", "SpecularFactor"), ("shininess", "ShininessExponent"),
                    ("reflection_color", "ReflectionColor"), ("reflection_factor", "ReflectionFactor"))
            },
            "texture_connections": connections,
            "user_properties": read_user_properties(fbx, m, user_flag),
        }
    return mats


def extract_textures(fbx: Any, scene: Any) -> dict:
    """Read texture objects and their file references as stored in the FBX."""
    out = {}
    for i in range(_safe(scene.GetTextureCount, 0) or 0):
        t = scene.GetTexture(i)
        file_name = _safe(lambda: str(t.GetFileName()))
        if file_name is None:
            file_name = _find_property_value(fbx, t, "FileName")
        rel = _safe(lambda: str(t.GetRelativeFileName()))
        if rel is None:
            rel = _find_property_value(fbx, t, "RelativeFilename")
        out[_uid(t)] = {
            "id": _uid(t),
            "name": _safe(lambda: str(t.GetName()), ""),
            "class": _class_name(t),
            "file_name": file_name or None,
            "relative_file_name": rel or None,
            "uv_set": _find_property_value(fbx, t, "UVSet"),
        }
    return out


def _object_class_counts(scene: Any) -> dict:
    """Count scene objects by FBX class name (FbxMesh, FbxAnimStack, ...)."""
    counts: Counter = Counter()
    for i in range(_safe(scene.GetSrcObjectCount, 0) or 0):
        obj = _safe(lambda i=i: scene.GetSrcObject(i))
        if obj is not None:
            counts[_class_name(obj)] += 1
    return dict(sorted(counts.items()))


def extract_scene(fbx: Any, scene: Any, options: AuditOptions) -> dict:
    """Extract all raw data from a loaded scene into plain Python structures."""
    warnings: list = []
    user_flag = _resolve_attr(fbx, ["FbxPropertyFlags", "FbxPropertyFlags.EFlags"], "eUserDefined")
    if user_flag is None:
        warnings.append("FbxPropertyFlags.eUserDefined not found in this SDK build; custom user properties were not extracted.")
    attr_map = _attribute_type_map(fbx)
    meshes: dict = {}
    nodes: list = []
    root = scene.GetRootNode()
    stack = [(root.GetChild(i), None, 0, "") for i in range(root.GetChildCount() - 1, -1, -1)]
    while stack:
        node, parent_id, depth, parent_path = stack.pop()
        nid = _uid(node)
        name = _safe(lambda: str(node.GetName()), "")
        path = f"{parent_path}/{name}"
        attrs = []
        for a in range(_safe(node.GetNodeAttributeCount, 0) or 0):
            t = _safe(lambda a=a: _as_int(node.GetNodeAttributeByIndex(a).GetAttributeType()))
            attrs.append(attr_map.get(t, f"unknown({t})"))
        mesh = _safe(node.GetMesh)
        mesh_id = None
        if mesh is not None:
            mesh_id = _uid(mesh)
            if mesh_id not in meshes:
                meshes[mesh_id] = extract_mesh(mesh, options.deep_topology, options.include_geometry)
        transform = extract_transform(node, fbx)
        children = [node.GetChild(i) for i in range(node.GetChildCount())]
        materials = [node.GetMaterial(i) for i in range(_safe(node.GetMaterialCount, 0) or 0)]
        nodes.append({
            "id": nid,
            "name": name,
            "path": path,
            "parent_id": parent_id,
            "children_ids": [_uid(c) for c in children],
            "depth": depth,
            "attribute_types": attrs,
            "type": attrs[0] if attrs else "Transform",
            "visibility": _safe(lambda: bool(node.GetVisibility())),
            "show": _safe(lambda: bool(node.Show.Get())),
            "mesh_id": mesh_id,
            "material_ids": [_uid(m) for m in materials if m is not None],
            "transform": transform,
            "user_properties": read_user_properties(fbx, node, user_flag),
            "world_bbox": bbox_through_matrix(meshes[mesh_id]["local_bbox"], [transform.get("geometric_matrix") or mat_identity(), transform.get("world_matrix")]) if mesh_id is not None else None,
        })
        for c in reversed(children):
            stack.append((c, nid, depth + 1, path))
    return {
        "document_info": extract_document_info(scene),
        "global_settings": extract_global_settings(fbx, scene),
        "nodes": nodes,
        "meshes": meshes,
        "materials": extract_materials(fbx, scene, user_flag),
        "textures": extract_textures(fbx, scene),
        "object_class_counts": _object_class_counts(scene),
        "extraction_warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Analysis (pure Python; operates on extracted data, no SDK needed)
# --------------------------------------------------------------------------- #
SEPARATORS = {"underscore": "_", "hyphen": "-", "space": " ", "dot": ".", "colon": ":", "pipe": "|"}
TOKEN_SPLIT = re.compile(r"[_\-\s\.:|]+|(?<=[a-z0-9])(?=[A-Z])")
USD_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REVIT_ID_RE = re.compile(r"\[(\d{3,})\]")
REVIT_PROP_HINTS = ("revit", "elementid", "element id", "element_id", "uniqueid", "unique id", "category", "family", "ifc")
AUTO_NAME_PATTERNS = [
    (re.compile(r"^(pCube|pSphere|pCylinder|pPlane|pCone|pTorus|polySurface|nurbsSphere|transform|group|null|locator)\d*$", re.I), "maya_default"),
    (re.compile(r"^(Box|Sphere|Cylinder|Plane|Cone|Torus|Teapot|Object|Mesh|Cube|Line|Shape|Group|Dummy|Point)[ _.]?\d+$", re.I), "dcc_default_numbered"),
    (re.compile(r"^(Material|lambert|phong|blinn|standardSurface|aiStandardSurface|initialShadingGroup|DefaultMaterial|Default)[ _.#]?\d*$", re.I), "default_material"),
    (re.compile(r"^(Texture|Map|file)\d+$", re.I), "default_texture"),
    (re.compile(r"^.+\.\d{3}$"), "blender_duplicate_suffix"),
    (re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"), "guid"),
]


def name_style(name: str) -> str:
    """Classify a name's casing/separator style."""
    if not name or not name.strip():
        return "empty"
    seps = [k for k, s in SEPARATORS.items() if s in name]
    camel = bool(re.search(r"[a-z0-9][A-Z]", name))
    if len(seps) > 1:
        return "mixed"
    if seps == ["underscore"]:
        if name == name.lower():
            return "snake_case"
        return "UPPER_SNAKE" if name == name.upper() else "underscore_mixed_case"
    if seps:
        return f"{seps[0]}_separated"
    if camel:
        return "PascalCase" if name[0].isupper() else "camelCase"
    return "single_token"


def analyze_names(names: list) -> dict:
    """Naming statistics for one category of names (report only)."""
    counts = Counter(names)
    styles: Counter = Counter()
    seps: Counter = Counter()
    prefixes: Counter = Counter()
    suffixes: Counter = Counter()
    auto: list = []
    invalid_usd: list = []
    numeric_suffix = 0
    for n in names:
        styles[name_style(n)] += 1
        for k, s in SEPARATORS.items():
            if s in (n or ""):
                seps[k] += 1
        tokens = [t for t in TOKEN_SPLIT.split(n or "") if t]
        if len(tokens) > 1:
            prefixes[tokens[0]] += 1
            suffixes[tokens[-1]] += 1
        if re.search(r"\d+$", n or ""):
            numeric_suffix += 1
        for rx, label in AUTO_NAME_PATTERNS:
            if rx.search(n or ""):
                auto.append({"name": n, "pattern": label})
                break
        if not USD_IDENT.match(n or ""):
            invalid_usd.append(n)
    total = len(names)
    dominant, dominant_count = (styles.most_common(1)[0] if styles else (None, 0))
    ratio = round(dominant_count / total, 4) if total else None
    return {
        "total": total,
        "unique": len(counts),
        "empty_count": sum(1 for n in names if not n or not n.strip()),
        "duplicates": [{"name": n, "count": c} for n, c in counts.most_common() if c > 1][:MAX_EXAMPLES * 5],
        "duplicate_name_count": sum(1 for c in counts.values() if c > 1),
        "style_distribution": dict(styles.most_common()),
        "separator_usage": dict(seps.most_common()),
        "top_prefixes": [{"token": t, "count": c} for t, c in prefixes.most_common(MAX_EXAMPLES)],
        "top_suffixes": [{"token": t, "count": c} for t, c in suffixes.most_common(MAX_EXAMPLES)],
        "numeric_suffix_count": numeric_suffix,
        "usd_invalid_identifier_count": len(invalid_usd),
        "usd_invalid_identifier_examples": invalid_usd[:MAX_EXAMPLES],
        "auto_generated": {"count": len(auto), "examples": auto[:MAX_EXAMPLES], "inferred": True, "inferred_from": "name_regex_patterns"},
        "dominant_style": dominant,
        "dominant_style_ratio": ratio,
        "inconsistent": {"value": bool(ratio is not None and ratio < 0.8 and total > 1), "inferred": True,
                         "inferred_from": "dominant_style_ratio < 0.8"},
        "examples": names[:MAX_EXAMPLES],
    }


def sibling_name_collisions(nodes: list) -> list:
    """Sibling nodes sharing a name (would collide as USD prim paths)."""
    by_parent: dict = defaultdict(list)
    for n in nodes:
        by_parent[n["parent_id"]].append(n)
    by_id = {n["id"]: n for n in nodes}
    out = []
    for pid, kids in by_parent.items():
        for name, c in Counter(k["name"] for k in kids).items():
            if c > 1:
                out.append({"parent_path": by_id[pid]["path"] if pid in by_id else "/", "name": name, "count": c})
    return out


def audit_naming(sd: dict) -> dict:
    """Naming audit across nodes, meshes, materials and textures."""
    textures = list(sd["textures"].values())
    return {
        "nodes": analyze_names([n["name"] for n in sd["nodes"]]),
        "meshes": analyze_names([m["name"] for m in sd["meshes"].values()]),
        "materials": analyze_names([m["name"] for m in sd["materials"].values()]),
        "textures": analyze_names([t["name"] for t in textures]),
        "texture_files": analyze_names([_basename_any(t["file_name"] or t["relative_file_name"] or "") for t in textures]),
        "sibling_name_collisions": sibling_name_collisions(sd["nodes"]),
        "note": "Report only. Nothing is renamed. USD identifier check uses [A-Za-z_][A-Za-z0-9_]*.",
    }


def resolve_texture_path(file_name: Optional[str], relative_name: Optional[str], fbx_dir: Path, fbx_stem: str) -> tuple:
    """Find a texture on disk. Returns (resolved_path or None, method or None)."""
    candidates = []
    if file_name:
        candidates.append(("absolute_path_as_stored", Path(file_name)))
    if relative_name:
        candidates.append(("relative_to_fbx", fbx_dir / relative_name.replace("\\", os.sep)))
    base = _basename_any(file_name or relative_name or "")
    if base:
        candidates.append(("basename_in_fbx_folder", fbx_dir / base))
        candidates.append(("basename_in_fbm_folder", fbx_dir / f"{fbx_stem}.fbm" / base))
    for method, cand in candidates:
        try:
            if cand.is_file():
                return str(cand.resolve()), method
        except OSError:
            continue
    return None, None


def audit_materials_textures(sd: dict, fbx_path: Path) -> tuple:
    """Return (materials, textures, mesh_material_mapping) lists."""
    nodes, mats, texs, meshes = sd["nodes"], sd["materials"], sd["textures"], sd["meshes"]
    mat_nodes: dict = defaultdict(list)
    mat_meshes: dict = defaultdict(set)
    for n in nodes:
        for mid in n["material_ids"]:
            mat_nodes[mid].append(n["path"])
            if n["mesh_id"] is not None:
                mat_meshes[mid].add(n["mesh_id"])
    tex_users: dict = defaultdict(list)
    for m in mats.values():
        for c in m["texture_connections"]:
            tex_users[c["texture_id"]].append({"material_id": m["id"], "material_name": m["name"], "material_property": c["material_property"]})

    textures = []
    key_groups: dict = defaultdict(list)
    for t in texs.values():
        resolved, method = resolve_texture_path(t["file_name"], t["relative_file_name"], fbx_path.parent, fbx_path.stem)
        base = _basename_any(t["file_name"] or t["relative_file_name"] or "")
        key = (resolved or t["file_name"] or t["relative_file_name"] or "").lower()
        if key:
            key_groups[key].append(t["id"])
        textures.append({
            **t,
            "extension": os.path.splitext(base)[1].lower() or None,
            "resolved_path": resolved,
            "exists": resolved is not None,
            "resolution_method": method,
            "has_file_reference": bool(t["file_name"] or t["relative_file_name"]),
            "referenced_by": tex_users.get(t["id"], []),
            "duplicate_reference_ids": [],
        })
    for t in textures:
        key = (t["resolved_path"] or t["file_name"] or t["relative_file_name"] or "").lower()
        if key and len(key_groups[key]) > 1:
            t["duplicate_reference_ids"] = [i for i in key_groups[key] if i != t["id"]]

    materials = []
    for m in mats.values():
        conns = [{**c, "texture_name": texs.get(c["texture_id"], {}).get("name")} for c in m["texture_connections"]]
        materials.append({**m, "texture_connections": conns,
                          "assigned_node_count": len(mat_nodes[m["id"]]),
                          "assigned_nodes": mat_nodes[m["id"]][:MAX_EXAMPLES * 5],
                          "assigned_mesh_ids": sorted(mat_meshes[m["id"]])})

    mapping = []
    for n in nodes:
        if n["mesh_id"] is None:
            continue
        mesh = meshes[n["mesh_id"]]
        layer0 = mesh["material_layers"][0] if mesh["material_layers"] else None
        usage = layer0["slot_polygon_counts"] if layer0 else {}
        slots = [{"slot_index": i, "material_id": mid, "material_name": mats.get(mid, {}).get("name"),
                  "polygon_count": usage.get(str(i))} for i, mid in enumerate(n["material_ids"])]
        mapping.append({
            "node_id": n["id"], "node_path": n["path"], "mesh_id": n["mesh_id"], "mesh_name": mesh["name"],
            "material_slot_count": len(slots), "material_slots": slots,
            "mapping_mode": layer0["mapping_mode"] if layer0 else None,
            "used_slot_indices": sorted(int(k) for k, v in usage.items() if v > 0 and k.lstrip("-").isdigit()),
            "multi_material": len(slots) > 1,
            "has_material": len(slots) > 0,
        })
    return materials, textures, mapping


def subtree_stats(nodes: list) -> dict:
    """Per node: descendant count, mesh count in subtree (incl. self), rotated descendant flag."""
    by_id = {n["id"]: n for n in nodes}
    stats = {n["id"]: {"descendants": 0, "meshes": 1 if n["mesh_id"] is not None else 0,
                       "rotated_descendant": False} for n in nodes}
    for n in sorted(nodes, key=lambda x: -x["depth"]):
        pid = n["parent_id"]
        if pid in stats:
            s, p = stats[n["id"]], stats[pid]
            p["descendants"] += 1 + s["descendants"]
            p["meshes"] += s["meshes"]
            rot = not _is_zero(by_id[n["id"]]["transform"].get("local_rotation"))
            p["rotated_descendant"] = p["rotated_descendant"] or s["rotated_descendant"] or rot
    return stats


def transform_flags(t: dict) -> list:
    """Calculated flags describing a node's transform stack."""
    flags = []
    tr, rot, sc = t.get("local_translation"), t.get("local_rotation"), t.get("local_scale")
    if not _is_zero(tr):
        flags.append("translated")
    if not _is_zero(rot):
        flags.append("rotated")
    if sc and all(v is not None for v in sc):
        if any(abs(v) < EPS for v in sc):
            flags.append("zero_scale")
        if any(v < 0 for v in sc):
            flags.append("negative_scale")
        mags = [abs(v) for v in sc]
        if max(mags) - min(mags) > EPS * max(1.0, max(mags)):
            flags.append("non_uniform_scale")
    if not (_is_zero(tr) and _is_zero(rot) and _is_one(sc)):
        flags.append("non_identity")
    if not all(_is_zero(t.get(k)) for k in ("rotation_pivot", "rotation_offset", "scaling_pivot", "scaling_offset")):
        flags.append("non_zero_pivot")
    if not (_is_zero(t.get("pre_rotation")) and _is_zero(t.get("post_rotation"))):
        flags.append("pre_post_rotation" if t.get("rotation_active") else "pre_post_rotation_inactive")
    if not (_is_zero(t.get("geometric_translation")) and _is_zero(t.get("geometric_rotation")) and _is_one(t.get("geometric_scaling"))):
        flags.append("geometric_transform")
    if (t.get("inherit_type") or {}).get("name") not in ("RSrs", "unknown", None):
        flags.append("non_default_inherit_type")
    if (t.get("rotation_order") or {}).get("name") not in ("XYZ", "unknown", None):
        flags.append("non_xyz_rotation_order")
    det = _det3(t.get("world_matrix"))
    if det is not None and det < 0:
        flags.append("mirrored_world")
    return flags


def analyze_transforms(sd: dict) -> tuple:
    """Return (per-node transform records, summary)."""
    records, summary = [], Counter()
    for n in sd["nodes"]:
        flags = transform_flags(n["transform"])
        summary.update(flags)
        records.append({"node_id": n["id"], "node_name": n["name"], "node_path": n["path"],
                        **n["transform"], "flags": flags})
    return records, {
        "flag_counts": dict(summary.most_common()),
        "units": {"translation": "scene_units", "rotation": "degrees", "scale": "factor"},
        "matrix_convention": "FbxAMatrix layout: 4x4 rows, translation in row 3 (same row-vector convention as USD GfMatrix4d).",
        "evaluated_at": "Default time; animation is not evaluated.",
        "note": "Values are recorded as stored. No transform has been applied or baked.",
    }


def analyze_hierarchy(sd: dict, records: list, include_nodes: bool) -> dict:
    """Hierarchy depth, structure and potentially redundant levels."""
    nodes = sd["nodes"]
    by_id = {n["id"]: n for n in nodes}
    flags_by_id = {r["node_id"]: r["flags"] for r in records}
    depths = Counter(n["depth"] for n in nodes)
    deep = [n["path"] for n in nodes if n["depth"] >= DEEP_HIERARCHY_THRESHOLD]
    redundant = [n["path"] for n in nodes
                 if n["mesh_id"] is None and n["type"] in ("Transform", "Null")
                 and len(n["children_ids"]) == 1 and "non_identity" not in flags_by_id.get(n["id"], [])
                 and not n["user_properties"]]
    out = {
        "root_children": [{"id": n["id"], "name": n["name"]} for n in nodes if n["parent_id"] is None],
        "max_depth": max(depths) if depths else 0,
        "depth_histogram": {str(k): v for k, v in sorted(depths.items())},
        "deep_threshold": DEEP_HIERARCHY_THRESHOLD,
        "deep_node_count": len(deep),
        "deep_node_examples": deep[:MAX_EXAMPLES],
        "potentially_redundant_groups": {"count": len(redundant), "examples": redundant[:MAX_EXAMPLES], "inferred": True,
                                         "inferred_from": "no mesh, single child, identity transform, no user properties"},
        "nodes": [],
    }
    if include_nodes:
        out["nodes"] = [{
            "id": n["id"], "name": n["name"], "path": n["path"], "type": n["type"],
            "attribute_types": n["attribute_types"], "parent_id": n["parent_id"],
            "parent_name": by_id[n["parent_id"]]["name"] if n["parent_id"] in by_id else None,
            "children_ids": n["children_ids"], "child_count": len(n["children_ids"]), "depth": n["depth"],
            "visibility": n["visibility"], "show": n["show"], "mesh_id": n["mesh_id"],
            "material_ids": n["material_ids"], "user_properties": n["user_properties"],
        } for n in nodes]
    return out


def analyze_grouping(sd: dict, stats: dict) -> dict:
    """Top-level groups, naming-based categories and custom property summary."""
    nodes = sd["nodes"]
    top = [{"id": n["id"], "name": n["name"], "type": n["type"], "descendant_count": stats[n["id"]]["descendants"],
            "mesh_count_in_subtree": stats[n["id"]]["meshes"]} for n in nodes if n["parent_id"] is None]
    groups = [n for n in nodes if n["mesh_id"] is None and n["children_ids"]]
    cats: Counter = Counter()
    for n in nodes:
        if n["mesh_id"] is None:
            continue
        clean = REVIT_ID_RE.sub("", n["name"]).strip()
        tokens = [t for t in TOKEN_SPLIT.split(clean) if t and not t.isdigit()]
        if tokens:
            cats[re.sub(r"\d+$", "", tokens[0]) or tokens[0]] += 1
    props: dict = {}
    for owner_kind, owners in (("node", nodes), ("material", sd["materials"].values())):
        for o in owners:
            for p in o["user_properties"]:
                e = props.setdefault(p["name"], {"count": 0, "owner_kinds": set(), "data_types": set(), "sample_values": [], "unparsed_count": 0})
                e["count"] += 1
                e["owner_kinds"].add(owner_kind)
                e["data_types"].add(p["data_type"])
                if not p["parsed"]:
                    e["unparsed_count"] += 1
                elif len(e["sample_values"]) < 3 and p["value"] not in e["sample_values"]:
                    e["sample_values"].append(p["value"])
    return {
        "top_level_groups": top,
        "group_node_count": len(groups),
        "group_parent_relationships": [{"group_path": g["path"], "parent_id": g["parent_id"], "child_count": len(g["children_ids"])}
                                       for g in groups][:MAX_EXAMPLES * 20],
        "name_based_categories": {"categories": [{"token": t, "mesh_node_count": c} for t, c in cats.most_common(30)],
                                  "inferred": True, "inferred_from": "first name token of mesh nodes"},
        "custom_properties_summary": {k: {**v, "owner_kinds": sorted(v["owner_kinds"]), "data_types": sorted(v["data_types"])}
                                      for k, v in sorted(props.items())},
    }


def analyze_revit(sd: dict, include_all: bool) -> dict:
    """Detect Revit-originated metadata. Absence is normal for non-Revit files."""
    doc = sd["document_info"]
    apps = " ".join(str(doc.get(k) or "") for k in ("Original_ApplicationName", "LastSaved_ApplicationName", "Original_ApplicationVendor"))
    from_app = "revit" in apps.lower()
    elements, props = [], []
    for n in sd["nodes"]:
        m = REVIT_ID_RE.search(n["name"])
        if m:
            elements.append({"node_id": n["id"], "node_path": n["path"], "element_id": m.group(1),
                             "inferred": True, "inferred_from": "node_name_bracket_pattern"})
        for p in n["user_properties"]:
            if any(h in p["name"].lower() for h in REVIT_PROP_HINTS):
                props.append({"node_id": n["id"], "node_path": n["path"], "property": p["name"],
                              "value": p["value"], "data_type": p["data_type"], "provenance": "raw"})
    return {
        "detected": bool(from_app or elements or props),
        "source_application": {"value": apps.strip() or None, "indicates_revit": from_app, "provenance": "raw"},
        "element_id_count": len(elements),
        "elements": elements if include_all else elements[:MAX_EXAMPLES],
        "revit_like_property_count": len(props),
        "revit_like_properties": props if include_all else props[:MAX_EXAMPLES],
    }


def analyze_coordinate_system(sd: dict) -> dict:
    """Record axis/unit metadata as declared; no target comparison or conversion."""
    g = sd["global_settings"]
    ax, un = g["axis"], g["unit"]
    up = UP_AXES.get(abs(ax["up_vector_raw"])) if ax["up_vector_raw"] else None
    front = FRONT_FROM_PARITY.get((up, ax["front_vector_raw"])) if up else None
    sign = lambda s: "+" if s is None or s >= 0 else "-"  # noqa: E731
    scale = un["scale_factor_cm"]
    boxes = [n["world_bbox"] for n in sd["nodes"] if n.get("world_bbox")]
    extent = None
    if boxes:
        mn = [min(b["min"][i] for b in boxes) for i in range(3)]
        mx = [max(b["max"][i] for b in boxes) for i in range(3)]
        size = [mx[i] - mn[i] for i in range(3)]
        extent = {"min": mn, "max": mx, "size": size, "units": "scene_units",
                  "size_meters": [s * scale / 100.0 for s in size] if scale else "unknown",
                  "provenance": "calculated from mesh bounding boxes (world * geometric transform)"}
    return {
        "up_axis": f"{sign(ax['up_sign'])}{up}" if up else "unknown",
        "front_axis": f"{sign(ax['front_sign'])}{front}" if front else "unknown",
        "front_axis_provenance": "calculated from FBX parity relative to up axis",
        "handedness": HANDEDNESS.get(ax["coord_system_raw"], "unknown"),
        "axis_matches_presets": ax["matches_presets"],
        "system_unit": un["label"] or "unknown",
        "unit_scale_factor_cm_per_unit": scale if scale is not None else "unknown",
        "meters_per_unit": scale / 100.0 if scale is not None else "unknown",
        "unit_multiplier": un["multiplier"] if un["multiplier"] is not None else "unknown",
        "unit_matches_presets": un["matches_presets"],
        "original_system_unit": g["original_unit"]["label"] or "unknown",
        "original_unit_scale_factor_cm_per_unit": g["original_unit"]["scale_factor_cm"] if g["original_unit"]["scale_factor_cm"] is not None else "unknown",
        "original_up_axis_raw": g["original_up_axis_raw"] if g["original_up_axis_raw"] is not None else "unknown",
        "scene_extent": extent,
        "raw": g,
        "note": "Recorded as declared in the FBX. No comparison against a target convention and no conversion applied.",
    }


def analyze_geometry(sd: dict, records: list, include_all: bool) -> dict:
    """Mesh topology, layers, instancing and duplicate-geometry analysis."""
    meshes, nodes = sd["meshes"], sd["nodes"]
    flags_by_node = {r["node_id"]: r["flags"] for r in records}
    users: dict = defaultdict(list)
    for n in nodes:
        if n["mesh_id"] is not None:
            users[n["mesh_id"]].append(n)
    textured_mats = {m["id"] for m in sd["materials"].values() if m["texture_connections"]}
    unusual = {"negative_scale", "zero_scale", "non_uniform_scale", "mirrored_world", "geometric_transform"}
    per_mesh, hashes = [], defaultdict(list)
    uv_names: Counter = Counter()
    totals = Counter()
    for mid, m in meshes.items():
        sizes = {int(k): v for k, v in m["polygon_size_counts"].items()}
        tri, quad = sizes.get(3, 0), sizes.get(4, 0)
        ngon = sum(v for k, v in sizes.items() if k > 4)
        invalid = sum(v for k, v in sizes.items() if k < 3)
        u = users.get(mid, [])
        uses_textures = any(set(n["material_ids"]) & textured_mats for n in u)
        unusual_nodes = [n["path"] for n in u if set(flags_by_node.get(n["id"], [])) & unusual]
        uv_names.update(m["uv_sets"])
        if m["geometry_hash"]:
            hashes[m["geometry_hash"]].append(mid)
        rec = {
            "mesh_id": mid, "name": m["name"], "used_by_node_count": len(u),
            "node_paths": [n["path"] for n in u][:MAX_EXAMPLES],
            "control_point_count": m["control_point_count"], "polygon_count": m["polygon_count"],
            "triangle_count": m["triangle_count"], "triangle_polygons": tri, "quad_polygons": quad,
            "ngon_polygons": ngon, "invalid_polygons": invalid, "triangulated": m["polygon_count"] > 0 and tri == m["polygon_count"],
            "degenerate_polygon_count": m["degenerate_polygon_count"],
            "degenerate_polygon_examples": m["degenerate_polygon_examples"],
            "empty": m["polygon_count"] == 0 or m["control_point_count"] == 0,
            "normals": m["normals"], "smoothing": m["smoothing"], "uv_sets": m["uv_sets"],
            "vertex_color_sets": m["vertex_color_sets"], "tangent_layer_count": m["tangent_layer_count"],
            "binormal_layer_count": m["binormal_layer_count"], "material_layer_count": len(m["material_layers"]),
            "deformer_count": m["deformer_count"], "uses_textured_material": uses_textures,
            "nodes_with_unusual_transforms": unusual_nodes[:MAX_EXAMPLES], "geometry_hash": m["geometry_hash"],
            "local_bbox": m["local_bbox"],
        }
        per_mesh.append(rec)
        totals["ngon_mesh"] += ngon > 0
        totals["non_triangulated_mesh"] += not rec["triangulated"] and not rec["empty"]
        totals["no_normals"] += m["normals"]["layer_count"] == 0
        totals["no_uvs"] += not m["uv_sets"]
        totals["vertex_colors"] += bool(m["vertex_color_sets"])
        totals["smoothing"] += m["smoothing"]["layer_count"] > 0
        totals["empty"] += rec["empty"]
        totals["degenerate"] += m["degenerate_polygon_count"] or 0
        totals["invalid"] += invalid
        totals["textured_no_uvs"] += uses_textures and not m["uv_sets"]
    shared = [{"mesh_id": mid, "name": meshes[mid]["name"], "instance_node_count": len(u)} for mid, u in users.items() if len(u) > 1]
    dup = [{"geometry_hash": h, "mesh_ids": ids, "mesh_names": [meshes[i]["name"] for i in ids]} for h, ids in hashes.items() if len(ids) > 1]
    deep = any(m["geometry_hash"] for m in meshes.values()) or not meshes
    return {
        "deep_topology_checks_performed": deep,
        "summary": {
            "mesh_count": len(meshes), "ngon_mesh_count": totals["ngon_mesh"],
            "non_triangulated_mesh_count": totals["non_triangulated_mesh"],
            "meshes_without_normals": totals["no_normals"], "meshes_without_uvs": totals["no_uvs"],
            "textured_meshes_without_uvs": totals["textured_no_uvs"],
            "meshes_with_vertex_colors": totals["vertex_colors"], "meshes_with_smoothing": totals["smoothing"],
            "empty_mesh_count": totals["empty"], "invalid_polygon_total": totals["invalid"],
            "degenerate_polygon_total": totals["degenerate"] if deep else None,
            "uv_set_name_counts": dict(uv_names.most_common()),
        },
        "instancing": {
            "shared_meshes": shared,
            "duplicate_geometry_groups": {"groups": dup, "inferred": True,
                                          "inferred_from": "identical vertex count, polygon indices and positions (rounded to 1e-5)"},
        },
        "meshes": per_mesh if include_all else sorted(per_mesh, key=lambda r: -r["polygon_count"])[:MAX_EXAMPLES * 5],
    }


def compute_statistics(sd: dict, mapping: list) -> dict:
    """Scene counts. Totals are 'as placed' (instances expanded); unique_* count each mesh once."""
    nodes, meshes = sd["nodes"], sd["meshes"]
    usage = Counter(n["mesh_id"] for n in nodes if n["mesh_id"] is not None)
    placed = lambda key: sum(meshes[mid][key] * c for mid, c in usage.items())  # noqa: E731
    unique = lambda key: sum(m[key] for m in meshes.values())  # noqa: E731
    return {
        "node_count": len(nodes),
        "mesh_count": sum(usage.values()),
        "unique_mesh_count": len(meshes),
        "instance_count": sum(usage.values()) - len(usage),
        "instanced_mesh_count": sum(1 for c in usage.values() if c > 1),
        "material_count": len(sd["materials"]),
        "texture_count": len(sd["textures"]),
        "polygon_count": placed("polygon_count"),
        "vertex_count": placed("control_point_count"),
        "triangle_count": placed("triangle_count"),
        "unique_polygon_count": unique("polygon_count"),
        "unique_vertex_count": unique("control_point_count"),
        "unique_triangle_count": unique("triangle_count"),
        "empty_node_count": sum(1 for n in nodes if not n["children_ids"] and n["type"] in ("Transform", "Null")),
        "nodes_without_mesh_count": sum(1 for n in nodes if n["mesh_id"] is None),
        "meshes_without_materials_count": sum(1 for m in mapping if not m["has_material"]),
        "object_class_counts": sd["object_class_counts"],
        "definitions": {
            "mesh_count": "nodes carrying a mesh (placements)",
            "unique_mesh_count": "distinct FbxMesh objects",
            "instance_count": "extra placements of shared meshes (mesh_count - meshes in use)",
            "vertex_count": "control points, instances expanded",
            "empty_node_count": "leaf nodes with no attribute or a Null attribute",
        },
    }


def _issue(category: str, severity: str, description: str, action: str, affected: Optional[list] = None,
           provenance: str = "calculated") -> dict:
    """Build one readiness issue record (category, severity, affected items, description, suggested action)."""
    affected = list(affected or [])
    return {"category": category, "severity": severity, "affected_count": len(affected),
            "affected": affected[:MAX_AFFECTED], "description": description,
            "suggested_action": action, "provenance": provenance}


def assess_readiness(ctx: dict) -> dict:
    """Rule-based readiness: BLOCKED if any 'blocking' issue, WARNING if any 'warning', else READY."""
    issues = []
    add = issues.append
    stats_by_id, records = ctx["subtree"], ctx["records"]
    flag_nodes: dict = defaultdict(list)
    for r in records:
        for f in r["flags"]:
            flag_nodes[f].append(r)

    missing = [t for t in ctx["textures"] if t["has_file_reference"] and not t["exists"]]
    if missing:
        add(_issue("textures", "blocking", "Texture files referenced by the FBX were not found on disk (may be embedded media).",
                   "Locate the files or extract embedded media, then fix paths in the conversion step.",
                   [t["file_name"] or t["relative_file_name"] for t in missing]))
    no_ref = [t["name"] for t in ctx["textures"] if not t["has_file_reference"]]
    if no_ref:
        add(_issue("textures", "warning", "Texture objects without a file reference.", "Check the source export.", no_ref))
    zero = flag_nodes["zero_scale"]
    zero_geo = [r["node_path"] for r in zero if stats_by_id[r["node_id"]]["meshes"] > 0]
    if zero_geo:
        add(_issue("transforms", "blocking", "Zero scale on nodes that contain geometry (non-invertible transform).",
                   "Fix scale in the source asset.", zero_geo))
    if len(zero) > len(zero_geo):
        add(_issue("transforms", "warning", "Zero scale on nodes without geometry.", "Review or remove these nodes.",
                   [r["node_path"] for r in zero if stats_by_id[r["node_id"]]["meshes"] == 0]))
    neg = {r["node_path"] for r in flag_nodes["negative_scale"] + flag_nodes["mirrored_world"]}
    if neg:
        add(_issue("transforms", "warning", "Negative scale / mirrored world transforms (face winding and normals may flip).",
                   "Converter should handle orientation or bake mirroring.", sorted(neg)))
    nu = flag_nodes["non_uniform_scale"]
    shear = [r["node_path"] for r in nu if stats_by_id[r["node_id"]]["rotated_descendant"]]
    if shear:
        add(_issue("transforms", "warning", "Non-uniform scale above rotated children (shear risk).",
                   "Converter may need full matrices instead of TRS ops.", shear))
    if len(nu) > len(shear):
        add(_issue("transforms", "info", "Non-uniform scale.", "No action unless physics colliders are generated from these.",
                   [r["node_path"] for r in nu if r["node_path"] not in shear]))
    stack = {r["node_path"] for f in ("non_zero_pivot", "pre_post_rotation", "geometric_transform") for r in flag_nodes[f]}
    if stack:
        add(_issue("transforms", "warning", "FBX-specific transform stack in use (pivots, pre/post rotation, geometric transform).",
                   "Converter must represent these as extra xformOps or bake them.", sorted(stack)))
    if flag_nodes["non_default_inherit_type"]:
        add(_issue("transforms", "warning", "Non-default inherit type (not RSrs).", "Converter must compose world matrices explicitly.",
                   [r["node_path"] for r in flag_nodes["non_default_inherit_type"]]))
    if flag_nodes["non_xyz_rotation_order"]:
        add(_issue("transforms", "info", "Non-XYZ rotation order.", "Use the matching USD rotate xformOp.",
                   [r["node_path"] for r in flag_nodes["non_xyz_rotation_order"]]))

    naming = ctx["naming"]
    if naming["sibling_name_collisions"]:
        add(_issue("naming", "warning", "Sibling nodes share a name (USD prim paths would collide).",
                   "Converter must make names unique; keep a name mapping.",
                   [f"{c['parent_path']} -> {c['name']} x{c['count']}" for c in naming["sibling_name_collisions"]]))
    invalid = naming["nodes"]["usd_invalid_identifier_examples"] + naming["materials"]["usd_invalid_identifier_examples"]
    n_invalid = naming["nodes"]["usd_invalid_identifier_count"] + naming["materials"]["usd_invalid_identifier_count"]
    if n_invalid:
        add(_issue("naming", "warning", f"{n_invalid} node/material names are not valid USD identifiers.",
                   "Converter must sanitize names and store originals (e.g. as customData).", invalid))
    dups = naming["nodes"]["duplicate_name_count"]
    if dups:
        add(_issue("naming", "info", f"{dups} node names are used more than once in the scene.", "No action required unless names are used as IDs.",
                   [d["name"] for d in naming["nodes"]["duplicates"]]))

    geo = ctx["geometry"]["summary"]
    meshes = ctx["geometry"]["meshes"]
    if geo["empty_mesh_count"]:
        add(_issue("geometry", "warning", "Empty meshes.", "Skip or remove in conversion.", [m["name"] or str(m["mesh_id"]) for m in meshes if m["empty"]]))
    if geo["invalid_polygon_total"] or geo["degenerate_polygon_total"]:
        add(_issue("geometry", "warning", "Invalid or degenerate polygons (fewer than 3 vertices, repeated indices or zero area).",
                   "Clean up before generating collision meshes.",
                   [m["name"] or str(m["mesh_id"]) for m in meshes if m["invalid_polygons"] or m["degenerate_polygon_count"]]))
    if geo["textured_meshes_without_uvs"]:
        add(_issue("geometry", "warning", "Meshes use textured materials but have no UV sets.", "Add UVs in source.",
                   [m["name"] or str(m["mesh_id"]) for m in meshes if m["uses_textured_material"] and not m["uv_sets"]]))
    if geo["meshes_without_normals"]:
        add(_issue("geometry", "info", "Meshes without normals.", "Converter can compute normals.",
                   [m["name"] or str(m["mesh_id"]) for m in meshes if m["normals"]["layer_count"] == 0]))
    if geo["ngon_mesh_count"]:
        add(_issue("geometry", "info", "Meshes contain n-gons (>4 sides).", "USD supports n-gons; triangulate only if a consumer requires it.",
                   [m["name"] or str(m["mesh_id"]) for m in meshes if m["ngon_polygons"]]))
    inst = ctx["geometry"]["instancing"]
    if inst["shared_meshes"]:
        add(_issue("instancing", "info", "Meshes shared by multiple nodes.", "Map to USD instancing or references.",
                   [s["name"] or str(s["mesh_id"]) for s in inst["shared_meshes"]]))
    if inst["duplicate_geometry_groups"]["groups"]:
        add(_issue("instancing", "info", "Distinct meshes with identical geometry (instancing opportunity).",
                   "Consider deduplicating into instances during conversion.",
                   [", ".join(g["mesh_names"]) for g in inst["duplicate_geometry_groups"]["groups"]], provenance="inferred"))

    if ctx["stats"]["meshes_without_materials_count"]:
        add(_issue("materials", "info", "Mesh nodes without materials.", "Assign a default material in conversion if needed.",
                   [m["node_path"] for m in ctx["mapping"] if not m["has_material"]]))
    multi = [m["node_path"] for m in ctx["mapping"] if m["multi_material"]]
    if multi:
        add(_issue("materials", "info", "Multi-material meshes.", "Map material slots to UsdGeomSubsets.", multi))

    cs = ctx["coordinate_system"]
    unknown = [k for k in ("up_axis", "system_unit", "meters_per_unit") if cs[k] == "unknown"]
    if unknown:
        add(_issue("coordinate_system", "warning", "Axis or unit metadata could not be read.", "Confirm axis and units with the asset author.", unknown))

    oos = {k: v for k, v in ctx["object_class_counts"].items() if k in OUT_OF_SCOPE_CLASSES and v}
    if oos:
        add(_issue("scope", "info", "Animation, deformers, cameras or lights present; counted but not audited.",
                   "Review separately if needed.", [f"{k}: {v}" for k, v in oos.items()]))
    h = ctx["hierarchy"]
    if h["deep_node_count"]:
        add(_issue("hierarchy", "info", f"Nodes at depth >= {DEEP_HIERARCHY_THRESHOLD}.", "Consider flattening in conversion.", h["deep_node_examples"]))
    if h["potentially_redundant_groups"]["count"]:
        add(_issue("hierarchy", "info", "Potentially redundant single-child groups.", "Optionally collapse in conversion.",
                   h["potentially_redundant_groups"]["examples"], provenance="inferred"))
    unparsed = sum(v["unparsed_count"] for v in ctx["grouping"]["custom_properties_summary"].values())
    if unparsed:
        add(_issue("metadata", "info", f"{unparsed} custom property values could not be parsed (names and types kept).",
                   "Inspect these properties manually if needed."))
    if ctx["revit"]["detected"]:
        add(_issue("metadata", "info", "Revit metadata detected (element IDs or Revit properties).",
                   "Carry element IDs into USD (e.g. customData or semantic labels).", provenance="inferred"))

    severities = {i["severity"] for i in issues}
    status = "BLOCKED" if "blocking" in severities else ("WARNING" if "warning" in severities else "READY")
    recs = []
    for i in issues:
        if i["severity"] in ("blocking", "warning") and i["suggested_action"] not in recs:
            recs.append(i["suggested_action"])
    recs.append("Validate the converted USD (e.g. with usdchecker) and test-load it in Isaac Sim.")
    return {"status": status, "issue_counts": dict(Counter(i["severity"] for i in issues)), "issues": issues,
            "recommendations": recs,
            "disclaimer": "Based on FBX inspection only. This does not confirm the converted USD will be valid or correct."}


def analyze_scene_data(sd: dict, fbx_path: Path, options: AuditOptions) -> dict:
    """Run all analysis on extracted data. Returns report sections."""
    include_all = not options.summary_only
    materials, textures, mapping = audit_materials_textures(sd, fbx_path)
    records, transform_summary = analyze_transforms(sd)
    subtree = subtree_stats(sd["nodes"])
    stats = compute_statistics(sd, mapping)
    naming = audit_naming(sd)
    hierarchy = analyze_hierarchy(sd, records, include_all)
    grouping = analyze_grouping(sd, subtree)
    revit = analyze_revit(sd, include_all)
    coordinate = analyze_coordinate_system(sd)
    geometry = analyze_geometry(sd, records, include_all)
    readiness = assess_readiness({
        "subtree": subtree, "records": records, "textures": textures, "naming": naming, "geometry": geometry,
        "stats": stats, "mapping": mapping, "coordinate_system": coordinate, "object_class_counts": sd["object_class_counts"],
        "hierarchy": hierarchy, "grouping": grouping, "revit": revit,
    })
    return {
        "statistics": stats, "naming_audit": naming, "materials": materials, "textures": textures,
        "mesh_material_mapping": mapping if include_all else mapping[:MAX_EXAMPLES * 5],
        "grouping": grouping, "revit_metadata": revit, "hierarchy": hierarchy,
        "transform_summary": transform_summary, "transforms": records if include_all else [],
        "coordinate_system": coordinate, "geometry_audit": geometry, "usd_conversion_readiness": readiness,
    }


# --------------------------------------------------------------------------- #
# Report assembly and I/O
# --------------------------------------------------------------------------- #
def report_skeleton(path: Path, options: AuditOptions) -> dict:
    """Report with every top-level key present, so failed audits keep the same shape."""
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, "python_version": platform.python_version(), "fbx_sdk_version": None},
        "source": {"filename": path.name, "filepath": str(path.resolve()), "file_size_bytes": None, "file_format": "FBX",
                   "fbx_file_version": None, "sha256": None, "modified_time_utc": None, "document_info": {}},
        "audit": {"status": "failed", "timestamp": _utc_now(), "duration_seconds": None, "options": asdict(options),
                  "warnings": [], "errors": []},
        "provenance_legend": PROVENANCE_LEGEND,
        "statistics": {}, "naming_audit": {}, "materials": [], "textures": [], "mesh_material_mapping": [],
        "grouping": {}, "revit_metadata": {}, "hierarchy": {}, "transform_summary": {}, "transforms": [],
        "coordinate_system": {}, "geometry_audit": {},
        "usd_conversion_readiness": {"status": "BLOCKED", "issue_counts": {}, "issues": [], "recommendations": [],
                                     "disclaimer": "Audit did not complete."},
    }


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_file(fbx: Any, manager: Any, path: Path, options: AuditOptions, manager_warnings: Optional[list] = None) -> dict:
    """Audit one FBX file and return the report dict. Never raises for per-file problems."""
    start = time.perf_counter()
    report = report_skeleton(path, options)
    audit = report["audit"]
    audit["warnings"].extend(manager_warnings or [])
    report["tool"]["fbx_sdk_version"] = _safe(lambda: str(manager.GetVersion()))
    try:
        st = path.stat()
        report["source"]["file_size_bytes"] = st.st_size
        report["source"]["modified_time_utc"] = _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc).isoformat(timespec="seconds")
        if options.hash_source:
            report["source"]["sha256"] = _sha256(path)
    except OSError as exc:
        audit["errors"].append(f"Cannot read file: {exc}")
        report["usd_conversion_readiness"]["issues"].append(_issue("file", "blocking", str(exc), "Check the path and permissions."))
        return report
    fbm = path.with_suffix(".fbm")
    fbm_existed = fbm.exists()
    scene = None
    try:
        scene, load_info = load_scene(fbx, manager, path)
        report["source"]["fbx_file_version"] = load_info["fbx_file_version"]
        sd = extract_scene(fbx, scene, options)
        audit["warnings"].extend(sd["extraction_warnings"])
        report["source"]["document_info"] = sd["document_info"]
        report.update(analyze_scene_data(sd, path, options))
        audit["status"] = "completed_with_warnings" if audit["warnings"] else "completed"
    except FbxLoadError as exc:
        audit["errors"].append(str(exc))
        report["usd_conversion_readiness"]["issues"].append(_issue("file", "blocking", str(exc), "Re-export or repair the FBX."))
    except Exception as exc:  # noqa: BLE001 - keep batch running; report the failure
        LOG.debug("Unexpected error", exc_info=True)
        audit["errors"].append(f"Unexpected audit error ({type(exc).__name__}): {exc}")
        audit["status"] = "error"
    finally:
        if scene is not None:
            _safe(scene.Destroy)
    if not fbm_existed and fbm.exists():
        audit["warnings"].append(f"The FBX SDK extracted embedded media to '{fbm}'. The FBX itself was not modified.")
    try:
        st2 = path.stat()
        if st2.st_size != report["source"]["file_size_bytes"]:
            audit["warnings"].append("Source file size changed during the audit (modified by another process?).")
    except OSError:
        pass
    audit["duration_seconds"] = round(time.perf_counter() - start, 3)
    return report


def exit_code_for(report: dict, strict: bool) -> int:
    """Map a report to an exit code."""
    if report["audit"]["status"] == "error":
        return EXIT_ERROR
    status = report["usd_conversion_readiness"]["status"]
    if status == "BLOCKED":
        return EXIT_BLOCKED
    if status == "WARNING":
        return EXIT_BLOCKED if strict else EXIT_WARNING
    return EXIT_READY


def write_json(data: dict, target: Optional[Path], pretty: bool) -> None:
    """Write JSON to a file (atomic replace) or stdout when target is None."""
    text = json.dumps(sanitize_json(data), indent=2 if pretty else None, ensure_ascii=False, allow_nan=False)
    if target is None:
        sys.stdout.write(text + "\n")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def collect_inputs(input_path: Path, recursive: bool) -> list:
    """Return FBX files for a file or directory input."""
    if input_path.is_file():
        return [input_path]
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in input_path.glob(pattern) if p.is_file() and p.suffix.lower() == ".fbx")


def report_name(path: Path, base: Path) -> str:
    """Unique report filename; nested files keep their relative path."""
    rel = path.relative_to(base) if base in path.parents else Path(path.name)
    return "__".join(rel.with_suffix("").parts) + ".audit.json"


def parse_args(argv: Optional[list]) -> argparse.Namespace:
    """Parse command-line arguments for the audit tool."""
    p = argparse.ArgumentParser(prog=TOOL_NAME, description="Read-only FBX audit before USD conversion.")
    p.add_argument("input", type=Path, help="FBX file or folder of FBX files")
    p.add_argument("--output", "-o", type=Path, help="Report file (.json) or folder. Single file default: stdout. Folder input default: ./audit_reports")
    p.add_argument("--recursive", action="store_true", help="Search subfolders (folder input)")
    p.add_argument("--pretty", action="store_true", help="Indented JSON")
    p.add_argument("--strict", action="store_true", help="Treat WARNING as failure (exit code 2)")
    p.add_argument("--summary-only", action="store_true", help="Omit per-node hierarchy/transform lists and cap long lists")
    p.add_argument("--skip-topology", action="store_true", help="Skip per-polygon degenerate checks and geometry hashing (faster)")
    p.add_argument("--no-hash", action="store_true", help="Skip SHA-256 of source files")
    p.add_argument("--verbose", "-v", action="store_true", help="Progress and debug logging to stderr")
    p.add_argument("--version", action="version", version=f"{TOOL_NAME} {TOOL_VERSION}")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    """CLI entry point. Exit codes: 0 READY, 1 WARNING, 2 BLOCKED (or WARNING with --strict), 3 tool error."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s", stream=sys.stderr)
    if not args.input.exists():
        LOG.error("Input not found: %s", args.input)
        return EXIT_ERROR
    inputs = collect_inputs(args.input, args.recursive)
    if not inputs:
        LOG.error("No .fbx files found in %s", args.input)
        return EXIT_ERROR
    try:
        fbx = import_fbx()
    except DependencyError as exc:
        LOG.error("%s", exc)
        return EXIT_ERROR
    options = AuditOptions(summary_only=args.summary_only, deep_topology=not args.skip_topology, hash_source=not args.no_hash)
    manager, mwarn = create_manager(fbx)
    batch = args.input.is_dir()
    codes, summary = [], []
    try:
        out_dir = None
        if batch:
            out_dir = args.output or Path("audit_reports")
        elif args.output is not None and args.output.suffix.lower() != ".json":
            out_dir = args.output
        for path in inputs:
            LOG.info("Auditing %s", path)
            report = audit_file(fbx, manager, path, options, mwarn)
            target = (out_dir / report_name(path, args.input if batch else path.parent)) if out_dir else args.output
            write_json(report, target, args.pretty)
            code = exit_code_for(report, args.strict)
            codes.append(code)
            summary.append({"source": str(path), "report": str(target) if target else None,
                            "audit_status": report["audit"]["status"],
                            "readiness_status": report["usd_conversion_readiness"]["status"],
                            "error_count": len(report["audit"]["errors"]), "warning_count": len(report["audit"]["warnings"]),
                            "exit_code": code})
            LOG.info("  -> %s (%s)", report["usd_conversion_readiness"]["status"], target or "stdout")
        if batch:
            write_json({"schema_version": SCHEMA_VERSION, "tool_version": TOOL_VERSION, "timestamp": _utc_now(),
                        "input": str(args.input.resolve()), "file_count": len(summary),
                        "readiness_counts": dict(Counter(s["readiness_status"] for s in summary)), "files": summary},
                       out_dir / "batch_summary.json", args.pretty)
    finally:
        _safe(manager.Destroy)
    return max(codes) if codes else EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
