"""Integration tests that build small FBX files with the FBX SDK, then audit them.

Requires the FBX SDK (run with the interpreter that has it, e.g. `py -3.10 -m pytest -v`).
Skipped automatically when `import fbx` fails.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import fbx_ingest_audit as fa

ROOT = Path(__file__).resolve().parents[1]


def _quad_mesh(fbx, scene, name):
    """Create a one-quad FbxMesh with four control points."""
    mesh = fbx.FbxMesh.Create(scene, name)
    mesh.InitControlPoints(4)
    for i, (x, y, z) in enumerate([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]):
        mesh.SetControlPointAt(fbx.FbxVector4(x, y, z), i)
    mesh.BeginPolygon()
    for i in range(4):
        mesh.AddPolygon(i)
    mesh.EndPolygon()
    return mesh


def _attach_material(fbx, node, mesh, name, texture_path=None):
    """Add a Phong material (optionally with a file texture) to a node."""
    mat = fbx.FbxSurfacePhong.Create(node.GetScene(), name)
    if texture_path:
        tex = fbx.FbxFileTexture.Create(node.GetScene(), f"{name}_tex")
        tex.SetFileName(texture_path)
        mat.Diffuse.ConnectSrcObject(tex)
    node.AddMaterial(mat)
    return mat


def build_fbx(fbx, path, *, up="Y", unit="cm", instance=False, transforms=False, missing_texture=False,
              duplicate_names=False, nested=0, count=1, texture_path=None, camera_light=False):
    """Write a small FBX with the requested axis, unit, instancing, transforms, textures, names, nesting or cameras/lights."""
    manager = fbx.FbxManager.Create()
    manager.SetIOSettings(fbx.FbxIOSettings.Create(manager, fbx.IOSROOT))
    scene = fbx.FbxScene.Create(manager, "test")
    gs = scene.GetGlobalSettings()
    gs.SetAxisSystem(fbx.FbxAxisSystem.MayaZUp if up == "Z" else fbx.FbxAxisSystem.MayaYUp)
    gs.SetSystemUnit(fbx.FbxSystemUnit.m if unit == "m" else fbx.FbxSystemUnit.cm)
    root = scene.GetRootNode()
    parent = root
    for i in range(nested):
        grp = fbx.FbxNode.Create(scene, f"Level_{i}")
        parent.AddChild(grp)
        parent = grp
    shared = _quad_mesh(fbx, scene, "sharedMesh")
    for i in range(count):
        n = fbx.FbxNode.Create(scene, "Box" if duplicate_names else f"Box_{i:03d}")
        n.SetNodeAttribute(shared if (instance or count > 1) else _quad_mesh(fbx, scene, f"mesh_{i}"))
        parent.AddChild(n)
        if i == 0:
            if transforms:
                n.LclTranslation.Set(fbx.FbxDouble3(1, 2, 3))
                n.LclRotation.Set(fbx.FbxDouble3(0, 90, 0))
                n.LclScaling.Set(fbx.FbxDouble3(-1, 1, 1))
            if missing_texture or texture_path:
                _attach_material(fbx, n, shared, "mat_A", texture_path or "C:/does/not/exist/missing_diffuse.png")
    if instance and count == 1:
        n2 = fbx.FbxNode.Create(scene, "Box" if duplicate_names else "Box_copy")
        n2.SetNodeAttribute(shared)
        parent.AddChild(n2)
    if camera_light:
        cam = fbx.FbxNode.Create(scene, "TestCam")
        cam.SetNodeAttribute(fbx.FbxCamera.Create(scene, "camAttr"))
        root.AddChild(cam)
        light = fbx.FbxNode.Create(scene, "TestLight")
        light.SetNodeAttribute(fbx.FbxLight.Create(scene, "lightAttr"))
        root.AddChild(light)
    exporter = fbx.FbxExporter.Create(manager, "")
    assert exporter.Initialize(str(path), -1, manager.GetIOSettings())
    assert exporter.Export(scene)
    exporter.Destroy()
    manager.Destroy()
    return path


def audit(fbx, path, **opts):
    """Audit one FBX file with a fresh FBX manager and return the report."""
    manager, warn = fa.create_manager(fbx)
    try:
        return fa.audit_file(fbx, manager, path, fa.AuditOptions(**opts), warn)
    finally:
        manager.Destroy()


def sha(path):
    """SHA-256 of a file, used to prove sources are not modified."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_basic_scene(fbx_module, tmp_path):
    """Verify: Basic scene."""
    p = build_fbx(fbx_module, tmp_path / "basic.fbx")
    r = audit(fbx_module, p)
    assert r["audit"]["errors"] == []
    s = r["statistics"]
    assert s["mesh_count"] == 1 and s["polygon_count"] == 1 and s["vertex_count"] == 4 and s["triangle_count"] == 2
    assert r["usd_conversion_readiness"]["status"] in ("READY", "WARNING")
    # Guard against silently degraded enum reads ("unknown" values).
    assert any(n["type"] == "Mesh" for n in r["hierarchy"]["nodes"])
    assert r["coordinate_system"]["handedness"] == "right"
    assert r["transforms"][0]["rotation_order"]["name"] == "XYZ"
    assert r["transforms"][0]["inherit_type"]["name"] != "unknown"
    assert r["coordinate_system"]["scene_extent"] is not None
    assert r["geometry_audit"]["meshes"][0]["normals"]["layer_count"] >= 0


def test_custom_property_value_is_read(fbx_module, tmp_path):
    """Regression: custom property values (e.g. 3ds Max 'MaxHandle') must be parsed, not just named."""
    import pytest

    fbx = fbx_module
    manager = fbx.FbxManager.Create()
    manager.SetIOSettings(fbx.FbxIOSettings.Create(manager, fbx.IOSROOT))
    scene = fbx.FbxScene.Create(manager, "props")
    node = fbx.FbxNode.Create(scene, "WithProp")
    scene.GetRootNode().AddChild(node)
    try:
        prop = fbx.FbxProperty.Create(node, fbx.FbxIntDT, "MaxHandle")
        prop.Set(146)
        prop.ModifyFlag(fa._resolve_attr(fbx, ["FbxPropertyFlags", "FbxPropertyFlags.EFlags"], "eUserDefined"), True)
    except (AttributeError, TypeError) as exc:
        pytest.skip(f"Could not create a custom property with this SDK build: {exc}")
    path = tmp_path / "props.fbx"
    exporter = fbx.FbxExporter.Create(manager, "")
    assert exporter.Initialize(str(path), -1, manager.GetIOSettings()) and exporter.Export(scene)
    exporter.Destroy()
    manager.Destroy()
    r = audit(fbx, path)
    props = {p["name"]: p for n in r["hierarchy"]["nodes"] for p in n["user_properties"]}
    assert props["MaxHandle"]["parsed"] is True and props["MaxHandle"]["value"] == 146


def test_geometry_and_material_parameters_extracted(fbx_module, tmp_path):
    """The converter depends on these: points/faces and material colors must be readable."""
    fbx = fbx_module
    p = build_fbx(fbx, tmp_path / "geo.fbx", missing_texture=True)
    manager, _ = fa.create_manager(fbx)
    try:
        scene, _ = fa.load_scene(fbx, manager, p)
        sd = fa.extract_scene(fbx, scene, fa.AuditOptions(include_geometry=True))
        scene.Destroy()
    finally:
        manager.Destroy()
    g = next(iter(sd["meshes"].values()))["geometry"]
    assert len(g["points"]) == 4 and g["face_vertex_counts"] == [4] and sorted(g["face_vertex_indices"]) == [0, 1, 2, 3]
    d = next(iter(sd["materials"].values()))["parameters"]["diffuse_color"]
    assert isinstance(d, list) and len(d) == 3


def test_source_file_is_not_modified(fbx_module, tmp_path):
    """Verify: Source file is not modified."""
    p = build_fbx(fbx_module, tmp_path / "ro.fbx")
    before = sha(p)
    audit(fbx_module, p)
    assert sha(p) == before


def test_instanced_geometry(fbx_module, tmp_path):
    """Verify: Instanced geometry."""
    r = audit(fbx_module, build_fbx(fbx_module, tmp_path / "inst.fbx", instance=True))
    s = r["statistics"]
    assert s["mesh_count"] == 2 and s["unique_mesh_count"] == 1 and s["instance_count"] == 1


def test_nested_hierarchy(fbx_module, tmp_path):
    """Verify: Nested hierarchy."""
    r = audit(fbx_module, build_fbx(fbx_module, tmp_path / "nest.fbx", nested=5))
    assert r["hierarchy"]["max_depth"] == 5
    assert r["hierarchy"]["potentially_redundant_groups"]["count"] >= 4


def test_non_identity_transforms_recorded(fbx_module, tmp_path):
    """Verify: Non identity transforms recorded."""
    r = audit(fbx_module, build_fbx(fbx_module, tmp_path / "xf.fbx", transforms=True))
    rec = next(t for t in r["transforms"] if t["node_path"].endswith("Box_000"))
    assert rec["local_translation"] == [1.0, 2.0, 3.0]
    assert rec["local_rotation"][1] == 90.0
    assert "negative_scale" in rec["flags"] and "rotated" in rec["flags"]
    assert rec["geometric_matrix"] is not None
    assert r["usd_conversion_readiness"]["status"] == "WARNING"


def test_missing_texture_blocks(fbx_module, tmp_path):
    """Verify: Missing texture blocks."""
    r = audit(fbx_module, build_fbx(fbx_module, tmp_path / "tex.fbx", missing_texture=True))
    assert r["statistics"]["texture_count"] == 1 and r["statistics"]["material_count"] == 1
    tex = r["textures"][0]
    assert tex["extension"] == ".png" and tex["exists"] is False
    assert r["usd_conversion_readiness"]["status"] == "BLOCKED"


def test_duplicate_sibling_names(fbx_module, tmp_path):
    """Verify: Duplicate sibling names."""
    r = audit(fbx_module, build_fbx(fbx_module, tmp_path / "dup.fbx", instance=True, duplicate_names=True))
    assert r["naming_audit"]["sibling_name_collisions"]


def test_units_and_axes_recorded(fbx_module, tmp_path):
    """Verify: Units and axes recorded."""
    z_m = audit(fbx_module, build_fbx(fbx_module, tmp_path / "zm.fbx", up="Z", unit="m"))["coordinate_system"]
    y_cm = audit(fbx_module, build_fbx(fbx_module, tmp_path / "ycm.fbx", up="Y", unit="cm"))["coordinate_system"]
    assert z_m["up_axis"].endswith("Z") and y_cm["up_axis"].endswith("Y")
    assert z_m["meters_per_unit"] == 1.0 and y_cm["meters_per_unit"] == 0.01


def test_unreadable_file_is_blocked_not_crash(fbx_module, tmp_path):
    """Verify: Unreadable file is blocked not crash."""
    bad = tmp_path / "broken.fbx"
    bad.write_bytes(b"not an fbx file")
    r = audit(fbx_module, bad)
    assert r["usd_conversion_readiness"]["status"] == "BLOCKED" and r["audit"]["errors"]


def test_report_validates_against_schema(fbx_module, tmp_path, validate_schema):
    """Verify: Report validates against schema."""
    validate_schema(audit(fbx_module, build_fbx(fbx_module, tmp_path / "v.fbx", missing_texture=True)))


def test_large_scene_handling(fbx_module, tmp_path):
    """Verify: Large scene handling."""
    p = build_fbx(fbx_module, tmp_path / "big.fbx", count=2000)
    r = audit(fbx_module, p, summary_only=True)
    assert r["statistics"]["node_count"] == 2000 and r["statistics"]["unique_mesh_count"] == 1
    assert r["transforms"] == [] and r["audit"]["duration_seconds"] < 120


def test_cli_single_file_and_exit_codes(fbx_module, tmp_path):
    """Verify: Cli single file and exit codes."""
    ok = build_fbx(fbx_module, tmp_path / "ok.fbx")
    bad = build_fbx(fbx_module, tmp_path / "blocked.fbx", missing_texture=True)
    script = str(ROOT / "fbx_ingest_audit.py")
    out = tmp_path / "ok.json"
    code = subprocess.run([sys.executable, script, str(ok), "--output", str(out), "--pretty"]).returncode
    assert code in (fa.EXIT_READY, fa.EXIT_WARNING)
    assert json.loads(out.read_text(encoding="utf-8"))["schema_version"] == "1.0"
    assert subprocess.run([sys.executable, script, str(bad), "--output", str(tmp_path / "b.json")]).returncode == fa.EXIT_BLOCKED
    assert subprocess.run([sys.executable, script, str(tmp_path / "nope.fbx")]).returncode == fa.EXIT_ERROR


def test_cli_batch_recursive(fbx_module, tmp_path):
    """Verify: Cli batch recursive."""
    (tmp_path / "in" / "sub").mkdir(parents=True)
    build_fbx(fbx_module, tmp_path / "in" / "a.fbx")
    build_fbx(fbx_module, tmp_path / "in" / "sub" / "b.fbx")
    out = tmp_path / "reports"
    subprocess.run([sys.executable, str(ROOT / "fbx_ingest_audit.py"), str(tmp_path / "in"), "--output", str(out), "--recursive"])
    assert (out / "a.audit.json").exists() and (out / "sub__b.audit.json").exists()
    assert json.loads((out / "batch_summary.json").read_text(encoding="utf-8"))["file_count"] == 2
