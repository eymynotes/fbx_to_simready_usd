"""End-to-end conversion tests: build small FBX files with the FBX SDK, convert, and inspect the USD.

Requires both the FBX SDK and pxr (usd-core) in the same interpreter: `py -3.10 -m pip install usd-core`.
"""
import base64
import subprocess
import sys
from pathlib import Path

import pytest

import fbx_ingest_audit as fa
import fbx_to_usd as cv
from test_fbx_sdk import build_fbx

ROOT = Path(__file__).resolve().parents[1]
PNG_1X1 = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


@pytest.fixture(scope="session")
def px():
    """pxr modules, or skip the test if they are not importable."""
    try:
        return cv.import_pxr()
    except cv.UsdDependencyError as exc:
        pytest.skip(str(exc))


def convert(fbx, path, out, **opts):
    """Convert an FBX with the given options and return the report."""
    manager, _ = fa.create_manager(fbx)
    try:
        return cv.convert_file(fbx, manager, path, out, cv.ConvertOptions(**opts))
    finally:
        manager.Destroy()


def check(report, name):
    """The named validation check from a conversion report."""
    return next(c for c in report["validation"]["checks"] if c["name"] == name)


def ok_status(r):
    """True if the conversion produced a USD (with or without warnings)."""
    return r["status"] in ("converted", "converted_with_warnings")


def test_basic_conversion_layout_metadata_and_origin(fbx_module, px, tmp_path):
    """Verify: Basic conversion layout metadata and origin."""
    src = build_fbx(fbx_module, tmp_path / "basic.fbx", up="Y", unit="cm")
    r = convert(fbx_module, src, tmp_path / "out")
    assert ok_status(r), r["errors"]
    main = Path(r["output"]["usd_path"])
    assert main.name == "basic.usda"
    assert all((main.parent / f).is_file() for f in ("basic.usda", "geometry.usda", "material.usda"))
    stage = px["Usd"].Stage.Open(str(main))
    assert px["UsdGeom"].GetStageUpAxis(stage) == "Z" and px["UsdGeom"].GetStageMetersPerUnit(stage) == 1.0
    root = stage.GetDefaultPrim()
    assert root.GetPath().pathString == "/basic" and px["Usd"].ModelAPI(root).GetKind() == "component"
    assert stage.GetPrimAtPath("/basic/geo").HasAuthoredPayloads() and stage.GetPrimAtPath("/basic/mtl").HasAuthoredReferences()
    assert stage.GetPrimAtPath("/basic/geo/render/Box_000").GetTypeName() == "Mesh"
    assert px["UsdGeom"].ModelAPI(root).GetExtentsHint()
    assert stage.GetRootLayer().customLayerData["fbxSource"]["filename"] == "basic.fbx"
    for name in ("recentered", "bounds_match_plan", "extents_hint", "scale_matches_source", "mesh_prim_types", "layout_payload_reference"):
        assert check(r, name)["status"] == "pass", check(r, name)
    assert r["hierarchy_preview"] and r["loss_report"]


def test_asset_name_option_renames_root_and_files(fbx_module, px, tmp_path):
    """Verify: Asset name option renames root and files."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "src.fbx"), tmp_path / "out", asset_name="table tennis")
    main = Path(r["output"]["usd_path"])
    assert ok_status(r) and main.parent.name == "table_tennis" and main.name == "table_tennis.usda"
    stage = px["Usd"].Stage.Open(str(main))
    assert stage.GetDefaultPrim().GetPath().pathString == "/table_tennis" and stage.GetPrimAtPath("/table_tennis/geo/render")


def test_native_instancing_xform_instances_of_xform_prototypes(fbx_module, px, tmp_path):
    """Verify: Native instancing xform instances of xform prototypes."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "inst.fbx", instance=True), tmp_path / "out")
    assert r["summary"]["prototypes"] == 1 and r["summary"]["instances"] == 2
    stage = px["Usd"].Stage.Open(r["output"]["usd_path"])
    inst = [p for p in stage.Traverse() if p.IsInstance()]
    assert len(inst) == 2 and all(p.GetTypeName() == "Xform" for p in inst)
    protos = stage.GetPrimAtPath("/inst/geo/prototypes")
    assert px["UsdGeom"].Imageable(protos).ComputeVisibility() == "invisible"
    proto = protos.GetChildren()[0]
    assert proto.GetTypeName() == "Xform" and proto.GetChildren()[0].GetTypeName() == "Mesh"
    assert not any(p.GetTypeName() == "Mesh" for p in stage.GetPrimAtPath("/inst/geo/render").GetChildren())
    assert check(r, "instancing")["status"] == "pass" and check(r, "bounds_match_plan")["status"] == "pass"


def test_transforms_match_between_plan_and_usd(fbx_module, px, tmp_path):
    """Rotation, translation and negative scale must evaluate to the same bounds in USD as in the plan."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "xf.fbx", transforms=True, up="Y", unit="cm"), tmp_path / "out")
    assert ok_status(r), r["errors"]
    assert check(r, "bounds_match_plan")["status"] == "pass"


def test_prim_names_sanitized_and_original_names_kept(fbx_module, px, tmp_path):
    """Verify: Prim names sanitized and original names kept."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "dup.fbx", instance=True, duplicate_names=True), tmp_path / "out")
    stage = px["Usd"].Stage.Open(r["output"]["usd_path"])
    assert stage.GetPrimAtPath("/dup/geo/render/Box") and stage.GetPrimAtPath("/dup/geo/render/Box_1")
    assert stage.GetPrimAtPath("/dup/geo/render/Box_1").GetCustomDataByKey("fbx:originalName") == "Box"


def test_cameras_and_lights_are_removed(fbx_module, px, tmp_path):
    """Verify: Cameras and lights are removed."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "cl.fbx", camera_light=True), tmp_path / "out")
    assert ok_status(r), r["errors"]
    stage = px["Usd"].Stage.Open(r["output"]["usd_path"])
    names = {p.GetName() for p in stage.Traverse()}
    assert "TestCam" not in names and "TestLight" not in names and r["summary"]["removed_cameras_lights"] == 2
    assert any(i["category"] == "removed" for i in r["loss_report"])


def test_blocked_audit_skips_unless_forced(fbx_module, px, tmp_path):
    """Verify: Blocked audit skips unless forced."""
    src = build_fbx(fbx_module, tmp_path / "blocked.fbx", missing_texture=True)
    skipped = convert(fbx_module, src, tmp_path / "out1")
    assert skipped["status"] == "skipped_blocked" and skipped["output"]["usd_path"] is None
    forced = convert(fbx_module, src, tmp_path / "out2", force=True)
    assert ok_status(forced) and Path(forced["output"]["usd_path"]).is_file()
    assert forced["audit_gate"]["forced"] is True


def test_texture_is_copied_wired_and_material_is_bound(fbx_module, px, tmp_path):
    """Verify: Texture is copied wired and material is bound."""
    tex = tmp_path / "wood.png"
    tex.write_bytes(PNG_1X1)
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "tex.fbx", texture_path=str(tex)), tmp_path / "out")
    assert ok_status(r), r["errors"]
    usd = Path(r["output"]["usd_path"])
    assert (usd.parent / "textures" / "wood.png").is_file()
    stage = px["Usd"].Stage.Open(str(usd))
    assert stage.GetPrimAtPath("/tex/mtl/mat_A/PreviewSurface") and stage.GetPrimAtPath("/tex/mtl/mat_A/diffuseColorTex")
    assert check(r, "texture_files")["status"] == "pass" and check(r, "material_bindings")["status"] == "pass"
    bound = px["UsdShade"].MaterialBindingAPI(stage.GetPrimAtPath("/tex/geo/render/Box_000")).ComputeBoundMaterial()[0]
    assert bound.GetPath().pathString == "/tex/mtl/mat_A"


def test_geometry_payload_is_standalone_and_unloadable(fbx_module, px, tmp_path):
    """Verify: Geometry payload is standalone and unloadable."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "pay.fbx"), tmp_path / "out")
    Usd = px["Usd"]
    stage = Usd.Stage.Open(r["output"]["usd_path"], Usd.Stage.LoadNone)
    assert not stage.GetPrimAtPath("/pay/geo/render/Box_000")  # geometry not loaded
    assert px["UsdGeom"].ModelAPI(stage.GetDefaultPrim()).GetExtentsHint()  # bounds still available
    geo = Usd.Stage.Open(str(Path(r["output"]["usd_path"]).with_name("geometry.usda")))
    assert geo.GetDefaultPrim().GetPath().pathString == "/geo" and geo.GetPrimAtPath("/geo/render/Box_000")


def test_dry_run_writes_no_usd_but_previews_hierarchy(fbx_module, tmp_path):
    """Verify: Dry run writes no usd but previews hierarchy."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "dry.fbx"), tmp_path / "out", dry_run=True)
    assert r["status"] == "dry_run" and r["output"]["usd_path"] is None
    assert not list((tmp_path / "out").rglob("*.usda")) and r["hierarchy_preview"][0].startswith("dry")


def test_audit_report_is_optional_sidecar(fbx_module, px, tmp_path):
    """Verify: Audit report is optional sidecar."""
    r = convert(fbx_module, build_fbx(fbx_module, tmp_path / "side.fbx"), tmp_path / "out", write_audit=True)
    assert Path(r["output"]["audit_report_path"]).is_file()


def test_cli(fbx_module, px, tmp_path):
    """Verify: Cli."""
    src = build_fbx(fbx_module, tmp_path / "cli.fbx")
    script = str(ROOT / "fbx_to_usd.py")
    out = tmp_path / "out"
    assert subprocess.run([sys.executable, script, str(src), "--output", str(out), "--asset-name", "demo"]).returncode in (cv.EXIT_OK, cv.EXIT_WARNING)
    assert (out / "demo" / "demo.usda").is_file() and (out / "demo" / "geometry.usda").is_file() and (out / "demo" / "material.usda").is_file()
    assert subprocess.run([sys.executable, script, str(src), "--dry-run", "--output", str(tmp_path / "o2")]).returncode in (0, 1)
    assert subprocess.run([sys.executable, script, str(tmp_path / "missing.fbx")]).returncode == cv.EXIT_ERROR


def test_cli_batch_and_asset_name_rejected_for_folders(fbx_module, px, tmp_path):
    """Verify: Cli batch and asset name rejected for folders."""
    (tmp_path / "in").mkdir()
    build_fbx(fbx_module, tmp_path / "in" / "a.fbx")
    build_fbx(fbx_module, tmp_path / "in" / "b.fbx", instance=True)
    out = tmp_path / "out"
    script = str(ROOT / "fbx_to_usd.py")
    subprocess.run([sys.executable, script, str(tmp_path / "in"), "--output", str(out)])
    assert (out / "a" / "a.usda").is_file() and (out / "b" / "b.usda").is_file() and (out / "conversion_batch_summary.json").is_file()
    assert subprocess.run([sys.executable, script, str(tmp_path / "in"), "--output", str(out), "--asset-name", "x"]).returncode == cv.EXIT_ERROR
