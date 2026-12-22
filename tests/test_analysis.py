"""Tests for the pure-Python analysis layer. These run without the FBX SDK."""
import json
import time
from pathlib import Path

import pytest

import fbx_ingest_audit as fa
import synthetic as sy

OPTS = fa.AuditOptions()


def run(sd, tmp_path=None, options=OPTS):
    """Run the analysis layer on synthetic scene data."""
    return fa.analyze_scene_data(sd, (tmp_path or Path(".")) / "scene.fbx", options)


def issues(report, category=None, severity=None):
    """Readiness issues of a report, optionally filtered by category and severity."""
    return [i for i in report["usd_conversion_readiness"]["issues"]
            if (category is None or i["category"] == category) and (severity is None or i["severity"] == severity)]


def basic_scene():
    """Minimal valid scene: one group and one mesh node with a material."""
    nodes = [sy.node(1, "Root_Grp"), sy.node(2, "Wall_01", 1, mesh_id=10, materials=[100])]
    return sy.scene_data(nodes, [sy.mesh(10, slots={0: 6})], [sy.material(100, "Mat_A")])


# ---- basic scene / statistics ------------------------------------------------
def test_basic_scene_statistics_and_ready(tmp_path):
    """Verify: Basic scene statistics and ready."""
    r = run(basic_scene(), tmp_path)
    s = r["statistics"]
    assert (s["node_count"], s["mesh_count"], s["unique_mesh_count"], s["instance_count"]) == (2, 1, 1, 0)
    assert (s["polygon_count"], s["vertex_count"], s["triangle_count"]) == (6, 8, 12)
    assert s["nodes_without_mesh_count"] == 1
    assert r["usd_conversion_readiness"]["status"] == "READY"


def test_multiple_meshes_and_meshes_without_materials(tmp_path):
    """Verify: Multiple meshes and meshes without materials."""
    nodes = [sy.node(1, "A", mesh_id=10, materials=[100]), sy.node(2, "B", mesh_id=11)]
    sd = sy.scene_data(nodes, [sy.mesh(10, hash_="a"), sy.mesh(11, "m2", hash_="b")], [sy.material(100, "M")])
    r = run(sd, tmp_path)
    assert r["statistics"]["unique_mesh_count"] == 2
    assert r["statistics"]["meshes_without_materials_count"] == 1
    assert issues(r, "materials", "info")


def test_instanced_geometry_counts(tmp_path):
    """Verify: Instanced geometry counts."""
    nodes = [sy.node(1, "A", mesh_id=10), sy.node(2, "B", mesh_id=10), sy.node(3, "C", mesh_id=10)]
    r = run(sy.scene_data(nodes, [sy.mesh(10)]), tmp_path)
    s = r["statistics"]
    assert (s["mesh_count"], s["unique_mesh_count"], s["instance_count"], s["instanced_mesh_count"]) == (3, 1, 2, 1)
    assert s["polygon_count"] == 18 and s["unique_polygon_count"] == 6
    assert r["geometry_audit"]["instancing"]["shared_meshes"][0]["instance_node_count"] == 3


def test_duplicate_geometry_detected_by_hash(tmp_path):
    """Verify: Duplicate geometry detected by hash."""
    nodes = [sy.node(1, "A", mesh_id=10), sy.node(2, "B", mesh_id=11)]
    r = run(sy.scene_data(nodes, [sy.mesh(10, "m1", hash_="same"), sy.mesh(11, "m2", hash_="same")]), tmp_path)
    groups = r["geometry_audit"]["instancing"]["duplicate_geometry_groups"]
    assert groups["inferred"] is True and len(groups["groups"]) == 1


# ---- materials / textures ----------------------------------------------------
def test_texture_found_and_missing(tmp_path):
    """Verify: Texture found and missing."""
    (tmp_path / "ok.png").write_bytes(b"x")
    nodes = [sy.node(1, "A", mesh_id=10, materials=[100])]
    tex = [sy.texture(200, "ok", "C:/gone/ok.png"), sy.texture(201, "bad", "C:/gone/missing.jpg")]
    sd = sy.scene_data(nodes, [sy.mesh(10, slots={0: 6})], [sy.material(100, "M", textures=[200, 201])], tex)
    r = run(sd, tmp_path)
    by_name = {t["name"]: t for t in r["textures"]}
    assert by_name["ok"]["exists"] and by_name["ok"]["resolution_method"] == "basename_in_fbx_folder"
    assert not by_name["bad"]["exists"] and by_name["bad"]["extension"] == ".jpg"
    assert r["usd_conversion_readiness"]["status"] == "BLOCKED"
    assert issues(r, "textures", "blocking")[0]["affected"] == ["C:/gone/missing.jpg"]


def test_duplicate_texture_references(tmp_path):
    """Verify: Duplicate texture references."""
    tex = [sy.texture(200, "t1", "C:/a/wood.png"), sy.texture(201, "t2", "C:/a/wood.png")]
    r = run(sy.scene_data([sy.node(1, "A")], [], [], tex), tmp_path)
    assert {t["id"]: t["duplicate_reference_ids"] for t in r["textures"]} == {200: [201], 201: [200]}


def test_multi_material_mapping(tmp_path):
    """Verify: Multi material mapping."""
    nodes = [sy.node(1, "A", mesh_id=10, materials=[100, 101])]
    sd = sy.scene_data(nodes, [sy.mesh(10, slots={0: 4, 1: 2})], [sy.material(100, "M1"), sy.material(101, "M2")])
    r = run(sd, tmp_path)
    m = r["mesh_material_mapping"][0]
    assert m["multi_material"] and [s["polygon_count"] for s in m["material_slots"]] == [4, 2]
    assert m["used_slot_indices"] == [0, 1]


def test_textured_mesh_without_uvs_warns(tmp_path):
    """Verify: Textured mesh without uvs warns."""
    nodes = [sy.node(1, "A", mesh_id=10, materials=[100])]
    (tmp_path / "t.png").write_bytes(b"x")
    sd = sy.scene_data(nodes, [sy.mesh(10, uv_sets=())], [sy.material(100, "M", [200])], [sy.texture(200, "t", "t.png")])
    r = run(sd, tmp_path)
    assert issues(r, "geometry", "warning")
    assert r["usd_conversion_readiness"]["status"] == "WARNING"


# ---- hierarchy / transforms --------------------------------------------------
def test_nested_hierarchy_depth_and_redundant_groups(tmp_path):
    """Verify: Nested hierarchy depth and redundant groups."""
    nodes = [sy.node(1, "L0")]
    for i in range(1, 12):
        nodes.append(sy.node(i + 1, f"L{i}", i))
    nodes.append(sy.node(100, "Leaf", 12, mesh_id=10))
    r = run(sy.scene_data(nodes, [sy.mesh(10)]), tmp_path)
    h = r["hierarchy"]
    assert h["max_depth"] == 12 and h["deep_node_count"] >= 1
    assert h["potentially_redundant_groups"]["count"] >= 10
    assert h["potentially_redundant_groups"]["inferred"] is True


def test_non_identity_transform_is_recorded_not_applied(tmp_path):
    """Verify: Non identity transform is recorded not applied."""
    xf = sy.transform(t=(1, 2, 3), r=(0, 90, 0))
    r = run(sy.scene_data([sy.node(1, "A", xf=xf)], []), tmp_path)
    rec = r["transforms"][0]
    assert rec["local_translation"] == [1, 2, 3] and rec["local_rotation"] == [0, 90, 0]
    assert {"translated", "rotated", "non_identity"} <= set(rec["flags"])


@pytest.mark.parametrize("scale,flag", [((-1, 1, 1), "negative_scale"), ((1, 2, 1), "non_uniform_scale"), ((0, 1, 1), "zero_scale")])
def test_scale_flags(scale, flag):
    """Verify: Scale flags."""
    assert flag in fa.transform_flags(sy.transform(s=scale))


def test_pivot_pre_post_geometric_and_inherit_flags():
    """Verify: Pivot pre post geometric and inherit flags."""
    assert "non_zero_pivot" in fa.transform_flags(sy.transform(rotation_pivot=[1, 0, 0]))
    assert "pre_post_rotation" in fa.transform_flags(sy.transform(pre_rotation=[0, 90, 0], rotation_active=True))
    assert "pre_post_rotation_inactive" in fa.transform_flags(sy.transform(pre_rotation=[0, 90, 0]))
    assert "geometric_transform" in fa.transform_flags(sy.transform(geometric_translation=[0, 1, 0]))
    assert "non_default_inherit_type" in fa.transform_flags(sy.transform(inherit_type={"raw": 0, "name": "RrSs"}))
    assert fa.transform_flags(sy.transform()) == []


def test_zero_scale_on_geometry_blocks(tmp_path):
    """Verify: Zero scale on geometry blocks."""
    nodes = [sy.node(1, "A", mesh_id=10, xf=sy.transform(s=(0, 1, 1)))]
    r = run(sy.scene_data(nodes, [sy.mesh(10)]), tmp_path)
    assert r["usd_conversion_readiness"]["status"] == "BLOCKED"


def test_negative_scale_warns(tmp_path):
    """Verify: Negative scale warns."""
    nodes = [sy.node(1, "A", mesh_id=10, xf=sy.transform(s=(-1, 1, 1)))]
    r = run(sy.scene_data(nodes, [sy.mesh(10)]), tmp_path)
    assert r["usd_conversion_readiness"]["status"] == "WARNING"
    assert issues(r, "transforms", "warning")


# ---- units / axes -------------------------------------------------------------
@pytest.mark.parametrize("up,expected", [(1, "+X"), (2, "+Y"), (3, "+Z")])
def test_up_axis_recorded(up, expected):
    """Verify: Up axis recorded."""
    cs = fa.analyze_coordinate_system(sy.scene_data([sy.node(1, "A")], [], up=up))
    assert cs["up_axis"] == expected


@pytest.mark.parametrize("cm,label,mpu", [(1.0, "cm", 0.01), (100.0, "m", 1.0), (0.1, "mm", 0.001)])
def test_units_recorded(cm, label, mpu):
    """Verify: Units recorded."""
    cs = fa.analyze_coordinate_system(sy.scene_data([sy.node(1, "A")], [], unit_cm=cm, unit_label=label))
    assert cs["system_unit"] == label and cs["meters_per_unit"] == pytest.approx(mpu)


def test_unknown_axis_and_unit_are_reported_as_unknown(tmp_path):
    """Verify: Unknown axis and unit are reported as unknown."""
    sd = sy.scene_data([sy.node(1, "A")], [])
    sd["global_settings"]["axis"]["up_vector_raw"] = None
    sd["global_settings"]["unit"].update(scale_factor_cm=None, label=None)
    r = run(sd, tmp_path)
    cs = r["coordinate_system"]
    assert cs["up_axis"] == "unknown" and cs["system_unit"] == "unknown" and cs["meters_per_unit"] == "unknown"
    assert issues(r, "coordinate_system", "warning")


def test_scene_extent_in_meters():
    """Verify: Scene extent in meters."""
    nodes = [sy.node(1, "A", mesh_id=10)]
    cs = fa.analyze_coordinate_system(sy.scene_data(nodes, [sy.mesh(10)], unit_cm=100.0, unit_label="m"))
    assert cs["scene_extent"]["size"] == [2, 2, 2] and cs["scene_extent"]["size_meters"] == [2.0, 2.0, 2.0]


# ---- naming -------------------------------------------------------------------
def test_naming_duplicates_styles_and_auto_generated(tmp_path):
    """Verify: Naming duplicates styles and auto generated."""
    nodes = [sy.node(1, "Wall_01"), sy.node(2, "Wall_02"), sy.node(3, "pCube1"), sy.node(4, "my-door"),
             sy.node(5, "camelCaseName"), sy.node(6, ""), sy.node(7, "Wall_01")]
    n = run(sy.scene_data(nodes, []), tmp_path)["naming_audit"]["nodes"]
    assert n["empty_count"] == 1
    assert {"name": "Wall_01", "count": 2} in n["duplicates"]
    assert n["style_distribution"]["underscore_mixed_case"] == 3 and n["style_distribution"]["empty"] == 1
    assert n["auto_generated"]["count"] >= 1 and n["auto_generated"]["inferred"] is True
    assert n["separator_usage"]["underscore"] >= 2 and n["separator_usage"]["hyphen"] == 1
    assert any(p["token"] == "Wall" for p in n["top_prefixes"])


def test_sibling_collisions_and_usd_invalid_names(tmp_path):
    """Verify: Sibling collisions and usd invalid names."""
    nodes = [sy.node(1, "Grp"), sy.node(2, "Box", 1), sy.node(3, "Box", 1), sy.node(4, "Bad Name!", 1)]
    r = run(sy.scene_data(nodes, []), tmp_path)
    assert r["naming_audit"]["sibling_name_collisions"] == [{"parent_path": "/Grp", "name": "Box", "count": 2}]
    assert r["naming_audit"]["nodes"]["usd_invalid_identifier_count"] == 1
    assert r["usd_conversion_readiness"]["status"] == "WARNING"


# ---- Revit / metadata ----------------------------------------------------------
def test_revit_ids_from_names_are_marked_inferred(tmp_path):
    """Verify: Revit ids from names are marked inferred."""
    nodes = [sy.node(1, "Basic Wall [123456]"), sy.node(2, "Door [7890123]"), sy.node(3, "Plain")]
    rv = run(sy.scene_data(nodes, []), tmp_path)["revit_metadata"]
    assert rv["detected"] and rv["element_id_count"] == 2
    assert all(e["inferred"] and e["inferred_from"] == "node_name_bracket_pattern" for e in rv["elements"])


def test_no_revit_metadata_is_not_an_error(tmp_path):
    """Verify: No revit metadata is not an error."""
    r = run(basic_scene(), tmp_path)
    assert r["revit_metadata"]["detected"] is False
    assert r["usd_conversion_readiness"]["status"] == "READY"


def test_revit_properties_and_application_are_raw(tmp_path):
    """Verify: Revit properties and application are raw."""
    prop = {"name": "Revit_ElementId", "data_type": "KString", "value": "42", "parsed": True}
    sd = sy.scene_data([sy.node(1, "Wall", props=[prop])], [], doc={"Original_ApplicationName": "Autodesk Revit 2024"})
    r = run(sd, tmp_path)
    assert r["revit_metadata"]["source_application"]["indicates_revit"] is True
    assert r["revit_metadata"]["revit_like_properties"][0]["provenance"] == "raw"
    assert r["grouping"]["custom_properties_summary"]["Revit_ElementId"]["count"] == 1


def test_missing_or_incomplete_metadata_does_not_crash(tmp_path):
    """Verify: Missing or incomplete metadata does not crash."""
    sd = sy.scene_data([sy.node(1, "A", mesh_id=10)], [sy.mesh(10)], doc={})
    sd["nodes"][0]["transform"].update(local_matrix=None, world_matrix=None, local_scale=None)
    r = run(sd, tmp_path)
    assert r["statistics"]["node_count"] == 1


# ---- geometry -------------------------------------------------------------------
def test_geometry_findings(tmp_path):
    """Verify: Geometry findings."""
    nodes = [sy.node(1, "A", mesh_id=10), sy.node(2, "B", mesh_id=11), sy.node(3, "C", mesh_id=12)]
    meshes = [sy.mesh(10, sizes={3: 4}, normals=0, hash_="a"), sy.mesh(11, "ng", sizes={5: 2}, hash_="b"),
              sy.mesh(12, "deg", sizes={3: 2, 2: 1}, hash_="c", degenerate=1)]
    r = run(sy.scene_data(nodes, meshes), tmp_path)
    g = r["geometry_audit"]["summary"]
    assert g["ngon_mesh_count"] == 1 and g["meshes_without_normals"] == 1
    assert g["invalid_polygon_total"] == 1 and g["degenerate_polygon_total"] == 1
    assert issues(r, "geometry", "warning") and issues(r, "geometry", "info")


def test_empty_geometry_warns(tmp_path):
    """Verify: Empty geometry warns."""
    m = sy.mesh(10, sizes={}, cps=0)
    r = run(sy.scene_data([sy.node(1, "A", mesh_id=10)], [m]), tmp_path)
    assert r["geometry_audit"]["summary"]["empty_mesh_count"] == 1
    assert r["usd_conversion_readiness"]["status"] == "WARNING"


# ---- readiness / CLI helpers ----------------------------------------------------
def test_readiness_has_required_fields_and_disclaimer(tmp_path):
    """Verify: Readiness has required fields and disclaimer."""
    r = run(sy.scene_data([sy.node(1, "Bad Name")], []), tmp_path)["usd_conversion_readiness"]
    for i in r["issues"]:
        assert {"category", "severity", "affected", "description", "suggested_action"} <= set(i)
    assert "does not confirm" in r["disclaimer"] and r["recommendations"]


def _report(status, audit_status="completed"):
    """Minimal report dict with the given audit and readiness status."""
    return {"audit": {"status": audit_status}, "usd_conversion_readiness": {"status": status}}


@pytest.mark.parametrize("status,strict,code", [("READY", False, 0), ("WARNING", False, 1), ("WARNING", True, 2), ("BLOCKED", False, 2)])
def test_exit_codes(status, strict, code):
    """Verify: Exit codes."""
    assert fa.exit_code_for(_report(status), strict) == code


def test_exit_code_for_tool_error():
    """Verify: Exit code for tool error."""
    assert fa.exit_code_for(_report("BLOCKED", "error"), False) == fa.EXIT_ERROR


def test_summary_only_omits_per_node_detail(tmp_path):
    """Verify: Summary only omits per node detail."""
    full = run(basic_scene(), tmp_path)
    slim = run(basic_scene(), tmp_path, fa.AuditOptions(summary_only=True))
    assert full["transforms"] and full["hierarchy"]["nodes"]
    assert slim["transforms"] == [] and slim["hierarchy"]["nodes"] == []
    assert slim["statistics"] == full["statistics"]


def test_as_int_handles_plain_python_enums():
    """Verify: As int handles plain python enums."""
    import enum

    class Up(enum.Enum):  # like SIP enums: int() raises TypeError
        eYAxis = 2

    assert fa._as_int(Up.eYAxis) == 2 and fa._as_int(3) == 3
    assert fa._unpack_signed((Up.eYAxis, 1)) == (2, 1)
    assert fa._unpack_signed(Up.eYAxis) == (2, None)


def test_fbx_enum_looks_in_module_and_efbxtype():
    """Verify: Fbx enum looks in module and efbxtype."""
    import enum
    import types

    class EFbxType(enum.Enum):
        eFbxInt = 10

    fake = types.SimpleNamespace(EFbxType=EFbxType, eFbxBool="module-level")
    assert fa._fbx_enum(fake, "eFbxInt") is EFbxType.eFbxInt
    assert fa._fbx_enum(fake, "eFbxBool") == "module-level"
    assert fa._fbx_enum(fake, "eFbxNope") is None


def test_read_property_with_scoped_enums():
    """Mimics the real SDK: type enum only exists under EFbxType, and values are read via FbxPropertyInteger1."""
    import enum
    import types

    class EFbxType(enum.Enum):
        eFbxInt = 10

    class FbxPropertyInteger1:
        def __init__(self, prop):
            """Remember the property the fake wraps."""
            self.prop = prop

        def Get(self):
            """Return a fixed value, like FbxPropertyInteger1(prop).Get()."""
            return 146

    dtype = types.SimpleNamespace(GetName=lambda: "Integer", GetType=lambda: EFbxType.eFbxInt)
    prop = types.SimpleNamespace(GetName=lambda: "MaxHandle", GetPropertyDataType=lambda: dtype)
    fake = types.SimpleNamespace(EFbxType=EFbxType, FbxPropertyInteger1=FbxPropertyInteger1)
    assert fa.read_property(fake, prop) == {"name": "MaxHandle", "data_type": "Integer", "value": 146, "parsed": True}


def test_sanitize_json_removes_nan_and_is_valid_json():
    """Verify: Sanitize json removes nan and is valid json."""
    data = {"a": float("nan"), "b": float("inf"), "c": (1, 2), "d": {3, 1}, 5: "k"}
    out = json.loads(json.dumps(fa.sanitize_json(data), allow_nan=False))
    assert out == {"a": None, "b": None, "c": [1, 2], "d": [1, 3], "5": "k"}


def test_report_schema_validation(tmp_path, validate_schema):
    """Verify: Report schema validation."""
    report = fa.report_skeleton(tmp_path / "x.fbx", OPTS)
    report["source"]["file_size_bytes"] = 1
    report.update(run(basic_scene(), tmp_path))
    report["audit"]["status"] = "completed"
    validate_schema(report)


def test_failed_report_keeps_schema_shape(tmp_path, validate_schema):
    """Verify: Failed report keeps schema shape."""
    validate_schema(fa.report_skeleton(tmp_path / "bad.fbx", OPTS))


def test_report_name_keeps_nested_paths(tmp_path):
    """Verify: Report name keeps nested paths."""
    (tmp_path / "a").mkdir()
    assert fa.report_name(tmp_path / "a" / "x.fbx", tmp_path) == "a__x.audit.json"


# ---- large scene ------------------------------------------------------------------
def test_large_scene_analysis_is_fast(tmp_path):
    """Verify: Large scene analysis is fast."""
    nodes = [sy.node(1, "Root")]
    for i in range(2, 20001):
        nodes.append(sy.node(i, f"Part_{i:05d}", 1, mesh_id=10 if i % 2 else 11, materials=[100]))
    sd = sy.scene_data([], [sy.mesh(10, hash_="a"), sy.mesh(11, "m2", hash_="b")], [sy.material(100, "M")])
    # Build without the O(n^2) finalize helper used for small scenes.
    for n in nodes:
        n.update(children_ids=[], depth=0 if n["parent_id"] is None else 1, path=f"/Root/{n['name']}" if n["parent_id"] else "/Root")
        if n["mesh_id"] is not None:
            n["world_bbox"] = {"min": [-1, -1, -1], "max": [1, 1, 1], "units": "scene_units"}
    nodes[0]["children_ids"] = [n["id"] for n in nodes[1:]]
    sd["nodes"] = nodes
    t0 = time.perf_counter()
    r = run(sd, tmp_path, fa.AuditOptions(summary_only=True))
    assert r["statistics"]["node_count"] == 20000 and r["statistics"]["instance_count"] == 19997
    assert time.perf_counter() - t0 < 30
