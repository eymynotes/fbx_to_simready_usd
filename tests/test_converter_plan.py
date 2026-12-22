"""Tests for the converter's planning layer (no FBX SDK or pxr needed)."""
import math
from pathlib import Path

import pytest

import fbx_ingest_audit as fa
import fbx_to_usd as cv
import synthetic as sy


R = "/x/geo/render"  # where the FBX hierarchy lives for source_name="x"


def make_scene(nodes, meshes, materials=None, textures=None, **kw):
    """Synthetic scene whose world matrices are derived from the local matrices."""
    sd = sy.scene_data(sy.set_worlds(nodes), meshes, materials, textures, **kw)
    return sd


def plan_for(sd, tmp_path, **opts):
    """Run the audit analysis and build the conversion plan (source name 'x')."""
    audit = fa.report_skeleton(tmp_path / "x.fbx", fa.AuditOptions())
    audit.update(fa.analyze_scene_data(sd, tmp_path / "x.fbx", fa.AuditOptions()))
    return cv.build_plan(sd, audit, cv.ConvertOptions(**opts), source_name="x"), audit


def cube_scene(translate=(0, 0, 0), size=2.0, up=3, unit_cm=100.0, label="m", extra_nodes=()):
    """Scene with one cube node; default is Z-up meters so no conversion is applied."""
    xf = sy.transform(t=translate)
    nodes = [sy.node(1, "Cube Node", mesh_id=10, xf=xf), *extra_nodes]
    return make_scene(nodes, [sy.mesh(10, geometry=sy.box_geometry(size))], up=up, unit_cm=unit_cm, unit_label=label)


def prim(plan, path):
    """Plan record for a path."""
    return next(p for p in plan["prims"] if p["path"] == path)


def close(a, b, tol=1e-9):
    """True if two vectors match within tol."""
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ---- names -------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [("Shopping Cart", "Shopping_Cart"), ("Rack_A [123456]", "Rack_A_123456"),
                                          ("3D Part", "_3D_Part"), ("", "Prim"), ("!!!", "Prim"), ("ok_name", "ok_name")])
def test_sanitize_name(raw, expected):
    """Verify: Sanitize name."""
    assert cv.sanitize_name(raw, "Prim") == expected


def test_name_allocator_makes_siblings_unique():
    """Verify: Name allocator makes siblings unique."""
    a = cv.NameAllocator()
    assert [a.claim("/World", "Box") for _ in range(3)] == ["Box", "Box_1", "Box_2"]
    assert a.claim("/World/Other", "Box") == "Box"


def test_prim_names_sanitized_and_original_kept(tmp_path):
    """Verify: Prim names sanitized and original kept."""
    sd = cube_scene()
    sd["nodes"][0]["name"] = "Shopping Cart"
    plan, _ = plan_for(sd, tmp_path)
    p = prim(plan, R + "/Shopping_Cart")
    assert p["renamed"] and p["custom"]["fbx"]["originalName"] == "Shopping Cart"


def test_duplicate_sibling_and_mesh_child_name_collisions(tmp_path):
    """Verify: Duplicate sibling and mesh child name collisions."""
    kids = [sy.node(2, "Box", 1), sy.node(3, "Box", 1), sy.node(4, "Mesh", 1)]
    sd = make_scene([sy.node(1, "Grp", mesh_id=10), *kids], [sy.mesh(10, geometry=sy.box_geometry())], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    paths = {p["path"] for p in plan["prims"]}
    assert {R + "/Grp/Box", R + "/Grp/Box_1", R + "/Grp/Mesh_1", R + "/Grp/Mesh"} <= paths


# ---- conversion matrix / transforms ---------------------------------------------
def test_conversion_matrix_y_up_cm_to_z_up_m():
    """Verify: Conversion matrix y up cm to z up m."""
    sd = sy.scene_data([sy.node(1, "A")], [], up=2, unit_cm=1.0)
    c, info, warns = cv.conversion_matrix(sd)
    assert close(fa.transform_point((0, 100, 0), c), (0, 0, 1))
    assert close(fa.transform_point((100, 0, 0), c), (1, 0, 0))
    assert close(fa.transform_point((0, 0, 100), c), (0, -1, 0))
    assert info["source_up_axis"] == "+Y" and not warns


def test_conversion_matrix_x_up_and_z_up_and_unknowns():
    """Verify: Conversion matrix x up and z up and unknowns."""
    c, _, _ = cv.conversion_matrix(sy.scene_data([sy.node(1, "A")], [], up=1, unit_cm=100.0))
    assert close(fa.transform_point((1, 0, 0), c), (0, 0, 1))
    c, _, _ = cv.conversion_matrix(sy.scene_data([sy.node(1, "A")], [], up=3, unit_cm=100.0))
    assert close(fa.transform_point((1, 2, 3), c), (1, 2, 3))
    sd = sy.scene_data([sy.node(1, "A")], [])
    sd["global_settings"]["axis"]["up_vector_raw"] = None
    sd["global_settings"]["unit"]["scale_factor_cm"] = None
    _, info, warns = cv.conversion_matrix(sd)
    assert len(warns) == 2 and info["source_up_axis"] == "+Y"


def test_node_transforms_are_conjugated_not_double_scaled(tmp_path):
    """Verify: Node transforms are conjugated not double scaled."""
    xf = sy.transform(t=(0, 100, 0))
    sd = make_scene([sy.node(1, "A", xf=xf, mesh_id=10)], [sy.mesh(10, geometry=sy.box_geometry(100.0))], up=2, unit_cm=1.0)
    plan, _ = plan_for(sd, tmp_path, recenter=False)
    assert close(prim(plan, R + "/A")["matrix"][3][:3], (0, 0, 1))
    ext = plan["groups"]["geo0"]["baked"]["extent"]
    assert close(ext[0], (-0.5, -0.5, -0.5)) and close(ext[1], (0.5, 0.5, 0.5))
    assert close(plan["bbox_after"]["min"], (-0.5, -0.5, 0.5)) and close(plan["bbox_after"]["max"], (0.5, 0.5, 1.5))


def test_nested_local_transform_from_world(tmp_path):
    """Verify: Nested local transform from world."""
    child = sy.node(2, "Child", 1, mesh_id=10, xf=sy.transform(t=(0, 2, 0)))
    sd = make_scene([sy.node(1, "Parent", xf=sy.transform(t=(1, 0, 0))), child], [sy.mesh(10, geometry=sy.box_geometry())], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path, recenter=False)
    assert close(prim(plan, R + "/Parent")["matrix"][3][:3], (1, 0, 0))
    assert close(prim(plan, R + "/Parent/Child")["matrix"][3][:3], (0, 2, 0))


def test_recenter_moves_bbox_bottom_center_to_origin(tmp_path):
    """Verify: Recenter moves bbox bottom center to origin."""
    plan, _ = plan_for(cube_scene(translate=(10, 20, 30)), tmp_path)
    mn, mx = plan["bbox_after"]["min"], plan["bbox_after"]["max"]
    assert close(mn, (-1, -1, 0)) and close(mx, (1, 1, 2))
    assert close(prim(plan, R + "/Cube_Node")["matrix"][3][:3], (0, 0, 1))
    assert plan["recentered"] and close(plan["offset"], (-10, -20, -29))


def test_no_recenter_keeps_source_position(tmp_path):
    """Verify: No recenter keeps source position."""
    plan, _ = plan_for(cube_scene(translate=(10, 20, 30)), tmp_path, recenter=False)
    assert close(prim(plan, R + "/Cube_Node")["matrix"][3][:3], (10, 20, 30)) and not plan["recentered"]


def test_geometric_transform_is_baked_into_points(tmp_path):
    """Verify: Geometric transform is baked into points."""
    xf = sy.transform()
    xf["geometric_matrix"] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [5, 0, 0, 1]]
    sd = make_scene([sy.node(1, "A", xf=xf, mesh_id=10)], [sy.mesh(10, geometry=sy.box_geometry(2.0))], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path, recenter=False)
    ext = plan["groups"]["geo0"]["baked"]["extent"]
    assert close(ext[0], (4, -1, -1)) and close(ext[1], (6, 1, 1))
    assert close(prim(plan, R + "/A")["matrix"][3][:3], (0, 0, 0))


def test_geometric_fallback_from_trs_when_sdk_matrix_missing(tmp_path):
    """Verify: Geometric fallback from trs when sdk matrix missing."""
    xf = sy.transform()
    xf.update(geometric_translation=[5, 0, 0], geometric_rotation=[90, 0, 0], geometric_scaling=[1, 1, 1])
    m = cv.geometric_from_trs(xf)
    assert close(fa.transform_point((0, 1, 0), m), (5, 0, 1), 1e-9)  # 90 deg about X: y -> z, then translate
    assert cv.geometric_from_trs(sy.transform()) is None
    sd = make_scene([sy.node(1, "A", xf=xf, mesh_id=10)], [sy.mesh(10, geometry=sy.box_geometry(2.0))], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path, recenter=False)
    ext = plan["groups"]["geo0"]["baked"]["extent"]
    assert close(ext[0], (4, -1, -1)) and close(ext[1], (6, 1, 1)) and any("rebuilt" in w for w in plan["warnings"])


def test_mirrored_geometric_transform_sets_left_handed(tmp_path):
    """Verify: Mirrored geometric transform sets left handed."""
    xf = sy.transform()
    xf["geometric_matrix"] = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    sd = make_scene([sy.node(1, "A", xf=xf, mesh_id=10)], [sy.mesh(10, geometry=sy.box_geometry())], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    assert plan["groups"]["geo0"]["baked"]["left_handed"] is True


def test_normals_use_inverse_transpose():
    """Verify: Normals use inverse transpose."""
    geom = sy.box_geometry()
    geom["normals"] = [(math.sqrt(0.5), math.sqrt(0.5), 0.0)] * 24
    m = [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    n = cv.bake_mesh(geom, m, "x")["normals"][0]
    assert close(n, (1 / math.sqrt(1.25) * 0.5, 1 / math.sqrt(1.25), 0.0), 1e-9)


def test_invisible_node_is_recorded(tmp_path):
    """Verify: Invisible node is recorded."""
    sd = cube_scene()
    sd["nodes"][0]["visibility"] = False
    plan, _ = plan_for(sd, tmp_path)
    assert prim(plan, R + "/Cube_Node")["visible"] is False


# ---- decomposition ----------------------------------------------------------------
def _compose(t, q, s):
    """Row-vector TRS matrix from translation, quaternion (w, x, y, z) and scale."""
    r = cv.quat_to_rows(q)
    m = [[r[i][j] * s[i] for j in range(3)] + [0.0] for i in range(3)]
    return m + [[t[0], t[1], t[2], 1.0]]


@pytest.mark.parametrize("q", [(1, 0, 0, 0), (math.sqrt(0.5), math.sqrt(0.5), 0, 0), (math.sqrt(0.5), 0, 0, math.sqrt(0.5)),
                               (0.5, 0.5, 0.5, 0.5), (0, 1, 0, 0), (0.1, 0.7, -0.3, 0.64)])
def test_decompose_round_trip(q):
    """Verify: Decompose round trip."""
    n = math.sqrt(sum(v * v for v in q))
    q = tuple(v / n for v in q)
    m = _compose((1, 2, 3), q, (2, 3, 4))
    d = cv.decompose_trs(m)
    assert d is not None
    again = _compose(d["translate"], d["orient"], d["scale"])
    assert all(abs(again[i][j] - m[i][j]) < 1e-9 for i in range(4) for j in range(4))


def test_decompose_rejects_shear_and_mirroring():
    """Verify: Decompose rejects shear and mirroring."""
    assert cv.decompose_trs([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) is None
    assert cv.decompose_trs([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) is None


# ---- instancing ----------------------------------------------------------------------
def instanced_scene(count=3, materials=None):
    """Scene with several nodes sharing one mesh, optionally with per-node materials."""
    nodes = [sy.node(i + 1, f"Rack_{i}", mesh_id=10, materials=(materials or {}).get(i, []), xf=sy.transform(t=(i * 3, 0, 0))) for i in range(count)]
    return make_scene(nodes, [sy.mesh(10, "RackMesh", geometry=sy.box_geometry())], [sy.material(100, "A"), sy.material(101, "B")],
                      up=3, unit_cm=100.0, unit_label="m")


def test_shared_mesh_becomes_prototype_with_instances(tmp_path):
    """Verify: Shared mesh becomes prototype with instances."""
    plan, audit = plan_for(instanced_scene(), tmp_path)
    roles = [p["role"] for p in plan["prims"]]
    assert roles.count("prototype") == 1 and roles.count("instance") == 3
    proto = next(p for p in plan["prims"] if p["role"] == "prototype")
    assert proto["path"] == "/x/geo/prototypes/RackMesh" and proto["type"] == "Xform" and "specifier" not in proto
    pm = prim(plan, proto["path"] + "/Mesh")
    assert pm["type"] == "Mesh" and pm["role"] == "prototype_mesh"
    inst = prim(plan, R + "/Rack_0")
    assert inst["reference"] == proto["path"] and inst["type"] == "Xform" and inst["role"] == "instance"
    assert prim(plan, "/x/geo/prototypes")["visible"] is False
    assert plan["groups"]["geo0"]["instanced"] and len(plan["groups"]["geo0"]["nodes"]) == 3


def test_no_instancing_option_writes_every_mesh(tmp_path):
    """Verify: No instancing option writes every mesh."""
    plan, _ = plan_for(instanced_scene(), tmp_path, instancing=False)
    roles = [p["role"] for p in plan["prims"]]
    assert roles.count("prototype") == 0 and roles.count("instance") == 0 and roles.count("mesh") == 3


def test_single_use_mesh_is_not_instanced(tmp_path):
    """Verify: Single use mesh is not instanced."""
    plan, _ = plan_for(instanced_scene(count=1), tmp_path)
    assert [p["role"] for p in plan["prims"]].count("prototype") == 0


def test_different_materials_split_instance_groups(tmp_path):
    """Verify: Different materials split instance groups."""
    plan, _ = plan_for(instanced_scene(count=4, materials={0: [100], 1: [100], 2: [101], 3: [101]}), tmp_path)
    assert len(plan["groups"]) == 2 and [p["role"] for p in plan["prims"]].count("prototype") == 2


# ---- materials -------------------------------------------------------------------------
def test_material_parameters_and_texture_mapping(tmp_path):
    """Verify: Material parameters and texture mapping."""
    tex = tmp_path / "wood.png"
    tex.write_bytes(b"x")
    mat = sy.material(100, "Wood Mat", textures=[200], parameters={"diffuse_color": [0.5, 0.25, 1.0], "diffuse_factor": 0.5, "shininess": 18.0, "transparency_factor": 0.25})
    sd = make_scene([sy.node(1, "A", mesh_id=10, materials=[100])], [sy.mesh(10, geometry=sy.box_geometry())], [mat],
                    [sy.texture(200, "wood", str(tex))], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    m = plan["materials"][100]
    assert m["path"] == "/x/mtl/Wood_Mat" and close(m["diffuse"], (0.25, 0.125, 0.5))
    assert abs(m["roughness"] - math.sqrt(2 / 20)) < 1e-9 and abs(m["opacity"] - 0.75) < 1e-9
    assert m["textures"]["diffuseColor"]["dest"] == "wood.png" and m["textures"]["diffuseColor"]["color_space"] == "sRGB"
    assert plan["textures"] == [{"source": str(tex.resolve()), "dest": "wood.png"}]
    assert m["approximations"]


def test_normal_map_is_raw_and_unknown_slots_are_reported_as_loss(tmp_path):
    """Verify: Normal map is raw and unknown slots are reported as loss."""
    for name in ("n.png", "b.png"):
        (tmp_path / name).write_bytes(b"x")
    mat = sy.material(100, "M", textures=[200])
    mat["texture_connections"].append({"material_property": "BumpMap", "texture_id": 201, "texture_class": "FbxFileTexture", "layer_parent_id": None})
    mat["texture_connections"][0]["material_property"] = "NormalMap"
    sd = make_scene([sy.node(1, "A", mesh_id=10, materials=[100])], [sy.mesh(10, geometry=sy.box_geometry())], [mat],
                    [sy.texture(200, "n", "n.png"), sy.texture(201, "b", "b.png")], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    assert plan["materials"][100]["textures"]["normal"]["color_space"] == "raw"
    assert any("BumpMap" in i["item"] for i in plan["loss"])


def test_missing_texture_falls_back_to_constant_with_warning(tmp_path):
    """Verify: Missing texture falls back to constant with warning."""
    mat = sy.material(100, "M", textures=[200], parameters={"diffuse_color": [1, 0, 0]})
    sd = make_scene([sy.node(1, "A", mesh_id=10, materials=[100])], [sy.mesh(10, geometry=sy.box_geometry())], [mat],
                    [sy.texture(200, "gone", "C:/nope/gone.png")], up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    assert plan["materials"][100]["textures"] == {} and close(plan["materials"][100]["diffuse"], (1, 0, 0))
    assert any("not found" in w for w in plan["warnings"])


def test_texture_name_collisions_get_unique_destinations(tmp_path):
    """Verify: Texture name collisions get unique destinations."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "t.png").write_bytes(b"1")
    (tmp_path / "b" / "t.png").write_bytes(b"2")
    mats = [sy.material(100, "M1", textures=[200]), sy.material(101, "M2", textures=[201])]
    sd = make_scene([sy.node(1, "A", mesh_id=10, materials=[100, 101])], [sy.mesh(10, geometry=sy.box_geometry())], mats,
                    [sy.texture(200, "t1", str(tmp_path / "a" / "t.png")), sy.texture(201, "t2", str(tmp_path / "b" / "t.png"))],
                    up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    assert sorted(t["dest"] for t in plan["textures"]) == ["t.png", "t_1.png"]


# ---- reports -----------------------------------------------------------------------------
def test_loss_report_lists_untransferred_data(tmp_path):
    """Verify: Loss report lists untransferred data."""
    sd = cube_scene()
    sd["object_class_counts"] = {"FbxAnimStack": 1, "FbxAnimCurve": 4, "FbxSkin": 2, "FbxCamera": 1}
    plan, _ = plan_for(sd, tmp_path)
    cats = {i["category"] for i in cv.build_loss_report(sd, plan)}
    assert {"animation", "skinning", "removed", "scene", "transforms"} <= cats


def test_hierarchy_preview_shows_structure(tmp_path):
    """Verify: Hierarchy preview shows structure."""
    plan, _ = plan_for(instanced_scene(count=2), tmp_path)
    text = "\n".join(cv.hierarchy_preview(plan))
    assert text.startswith("x  [Xform, kind=component, defaultPrim, file: x.usda]")
    assert "geo  [Scope, payload -> geometry.usda]" in text and "mtl  [Scope, reference -> material.usda]" in text
    assert "prototypes  [Scope, invisible]" in text and "RackMesh  [Xform, prototype for 2 instances]" in text
    assert "Mesh  [Mesh, 6 faces, 8 points]" in text and "[Xform, instanceable -> /x/geo/prototypes/RackMesh]" in text


def test_plan_validation_passes_and_detects_problems(tmp_path):
    """Verify: Plan validation passes and detects problems."""
    plan, audit = plan_for(cube_scene(translate=(1, 2, 3)), tmp_path)
    checks = {c["name"]: c for c in cv.validate_plan(plan, audit)}
    assert all(c["status"] == "pass" for c in checks.values()), checks
    plan["groups"]["geo0"]["baked"]["indices"][0] = 99
    bad = {c["name"]: c for c in cv.validate_plan(plan, audit)}
    assert bad["geometry_validity"]["status"] == "fail"


def test_plan_validation_flags_polygon_count_mismatch(tmp_path):
    """Verify: Plan validation flags polygon count mismatch."""
    plan, audit = plan_for(cube_scene(), tmp_path)
    audit["statistics"]["polygon_count"] += 1
    assert {c["name"]: c for c in cv.validate_plan(plan, audit)}["polygon_count_matches_audit"]["status"] == "fail"


def test_scale_warning_for_extreme_size(tmp_path):
    """Verify: Scale warning for extreme size."""
    plan, audit = plan_for(cube_scene(size=5000.0), tmp_path)
    assert {c["name"]: c for c in cv.validate_plan(plan, audit)}["scale"]["status"] == "warn"


def test_empty_mesh_is_skipped_with_loss_entry(tmp_path):
    """Verify: Empty mesh is skipped with loss entry."""
    sd = make_scene([sy.node(1, "A", mesh_id=10)], [sy.mesh(10, geometry={"points": [], "face_vertex_counts": [], "face_vertex_indices": [], "normals": None, "uv_sets": [], "vertex_colors": None, "material_polygon_slots": None})])
    plan, _ = plan_for(sd, tmp_path)
    assert [p["role"] for p in plan["prims"]].count("mesh") == 0 and plan["loss"]


@pytest.mark.parametrize("status,code", [("converted", 0), ("converted_with_warnings", 1), ("skipped_blocked", 2), ("failed", 2), ("error", 3)])
def test_exit_codes(status, code):
    """Verify: Exit codes."""
    assert cv.exit_code_for({"status": status, "warnings": []}) == code


def test_dry_run_exit_code_reflects_warnings():
    """Verify: Dry run exit code reflects warnings."""
    assert cv.exit_code_for({"status": "dry_run", "warnings": []}) == 0
    assert cv.exit_code_for({"status": "dry_run", "warnings": ["x"]}) == 1


def test_large_scene_plan_is_fast(tmp_path):
    """Verify: Large scene plan is fast."""
    import time
    nodes = [sy.node(1, "Root")] + [sy.node(i, f"Part_{i}", 1, mesh_id=10, xf=sy.transform(t=(i, 0, 0))) for i in range(2, 3001)]
    sd = make_scene([], [sy.mesh(10, geometry=sy.box_geometry())], up=3, unit_cm=100.0, unit_label="m")
    for n in nodes:
        n.update(children_ids=[], depth=0 if n["parent_id"] is None else 1, path=f"/Root/{n['name']}" if n["parent_id"] else "/Root")
    sd["nodes"] = sy.set_worlds(nodes)
    t0 = time.perf_counter()
    plan, _ = plan_for(sd, tmp_path)
    assert [p["role"] for p in plan["prims"]].count("instance") == 2999 and time.perf_counter() - t0 < 60


# ---- layout, naming, Mesh prims, camera/light removal ----------------------------------
def test_layout_scopes_files_and_default_asset_name(tmp_path):
    """Verify: Layout scopes files and default asset name."""
    plan, _ = plan_for(instanced_scene(), tmp_path)
    assert plan["asset"] == "x" and plan["paths"] == {"root": "/x", "geo": "/x/geo", "render": "/x/geo/render",
                                                       "prototypes": "/x/geo/prototypes", "proxy": "/x/geo/proxy", "mtl": "/x/mtl"}
    assert plan["files"] == {"main": "x.usda", "geo": "geometry.usda", "mtl": "material.usda"}
    by_path = {p["path"]: p for p in plan["prims"]}
    assert by_path["/x"]["layer"] == "main" and by_path["/x/geo"]["payload"] == "geometry.usda" and by_path["/x/geo"]["layer"] == "main"
    assert by_path["/x/mtl"]["reference"] == "material.usda" and by_path["/x/geo/render"]["layer"] == "geo"
    assert by_path["/x/geo/prototypes"]["type"] == "Scope"


def test_asset_name_option_overrides_and_is_sanitized(tmp_path):
    """Verify: Asset name option overrides and is sanitized."""
    plan, _ = plan_for(cube_scene(), tmp_path, asset_name="table tennis")
    assert plan["asset"] == "table_tennis" and plan["paths"]["render"] == "/table_tennis/geo/render"
    assert plan["files"]["geo"] == "geometry.usda" and plan["files"]["main"] == "table_tennis.usda"


def test_source_name_is_sanitized_when_no_asset_name(tmp_path):
    """Verify: Source name is sanitized when no asset name."""
    audit = fa.report_skeleton(tmp_path / "x.fbx", fa.AuditOptions())
    audit.update(fa.analyze_scene_data(cube_scene(), tmp_path / "x.fbx", fa.AuditOptions()))
    assert cv.build_plan(cube_scene(), audit, cv.ConvertOptions(), source_name="02-model")["asset"] == "asset_02_model"


def test_every_prim_that_holds_geometry_is_type_mesh(tmp_path):
    """Verify: Every prim that holds geometry is type mesh."""
    plan, _ = plan_for(instanced_scene(), tmp_path)
    geometry = [p for p in plan["prims"] if p["role"] in ("mesh", "prototype_mesh")]
    assert geometry and all(p["type"] == "Mesh" for p in geometry)
    # instances, prototypes, groups and scopes hold no geometry of their own
    assert all(p["type"] != "Mesh" for p in plan["prims"] if p["role"] in ("node", "scope", "root", "instance", "prototype"))
    assert all(p["type"] == "Xform" for p in plan["prims"] if p["role"] in ("instance", "prototype"))


def test_leaf_geometry_node_is_a_single_mesh_prim(tmp_path):
    """Verify: Leaf geometry node is a single mesh prim."""
    plan, _ = plan_for(cube_scene(), tmp_path)
    paths = [p["path"] for p in plan["prims"] if p["layer"] == "geo"]
    assert R + "/Cube_Node" in paths and R + "/Cube_Node/Mesh" not in paths
    assert prim(plan, R + "/Cube_Node")["type"] == "Mesh"


def test_geometry_node_with_children_is_split_into_group_and_mesh(tmp_path):
    """Verify: Geometry node with children is split into group and mesh."""
    plan, _ = plan_for(make_scene([sy.node(1, "Grp", mesh_id=10), sy.node(2, "Kid", 1)], [sy.mesh(10, geometry=sy.box_geometry())],
                                  up=3, unit_cm=100.0, unit_label="m"), tmp_path)
    assert prim(plan, R + "/Grp")["type"] == "Xform" and prim(plan, R + "/Grp/Mesh")["type"] == "Mesh"
    assert close(prim(plan, R + "/Grp/Mesh")["matrix"][3][:3], (0, 0, 0))


def test_instance_with_children_gets_a_geo_wrapper(tmp_path):
    """Verify: Instance with children gets a geo wrapper."""
    nodes = [sy.node(1, "A", mesh_id=10), sy.node(2, "B", mesh_id=10), sy.node(3, "Kid", 1)]
    plan, _ = plan_for(make_scene(nodes, [sy.mesh(10, "M", geometry=sy.box_geometry())], up=3, unit_cm=100.0, unit_label="m"), tmp_path)
    assert prim(plan, R + "/A")["role"] == "node" and prim(plan, R + "/A/Geo")["role"] == "instance"
    assert prim(plan, R + "/A/Geo")["type"] == "Xform" and prim(plan, R + "/A/Kid")
    assert prim(plan, R + "/B")["role"] == "instance" and prim(plan, R + "/B")["type"] == "Xform"


def test_cameras_and_lights_are_removed_with_their_subtrees(tmp_path):
    """Verify: Cameras and lights are removed together with their descendants."""
    cam = sy.node(2, "Cam", 1, type_="Camera", xf=sy.transform(t=(5, 0, 0)))
    light = sy.node(4, "Sun", type_="Light")
    kid = sy.node(3, "Kid", 2, mesh_id=10, xf=sy.transform(t=(0, 2, 0)))
    sd = make_scene([sy.node(1, "Grp", xf=sy.transform(t=(1, 0, 0))), cam, kid, light], [sy.mesh(10, geometry=sy.box_geometry())],
                    up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path, recenter=False)
    paths = {p["path"] for p in plan["prims"]}
    assert R + "/Grp" in paths
    assert not any(name in path for path in paths for name in ("Cam", "Kid", "Sun"))
    assert len(plan["removed_nodes"]) == 3
    assert plan["removed_polygons"] > 0


def test_prototype_mesh_carries_the_binding_and_instances_do_not(tmp_path):
    """Verify: Prototype mesh carries the binding and instances do not."""
    plan, _ = plan_for(instanced_scene(materials={0: [100], 1: [100], 2: [100]}), tmp_path)
    assert prim(plan, "/x/geo/prototypes/RackMesh/Mesh")["binding"] == {"mode": "single", "material": "/x/mtl/A"}
    assert "binding" not in prim(plan, R + "/Rack_0")


def test_material_bindings_are_planned_per_group(tmp_path):
    """Verify: Material bindings are planned per group."""
    nodes = [sy.node(1, "A", mesh_id=10, materials=[100, 101])]
    geom = sy.box_geometry()
    geom["material_polygon_slots"] = [0, 0, 1, 1, 1, 0]
    sd = make_scene(nodes, [sy.mesh(10, geometry=geom, slots={0: 3, 1: 3})], [sy.material(100, "M1"), sy.material(101, "M2")],
                    up=3, unit_cm=100.0, unit_label="m")
    plan, _ = plan_for(sd, tmp_path)
    b = prim(plan, R + "/A")["binding"]
    assert b["mode"] == "subsets" and [s["name"] for s in b["subsets"]] == ["Mat_M1", "Mat_M2"]
    assert b["subsets"][0]["faces"] == [0, 1, 5] and b["subsets"][1]["material"] == "/x/mtl/M2"
    single, _ = plan_for(make_scene([sy.node(1, "A", mesh_id=10, materials=[100])], [sy.mesh(10, geometry=sy.box_geometry())], [sy.material(100, "M1")],
                                    up=3, unit_cm=100.0, unit_label="m"), tmp_path)
    assert prim(single, R + "/A")["binding"] == {"mode": "single", "material": "/x/mtl/M1"}


def test_prims_know_which_file_they_belong_to(tmp_path):
    """Verify: Prims know which file they belong to."""
    plan, _ = plan_for(instanced_scene(materials={0: [100], 1: [100], 2: [100]}), tmp_path)
    layers = {p["role"]: p["layer"] for p in plan["prims"]}
    assert layers["root"] == "main" and layers["material"] == "mtl" and layers["prototype"] == "geo" and layers["instance"] == "geo"
    assert layers["prototype_mesh"] == "geo"
