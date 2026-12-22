"""usdPurpose tests on a small synthetic scene (no FBX SDK needed)."""
import pytest

import fbx_ingest_audit as fa
import fbx_to_usd as conv


def make_node(nid, name, parent=None, mesh=None, purpose=None, x=0.0):
    """One scene node in the shape build_plan expects."""
    m = fa.mat_identity()
    m[3][0] = x
    props = [] if purpose is None else [{"name": "usdPurpose", "value": purpose, "parsed": True}]
    return {"id": nid, "name": name, "path": name, "type": "Mesh" if mesh else "Null", "parent_id": parent,
            "mesh_id": mesh, "attribute_types": ["Mesh"] if mesh else ["Null"], "material_ids": [],
            "user_properties": props, "visibility": True, "show": True,
            "transform": {"world_matrix": m, "local_matrix": m, "geometric_matrix": fa.mat_identity()}}


def make_scene(nodes):
    """Scene with one triangle mesh shared by all mesh nodes."""
    geom = {"points": [(0, 0, 0), (1, 0, 0), (0, 0, 1)], "face_vertex_counts": [3], "face_vertex_indices": [0, 1, 2],
            "normals": None, "uv_sets": []}
    return {"global_settings": {"axis": {"up_vector_raw": 3, "up_sign": 1}, "unit": {"scale_factor_cm": 100.0}},
            "nodes": nodes, "meshes": {10: {"name": "tri", "geometry": geom}}, "materials": {}}


def racket():
    """Render group plus a top-level proxy mesh placed far away."""
    return make_scene([make_node(1, "racket", purpose="Render"), make_node(2, "head", 1, mesh=10),
                       make_node(3, "racket_col", mesh=10, purpose="proxy", x=50.0)])


def plan_for(scene, **opts):
    """Plan a synthetic scene and index the prims by path."""
    plan = conv.build_plan(scene, {}, conv.ConvertOptions(**opts), "racket")
    return plan, {p["path"]: p for p in plan["prims"]}


def test_proxy_scope_inheritance_and_bounds():
    plan, prims = plan_for(racket(), instancing=False)
    assert prims["/racket/geo/proxy/racket_col"]["purpose"] == "proxy"
    head = prims["/racket/geo/render/racket/head"]
    assert head["purpose"] is None and head["computed_purpose"] == "render"
    assert plan["bbox_after"]["max"][0] == pytest.approx(0.5)


def test_invalid_value_warns():
    plan, _ = plan_for(make_scene([make_node(1, "a", mesh=10, purpose="collision")]))
    assert any("invalid usdPurpose" in w for w in plan["warnings"])


def test_all_proxy_falls_back():
    plan, _ = plan_for(make_scene([make_node(1, "a", mesh=10, purpose="proxy")]))
    assert plan["bounds_from_helpers"] and plan["bbox_after"]


@pytest.mark.parametrize("instancing", [True, False])
def test_usd_output(tmp_path, instancing):
    pytest.importorskip("pxr")
    plan, _ = plan_for(racket(), instancing=instancing)
    conv.write_usd(plan, tmp_path, {"filename": "racket.fbx"})
    checks = conv.validate_stage(tmp_path, plan, {})
    assert not [c for c in checks if c["status"] == "fail"]


def test_camera_subtree_is_removed():
    scene = racket()
    camera = make_node(4, "cam")
    camera["attribute_types"] = ["Camera"]
    scene["nodes"] += [camera, make_node(5, "rig", 4), make_node(6, "lens", 5, mesh=10)]
    plan, prims = plan_for(scene)
    assert [r["path"] for r in plan["removed_nodes"]] == ["cam", "rig", "lens"]
    assert plan["removed_polygons"] == 1
    assert not any(n in path for path in prims for n in ("cam", "rig", "lens"))


def test_scope_purpose_and_extents(tmp_path):
    pytest.importorskip("pxr")
    plan, _ = plan_for(racket())
    conv.write_usd(plan, tmp_path, {"filename": "racket.fbx"})
    px = conv.import_pxr()
    stage = px["Usd"].Stage.Open(str(tmp_path / "racket.usda"))
    for name in ("render", "proxy"):
        scope = px["UsdGeom"].Imageable(stage.GetPrimAtPath(f"/racket/geo/{name}"))
        assert scope.GetPurposeAttr().Get() == name
    result = conv.check_extents(px, stage.GetPrimAtPath("/racket/geo"))
    assert result["meshes_validated"] and not result["problems"]


@pytest.mark.parametrize("raw, expected", [
    ("RedCup", "red_cup"), ("Red_Cup", "red_cup"), ("pingpong_racket", "pingpong_racket"), ("My Table-2", "my_table_2"),
    ("FBXFile", "fbx_file"), ("Table2B", "table2b"), ("3d_cup", "asset_3d_cup"), ("###", "asset"), (None, "asset")])
def test_asset_name_is_snake_case(raw, expected):
    assert conv.asset_name_from(raw) == expected


def test_shader_input_types_match_usd_preview_definitions():
    """The material shaders use the input types the UsdPreviewSurface definitions expect (usdchecker rule)."""
    pxr = pytest.importorskip("pxr")
    px = conv.import_pxr()
    stage = pxr.Usd.Stage.CreateInMemory()
    material = {"diffuse": [0.8, 0.1, 0.1], "emissive": [0.1, 0, 0], "opacity": 1.0, "roughness": 0.5, "metallic": 0,
                "textures": {"diffuseColor": {"dest": "a.png", "color_space": "sRGB"}, "normal": {"dest": "n.png", "color_space": "raw"}}}
    conv._author_material(px, stage, material, "/M")
    registry, checked = pxr.Sdr.Registry(), 0
    for prim in stage.Traverse():
        if prim.IsA(pxr.UsdShade.Shader):
            shader = pxr.UsdShade.Shader(prim)
            node = registry.GetShaderNodeByIdentifier(shader.GetShaderId())
            for inp in shader.GetInputs():
                assert node.GetShaderInput(inp.GetBaseName()).GetTypeAsSdfType().GetSdfType() == inp.GetTypeName(), inp.GetAttr().GetPath()
                checked += 1
    assert checked


def test_default_texture_map_wires_roughness_and_metallic():
    """By default SpecularFactor and ReflectionFactor feed the roughness and metallic inputs from the red channel."""
    pxr = pytest.importorskip("pxr")
    mat = {"id": 1, "name": "M", "parameters": {}, "shading_model": "Phong",
           "texture_connections": [{"material_property": "SpecularFactor", "texture_id": 7},
                                   {"material_property": "ReflectionFactor", "texture_id": 8},
                                   {"material_property": "ShininessExponent", "texture_id": 9}]}
    textures = {7: {"id": 7, "exists": True, "resolved_path": "r.png"}, 8: {"id": 8, "exists": True, "resolved_path": "m.png"},
                9: {"id": 9, "exists": True, "resolved_path": "s.png"}}
    loss, warnings = [], []
    plan = conv.plan_material(mat, textures, lambda p: p, "M", "/M", warnings, loss, conv.ConvertOptions().texture_map)
    assert plan["textures"]["roughness"]["slot"] == "SpecularFactor"
    assert plan["textures"]["roughness"]["channel"] == "r" and plan["textures"]["metallic"]["color_space"] == "raw"
    assert [item["item"] for item in loss] == ["M: texture slot 'ShininessExponent'"]
    stage = pxr.Usd.Stage.CreateInMemory()
    conv._author_material(conv.import_pxr(), stage, plan, "/M")
    registry = pxr.Sdr.Registry()
    for prim in stage.Traverse():
        if prim.IsA(pxr.UsdShade.Shader):
            shader = pxr.UsdShade.Shader(prim)
            node = registry.GetShaderNodeByIdentifier(shader.GetShaderId())
            for inp in shader.GetInputs():
                assert node.GetShaderInput(inp.GetBaseName()).GetTypeAsSdfType().GetSdfType() == inp.GetTypeName()
    surface = pxr.UsdShade.Shader(stage.GetPrimAtPath("/M/PreviewSurface"))
    for name in ("roughness", "metallic"):
        source = surface.GetInput(name).GetConnectedSource()
        assert source and source[1] == "r"
