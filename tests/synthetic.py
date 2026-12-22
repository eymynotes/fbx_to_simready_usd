"""Build extracted-scene dicts (the output shape of extract_scene) without the FBX SDK."""
from __future__ import annotations


def transform(t=(0, 0, 0), r=(0, 0, 0), s=(1, 1, 1), **overrides):
    """Node transform dict (TRS, pivots, matrices) matching extract_transform's output; overrides replace fields."""
    world = [[s[0], 0, 0, 0], [0, s[1], 0, 0], [0, 0, s[2], 0], [t[0], t[1], t[2], 1]]
    base = {
        "local_translation": list(t), "local_rotation": list(r), "local_scale": list(s),
        "rotation_order": {"raw": 0, "name": "XYZ"}, "rotation_active": False,
        "pre_rotation": [0, 0, 0], "post_rotation": [0, 0, 0],
        "rotation_pivot": [0, 0, 0], "rotation_offset": [0, 0, 0],
        "scaling_pivot": [0, 0, 0], "scaling_offset": [0, 0, 0],
        "geometric_translation": [0, 0, 0], "geometric_rotation": [0, 0, 0], "geometric_scaling": [1, 1, 1],
        "inherit_type": {"raw": 1, "name": "RSrs"},
        "local_matrix": world, "world_matrix": world,
    }
    base.update(overrides)
    return base


def mesh(mid, name="cubeMesh", sizes=None, cps=8, uv_sets=("map1",), normals=1, hash_="h", slots=None, degenerate=0, geometry=None):
    """Extracted-mesh dict as produced by extract_mesh, optionally with baked geometry arrays."""
    sizes = sizes or {4: 6}
    polys = sum(sizes.values())
    tris = sum((k - 2) * v for k, v in sizes.items() if k >= 3)
    layers = []
    if slots is not None:
        layers.append({"layer": 0, "mapping_mode": "ByPolygon" if len(slots) > 1 else "AllSame",
                       "slot_polygon_counts": {str(k): v for k, v in slots.items()}})
    return {
        "id": mid, "name": name, "control_point_count": cps, "polygon_count": polys, "triangle_count": tris,
        "polygon_size_counts": {str(k): v for k, v in sizes.items()},
        "degenerate_polygon_count": degenerate, "degenerate_polygon_examples": [],
        "geometry_hash": hash_, "normals": {"layer_count": normals, "mapping_mode": "ByPolygonVertex" if normals else None},
        "smoothing": {"layer_count": 0, "mapping_mode": None}, "uv_sets": list(uv_sets), "vertex_color_sets": [],
        "tangent_layer_count": 0, "binormal_layer_count": 0, "material_layers": layers, "deformer_count": 0,
        "local_bbox": {"min": [-1, -1, -1], "max": [1, 1, 1], "units": "scene_units"},
        "geometry": geometry,
    }


def box_geometry(size=2.0, normals=True):
    """Cube centered at the origin: 8 points, 6 quads, per-corner normals and UVs."""
    h = size / 2.0
    pts = [(-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h), (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    return {"points": pts, "face_vertex_counts": [4] * 6, "face_vertex_indices": [i for f in faces for i in f],
            "normals": [(0.0, 0.0, 1.0)] * 24 if normals else None,
            "uv_sets": [{"name": "map1", "values": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] * 6}],
            "vertex_colors": None, "material_polygon_slots": None}


def set_worlds(nodes):
    """Fill transform['world_matrix'] from local matrices (parents must come first)."""
    import fbx_ingest_audit as fa
    world = {}
    for n in nodes:
        loc = n["transform"]["local_matrix"]
        w = fa.mat_mul(loc, world[n["parent_id"]]) if n["parent_id"] is not None else loc
        n["transform"]["world_matrix"] = w
        world[n["id"]] = w
    return nodes


def node(nid, name, parent=None, mesh_id=None, materials=(), xf=None, props=(), type_=None):
    """Extracted-node dict (parent links, mesh, materials, transform, user properties)."""
    return {"id": nid, "name": name, "parent_id": parent, "mesh_id": mesh_id, "material_ids": list(materials),
            "transform": xf or transform(), "user_properties": list(props),
            "attribute_types": ["Mesh"] if mesh_id is not None else ([type_] if type_ else []),
            "type": "Mesh" if mesh_id is not None else (type_ or "Transform"),
            "visibility": True, "show": True, "world_bbox": None}


def finalize(nodes):
    """Fill path, depth and children_ids from parent links (parents must come first)."""
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        n["children_ids"] = [c["id"] for c in nodes if c["parent_id"] == n["id"]]
        p = by_id.get(n["parent_id"])
        n["depth"] = 0 if p is None else p["depth"] + 1
        n["path"] = f"{p['path'] if p else ''}/{n['name']}"
        if n["mesh_id"] is not None:
            n["world_bbox"] = {"min": [-1, -1, -1], "max": [1, 1, 1], "units": "scene_units"}
    return nodes


def scene_data(nodes, meshes, materials=None, textures=None, up=2, unit_cm=1.0, unit_label="cm", doc=None, classes=None):
    """Complete extracted-scene dict (as returned by extract_scene) built from nodes, meshes, materials and textures."""
    return {
        "document_info": doc or {"Original_ApplicationName": "Maya"},
        "global_settings": {
            "axis": {"up_vector_raw": up, "up_sign": 1, "front_vector_raw": 2, "front_sign": 1,
                     "coord_system_raw": 0, "matches_presets": []},
            "unit": {"scale_factor_cm": unit_cm, "multiplier": 1.0, "label": unit_label, "matches_presets": []},
            "original_unit": {"scale_factor_cm": unit_cm, "multiplier": 1.0, "label": unit_label, "matches_presets": []},
            "original_up_axis_raw": None,
        },
        "nodes": finalize(nodes),
        "meshes": {m["id"]: m for m in meshes},
        "materials": {m["id"]: m for m in (materials or [])},
        "textures": {t["id"]: t for t in (textures or [])},
        "object_class_counts": classes or {},
        "extraction_warnings": [],
    }


def material(mid, name, textures=(), slot="DiffuseColor", parameters=None):
    """Extracted-material dict with optional texture connections and parameters."""
    return {"id": mid, "name": name, "class": "FbxSurfacePhong", "shading_model": "Phong", "parameters": parameters or {},
            "texture_connections": [{"material_property": slot, "texture_id": t, "texture_class": "FbxFileTexture",
                                     "layer_parent_id": None} for t in textures],
            "user_properties": []}


def texture(tid, name, file_name, rel=None):
    """Extracted-texture dict with file name and optional relative path."""
    return {"id": tid, "name": name, "class": "FbxFileTexture", "file_name": file_name,
            "relative_file_name": rel, "uv_set": "map1"}
