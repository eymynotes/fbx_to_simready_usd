# FBX to USD Asset Pipeline

Turns FBX files (from Blender) into USD assets for Isaac Sim: geometry, materials, physics and semantic labels.

```
FBX  -->  convert  -->  edit asset_config.json  -->  build (physics + semantics + validation)
```

## Requirements
- Windows, Python 3.10 (`py -3.10`)
- Autodesk FBX Python SDK (for `convert`)
- `py -3.10 -m pip install usd-core` (USD with physics and semantics schemas)

Keep all scripts in one folder.

## Scripts
| Script | Purpose |
|---|---|
| `convert_fbx.py` | **Main entry.** `convert` and `build` commands |
| `fbx_to_usd.py` | FBX to USD converter (called by `convert`) |
| `fbx_ingest_audit.py` | FBX audit used by the converter |
| `physics_setup.py` | Colliders, rigid body, mass, physics materials |
| `semantic_setup.py` | Class label |
| `asset_validation.py` | Read-only check of the finished asset |
| `asset_config.py` | Shared reading and writing of `asset_config.json` |

`physics_setup.py`, `semantic_setup.py` and `asset_validation.py` can also be run alone (see Running one stage).

## Quick start
```powershell
py -3.10 convert_fbx.py convert .\fbx_in .\usd_out
# edit usd_out\<asset>\analysis\asset_config.json, then set "reviewed": true
py -3.10 convert_fbx.py build .\usd_out --class-list class_list.json
```

- `convert`: converts every `.fbx` in the folder (add `--recursive` for subfolders) and creates the config. Other options go to `fbx_to_usd.py`: `--asset-name` (single file), `--map-texture SLOT=INPUT`, `--no-default-texture-map`, `--no-instancing`, `--no-recenter`, `--force`, `--dry-run`, `--audit-report`, `--print-hierarchy`.
- `build`: accepts the output folder, one asset folder, or `.usda` files. It stops without writing anything if `reviewed` is not `true`.
- `--class-list`: optional JSON list of allowed class labels, for example `["cup", "table", "pingpong_racket"]`. `--strict` treats warnings as failures.

## Preparing the FBX in Blender
| Item | Rule |
|---|---|
| File name | `red_cup.fbx`. It becomes the asset name in lowercase `snake_case` and must match the folder, `.usda` and root prim |
| Render meshes | any descriptive name (`cup`, `handle_wood`) |
| Collision meshes | one per part, named `<part>_col` (`cup_col`) |
| Purpose | custom property `usdPurpose` on the object: `proxy` for collision, `render` for render groups. `default` or unset means inherit |
| Export | tick **Custom Properties** in the FBX export, or `usdPurpose` is lost |
| Export | set Apply Scaling to **FBX Units Scale** in the FBX export so scale is set to (1,1,1) |
| Cameras, lights | deleted together with everything parented under them |
| Roughness / metallic maps | plug the roughness image into **Specular IOR Level** and the metallic image into **Metallic** in Blender. The converter maps them automatically (`SpecularFactor` to roughness, `ReflectionFactor` to metallic, red channel) and lists them in its summary, for example `RedCup: roughness map from SpecularFactor, metallic map from ReflectionFactor`. Use `--no-default-texture-map` to turn this off, or `--map-texture SLOT=INPUT` to change it |

## What the converter does
- Z-up, 1 unit = 1 m, asset moved so the bottom center of its render bounds sits at the origin.
- Layout: `/<asset>/geo/render` (render), `/geo/proxy` (top-level proxy groups), `/geo/prototypes` (instances), `/mtl` (materials). `render` and `proxy` scopes carry those purposes.
- Shared meshes become instances. Proxy and guide geometry is ignored for bounds.
- Materials are UsdPreviewSurface, with diffuse, emissive and normal textures copied.
- Every mesh gets a local-space `extent`.
- The FBX filename, SHA-256 and version are stored in the main file. No local paths are stored.

## Output per asset
```
usd_out\<asset>\
  <asset>.usda        main file (sublayers physics and semantics)
  geometry.usda       payload
  material.usda       materials
  textures\
  physics.usda        written by build
  semantics.usda      written by build
  analysis\
    asset_analysis.json   mesh analysis
    asset_config.json     your settings
```
A folder batch also writes `usd_out\conversion_batch_summary.json`.

## asset_config.json
| Field | Meaning |
|---|---|
| `reviewed` | set `true` once you have checked the asset (one flag for the whole file) |
| `physics.rigid_bodies[].type` | `dynamic`, `kinematic` or `static` (fixed objects such as tables) |
| `mass_kg` | above 0, required for `dynamic` |
| `physics_materials` | `static_friction`, `dynamic_friction` (0 or more), `restitution` (0 to 1) |
| `colliders[].approximation` | `convexHull`, `convexDecomposition` (hollow shapes), `boundingCube`, `boundingSphere`, `meshSimplification`, `none` (last two not for dynamic) |
| `semantics.class` | the object category, lowercase, for example `cup` (not `red_cup`) |

Colliders are suggested from meshes with `proxy` purpose or a `*_col` name. If there are none, all meshes are listed with `enabled: false`. Center of mass and inertia stay `null` to be computed by the simulator.

## Physics details
**Where each setting goes**
| Authored on | What |
|---|---|
| Collision meshes (`*_col`) | `CollisionAPI`, `MeshCollisionAPI` (approximation), physics material binding |
| Asset root | `RigidBodyAPI` and `MassAPI` (`dynamic` or `kinematic` only; `static` gets colliders and no body) |
| `/<asset>/physics_materials/` | friction and restitution materials |

Render meshes get no physics. A physics material applies to the whole collision mesh, so split the mesh in Blender (for example `blade_col`, `handle_col`) if parts need different friction.

**Approximation choice**
| Approximation | Use for |
|---|---|
| `convexHull` | simple outward shapes |
| `convexDecomposition` | hollow or curved shapes (cup, chair); `convex: false` in `asset_analysis.json` means the mesh has a hollow or dent |
| `boundingCube`, `boundingSphere` | box-like or ball-like objects, fastest |
| `meshSimplification`, `none` | triangle meshes; not for `dynamic` bodies |

**Build rules** (checked before anything is written): `reviewed` is `true`, dynamic bodies have `mass_kg` above 0, every enabled collider sits under a rigid body, approximations are valid, materials have numeric values, and `type` is one of the three allowed values.

`physics.usda` is regenerated from the config on every `build`. `geometry.usda` and `material.usda` are never modified. `build` adds `physics.usda` and `semantics.usda` as sublayers of the main file.

## Running one stage
```powershell
py -3.10 physics_setup.py  analyze|config|build|validate <asset.usda | folder> ...   # config: --reset
py -3.10 semantic_setup.py config|build|validate         <asset.usda | folder> ...
py -3.10 asset_validation.py <asset.usda | folder> ... [--class-list class_list.json] [--strict]
```
A folder means `<folder>\<folder>.usda`, or every `<folder>\<asset>\<asset>.usda`. `validate` in the setup scripts checks the composed asset against the config; `convert_fbx.py build` skips it because `asset_validation.py` runs instead.

## Validation (asset_validation.py)
Run automatically at the end of `build`. It prints PASS, WARN or FAIL and writes no files.

| Check | Looks at |
|---|---|
| `default_prim_kind` | defaultPrim exists, kind `component` |
| `units` | 1 m per unit, up axis authored |
| `naming` | asset name matches file and folder; `*_col` meshes are proxy; default names such as `Cube` warn |
| `files` | layers and textures resolve, no local paths |
| `geometry_extents` | every mesh has a valid extent |
| `purposes` | render geometry exists |
| `materials` | every render mesh has a material |
| `physics_collision` | colliders, mass, physics materials, no triangle mesh on a dynamic body |
| `semantics` | one valid class label (and in the class list, if given) |

## Re-running
- Reconverting overwrites the main `.usda`, so run `build` again afterwards.
- `config` keeps your values. New colliders are added and `reviewed` is reset to `false`. `--reset` replaces your edits.
- Configs from older versions (`physics_config.json`, `semantics_config.json`, or `asset_config.json` in the asset folder) are read automatically.

## Viewing in Houdini
Open the `.usda` with a Reference LOP. The viewport hides `render` purpose by default, so enable the Render purpose in the display options (`D` over the viewport). Check physics and semantic attributes in Scene Graph Details.

## Limits
- One rigid body per asset by default, no joints.
- Not tested in Isaac Sim yet. Do a drop test (it falls, collides, comes to rest).
- Physics values are your estimates. The tools do not check that they are realistic, and `validate` does not compare friction or restitution values (run `build` again after changing them).

## Tests
```powershell
py -3.10 -m pytest
```
