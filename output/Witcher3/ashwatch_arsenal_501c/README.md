# Ashwatch Arsenal

Two original equipment models for The Witcher 3 Remastered modding. The cuirass combines blackened steel, bronze edging, indigo cloth, and an embossed ash sprig. The sword carries the same insignia and uses a swept bronze guard with a leather grip. [Rendered preview](preview.png)

| Equipment | LOD0 triangles | LOD1 triangles | Size in metres, W × D × H | Source |
| --- | ---: | ---: | --- | --- |
| Ashwatch cuirass | 11,088 | 7,160 | 0.635 × 0.347 × 0.551 | [Blender](ashwatch_cuirass/ashwatch_cuirass.blend) · [LOD0 FBX](ashwatch_cuirass/ashwatch_cuirass_LOD0.fbx) · [LOD1 FBX](ashwatch_cuirass/ashwatch_cuirass_LOD1.fbx) |
| Ashwatch sword | 3,304 | 2,168 | 0.266 × 0.056 × 1.167 | [Blender](ashwatch_sword/ashwatch_sword.blend) · [LOD0 FBX](ashwatch_sword/ashwatch_sword_LOD0.fbx) · [LOD1 FBX](ashwatch_sword/ashwatch_sword_LOD1.fbx) |

Each folder has one two-LOD GLB for Workbench and 1,024-pixel base-color, metallic-roughness, and normal atlases. Blender opens with LOD0 visible. The cuirass is weighted to the installed game's male base-body bind rig in character space. The sword is rigid, with its origin at the grip and blade along +Z. Check the sword's local rotation against the hand and scabbard sockets when creating the item template.

## Native assets

Open the Workbench project to inspect the cooked meshes, render buffers, and editable textures. The build folder contains the bundles, metadata store, and texture cache. Workbench's standard material carries diffuse, normal, and packed roughness. The separate PBR atlases retain metalness for native material authoring. [Workbench project](<workbench_project/Ashwatch Arsenal 501c.w3bench>) · [Cook log](build-logs/workbench-cook.log)

```text
items\ashwatch_501c\ashwatch_cuirass.w2mesh
items\ashwatch_501c\ashwatch_sword.w2mesh
```

For the armor appearance, bind the cuirass mesh component to the existing body skeleton. For the sword item, attach the rigid mesh to the weapon entity and check the hand and stowed transforms. This pack currently contains the meshes and textures. The equippable item definitions, appearances, scabbard, and in-game outfit and combat checks remain pending.

## Verification

Blender checked all four render meshes for manifold edges and nondegenerate faces. Both GLBs passed Khronos validation. All four FBXs reopened with matching bounds and triangle counts. A 25° rotation of each bicep in both armor FBXs moved the matching side only. Workbench reopened both native LODs for each asset and verified eight bundle entries and four streamed textures. The cuirass native inverse binds matched the base-body rig within a maximum error of 0.000001 across the four test points per bone. [Geometry](build-logs/geometry.json) · [GLB validation](build-logs/gltf-validation.json) · [FBX round trips](build-logs/fbx-roundtrip.json)

The Blender source script takes the asset output folder and a TSV of base-body bind transforms. Generate that TSV by building the rig reader against W3ModWorkbench and passing it the official `startup.bundle` and the entry index for `characters\base_entities\man_base\man_base.w2rig` (45 on the detected build). The Workbench cooker takes the same bundle and index after the asset output folder. Use a fresh output folder when rebuilding the Workbench project. [Blender source script](source/create_arsenal.py) · [Rig reader](source/read_body_rig.rs) · [Workbench cooker](source/cook_workbench.rs)
