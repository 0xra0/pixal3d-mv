# Field Alchemy

Three original static props for The Witcher 3 Remastered 5.01c. The chest, still and jar were modeled in Blender with ground-level pivots and metre units. The preview shows the baked LOD0 meshes. [Preview](preview.png)

| Prop | Dimensions in metres, W × D × H | LOD0 triangles | LOD1 triangles | REDkit handoff |
| --- | ---: | ---: | ---: | --- |
| Iron-banded field chest | 0.818 × 0.492 × 0.475 | 3,940 | 1,830 | [Import notes](field_chest/redengine/IMPORT.md) |
| Copper alembic with stoneware receiver | 0.617 × 0.358 × 0.638 | 5,232 | 2,490 | [Import notes](copper_alembic/redengine/IMPORT.md) |
| Glazed remedy jar with hemp tie and wax seal | 0.246 × 0.259 × 0.380 | 4,058 | 1,930 | [Import notes](remedy_jar/redengine/IMPORT.md) |

## W3ModWorkbench project

The editable project contains the `.w2mesh`, numbered render buffer and four editable TGA pictures for each prop. Workbench cooked the combined GLBs with two LODs and reopened all three meshes. The stock cooker put the second LOD at 10 metres. Its build produced 18 bundled resources and 12 texture cache entries. [Open project](<workbench_project/Field Alchemy 501c.w3bench>) · [Build output](workbench_project/build/) · [Cook log](build-logs/workbench-cook.log)

The mesh depot paths are

```text
environment\decorations\field_alchemy_501c\field_chest.w2mesh
environment\decorations\field_alchemy_501c\copper_alembic.w2mesh
environment\decorations\field_alchemy_501c\remedy_jar.w2mesh
```

The built materials use Workbench’s standard shader with diffuse and normal data and roughness packed by the importer. The separate bake sets include metalness and ambient occlusion for native material authoring in REDkit. The asset folders also contain convex collision reference meshes for native physics authoring. World placement, native collision and an in-game check on 5.01c remain pending.

## Validation

All six render LODs passed the mesh checks with zero open boundaries, degenerate faces or UV overlaps. Twelve GLBs passed Khronos validation with zero errors and warnings. The six FBX render meshes reopened in Blender with the same triangle counts and bounds as their GLBs. [GLB validation](build-logs/gltf-validation.json) · [FBX round trips](build-logs/fbx-roundtrip.json)

Quen and WitcherNativeBridge reached gameplay on the installed DX12 executable, version **5.0.0.1090142** (Steam build **26238013**). The initial probe ran but all 15 `LoadResource` calls failed. The test ended with zero saves created, changed, deleted or tainted, and the temporary mod was removed.

The corrected probe loaded all three meshes, each with two material slots, and all twelve textures on the same executable. The vanilla entity and installed mod texture controls loaded with single backslashes. The doubled-backslash variants of the vanilla entity path and the chest path both failed. The successful retry used the same Workbench files and temporary mount. Quen closed the game and cleared the session journal. The temporary mod was removed and the quicksave was unchanged. [Live resource-load report](build-logs/live-resource-loads.json)

Both the Field Alchemy build and the installed control mod used version 7 metadata. All 18 Field Alchemy bundle entries had in-range payload offsets and matching paths in `metadata.store`.

Each asset folder includes two FBXs, two PBR GLBs, baked texture maps, a collision reference, an editable Blender file and an offline review. The `source` folder contains the original Blender meshes and the scripts used to model, assemble and cook the set. The Workbench cooker ran against an existing local Rust build and wrote to the project bundled here.
