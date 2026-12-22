# Ashwatch Arsenal II

An original cuirass and sword for The Witcher 3 Remastered modding. The cuirass has a ridged breastplate, layered asymmetric shoulder plates, a V-cut gorget, a sculpted ash-and-sun crest, and hinged tassets over an oxblood skirt. The sword has a pierced bronze guard, a dark fuller, and a cross-stitched grip. The renders show the exported meshes and their PBR atlases. [Front render](preview.webp) · [Back render](preview-back.webp)

| Model | Blender | Workbench GLB | REDkit FBX | TextureCraft |
| --- | --- | --- | --- | --- |
| Cuirass | [Editable model](ashwatch_cuirass/ashwatch_cuirass.blend) | [Two LODs](ashwatch_cuirass/ashwatch_cuirass.glb) | [LOD0](ashwatch_cuirass/ashwatch_cuirass_LOD0.fbx) · [LOD1](ashwatch_cuirass/ashwatch_cuirass_LOD1.fbx) | [Baked project](ashwatch_cuirass/ashwatch_cuirass.tcraft) |
| Sword | [Editable model](ashwatch_sword/ashwatch_sword.blend) | [Two LODs](ashwatch_sword/ashwatch_sword.glb) | [LOD0](ashwatch_sword/ashwatch_sword_LOD0.fbx) · [LOD1](ashwatch_sword/ashwatch_sword_LOD1.fbx) | [Baked project](ashwatch_sword/ashwatch_sword.tcraft) |

## Local authoring workflow

Ideogram 4.6 in ComfyUI produced both design references on the RX 6800 at 1024 × 1024 with the 48-step quality schedule. The Q8 graph ran out of memory. The successful runs used the Q4_K_S checkpoint with FP16 diffusion compute. The armor reference informed the sharper plate shapes, ornamental linework and side hardware. [Armor reference](reference/cuirass-front.png) · [Sword reference](reference/sword-front.png)

VectorCraft rasterized the original crest design. SculptForge made a 204,800-triangle relief master and Blender adapted its raised details to the breastplate. MaterialCraft converted height data into tangent-space OpenGL normal maps for the 2K PBR atlases. TextureCraft baked ambient occlusion and curvature into editable LOD0 projects. PhotoCraft composed the render previews on neutral backgrounds. [Crest source](source/ash-sigil.svg) · [SculptForge master](source/ash-sigil.sfproj) · [MaterialCraft graph](materials/ashwatch-surface.sbs)

## REDkit handoff

The cuirass is weighted to the installed male base-body bind rig in character space. The sword is rigid, with its blade along +Z and its pivot in the grip. Both carry base color, metallic-roughness, normal and height source maps. The Workbench material includes diffuse, normal and roughness. Use the separate atlases when authoring native metallic response.

The new native resources have their own depot paths. [Workbench project](<workbench_project/Ashwatch Arsenal II 501c.w3bench>) · [Native cook log](build-logs/workbench-cook.log)

```text
items\ashwatch_v2_501c\ashwatch_cuirass.w2mesh
items\ashwatch_v2_501c\ashwatch_sword.w2mesh
```

Equippable item definitions, the scabbard, and in-game fit and combat checks remain pending.

## Verification

The cuirass has 39,950 LOD0 triangles and 24,350 LOD1 triangles. The sword has 5,820 and 4,268. Blender verified manifold render meshes, normalized skin weights, and matching FBX bounds and triangle counts. Rotating each armor bicep by 25° moved the corresponding shoulder. Both GLBs passed Khronos validation with zero errors or warnings. Workbench reopened the two native meshes and verified eight bundle entries and four streamed textures. [Geometry checks](build-logs/geometry.json) · [FBX verification](build-logs/fbx-roundtrip.json) · [GLB validation](build-logs/gltf-validation.json)
