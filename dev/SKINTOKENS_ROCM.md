# SkinTokens on the ROCm rig (gfx1030 / RX 6800)

## What it is

[SkinTokens](https://github.com/VAST-AI-Research/SkinTokens) (TokenRig, arXiv 2602.04805) is a
Qwen3-0.6B autoregressive model that emits a skeleton hierarchy and discrete skinning weights
(FSQ-CVAE "SkinTokens") as one token sequence. [Aero-Ex's ComfyUI-SkinTokens](https://github.com/Aero-Ex/ComfyUI-SkinTokens)
is a dependency-free port: it reimplements the model with `comfy.ops`, `comfy.text_encoders.llama`
and ComfyUI's attention, so no flash-attn/transformers/diffusers/Blender install is needed and the
checkpoint runs through ComfyUI's normal ROCm dtype/quantization selection.

## Setup (once)

```bash
$P ./setup_skintokens.sh      # clones custom_nodes/ComfyUI-SkinTokens, downloads bf16 checkpoint
# restart ComfyUI
```

`setup_skintokens.sh` is idempotent and uses a resumable `curl -C -`. Checkpoint target:
`/mnt/ssd/ComfyUI/models/checkpoints/skintokens_bf16.safetensors` (1.09 GB). Set
`SKINTOKENS_QUANT=int8` to fetch `skintokens_int8_convrot.safetensors` (0.70 GB) instead and pass
`--checkpoint=skintokens_int8_convrot.safetensors` when rigging. The original upstream weights
(`VAST-AI/SkinTokens` `grpo_1400.ckpt`) are not used directly — the node pack expects the converted
single-file format published at `Aero-Ex/ComfyUI-SkinToken`.

## Graph

`workflows/skintokens_rig.json` (API format):

```
1 Load3D(model_file=3d/pa_<name>_skintokens_in.glb) --model_3d(out 6)--+
2 SkinTokensModelLoader(skintokens_bf16.safetensors) --model-------------+--> 3 SkinTokensGenerator --> 4 SaveGLB(3d/skintokens_<name>)
```

`Load3D` consumes a mesh staged in `input/3d/`, the same mechanism `hi3d_chain.json` uses. The
`image`/`width`/`height` inputs satisfy Load3D's schema; a 64×64 blank image is enough because the
rig path only uses the `model_3d` output. `SaveGLB` writes to `output/3d/skintokens_<name>_*.glb`;
`pa.py` copies the newest match to `output/SkinTokens/<name>.glb`.

## CLI

```
pa.py skintokens <name> <mesh.glb> [--seed N] [--num-beams N] [--top-k N] [--top-p F]
    [--temperature F] [--repetition-penalty F] [--use-skeleton] [--bones NAME]
    [--postprocess] [--style NAME] [--checkpoint NAME]
```

Defaults are upstream's: `seed=0`, `num_beams=10`, `top_k=5`, `top_p=0.95`, `temperature=1.0`,
`repetition_penalty=2.0`, `bone_names=articulated`, `postprocess=false`,
`skeleton_style=articulation`. `--bones` accepts `articulated`, `mixamo`, `ue5`, `vroid`;
`--style` accepts `articulation`, `vroid`, `rignet`. `--use-skeleton` requires an already-skinned
glTF input and only replaces its skin weights (bone count is preserved). Input formats accepted by
the node: GLB, GLTF, OBJ, STL; FBX and Draco-compressed glTF are not supported. The CLI looks for a
mesh extension anywhere after `<name>` so `pa.py skintokens hero path/to/hero.glb --seed=7` works.

## Notes / limitations

- The model is trained on **characters** (articulated humanoids, anime avatars, game assets). It
  is not a rigger for arbitrary hard-surface props.
- `num_beams=1` samples a single sequence — much faster, less robust. Try a different `--seed` if a
  skeleton comes out malformed.
- Already-skinned meshes are read at bind pose; a mesh stored posed is baked to that pose.
- `mixamo`/`vroid` naming stores the rest pose with no joint rotation. Check the bone hierarchy
  and rest pose before applying a clip. Names alone do not guarantee compatibility.
  `ue5` adds a `root` bone. SkinTokens generates no animation keyframes.
- The node runs under `comfy.model_management` controls, so ComfyUI's `--cache-none` (launch
  script default) prevents the rig model from resident-blocking later stages.
- Generation is stochastic; outputs are not bit-reproducible across ComfyUI/PyTorch versions even
  with the same seed.

## ComfyUI 0.38 compatibility patch

The upstream node pack (`c02e935`) calls `Llama2_.forward(..., freqs_cis=...)`, a keyword ComfyUI
0.38 removed in favor of internally computed RoPE from `position_ids`. Without the patch the live
run fails with `TypeError: Llama2_.forward() got an unexpected keyword argument 'freqs_cis'`.
`dev/skintokens_comfy038.patch` adapts `skintokens/model.py`: the instance's `compute_freqs_cis`
returns the pack's precomputed bf16-rounded RoPE table (the `rope_matrix(tensor)` identity path),
and calls pass absolute `position_ids` so prefill/decode slices stay aligned. Numerics are
unchanged — the same table the upstream generated is fed to attention. `setup_skintokens.sh`
applies the patch on a fresh clone and skips it when already present (`grep _generate_impl`).

## Verified on the rig (gfx1030)

- RED first: 8 tests failed for exactly the missing workflow/handler/CLI; after implementation
  8/8 pass. Full suite: 129 tests, only the 7 pre-existing failures (hi3d/parts/view_runtime).
- `pa.py check` reports `ok checkpoints/skintokens_bf16.safetensors` and
  `ok workflow skintokens_rig.json`; `workflow_drift` against `/object_info` is clean.
- Live run: `pa.py skintokens giraffe /tmp/giraffe_test.glb --seed=7 --bones=mixamo --num-beams=10`
  (the upstream `examples/giraffe.glb`) succeeded in **80 s** with no HIP/MIOPEN faults.
  Output `output/SkinTokens/giraffe.glb`: valid glTF 2.0, 1 skin with 98 joints, Mixamo bone
  names (`Hips`, `Spine`, `RightArm`, `RightHandThumb1`, …), 100 nodes, and the source mesh's
  3 materials + 2 textures preserved. Queue idle after the run; no leaked processes.
- The compatibility patch above was required and is verified working; no other ROCm-specific
  changes were needed.
