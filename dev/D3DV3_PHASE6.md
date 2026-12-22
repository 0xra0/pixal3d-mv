# Direct3D-V3 Phase 6 on RDNA2

The Phase 5 1536 trace on the 60-CU RX 6800 measured 7.65 s of cross-attention and 7.25 s of windowed self-attention over two steps. Each conditional and unconditional denoiser pass made 17 cross-attention calls over 23,904 queries and 9,221 context tokens, with 16 BF16 heads of width 96. Cross-attention took approximately 113 ms per conditional call and 112 ms per unconditional call. [Phase 5 GPU trace](../.benchmarks/phase5/cached-1536/stage-1536.torch.json.gz)

The 1536 scheduler creates an immutable zero tensor for unconditional guidance. The block's bias-free value projection therefore produces zeros. For finite inputs, the resulting cross-attention contribution is the output projection's rounded bias, broadcast over the geometry tokens. The runner first calls the original backend and verifies that the output is finite and constant across every row. Later calls can reuse one row for that block and context. Nonfinite inputs, nonzero conditioning and blocks with a value bias run through the existing implementation. The stage also excludes known zero contexts from the Phase 5 K/V cache, because only the representative output row is needed after the first call.

`PA_D3DV3_1536_ZERO_CONTEXT=1` enables the path for the Direct3D-V3 1536 stage. It uses the original two denoiser passes per step, CFG interpolation, timestep schedule, noise draws and BF16 rounding boundaries. Conditional cross-attention and windowed self-attention use the existing Fable kernels. The setting is opt-in because the paired geometry validation covers one asset on the local RX 6800.

## Measured results

All runs used the same cached 1024 geometry, RGBA reference, seed 2026, HIP voxelization and 15 BF16 steps at 1536. Both Phase 6 SDF archives and GLBs matched the Phase 5 control byte for byte. Each Phase 6 run verified all 17 blocks and reused 238 unconditional cross-attention outputs. [Phase 5 control](../.benchmarks/phase5/cached-1536-repeat/timings.json) · [Initial Phase 6 run](../.benchmarks/phase6/zero-context/timings.json) · [Final Phase 6 run](../.benchmarks/phase6/zero-context-bounded/timings.json)

| Metric | Phase 5 control | Phase 6 initial | Phase 6 final |
| --- | ---: | ---: | ---: |
| Median steady step | 17.70 s | 15.40 s | 15.31 s |
| 1536 stage | 279.10 s | 260.87 s | 246.49 s |
| Whole replay process | 292.56 s | 273.39 s | 257.33 s |
| Retained K/V cache | 1.93 GB | 1.93 GB | 0.96 GB |
| Peak PyTorch allocated / reserved | 8.09 / 8.25 GB | 8.09 / 8.25 GB | 8.09 / 8.25 GB |
| Sampled peak whole-device VRAM | 8.90 GB | 9.38 GB | 9.42 GB |

The final path cut median steady step time by 13.5% and stage wall time by 11.7%. The run-to-run gap in stage wall time also includes differences in loading and initialization. Peak PyTorch memory is measured independently from the number of bytes retained in the conditioning cache. Paired SDF RMSE was zero with zero NaN or Inf values. All four silhouette IoUs were 1.0, and both exports had 3,712,618 faces with identical topology. [Paired metrics](../.benchmarks/phase6/paired-quality.json) · [Paired renders](../.benchmarks/phase6/paired-quality.png)

At the captured 1536 operand dimensions, complete packed Fable execution took 113.86 ms per call and dense Fable took 114.45 ms with identical output. Fused PyTorch flash and memory-efficient SDPA reported no available kernel for `gfx1030` in the installed build. [Backend probe JSON](../.benchmarks/phase6/probe-cross-production-shapes.json) · [Probe script](../.benchmarks/phase6/probe_cross_production_shapes.py)

The complete application suite passed 348 tests and 81 subtests. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`, the compiler compatibility setting recorded in Phase 5. [Application tests](../.benchmarks/phase6/regressions.log) · [torch-rdna2 tests](../.benchmarks/phase6/rdna2-compat.log) · [Results index](../.benchmarks/phase6/results-manifest.json)

## Reproduce the stage comparison

Run from the repository root with the Direct3D-V3 and DINO checkpoint snapshots staged as described in the [Phase 5 report](D3DV3_PHASE5.md). Choose fresh benchmark directories for each run.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase6
export PYTHONPATH="$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048

for mode in 0 1; do
  PA_D3DV3_1536_ZERO_CONTEXT="$mode" "$py" dev/d3dv3/bench_phase4.py \
    "$inputs/front.png" "$inputs/cached-1024-bf16.glb" "$results/repro-$mode" \
    --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1
done

"$py" dev/d3dv3/compare_phase4.py "$results/repro-0" "$results/repro-1" \
  "$inputs/front.png" "$results/repro-quality.json"
```
