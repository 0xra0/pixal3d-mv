# Direct3D-V3 Phase 9 on RDNA2

The 1536 GPU trace recorded 272 `aten::cat` calls whose sole input was a 23,904 by 1,536 tensor over two denoising steps. The denoiser sampler supplies one layout covering every geometry token. The Phase 9 path applies the original trunk submodules directly to that layout. It uses native BF16 LayerNorm with FP32 accumulation and two HIP pointwise fusions for the adaptive affine and gated residual expressions. The pointwise kernels preserve the original BF16 roundings of the scale adjustment, multiplication and addition. Other layouts use the upstream block forward. [1536 source trace](../.benchmarks/phase7/trace/torch.json.gz)

## Operator measurements

The comparisons used the RX 6800 and the 23,904-token, 1,536-channel trunk shape. The LayerNorm probes used the checkpoint's first-block weights. The pointwise probes matched the reference BF16 bits, and the LayerNorm probes matched its BF16 values.

| Operator | Original | Single layout with eager PyTorch | Selected |
| --- | ---: | ---: | ---: |
| Adaptive affine | 0.982 ms | 0.744 ms | 0.383 ms |
| Gated residual | 1.157 ms | 0.888 ms | 0.522 ms |
| First LayerNorm | 1.681 ms | — | 0.395 ms |

The offline FP32 rocBLAS probe measured 44.06 ms for the first widened MLP projection at the default solution. The tuner was stopped after about three minutes of searching that shape, with no completed tuned result. The candidate keeps the established widened projection path. [Pointwise timings](../.benchmarks/phase9/pointwise.json) · [LayerNorm timings](../.benchmarks/phase9/norm.json) · [Tuning log](../.benchmarks/phase9/widened-tunable.log) · [HIP build log](../.benchmarks/phase9/build.log)

A complete checkpoint trunk block with the replay's coordinates took 406.53 ms in the original path, 399.78 ms with fusion and 406.86 ms in the original repeat. The fused output matched bit for bit. Peak extra allocation fell from 1.58 GB to 1.36 GB. The two operator traces show four fewer concatenations and 12 fewer copy calls, with four fused pointwise launches. [Block probe](../.benchmarks/phase9/trunk-block.json) · [Trace summary](../.benchmarks/phase9/trunk-trace/summary.json)

## Paired 1536 replay

The two untraced replays used the same cached 1024 geometry, RGBA image, seed 2026, HIP voxelizer and 15 BF16 steps on the RX 6800. The fused path ran in all 510 trunk blocks. Both runs produced byte-identical SDF archives and GLBs. SDF error and nonfinite counts were zero, all four silhouette IoUs were 1.0, and the 3,712,618-face meshes had identical topology. [Paired quality JSON](../.benchmarks/phase9/paired-quality.json) · [Paired renders](../.benchmarks/phase9/paired-quality.png)

| Metric | Fresh packed control | Fused trunk |
| --- | ---: | ---: |
| Median steady step | 14.59 s | 14.34 s |
| 1536 stage | 244.72 s | 236.55 s |
| Whole replay process | 258.38 s | 251.34 s |
| Peak PyTorch allocated / reserved | 8.09 / 8.25 GB | 8.09 / 8.25 GB |
| Sampled peak device VRAM | 9.29 GB | 9.29 GB |

Median steady-step time fell 1.7%. Stage wall time fell 3.3% in the matched pair, which included two slow steady steps in the control and one in the candidate. The candidate's slow step took 19.69 s on the wall clock and in the HIP stream event interval. Five of its twenty telemetry samples showed GPU utilization at or below 5%. The three slow steps together showed zero sampled process reads, major faults and process swap. The main thread's sampled run-queue wait increased by 0.24 s in the candidate outlier and by 0.79 s and 1.02 s in the two control outliers. The underlying interruptions remain unresolved. [Control telemetry](../.benchmarks/phase9/control-telemetry.json) · [Candidate telemetry](../.benchmarks/phase9/candidate-telemetry.json) · [Phase 8 telemetry reanalysis](../.benchmarks/phase9/historical-phase8-telemetry.json)

`PA_D3DV3_1536_FUSED_TRUNK=1` enables the experimental path for the tested hardware and dtype. The default uses the upstream block forward.

The application suite passed 352 tests and 81 subtests, including a gfx1030 rounding check for native LayerNorm and both fused pointwise operations. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`. [Application suite](../.benchmarks/phase9/regressions.log) · [torch-rdna2 suite](../.benchmarks/phase9/rdna2-compat.log) · [Results index](../.benchmarks/phase9/results-manifest.json)

## Reproduce the paired replay

Run from the repository root with the checkpoint and fixture setup from the [Phase 7 report](D3DV3_PHASE7.md). Use fresh output directories.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase9
export PYTHONPATH="$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1536_ZERO_CONTEXT=1 PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152
export PA_D3DV3_1536_SEPARATE_QKV=0

"$py" dev/torch-rdna2/scripts/build_trunk_pointwise.py
for mode in 1 0; do
  PA_D3DV3_1536_FUSED_TRUNK="$mode" "$py" dev/d3dv3/bench_phase4.py \
    "$inputs/front.png" "$inputs/cached-1024-bf16.glb" "$results/repro-$mode" \
    --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1
done

"$py" dev/d3dv3/compare_phase4.py "$results/repro-0" "$results/repro-1" \
  "$inputs/front.png" "$results/repro-quality.json"
```
