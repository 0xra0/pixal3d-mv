# Direct3D-V3 Phase 10 on RDNA2

The 1536 path caches conditioning after key normalization, in the separate contiguous K/V layout consumed by Fable. This replaces the earlier projection cache for the stage and uses its existing byte budget. It also shares the rotary phase tensor across blocks with identical frequencies and fixed patch coordinates. The D96 HIP kernel applies the complex rotation with the contraction order measured for PyTorch ROCm and rounds back to BF16 before head normalization. Native BF16 RMSNorm runs with autocast disabled. The Phase 6 zero-context path composes with the prepared K/V cache.

## Operator measurements

On the captured 1536 shape, prepared K/V reduced complete cross-attention time from 141.83 to 139.77 ms with bit-identical output. The standalone rotary probe applied Q/K rotation in 0.733 ms against 3.466 ms for the original application with precomputed phases. The selected contraction order matched every sampled BF16 bit. The native head RMSNorm probe matched its widened reference and took 2.903 ms against 3.829 ms. [Prepared-cache probe](../.benchmarks/phase10/operator-probe.json) · [Rotary and RMSNorm probe](../.benchmarks/phase10/rotary-kernel.json) · [HIP build log](../.benchmarks/phase10/build.log)

The integrated native probe matched the cross-attention and both rotary outputs bit for bit. Across one warmed cross-attention and Q/K rotation call, the trace recorded 7 `aten::copy_` calls and 1.05 GB in positive GPU allocation events, down from 24 calls and 2.20 GB. Both traces show one Fable dispatch. The allocation totals measure traffic during the traced operations. [Integrated probe](../.benchmarks/phase10/native-operator-probe.json) · [Trace summary](../.benchmarks/phase10/attention-trace/summary.json) · [Phase 9 GPU trace](../.benchmarks/phase10/attention-trace/phase9.torch.json.gz) · [Phase 10 GPU trace](../.benchmarks/phase10/attention-trace/prepared_native.torch.json.gz)

## Paired 1536 replay

The paired replays used the same cached 1024 lantern mesh, RGBA image, seed 2026, HIP voxelizer and 15 BF16 steps on the RX 6800. The SDF archives and GLBs matched byte for byte. All four silhouette IoUs were 1.0, SDF RMSE and nonfinite counts were zero, and both 3,712,618-face meshes had identical topology. The candidate reused 238 prepared K/V pairs, shared one 9.18 MB rotary phase tensor across 570 calls, and ran 1,446 native head RMSNorm calls. It retained 963.12 MB of K/V tensors under the existing cache budget. [Paired quality JSON](../.benchmarks/phase10/paired-quality.json) · [Paired renders](../.benchmarks/phase10/paired-quality.png) · [Candidate timings](../.benchmarks/phase10/candidate/timings.json)

| Metric | Fresh Phase 9 control | Phase 10 |
| --- | ---: | ---: |
| Median steady step | 14.31 s | 14.13 s |
| 1536 stage | 233.80 s | 232.79 s |
| Whole replay process | 244.93 s | 247.67 s |
| Peak PyTorch allocated / reserved | 8.09 / 8.25 GB | 8.09 / 8.25 GB |
| Sampled peak device VRAM | 9.32 GB | 9.36 GB |

Median steady-step latency fell 1.2%. Stage wall time fell by 1.01 s and process wall time rose by 2.74 s. Each replay showed an isolated slow steady step with GPU-idle samples and zero sampled process reads, major faults and swap. The cause remains unresolved. `PA_D3DV3_1536_PREPARED_ATTENTION=1` enables the experimental path after building the D96 rotary library. [Control telemetry](../.benchmarks/phase10/control-telemetry.json) · [Candidate telemetry](../.benchmarks/phase10/candidate-telemetry.json)

The application suite passed 354 tests and 81 subtests, including cache budget and strided BF16 rotary checks. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`. [Application tests](../.benchmarks/phase10/regressions.log) · [torch-rdna2 tests](../.benchmarks/phase10/rdna2-compat.log) · [Results index](../.benchmarks/phase10/results-manifest.json)

## Reproduce the stage comparison

Run from the repository root with the checkpoint and fixture setup described in the [Phase 9 report](D3DV3_PHASE9.md). Choose fresh output directories.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase10
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1536_ZERO_CONTEXT=1 PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152
export PA_D3DV3_1536_SEPARATE_QKV=0 PA_D3DV3_1536_FUSED_TRUNK=1

"$py" dev/torch-rdna2/scripts/build_trunk_pointwise.py
"$py" dev/torch-rdna2/scripts/build_rotary_d96.py
for mode in 1 0; do
  PA_D3DV3_1536_PREPARED_ATTENTION="$mode" "$py" dev/d3dv3/bench_phase4.py \
    "$inputs/front.png" "$inputs/cached-1024-bf16.glb" "$results/repro-$mode" \
    --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1
done

"$py" dev/d3dv3/compare_phase4.py "$results/repro-0" "$results/repro-1" \
  "$inputs/front.png" "$results/repro-quality.json"
```
