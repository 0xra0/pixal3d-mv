# Direct3D-V3 Phase 8 on RDNA2

Phase 8 reduces the data movement around 1536 D96 windowed self-attention. The original path concatenates Q, K and V before RoPE, stacks them again, gathers each packed head group and then splits it into contiguous inputs for Fable. The new path keeps the projected tensors separate and gathers each head group directly into the layout accepted by Fable's separate Q/K/V API. It reuses sequence offsets while the window lengths are fixed and restores the original token order through the same inverse permutation. The trunk and decoder use their original projections, RoPE, normalization and output projection.

At the production operand sizes, a fused widened GEMM took 31.74 ms versus 34.15 ms for the three projections and concatenation. The fusion changed 23,953 BF16 values in the operator probe. For D96 Fable, the 128-row query tile remained fastest across the recorded cross-attention, regular-window and shifted-window shapes. The integrated path uses the installed Fable implementation. [Projection probe](../.benchmarks/phase8/qkv.json) · [D96 tile probe](../.benchmarks/phase8/attention-tiles.json)

Using the real 1536 checkpoint block and the lantern's 23,904 patch coordinates, median complete attention time fell from 159.09 to 153.07 ms. The output matched exactly and peak extra PyTorch allocation went from 1.04 GB to 0.67 GB. A second packed measurement was 159.20 ms. [Block probe](../.benchmarks/phase8/window-layout-gather.json) · [Probe source](../.benchmarks/phase8/probe_window_layout.py)

Both block traces dispatched two Fable kernels. Positive GPU allocator events totaled 4.32 GB on the packed path and 3.44 GB with separate gathers. `aten::contiguous` calls went from eight to zero and `aten::copy_` calls went from 36 to 24. These are per-block logical allocation totals, measured separately from peak live allocation. [Packed GPU trace](../.benchmarks/phase8/layout-trace/packed.torch.json.gz) · [Separate GPU trace](../.benchmarks/phase8/layout-trace/separate.torch.json.gz) · [Trace summary](../.benchmarks/phase8/layout-trace/summary.json)

## Full 1536 replays

The paired runs used the same cached 1024 lantern mesh, RGBA image, seed 2026 and 15 BF16 steps on the RX 6800. Both separate-layout runs reproduced the control's SDF archive and GLB byte for byte. The paired SDF had zero RMSE and zero NaN or Inf values. All four silhouette IoUs were 1.0 and the mesh topology matched. Each candidate made 570 windowed attention calls through the direct gathers. [Paired quality JSON](../.benchmarks/phase8/paired-quality.json) · [Paired renders](../.benchmarks/phase8/paired-quality.png)

| Metric | Current Phase 7 control | Separate Q/K/V | Separate Q/K/V repeat |
| --- | ---: | ---: | ---: |
| Median steady step | 14.55 s | 14.35 s | 14.34 s |
| First step | 18.70 s | 17.32 s | 25.03 s |
| 1536 stage | 237.59 s | 238.43 s | 248.30 s |
| Whole replay process | 248.74 s | 249.56 s | 267.94 s |
| Peak PyTorch allocated / reserved | 8.09 / 8.25 GB | 8.09 / 8.25 GB | 8.09 / 8.25 GB |
| Sampled peak whole-device VRAM | 9.28 GB | 9.34 GB | 9.28 GB |

The candidate reduced steady-step latency by about 1.4% in both runs. The measured stage walls were longer than the control. Telemetry captured isolated GPU-idle samples during slow steps in both layouts. Those steps show zero process disk reads, major page faults and swap in their sampled intervals. The cause of the interruptions remains unresolved. `PA_D3DV3_1536_SEPARATE_QKV=1` enables the experiment. The packed layout remains the default. [Per-step timings and correlated stall samples](../.benchmarks/phase8/replay-summary.json)

The full application suite passed 351 tests and 81 subtests. The torch-rdna2 suite passed 140 tests and 331 subtests with the previously documented `TR2_ALLOW_SGPR_SPILL=1` compiler compatibility setting. [Application suite](../.benchmarks/phase8/regressions.log) · [torch-rdna2 suite](../.benchmarks/phase8/rdna2-compat.log) · [Results index](../.benchmarks/phase8/results-manifest.json)

## Reproduce the stage comparison

Run from the repository root using the checkpoint and fixture setup in the [Phase 7 report](D3DV3_PHASE7.md). Choose fresh benchmark output directories.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase8
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1536_ZERO_CONTEXT=1 PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152

for mode in 1 0; do
  PA_D3DV3_1536_SEPARATE_QKV="$mode" "$py" dev/d3dv3/bench_phase4.py \
    "$inputs/front.png" "$inputs/cached-1024-bf16.glb" "$results/repro-$mode" \
    --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1
done

"$py" dev/d3dv3/compare_phase4.py "$results/repro-0" "$results/repro-1" \
  "$inputs/front.png" "$results/repro-quality.json"
```
