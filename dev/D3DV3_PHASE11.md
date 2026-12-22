# Direct3D-V3 Phase 11 on RDNA2

The 1024 and 1536 checkpoints both use a 1,536-channel BF16 trunk, 16 attention heads of width 96, two pixel decoder blocks and bias-free conditioning projections. The 1024 checkpoint uses its original 64-cell window and 32-cell shift. The new `PA_D3DV3_1024_OPTIMIZED=1` profile applies the previously benchmarked zero-context fast path, window and decoder reuse, direct Q/K/V gathers, fused trunk, and prepared K/V and rotary path to the 1024 stage. Its decoder cache has a 512 MiB budget and prepared K/V uses the existing conditioning cache budget. The linear policy remains independently selectable through `PA_D3DV3_1024_LINEAR`.

## Measurement

The four untraced runs used the same cached 512 lantern mesh, reference image, seed 2026, HIP voxelizer and 15 BF16 steps on the RX 6800. The adaptive table matched the runtime fingerprint in both adaptive runs. [Reference comparison](../.benchmarks/phase11/reference-quality.json) · [Adaptive comparison](../.benchmarks/phase11/adaptive-quality.json)

| Linear policy | Steady step before → after | 1024 stage before → after | Process before → after |
| --- | ---: | ---: | ---: |
| Reference BF16 | 11.74 → 9.52 s | 195.44 → 151.06 s | 212.54 → 160.35 s |
| Adaptive BF16 | 6.05 → 4.83 s | 97.70 → 79.74 s | 107.07 → 89.03 s |

Peak PyTorch allocation was 5.96 GB in all four runs. The candidate path reused 660 decoder projections, 238 prepared K/V pairs and 58 window partitions in each run. It retained 428.34 MB of prepared K/V data and held a peak of 527.50 MB of decoder modulation data within one decoder block. [Reference candidate timing](../.benchmarks/phase11/reference-candidate/timings.json) · [Adaptive candidate timing](../.benchmarks/phase11/adaptive-candidate/timings.json)

The adaptive profile captured the first two steps of a full 15-step replay. GPU kernels occupied 10.68 s in that trace. Fable's 203 D96 dispatches accounted for 2.68 s. The widening dispatches for the 1,536-wide no-bias projections accounted for 1.29 s, and the MLP expansion and contraction accounted for 2.50 s combined. Full decoder modulation chunks accounted for another 0.58 s. The fused rotary and trunk pointwise kernels accounted for 27 ms and 45 ms, respectively. [GPU trace](../.benchmarks/phase11/adaptive-profile/stage-1024.torch.json.gz) · [Trace summary](../.benchmarks/phase11/adaptive-profile/trace-summary.json)

## Output validation

Each paired run had the same SDF coordinates and zero NaN or Inf values. The optimized exports had small face-count differences. The adaptive control was replayed again with the same settings, and the optimized trace run repeated the full sampling schedule. [Fresh adaptive control repeat](../.benchmarks/phase11/adaptive-fresh-repeat-quality.json) · [Optimized adaptive repeat](../.benchmarks/phase11/adaptive-profile-quality.json)

| Pair | SDF RMSE | SDF sign changes | Lowest silhouette IoU | Worst directional p95 surface deviation, % of bounding-box diagonal |
| --- | ---: | ---: | ---: | ---: |
| Reference control and optimized | 0.00437 | 0.08625% | 0.99919 | 0.00256% |
| Adaptive control and optimized | 0.00529 | 0.09107% | 0.99899 | 0.00261% |
| Adaptive control and fresh repeat | 0.00532 | 0.09251% | 0.99946 | 0.00273% |
| Optimized adaptive and traced repeat | 0.00635 | 0.08843% | 0.99919 | 0.00254% |

The adaptive optimized pair had a lower SDF RMSE and p95 surface deviation than the fresh control repeat. Its lowest silhouette IoU was also lower, and its maximum absolute SDF error was 0.670 versus 0.450. The reference optimized pair had lower SDF RMSE and p95 surface deviation than the archived reference comparison, which used the same mesh and seed with the projection cache disabled. The root of the run-to-run variation remains unresolved. The profile is opt-in. [Archived reference comparison](../.benchmarks/phase11/reference-control-repeat.json) · [Archived adaptive comparison](../.benchmarks/phase11/adaptive-control-repeat.json)

The application suite passed 354 tests and 81 subtests. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`. An explicit FP32 request with the BF16 profile returned the expected error before loading model weights. [Application tests](../.benchmarks/phase11/regressions.log) · [torch-rdna2 tests](../.benchmarks/phase11/rdna2-compat.log) · [FP32 guard check](../.benchmarks/phase11/fp32-guard.log) · [Results index](../.benchmarks/phase11/results-manifest.json)

## Reproduce the comparison

Run from the repository root with the checkpoint setup in the [Phase 10 report](D3DV3_PHASE10.md). The replay uses the saved 512-stage lantern GLB, the same RGBA image and seed 2026 for each case. Choose fresh output directories.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
image=.benchmarks/phase4/inputs/front.png
mesh=.benchmarks/phase5/profile-512/mesh.glb
results=.benchmarks/phase11
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_LINEAR_TABLE="$PWD/.benchmarks/phase5/candidate-linear-1024.json"

"$py" dev/torch-rdna2/scripts/build_trunk_pointwise.py
"$py" dev/torch-rdna2/scripts/build_rotary_d96.py
for policy in reference adaptive; do
  for mode in 0 1; do
    PA_D3DV3_1024_LINEAR="$policy" PA_D3DV3_1024_OPTIMIZED="$mode" \
      "$py" dev/d3dv3/bench_phase4.py "$image" "$mesh" "$results/repro-$policy-$mode" \
      --resolution 1024 --cached-stage 512 --save-sdf --telemetry-detail --interval 1
  done
  "$py" dev/d3dv3/compare_phase4.py "$results/repro-$policy-0" "$results/repro-$policy-1" \
    "$image" "$results/repro-$policy-quality.json"
done
```
