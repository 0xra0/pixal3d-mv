# Direct3D-V3 Phase 7 on RDNA2

The Phase 5 GPU trace for 1536 recorded 2.65 seconds in the full-size decoder modulation GEMMs across two denoising steps. Each decoder block computes the same projection on each slice of its conditioning tensor before and after windowed attention. Phase 7 reuses the first BF16 result during the second pass. It retains results only within one block invocation, releases each result on reuse and recomputes chunks that exceed the configured cache budget. The cache uses the Phase 4 widened and native-tail projections selected by the original decoder path. [Phase 5 GPU trace summary](../.benchmarks/phase5/cached-1536/trace-summary.json)

The sampler also passes the same coordinate tensor into each denoiser call. The optional window cache retains the original regular and shifted partition results by coordinate tensor, window size and shift. Both caches are scoped to the selected 1536 stage.

## Measured results

The paired replay used the cached 1024 lantern mesh, the same reference image, seed 2026 and 15 BF16 steps on the RX 6800. Both runs enabled Phase 6 zero-context attention and the Phase 4 widened projections. Phase 7 reused 1,440 decoder projections and 58 window partitions. The final SDF archive and GLB matched the Phase 6 control byte for byte. SDF RMSE and nonfinite counts were zero, all four silhouette IoUs were 1.0, and both meshes had 3,712,618 faces with identical topology. [Paired benchmark JSON](../.benchmarks/phase7/paired-quality.json) · [Paired renders](../.benchmarks/phase7/paired-quality.png) · [Phase 7 timing and cache diagnostics](../.benchmarks/phase7/candidate/timings.json)

| Metric | Phase 6 control | Phase 7 |
| --- | ---: | ---: |
| Median steady step | 15.31 s | 14.58 s |
| 1536 stage | 246.49 s | 235.81 s |
| Whole replay process | 257.33 s | 247.41 s |
| Peak live decoder cache | 0 | 1.175 GB |
| Peak PyTorch allocated / reserved | 8.09 / 8.25 GB | 8.09 / 8.25 GB |
| Sampled peak whole-device VRAM | 9.42 GB | 9.33 GB |

The steady step fell 4.8% and stage wall time fell 4.3%. The decoder cache held 1.175 GB at its peak within a block. The reported process-wide PyTorch peaks also include work before and after those blocks.

The operator probe used the replay's 23,904 coordinates and the checkpoint's decoder weights. The two modulation passes through one block took 389.23 ms with the cache disabled, 348.73 ms at 256 MiB, 290.96 ms at 576 MiB and 194.78 ms at 1,152 MiB. All sampled output values matched. Over 30 forwards, building both window partitions took 33.48 ms without reuse and 1.22 ms with reuse. [Operator probe JSON](../.benchmarks/phase7/operator-probe.json) · [Probe script](../.benchmarks/phase7/probe_sparse_reuse.py)

The two-step operator trace recorded 368 GPU GEMM and epilogue dispatches for the full-size decoder modulation signature, compared with 736 in the Phase 5 two-step trace. The short Phase 7 trace used a diagnostic sampling schedule. The performance table uses the untraced 15-step runs. [Phase 7 GPU trace](../.benchmarks/phase7/trace/torch.json.gz) · [Trace summary](../.benchmarks/phase7/trace/summary.json)

Both settings are opt-in. `PA_D3DV3_1536_MODULATION_CACHE_MIB` sets the budget, and `PA_D3DV3_1536_WINDOW_CACHE=1` enables window reuse. The paired asset validation covered the 1,152 MiB configuration on the local GPU. The lower budgets were measured in the operator probe.

The complete application suite passed 350 tests and 81 subtests. The torch-rdna2 suite passed 140 tests and 331 subtests with the compiler compatibility setting `TR2_ALLOW_SGPR_SPILL=1`. [Application suite](../.benchmarks/phase7/regressions.log) · [torch-rdna2 suite](../.benchmarks/phase7/rdna2-compat.log) · [Results index](../.benchmarks/phase7/results-manifest.json)

## Reproduce the comparison

Run from the repository root with the checkpoint and fixture setup described in the [Phase 6 report](D3DV3_PHASE6.md). Use fresh output directories for the benchmark runs.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase7
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1536_ZERO_CONTEXT=1

PA_D3DV3_1536_WINDOW_CACHE=0 PA_D3DV3_1536_MODULATION_CACHE_MIB=0 \
  "$py" dev/d3dv3/bench_phase4.py "$inputs/front.png" "$inputs/cached-1024-bf16.glb" \
  "$results/repro-control" --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1

PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152 \
  "$py" dev/d3dv3/bench_phase4.py "$inputs/front.png" "$inputs/cached-1024-bf16.glb" \
  "$results/repro-candidate" --resolution 1536 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1

"$py" dev/d3dv3/compare_phase4.py "$results/repro-control" "$results/repro-candidate" \
  "$inputs/front.png" "$results/repro-quality.json"

"$py" "$results/probe_sparse_reuse.py" "$results/repro-control/sdf.pt" \
  "$ssd/model/shape_transformers_1536/model.safetensors" "$results/repro-operator-probe.json"
```
