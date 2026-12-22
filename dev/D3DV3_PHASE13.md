# Direct3D-V3 Phase 13 on RDNA2

Unconditional cross-attention reuses a verified output when the zero conditioning produces a constant row. The checked path reads back a GPU finiteness predicate for each reuse. In the 1536 lantern replay, 17 layers reused the result on 14 unconditional passes, causing 238 separate reads after the first pass. Phase 12 captured a GPU idle interval with the CPU inside PyTorch's GPU scalar read. The sampled stack ended before the application call site. [Phase 12 stall evidence](D3DV3_PHASE12.md)

`PA_D3DV3_1536_BATCH_ZERO_CHECKS=1` collects the same predicates on the GPU during each eval denoiser pass. It reads their conjunction before returning to the sampler. A false predicate discards the trial result and reruns the denoiser pass through the per-layer guards. The eval denoiser consumes no random draws, and the sampler sees a single result for each pass. This option requires `PA_D3DV3_1536_ZERO_CONTEXT=1`.

## Fixed 1536 replay

The three untraced processes used the same saved 1024 mesh, RGBA image, HIP voxelizer, seed 2026 and 15 BF16 steps on the PowerColor RX 6800. Each generated 23,904 sparse patches. The denoiser settings included the Phase 12 encoder and packed window offset cache. [First control](../.benchmarks/phase13/control/timings.json) · [Batch-check candidate](../.benchmarks/phase13/candidate/timings.json) · [Warm control](../.benchmarks/phase13/warm-control/timings.json)

| Run | Median steady step | Denoising | 1536 stage | Process wall | Process disk reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| First control | 14.13 s | 219.13 s | 234.80 s | 259.67 s | 6.35 GB |
| Warm control | 14.08 s | 217.17 s | 223.72 s | 236.48 s | 65.00 MB |
| Batch-check candidate | 14.14 s | 218.67 s | 225.49 s | 238.96 s | 139.12 MB |

The warm control made 238 per-layer finiteness reads. The candidate checked the same 238 reuses with 14 readbacks and zero denoiser replays. In the warm pair, peak PyTorch allocation was 6.47 GB, peak reserved memory was 6.81 GB and sampled device VRAM peaked at 7.52 GB in both cases. The candidate used 2.48 s more process time. The flag remains experimental. [Warm control counters](../.benchmarks/phase13/warm-control-telemetry.json) · [Candidate counters](../.benchmarks/phase13/candidate-telemetry.json)

Both controls, the candidate and the traced repeat produced byte-identical GLBs and SDF archives. The paired SDF RMSE was zero, the nonfinite count was zero, and all four silhouette IoUs were 1.0. The meshes had identical topology with 3,714,508 faces. [Paired comparison](../.benchmarks/phase13/paired-quality.json) · [Artifact hashes](../.benchmarks/phase13/untraced-artifact-sha256.txt) · [Traced-repeat hashes](../.benchmarks/phase13/traced-repeat-sha256.txt)

## Synchronization trace

The first three production sampling steps contained 34 `aten::aminmax` guard reductions, grouped into two batches of 17 predicates. The trace recorded two conjunctions on 17-element tensors. There were 40 GPU scalar reads across the prefix including setup and first-use cache verification. The replay overlapped offline mesh comparison after the traced prefix. The performance table uses the untraced runs. [GPU trace](../.benchmarks/phase13/traced-candidate/stage-1536.torch.json.gz) · [Guard counts](../.benchmarks/phase13/trace-guard-counts.json) · [Trace summary](../.benchmarks/phase13/trace-summary.json)

Every steady step in the untraced 1536 runs stayed below 1.2 times its stage median. The cause of the historical 206-second step remains unresolved.

## Regression suites

The application suite passed 363 tests and 81 subtests. The six new cases cover NaN and both infinities in BF16 on CPU and GPU. They verify that the replay returns the original guarded result. The test environment used the installed Hunyuan3D-Part `fpsample` package and a temporary link to the existing Sprint3D lantern fixture. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`. The strict run passed 139 tests and reproduced the existing SGPR-spill failure in `diffusion/rdna2_attention_v3.hip`. [Application suite](../.benchmarks/phase13/regressions.log) · [Compatibility suite](../.benchmarks/phase13/rdna2-compat.log) · [Strict build gate](../.benchmarks/phase13/rdna2-strict.log) · [Results manifest](../.benchmarks/phase13/results-manifest.json)

## Reproduce

Use the same hardware, checkpoint paths and native libraries as Phase 12. The fixed 1024 lantern GLB keeps 1536 patch coordinates constant across all cases. Record page residency before each fresh process and use the telemetry to account for checkpoint reads. [Hardware report](../.benchmarks/phase5/hardware-current.json) · [Checkpoint and build instructions](D3DV3_PHASE12.md)

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase13-repro
mkdir -p "$results"
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1536_ZERO_CONTEXT=1 PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152
export PA_D3DV3_1536_SEPARATE_QKV=0 PA_D3DV3_1536_FUSED_TRUNK=1 PA_D3DV3_1536_PREPARED_ATTENTION=1
export PA_D3DV3_1536_ENCODER_SDPA=rdna2 PA_D3DV3_1536_PACKED_OFFSETS=1

run_case() {
  local mode="$1" name="$2"
  shift 2
  fincore -b "$ssd/encoder/model.safetensors" "$ssd/model/shape_transformers_1536/model.safetensors" \
    > "$results/$name-residency.txt"
  PA_D3DV3_1536_BATCH_ZERO_CHECKS="$mode" "$py" dev/d3dv3/bench_phase4.py \
    "$inputs/front.png" "$inputs/cached-1024-bf16.glb" "$results/$name" \
    --cached-stage 1024 --seed 2026 --save-sdf --telemetry-detail --interval 1 "$@"
  "$py" dev/d3dv3/summarize_phase5_run.py "$results/$name" "$results/$name-telemetry.json"
}

run_case 0 control
run_case 1 candidate
run_case 0 warm-control
run_case 1 traced-candidate --trace-prefix 3

"$py" dev/d3dv3/compare_phase4.py "$results/warm-control" "$results/candidate" \
  "$inputs/front.png" "$results/paired-quality.json"
"$py" dev/d3dv3/summarize_phase4_trace.py "$results/traced-candidate/stage-1536.torch.json.gz" \
  /dev/null "$results/trace-summary.json"
```
