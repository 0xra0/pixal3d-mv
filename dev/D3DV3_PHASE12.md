# Direct3D-V3 Phase 12 on RDNA2

The 1536 image encoder uses 32 DINOv3 attention layers with FP16 Q/K/V, 20 heads, 9,221 tokens and a head width of 64. `PA_D3DV3_1536_ENCODER_SDPA=rdna2` routes these calls through the existing torch-rdna2 D64 operator. The flag requires gfx1030 and unmasked FP16 inference. The encoder exports the same four feature levels and casts them to the production BF16 conditioning dtype. The PyTorch math path remains the default.

## Encoder measurements

The probe ran the installed checkpoint on the same RGBA reference used by the cascade. At 1024 and 1536 the table uses the median of the two untraced measurements per backend. The 512 row uses the second measurement of each backend because their first calls included initialization. The values include the full encoder forward. [Probe JSON](../.benchmarks/phase12/encoder.json)

| Image size | PyTorch math | torch-rdna2 | Additional peak allocation, math → torch-rdna2 |
| --- | ---: | ---: | ---: |
| 512 | 0.209 s | 0.168 s | 0.245 → 0.060 GB |
| 1024 | 1.652 s | 0.751 s | 1.713 → 0.238 GB |
| 1536 | 7.671 s | 2.555 s | 3.830 → 0.536 GB |

At 1536, the attention intervals totaled 6.46 s with chunked math and 1.34 s with torch-rdna2. After casting the features to BF16, the paired RMSE was 0.00211. Both outputs were finite. The two torch-rdna2 runs produced the same reported error statistics against the math reference. [Math GPU trace](../.benchmarks/phase12/encoder-traces/encoder-math.torch.json.gz) · [RDNA2 GPU trace](../.benchmarks/phase12/encoder-traces/encoder-rdna2.torch.json.gz)

## Full cascade

Each run started from the same lantern GLB and RGBA image with seed 2026. The 512 stage kept FP16 and the 1024 and 1536 stages kept BF16. Each stage used its production 15-step schedule and the HIP voxelizer. The adaptive linear table matched the actual hardware and software in every 1024 stage. The 1536 denoiser used the Phase 10 settings throughout. All timings in this table come from untraced runs.

| Run | 512 stage | 1024 stage | 1536 stage | 1536 encoding | Process wall | Peak PyTorch allocated / reserved | Peak sampled device VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First control | 31.19 s | 95.30 s | 237.59 s | 7.64 s | 375.19 s | 8.16 / 8.32 GB | 9.27 GB |
| Warm control | 20.22 s | 94.98 s | 235.21 s | 7.64 s | 361.22 s | 8.16 / 8.35 GB | 9.27 GB |
| 1024 optimized | 19.58 s | 77.05 s | 227.08 s | 7.64 s | 335.19 s | 8.20 / 8.36 GB | 9.25 GB |
| 1024 optimized and 1536 encoder RDNA2 | 20.20 s | 79.69 s | 230.57 s | 2.84 s | 348.64 s | 6.49 / 6.91 GB | 7.80 GB |

The 1024 steady median fell from 6.05 s in the warm control to 4.83 s in both optimized runs with 10,732 input patches in every case. The 1536 steady medians ranged from 14.17 to 14.27 s. The RDNA2 case dispatched all 32 encoder attention calls through the opt-in backend. Relative to the 1024 optimized run with math SDPA, it saved 4.80 s in encoding and 1.45 GB of sampled peak VRAM. The observed process wall time rose by 13.45 s in that pair. The RDNA2 run included slow sampling steps at 1024 and 1536, so the encoding and process measurements describe different effects. [Warm control timing](../.benchmarks/phase12/warm-control/timings.json) · [1024 optimized timing](../.benchmarks/phase12/cascade-1/timings.json) · [RDNA2 timing](../.benchmarks/phase12/encoder-cascade/timings.json) · [RDNA2 telemetry](../.benchmarks/phase12/encoder-cascade-telemetry.json)

The same-seed math control repeat also changed the generated 1024 mesh and the resulting sparse patch set at 1536. The full-cascade comparisons use the original coarse GLB as the common input. SDF errors are reported over shared patches when the final patch sets differ. All full runs produced finite SDFs. [Same-settings control repeat](../.benchmarks/phase12/control-repeat-quality.json) · [1024 profile comparison](../.benchmarks/phase12/cascade-quality.json) · [Encoder comparison](../.benchmarks/phase12/encoder-cascade-quality.json)

| Full-cascade pair | Shared 1536 patches | Lowest silhouette IoU | Worst directional p95 surface deviation, % of bounding-box diagonal | Faces before → after |
| --- | ---: | ---: | ---: | ---: |
| First control and warm control | 23,888 | 0.99014 | 0.07936% | 3,802,232 → 3,341,768 |
| Warm control and 1024 optimized | 23,879 | 0.99074 | 0.07649% | 3,341,768 → 3,489,286 |
| 1024 optimized with math and RDNA2 encoder | 23,876 | 0.99227 | 0.06000% | 3,489,286 → 3,736,458 |

## Fixed 1536 geometry

The RDNA2 encoder replay and the archived Phase 10 math control started from the same saved 1024 mesh and produced identical 23,904 SDF coordinates. Both used seed 2026, 15 BF16 steps and the HIP voxelizer. The RDNA2 replay collected CPU samples and took 241.92 s end to end against 247.67 s for the archived control. Encoding fell from 9.53 to 3.22 s, and peak PyTorch allocation fell from 8.09 to 6.47 GB. The SDF RMSE was 0.00359, 0.136% of signs changed and both outputs had zero NaN or Inf values. The lowest silhouette IoU was 0.99966 and the largest directional p95 surface deviation was 0.00200% of the bounding-box diagonal. Face counts were 3,712,618 and 3,714,508. Boundary edges changed from 21 to 35 and nonmanifold edges from 431 to 363. Both meshes had boundary edges. [Fixed-mesh comparison](../.benchmarks/phase12/fixed-quality.json) · [Paired renders](../.benchmarks/phase12/fixed-quality.png)

## Packed attention offset reuse

The packed window path copies cumulative sequence offsets to the GPU on each call. The window partition is fixed for a sampling stage. `PA_D3DV3_1536_PACKED_OFFSETS=1` uploads each distinct offset tensor once and keeps the existing packed Fable kernel, input ordering and BF16 arithmetic. The option applies when the 1536 stage uses packed Q/K/V.

The operator probe used the real 23,904-patch fixture and seeded BF16 Q/K/V values. The two window layouts produced identical outputs. Six warmed calls made six synchronous host-to-device copies before the change and zero after it. The median for a pair of window calls fell from 98.90 to 98.07 ms. [Probe JSON](../.benchmarks/phase12/packed-offsets-probe.json) · [Reference trace](../.benchmarks/phase12/packed-offsets-reference.torch.json.gz) · [Cached trace](../.benchmarks/phase12/packed-offsets-cached.torch.json.gz)

In the matched 15-step fixed replays with CPU sampling, two offset uploads served 1,140 packed window calls. Both GLBs and SDF archives were byte-identical. Stage wall time fell from 230.06 to 228.49 s and process time fell from 241.92 to 240.83 s. The cache saved repeated transfers, and the replay still showed an 18.11 s step against a 14.10 s steady median. [Paired replay JSON](../.benchmarks/phase12/packed-offsets-quality.json) · [Transfer counters](../.benchmarks/phase12/fixed-offsets/timings.json) · [Replay telemetry](../.benchmarks/phase12/fixed-offsets-telemetry.json)

## Hardware and stall evidence

The runs used a PowerColor Radeon RX 6800 with 60 compute units and `gfx1030` at PCI `0000:0a:00.0`. The vendor and device IDs are `1002:73bf` and the subsystem is `148c:2407`. The shared Navi 21 PCI device ID also appears on other Radeon models. ROCm identified the RX 6800 and the 60-CU count. The GPU has 16 GiB of physical VRAM and the runtime reported 17.16 GB usable and 16.82 GB free at the hardware probe. PyTorch 2.12.0 uses HIP 7.2.26053 and bundled rocBLAS 5.2.0. The system ROCm release file reports 10.1.0 under `/opt/rocm-10.2.0`, with HIP compiler 7.17.0 and system rocBLAS 5.8.0. [Hardware identification JSON](../.benchmarks/phase5/hardware-current.json)

The first control read 10.04 GB from disk and recorded 3,380 major faults. The 512 and 1536 denoiser loads took 11.60 and 11.51 s. Both load windows accumulated about 1,480 major faults and had threads waiting in `filemap_fault` and `filemap_read_folio`. The page-resident control read 1.70 MB and recorded eight major faults across the entire process. [First control telemetry](../.benchmarks/phase12/cascade-0-telemetry.json) · [Warm page residency](../.benchmarks/phase12/warm-page-residency.txt) · [Warm control telemetry](../.benchmarks/phase12/warm-control-telemetry.json)

At 1536, the warm control's step 14 took 22.22 s against a steady median of 14.17 s. GPU busy fell to 5% or below in seven samples, and the main thread accumulated 1.72 s of run-queue wait. CPU pressure rose during the GPU idle interval. Host swap-out rose by 71,237 pages and host I/O pressure peaked at 37.69% full `avg10`. The benchmark process recorded zero additional major faults, zero disk reads and zero sampled swap in the step. The RDNA2 cascade also had a 19.79 s step at 1536 with five GPU idle samples, 1.08 s of run-queue wait and zero process disk reads or major faults. These counters establish concurrent host pressure and runnable delay. They account for only part of the prolonged steps. The cause of the historical 206-second step remains unresolved. [Exact warm control stall window and samples](../.benchmarks/phase12/warm-control-stalls.json) · [RDNA2 cascade telemetry](../.benchmarks/phase12/encoder-cascade-telemetry.json)

The fixed replay reproduced a 20.11 s step. In its five-second GPU idle interval, 190 of 191 timestamped user CPU stacks showed PyTorch in `c10::cuda::memcpy_and_sync` through HIP and the HSA runtime. A concurrent codebase-memory process used 10.67 to 13.05 CPU cores in the same window, and the benchmark's main thread accumulated 1.44 s of run-queue delay during the step. The stack trace ends at PyTorch's tensor-copy implementation and leaves the triggering call site unresolved. [Timestamped stall stacks](../.benchmarks/phase12/fixed-stall-stacks.txt) · [CPU sample summary](../.benchmarks/phase12/fixed-stall-cpu.txt) · [Host process telemetry](../.benchmarks/phase12/fixed-host-pidstat.log)

In the offset-cache replay, 118 of 138 CPU stacks from the sampled idle windows of step 5 showed `_local_scalar_dense_cuda`, with zero samples in `memcpy_and_sync`. The zero-context attention path reads a GPU finiteness check on each cached call so nonfinite inputs still use the original attention path. The sampled stacks reach PyTorch's scalar read. The originating call site and the duration of the HIP wait remain unexplained. [Stack counts and sampled windows](../.benchmarks/phase12/stall-stack-counts.json) · [Offset-cache stall stacks](../.benchmarks/phase12/fixed-offsets-stall-stacks.txt) · [Finiteness check](d3dv3/d3dv3_context_cache.py)

## Remaining costs

In the untraced RDNA2 cascade, 1536 denoising took 225.78 s, 1024 denoising took 76.22 s and 512 denoising took 15.59 s. Model and denoiser loading took 6.68 s, DINO encoding took 5.50 s and mesh extraction took 1.34 s. The latest 1024 operator trace ranks Fable D96 attention at 2.68 s, MLP expansion and contraction at 2.50 s combined, and the 1,536-wide bias-free projections at 1.29 s across two steps. [Full timing breakdown](../.benchmarks/phase12/encoder-cascade/timings.json) · [1024 operator trace summary](../.benchmarks/phase11/adaptive-profile/trace-summary.json)

## Regression suites

The application suite passed 357 tests and 81 subtests. The run used the installed Hunyuan3D-Part `fpsample` package and a temporary link to the existing Sprint3D lantern fixture. The torch-rdna2 suite passed 140 tests and 331 subtests with `TR2_ALLOW_SGPR_SPILL=1`. With the strict setting, 139 tests passed and the existing manifest gate reported 24 SGPR-spilling kernels in `diffusion/rdna2_attention_v3.hip`. [Application log](../.benchmarks/phase12/regressions-final.log) · [Strict build gate](../.benchmarks/phase12/rdna2-strict-final.log) · [Compatibility suite](../.benchmarks/phase12/rdna2-compat-final.log) · [Results manifest](../.benchmarks/phase12/results-manifest.json)

## Reproduce

Run from the repository root with the checksum-verified model and encoder copies from Phase 5. Use fresh output directories. The trunk and rotary libraries from Phase 10 and the torch-rdna2 extension must be built. [Phase 5 checkpoint setup](D3DV3_PHASE5.md) · [Phase 10 libraries](D3DV3_PHASE10.md) · [torch-rdna2 build](torch-rdna2/README.md)

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase12-repro
mkdir -p "$results"
export PYTHONPATH="$PWD/dev/d3dv3:$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
export PA_D3DV3_MODEL_LOAD=staged PA_D3DV3_LINEAR=widened PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_1024_LINEAR=adaptive PA_D3DV3_LINEAR_TABLE="$PWD/.benchmarks/phase5/candidate-linear-1024.json"
export PA_D3DV3_1536_ZERO_CONTEXT=1 PA_D3DV3_1536_WINDOW_CACHE=1 PA_D3DV3_1536_MODULATION_CACHE_MIB=1152
export PA_D3DV3_1536_SEPARATE_QKV=0 PA_D3DV3_1536_FUSED_TRUNK=1 PA_D3DV3_1536_PREPARED_ATTENTION=1

"$py" dev/d3dv3/bench_encoder_attention.py "$ssd/encoder" "$inputs/front.png" \
  "$results/encoder.json" --trace-dir "$results/encoder-traces"

for run in cold-control optimized warm-control encoder; do
  opt=0
  sdpa=math
  case "$run" in optimized|encoder) opt=1 ;; esac
  if [ "$run" = encoder ]; then sdpa=rdna2; fi
  PA_D3DV3_1024_OPTIMIZED="$opt" PA_D3DV3_1536_ENCODER_SDPA="$sdpa" \
    "$py" dev/d3dv3/bench_phase4.py "$inputs/front.png" "$inputs/coarse.glb" "$results/$run" \
    --seed 2026 --save-sdf --telemetry-detail --interval 1
  "$py" dev/d3dv3/summarize_phase5_run.py "$results/$run" "$results/$run-telemetry.json"
done

"$py" dev/d3dv3/compare_phase4.py "$results/warm-control" "$results/optimized" \
  "$inputs/front.png" "$results/cascade-quality.json"
"$py" dev/d3dv3/compare_phase4.py "$results/optimized" "$results/encoder" \
  "$inputs/front.png" "$results/encoder-cascade-quality.json"
```

Inspect `fincore -b "$ssd/encoder/model.safetensors" "$ssd/model/"*/model.safetensors` and the per-run read and major-fault counters to establish page residency. The first control in this phase incurred storage reads on 512 and 1536 denoiser loads. A fresh launch with those files already resident measures a warm control.

Use a separate replay to sample the CPU with the same monotonic clock as the benchmark telemetry. User-only call chains were required by this host's perf policy. The traced replay uses the identical saved 1024 mesh from Phase 10. [Phase 10 control instructions](D3DV3_PHASE10.md)

```bash
PA_D3DV3_1536_ENCODER_SDPA=rdna2 \
  perf record -N --clockid mono -F 49 -e cpu-clock:u --user-callchains \
  --call-graph dwarf,4096 -o "$results/fixed-cpu.perf.data" -- \
  "$py" dev/d3dv3/bench_phase4.py "$inputs/front.png" "$inputs/cached-1024-bf16.glb" \
  "$results/fixed-encoder" --seed 2026 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1

"$py" dev/d3dv3/compare_phase4.py .benchmarks/phase10/candidate "$results/fixed-encoder" \
  "$inputs/front.png" "$results/fixed-quality.json"

PA_D3DV3_1536_ENCODER_SDPA=rdna2 PA_D3DV3_1536_PACKED_OFFSETS=1 \
  perf record -N --clockid mono -F 49 -e cpu-clock:u --user-callchains \
  --call-graph dwarf,4096 -o "$results/fixed-offsets-cpu.perf.data" -- \
  "$py" dev/d3dv3/bench_phase4.py "$inputs/front.png" "$inputs/cached-1024-bf16.glb" \
  "$results/fixed-offsets" --seed 2026 --cached-stage 1024 --save-sdf --telemetry-detail --interval 1

"$py" dev/d3dv3/compare_phase4.py "$results/fixed-encoder" "$results/fixed-offsets" \
  "$inputs/front.png" "$results/packed-offsets-quality.json"
"$py" .benchmarks/phase12/probe_packed_offsets.py "$results/fixed-encoder/sdf.pt" "$results"
```
