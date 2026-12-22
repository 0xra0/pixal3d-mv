# Direct3D-V3 Phase 5 on RDNA2

## Hardware and runtime

The installed board is a PowerColor/Tul AMD Radeon RX 6800 at `0000:0a:00.0`. AMD SMI and ROCm agree on Navi 21 `gfx1030`, 60 compute units, and Wave32. PyTorch reports 30 workgroup processors. PCI device `1002:73bf`, revision `c3`, is shared by several Navi 21 boards. The subsystem is `148c:2407` and the VBIOS is `113-D4140EXL-XL`. The RX 6800 XT configuration has 72 CUs. Measurements in this report cover the installed 60-CU RX 6800.

The card has 16 GiB of GDDR6. Linux and the HIP runtime expose 17,163,091,968 bytes (16,368 MiB), with 17,112,760,320 bytes free in the PyTorch probe. The running stack is PyTorch 2.12.0 with HIP 7.2.26053 and rocBLAS 5.2.0.dabb6df2b9. The system `/opt/rocm` link resolves to `/opt/rocm-10.2.0`. Its `.info/version` says 10.1.0, its HIP compiler reports 7.17.0 and its system rocBLAS reports 5.8.0.8faffed0-dirty. The runtime and compiler versions are recorded separately. [Hardware capture](../.benchmarks/phase5/hardware.json)

## Stall evidence

The historical Phase 3 step took 206 seconds against a 33–34 second steady baseline. Phase 4 observed a separate 45.56-second step with low GPU utilization and elevated host I/O pressure. Both historical phases used BF16 at 1536. The old slow steps have insufficient process-level evidence for a causal attribution. [Historical comparison](../.benchmarks/phase4/phase3-regression.json)

A new unmodified Phase 4 widened control on the same lantern inputs reproduced a cold **checkpoint-loading** stall. The loader alone took 256.93 s. Before the first sampling step the process read 19.87 GB, incurred 3,461 major faults, and was in Linux uninterruptible sleep in 135 samples. Workers were blocked in `filemap_fault`, `filemap_get_pages` and `blk_mq_get_tag`. Of 294 one-second samples in that period, 287 had GPU utilization at or below 5%. Full host I/O pressure reached 73.7% over a 10-second window. The measured process had zero swap use. The physical drive counters attributed 23.06 GB of whole-system reads in this period to the rotational `/dev/sdb`. The apparent SSD checkpoint path is a symlink into the Hugging Face cache on that same disk. DINO weights resolve to the same physical drive. [Correlated telemetry](../.benchmarks/phase5/full-control-telemetry.json)

All 45 sampling steps in that control completed without a steady-step outlier exceeding 1.2× its stage median. Steady medians were approximately 1.08, 12.80 and 18.79 s for 512, 1024 and 1536. The I/O diagnosis applies to the measured cold loading stalls. There is still no reproduction of the historical 206-second denoising step. [Control timings](../.benchmarks/phase5/full-control/timings.json)

The monitor joins monotonic stage and step timestamps with process CPU ticks, scheduling delay, blocked thread wait channels, read/write counters, major faults and RSS/swap. It also records host RAM and swap activity, CPU and I/O pressure, physical disk counters, whole-device VRAM, GPU and memory busy percentages, power policy, core and memory clocks, temperature and power. Per-step allocator snapshots distinguish live PyTorch allocations from reservations. The optional GPU traces record kernel dispatches, HIP calls and memory copies. HIP API waits can overlap in-flight kernels.

## Implementation

- `PA_D3DV3_MODEL_LOAD=staged` loads each F32 checkpoint once, directly into the stage's existing FP16 or BF16 dtype, and releases the denoiser after its stage. Eager Phase 4 initialized all denoisers as FP16 and reread both BF16 stages. The staged loader uses the same checkpoint conversion and releases the model after its last GPU work. The encoder follows the existing offload and retry policy.
- `PA_D3DV3_MODEL_DIR` and `PA_D3DV3_ENCODER_DIR` accept explicit local checkpoint directories. The SSD staging tool copies the existing snapshots and verifies every copy with SHA-256. It publishes a new directory and leaves the original checkpoint paths in place.
- `PA_D3DV3_CONTEXT_CACHE_MIB` sets an optional byte budget for image and unconditional CFG K/V projection outputs. The cache is scoped to one denoiser invocation. It reuses the same projections for the same immutable conditioning tensors. Queries, attention, normalization, sampling and BF16 rounding follow their existing boundaries.
- The reusable `torch_rdna2.adaptive_linear` dispatcher supports native BF16, exactly widened SGEMM with BF16 output, and the experimental HIP Wave32 BF16 operator. It keys offline decisions by GFX architecture, reported multiprocessors, VRAM capacity, runtime/software versions, math settings, shape, dense layout and dtype. Unmeasured shapes and mismatched tables use the normal backend. Experimental choice and diagnostics stay explicit.
- The dispatcher supports optional session-scoped FP32 weight and bias reuse under both a byte limit and a device free-memory reserve. It also accepts a temporary workspace budget. Output tensors and temporary casts use PyTorch's GPU allocator. Only the offline tool benchmarks candidates. The table does not grant a change to quantized or FP16 arithmetic.
- Phase 4 remains available through `PA_D3DV3_LINEAR=widened`. `PA_D3DV3_1024_LINEAR=adaptive` adds an offline table at 1024 while retaining that Phase 4 1536 selection. The whole-model adaptive override is `PA_D3DV3_LINEAR=adaptive` with an explicit `PA_D3DV3_LINEAR_TABLE`. The HIP rasterizer and voxelizer maintain their existing entry points and fallback controls.

## Reproduction

Run from the repository root with the hardware and model setup above. The benchmark directory must be new.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
export PYTHONPATH="$PWD/dev/d3dv3/Direct3D-V3:$PWD/dev/torch-rdna2/python:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
inputs=.benchmarks/phase4/inputs
results=.benchmarks/phase5
"$py" dev/torch-rdna2/scripts/rdna2_hardware.py "$results/repro-hardware.json"

PA_D3DV3_LINEAR=widened "$py" dev/d3dv3/bench_phase4.py \
  "$inputs/front.png" "$inputs/coarse.glb" "$results/repro-control" \
  --save-sdf --telemetry-detail --interval 1
"$py" dev/d3dv3/summarize_phase5_run.py "$results/repro-control" "$results/repro-control-telemetry.json"
```

Use `--trace-prefix 2` to capture the first two iterations at each stage while keeping the original denoising schedule. `--trace-steps 2` is the Phase 4 short replay that changes the sampling schedule and is useful only for operator inspection. Pass `--cached-1024` with the Phase 4 cached mesh for a strict 1536 replay. `--resolution 1024 --cached-stage 512` repeats the same comparison for stage 1024.

```bash
PA_D3DV3_LINEAR=widened "$py" dev/d3dv3/bench_phase4.py \
  "$inputs/front.png" "$inputs/coarse.glb" "$results/repro-profile" \
  --trace-prefix 2 --telemetry-detail --interval 1
"$py" dev/d3dv3/summarize_phase4_trace.py \
  "$results/repro-profile/stage-1024.torch.json.gz" /dev/null "$results/repro-1024-trace.json" --d3dv3-depth 17
"$py" dev/torch-rdna2/scripts/build_bf16_linear.py
"$py" dev/torch-rdna2/scripts/tune_adaptive_linear.py \
  --trace-summary "$results/repro-1024-trace.json" --weight-cache-mib 256 --wave32 \
  --output "$results/repro-1024-candidates.json"
```

The benchmark records full-operator wall and GPU event samples with widening, allocation and conversion costs included. The offline TunableOp comparison can be added with `--tune-rocblas`. Treat a generated table as an operator result until the corresponding model and input family pass quality and end-to-end checks.

```bash
model="$PWD/ComfyUI/models/direct3d_v3/Direct3D-V3"
encoder=/mnt/sata/system/cache/huggingface/hub/models--facebook--dinov3-vith16plus-pretrain-lvd1689m/snapshots/c807c9eeea853df70aec4069e6f56b28ddc82acc
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
mkdir -p "$(dirname "$ssd")"
"$py" dev/d3dv3/stage_model_files.py "$model" "$encoder" "$ssd"
export PA_D3DV3_MODEL_DIR="$ssd/model"
export PA_D3DV3_ENCODER_DIR="$ssd/encoder"
```

```bash
export PA_D3DV3_MODEL_LOAD=staged
export PA_D3DV3_CONTEXT_CACHE_MIB=2048
export PA_D3DV3_LINEAR=widened
export PA_D3DV3_1024_LINEAR=adaptive
export PA_D3DV3_LINEAR_TABLE="$PWD/$results/repro-1024-candidates.json"
"$py" dev/d3dv3/bench_phase4.py \
  "$inputs/front.png" "$inputs/coarse.glb" "$results/repro-candidate" \
  --save-sdf --telemetry-detail --interval 1
"$py" dev/d3dv3/compare_phase4.py \
  "$results/repro-control" "$results/repro-candidate" "$inputs/front.png" "$results/repro-quality.json"
```

## Cross-model compatibility audit

| Integration | Installed production path | BF16 linear selection |
| --- | --- | --- |
| TRELLIS / TRELLIS.2 | The local shape flows are Q8_0 GGUF. The loader uses specialized quantized linears, SDPA and sparse decoder operators. | The dense BF16 adapter leaves these paths alone. A separate operator profile would have to distinguish the dequantized computation and existing quantized storage. |
| Pixal3D / Pixal3D-MV | The production mesh workflow loads Q8_0 weights with `Trellis2LoadPixal3DMV_GGUF`, SDPA and VRAM offload. | Preserve quantized linears and the separate sparse attention path. |
| Hi3D | The official standalone entry requires NVIDIA dependencies. The working ROCm node uses the installed `hi3d_v1.safetensors`, Comfy operations and packed sparse attention. Cross-attention requests an FP32 attention contract. | Comfy weight casting and operation subclasses require their own binding and measurements. |
| SpatialGen | The installed inference script selects FP16 for its view diffusion UNet. The integration sets `CUDA_LAUNCH_BLOCKING=1` for its established ROCm path. | Preserve FP16. The Phase 5 BF16 dispatcher has no matching contract. |
| HYMotion | The workflow loads the network in FP32, and the production Euler sampling uses FP32 network inputs. The separately loaded text LLM is GGUF by default. | Preserve FP32 motion projections and the existing LLM backend. |
| MIKU | Its production diffusion profile is FP16 and explicitly routes supported attention to the installed Fable implementation. | Keep the production precision and Fable dispatch. |
| MatLat | The installed SD3.5/MatDiff transformer uses BF16, standard dense projections and a separate correspondence-aware attention processor. | The benchmark binds the reusable dispatcher to actual BF16 projections within the transformer scope. The normal MatLat command retains its original backend. |
| UltraTex / SUPRA-Tex | UltraTex uses GGUF in the production texture workflow, and SUPRA-Tex uses Comfy casting, sparse flow and HIP rasterization. | The dense BF16 table does not replace these specialized paths. |

The CLI audit covered the current working tree and installed dependencies. The ComfyUI server endpoint was down during the audit, so the Comfy-based rows use workflow, loader and installed-weight evidence. [Checkpoint inventory](../.benchmarks/phase5/model-audit.json) · [Mesh workflow](../workflows/03_mesh.json) · [Hi3D integration](HI3D_ROCM.md) · [MIKU integration](MIKU_ROCM.md) · [MatLat runner](../matlat.py)

```bash
asset="$PWD/dev/matlat/MatLat/assets/motorcycle_cafe_racer/motorcycle_cafe_racer.obj"
"$py" dev/bench_matlat_linear.py --trace "$results/repro-matlat-control" -- \
  phase5 "$asset" --prompt 'a matte olive green cafe racer motorcycle with brushed steel parts' \
  --seed 42 --steps 30 --guidance 5 --uv-size 512 --inpaint-size 512 --precision bf16
```

## Measured kernel priorities

The control traces cover two production denoising iterations. The 512 trace encompasses 2.07 s of GPU kernel work, including 1.39 s of linear GEMMs and epilogues, 0.216 s of attention, 0.242 s of LayerNorm and 0.071 s of RMSNorm. The 1024 trace encompasses 32.28 s of GPU work, including 25.99 s in linear operations, 3.85 s in D96 attention, 1.04 s in LayerNorm, 0.64 s in RMSNorm and 0.34 s in copies. The hot BF16 layouts at 1024 use `[M,K]` strides `(K,1)` and a `[K,N]` weight view with strides `(1,K)`. The captured asset has 10,732 geometry tokens and 4,101 reference tokens. Practical hot spots include the 1,536-wide projections, 6,144-wide MLP expansion and contraction, and 24,576-wide decoder modulation. Neither trace shows sparse convolution in the denoiser. [512 trace summary](../.benchmarks/phase5/profile-512/trace-summary.json) · [1024 trace summary](../.benchmarks/phase5/control-1024/trace-summary.json)

Complete widened operator execution beat native BF16 by 2.17×–3.72× on all 11 captured 1024 signatures and beat the experimental Wave32 backend on each one. The largest cumulative contiguous projection `10732×1536×1536` with no bias measured 13.32 ms native, 6.44 ms Wave32 and 4.98 ms widened. The expanding MLP measured 50.73 to 19.88 ms and the contracting MLP measured 53.89 to 19.28 ms. Measured widening errors against native BF16 had RMSE at or below 0.000063 on the operator inputs. There were zero nonfinite values. [Operator timings and errors](../.benchmarks/phase5/candidate-linear-1024.json)

On the trunk projections, retaining FP32 weights gave small additional gains. The full decoder modulation improved from 8.17 to 7.58 ms with a roughly 151 MB FP32 weight and bias per layer, and the shorter decoder tail improved from 4.48 to 3.77 ms. The stage policies leave that weight cache disabled. The bounded K/V activation cache instead removes whole projections of the fixed reference and CFG tensors. PyTorch's caching allocator continues to recycle temporary casts. A second GPU workspace allocator would have to demonstrate greater benefit before it earns a place here.

After widening, D96 attention and the remaining GEMMs dominate the 1536 workload. Existing D64/D128 Wave32 attention and fused RMSNorm/RoPE kernels have different head, layout, operation order or arithmetic contracts. The reference attention's cumulative cost justifies future exact D96 evaluation. The smaller GELU, SiLU, RoPE, gather and sort costs offer limited opportunity at their measured scale. The decoder's repeated modulation GEMM is a further target, with a tradeoff between duplicate projection work and retaining a large per-patch activation.

## Fixed-geometry 1024 validation

Both runs started from the same exported 512 mesh and RGBA image, used seed 2026, and kept all 15 BF16 steps, CFG 4.0, the CFG interval and clamp. The adaptive stage selected widened kernels for 7,658 calls and reused 952 conditioning projections. The cached conditioning data occupied 856,682,496 bytes. The stage peak remained at 5.96 GB allocated, 6.19 GB reserved and 6.84 GB sampled whole-device VRAM. [Strict paired output](../.benchmarks/phase5/quality-1024.json) · [Paired views](../.benchmarks/phase5/quality-1024.png)

| Metric | Control | Phase 5 candidate |
| --- | ---: | ---: |
| First denoising step | 18.74 s | 14.64 s |
| Median steady step | 13.66 s | 6.07 s |
| 15-step denoising event span | 225.25 s | 100.14 s |
| Complete stage | 263.04 s | 125.45 s |
| Whole benchmark process | 303.05 s | 142.41 s |
| Peak RSS | 9.90 GiB | 9.90 GiB |

The control includes a two-step GPU trace on the HDD-backed model files. The candidate is untraced and uses the SSD copy. The untraced full Phase 4 control measured 12.80 s per steady 1024 step on the same token count. That comparison still gives approximately 2.1× the steady-step throughput. Loading and instrumentation affect the stage and process wall-time comparisons.

The SDF grid coordinates were identical. Both outputs had zero NaN/Inf, with SDF RMSE 0.00479 and 0.0892% of signs changed. Silhouette IoU was 0.99986 front/back and 0.99946 on the sides. The maximum bidirectional sampled p95 surface deviation was 0.00265% of the common bounding-box diagonal. The face count changed by 272 of 1,228,280 faces, with one connected component and 15 boundary edges in each mesh. Nonmanifold edges changed from 51 to 55.

The traced 1024 control also recorded a 26.99-second third step immediately following the profiler stop. During that step the GPU was idle in 13 of 27 samples and the traced process reached 793,176 KiB of swap while host swap activity spiked. Its sampled main thread stayed runnable, with four major faults in that interval. This is evidence of a stall under instrumentation and memory pressure. The cause of the similar historical production stall remains unresolved. In the untraced SSD candidate, the first step still experienced file-backed I/O, with 72.66 MB read by the process, 22 major faults and eight blocked main-thread samples. Later steps had no outliers above 1.2× the median. [1024 control telemetry](../.benchmarks/phase5/control-1024-telemetry.json) · [1024 candidate telemetry](../.benchmarks/phase5/candidate-1024-telemetry.json)

## Full cascade validation

The timed Phase 4 and Phase 5 runs shared the coarse mesh, reference image, seed 2026 and stage sampling settings. Both used stage timestamps and one-second telemetry without GPU tracing. Phase 5 used the verified SSD copies, staged loading, the matched 1024 table, the Phase 4 widened 1536 path and a 2 GiB K/V cache budget. [Full comparison and topology measurements](../.benchmarks/phase5/full-quality.json) · [Rendered comparison](../.benchmarks/phase5/full-quality.png)

| Metric | Phase 4 control | Phase 5 |
| --- | ---: | ---: |
| 512 stage, including stage-local loading | 34.73 s | 31.91 s |
| 1024 stage, including stage-local loading | 236.80 s | 104.98 s |
| 1536 stage, including stage-local loading | 335.76 s | 289.23 s |
| All stages | 607.29 s | 426.12 s |
| Denoising across all three stages | 491.46 s | 376.61 s |
| Whole benchmark process | 902.00 s | 438.31 s |
| Peak allocated / reserved VRAM | 8.16 / 8.32 GB | 8.16 / 8.34 GB |
| Sampled peak whole-device VRAM | 9.00 GB | 9.01 GB |
| Peak RSS | 19.07 GiB | 12.85 GiB |
| Sampled process swap | 0 | 0 |

Steady step medians changed from 1.08 to 0.98 s at 512, 12.80 to 6.04 s at 1024 and 18.79 to 17.84 s at 1536. Summed denoising time fell 23.4%. The full wall comparison also includes a different checkpoint-loading regime. The broad eager model load plus two BF16 rereads took 341.83 s in this cold control, compared with 37.66 s for initial encoder loading and each stage's direct load on the SSD in the candidate. The earlier Phase 4 widened run finished in 566.96 s process wall, with 510.37 s in stages. The Phase 5 stage total is also 16.5% below that earlier warmed Phase 4 run. [Phase 4 submission manifest](../.benchmarks/phase4/full-widened/run.json) · [Phase 5 telemetry](../.benchmarks/phase5/full-candidate-telemetry.json) · [SSD checksums](../.benchmarks/phase5/ssd-manifest.json)

The full variant produced zero NaN/Inf and fed 23,969 sparse tokens into stage 1536, compared with 24,019 in the control. A pointwise SDF error between these two grids would mix different spatial coordinates. Full output silhouette IoU was 0.99784 front/back and 0.98869 from the sides. Bidirectional sampled p95 surface deviation was at most 0.0540% of the bounding-box diagonal. The front silhouette IoU against the image was 0.83926 versus 0.84409. The four rendered views preserve the piece's outline, relief and thin profile, with local differences in the back face. Face count rose from 3,667,284 to 3,802,652 (3.69%) and area rose 10.5%. Boundary edges changed from 45 to 14 and nonmanifold edges from 310 to 272. Both meshes remained non-watertight. These differences justify leaving the new cascade profile opt-in.

The optional offline rocBLAS solution comparison found one exception to widened selection. For the tiny `M=1,N=9216,K=1536` biased projection, tuned native BF16 took 0.18 ms while widening took 0.42 ms. The tuned comparison table selects native for that shape. Widened SGEMM remained ahead of tuned BF16 across the ten other shapes, including all high-cumulative projections. The unmodified production PyTorch configuration has TunableOp disabled. [Tuned BF16 comparison](../.benchmarks/phase5/tuned-linear-1024.json)

The remaining costs, ranked by end-to-end impact on the full optimized run, are 1536 denoising (270.0 s), 1024 denoising (91.1 s), checkpoint loading (37.7 s), and 512 denoising (15.6 s). DINO image encoding across the three stages took 11.3 s, including 7.65 s at 1536. GPU mesh extraction took 1.35 s total, with a separate 1.16 s final CPU mesh transfer and 0.20 s GLB export.

The new fixed-geometry 1536 trace has 36.28 s of GPU kernels across its first two steps. Linear GEMMs and bias epilogues account for 15.31 s. Cross and self attention contribute 7.65 and 7.25 s. LayerNorm and RMSNorm add 2.28 and 0.71 s, respectively. Copies and concatenations add 1.92 and 0.44 s. Complex RoPE is 0.120 s, GELU is 0.109 s, and sparse indexing is 0.089 s. Allocator events total 959.6 GB of logical allocation traffic across the two iterations. Peak live allocation is measured independently. The HIP trace records 363 `hipMemcpyWithStream` calls with 34.91 s of cumulative host duration, which overlaps GPU compute, and two `hipModuleLoadData` calls totaling 9.48 ms. [1536 Phase 5 trace](../.benchmarks/phase5/cached-1536/stage-1536.torch.json.gz) · [1536 trace summary](../.benchmarks/phase5/cached-1536/trace-summary.json)

## Fixed-geometry 1536 validation and repeatability

Both new replays used the same cached 1024 geometry, RGBA reference, seed 2026, HIP voxelization and 15-step BF16 settings as the Phase 4 widened replay. The activation cache reused 952 projections and retained 1.93 GB of denoiser-local data. Both new SDF archives and GLBs are byte-identical to the Phase 4 widened artifacts and to one another. The SDF error is zero, both grids have zero NaN/Inf, the silhouettes coincide and all topology counts match. [Phase 4 pair](../.benchmarks/phase5/quality-1536.json) · [Phase 5 repeatability](../.benchmarks/phase5/stability-1536.json)

| Metric | Phase 4 widened | Phase 5 traced | Phase 5 untraced |
| --- | ---: | ---: | ---: |
| Steady denoising step | 18.70 s | 17.70 s | 17.70 s |
| All steps | 281.65 s | 272.74 s | 267.93 s |
| 1536 stage | 294.27 s | 285.05 s | 279.10 s |
| Benchmark process wall | 310.00 s | 296.61 s | 292.56 s |

The traced process spent 4.89 s stopping and exporting the GPU trace. The 1536 cache recovers about one second per warm denoising step while preserving identical artifacts on this fixed input. The two full-cascade runs passed different intermediate meshes and sparse grids into 1536.

## Measured MatLat integration

`dev/bench_matlat_linear.py` binds the dispatcher to the BF16 SD3.5 transformer inside MatLat's own inference script. It captured seven production signatures and wrote a hardware-matched table. The measured pair used the same motorcycle mesh SHA-256, prompt, seed 42, 30 steps, guidance 5, BF16, and 512² UV/inpainting settings. The candidate applied widened SGEMM to the six dense trunk/MLP shapes and the measured Wave32 kernel to `12288×32×1536`. Small earlier shapes and `12288×1536×32` stayed on the native reference backend, so the table does not assume a universal winner. [Operator decisions](../.benchmarks/phase5/matlat-linear.json) · [Paired outputs](../.benchmarks/phase5/matlat-quality.json)

| Metric | Native MatLat | Adaptive backend |
| --- | ---: | ---: |
| Steady transformer step (median) | 9.203 s | 5.438 s |
| 30 transformer steps | 280.98 s | 164.11 s |
| Whole benchmark process | 792.94 s | 595.79 s |
| Transformer setup (shared) | 226.65 s | 228.02 s |
| Peak allocated / reserved VRAM | 10.44 / 10.57 GB | 10.44 / 10.57 GB |
| Nonfinite latents | 0 | 0 |

Latent RMSE was 0.01076 (maximum absolute difference 0.0625, consistent with reordered BF16 rounding). Exported vertices, faces, UVs and both 512² PBR maps were exactly equal.

The production trace gives one full 30-step denoising schedule worth of call frequencies. The three largest BF16 signatures are `12288×1536×1536` with 161 calls/step (2.56 s/step, 76.9 s cumulative), `12288×6144×1536` with 24 calls/step (1.46 s/step, 43.9 s cumulative) and `12288×1536×6144` with 24 calls/step (1.35 s/step, 40.5 s cumulative). The two 1848-row MLP shapes add 12.3 s cumulative. The mapped BF16 GEMMs account for 6.16 s of the native 9.20 s median step. [Shape, frequency and cumulative timing report](../.benchmarks/phase5/matlat-shape-profile.json)

An offline TunableOp comparison changed only the tiny `12288×32×1536` decision: tuned native BF16 measured 0.50 ms versus 0.53 ms Wave32 and 0.70 ms widened. Widened remained faster than tuned native on the other six shapes (for example 5.93 ms versus 13.84 ms on `12288×1536×1536`). The production table keeps Wave32 on that tiny shape because the normal MatLat process has TunableOp disabled, where native measured 0.69 ms. [All backend medians](../.benchmarks/phase5/matlat-backends.json)

An exact content-hashed cache on the text-conditioning `add_q/k/v` projections was also measured. It recorded 0 hits and 2,160 misses: the SD3.5 block context is recomputed from image-dependent hidden states at every step, so there is no repeated conditioning tensor to reuse. The cache held 266.8 MB and raised the steady step from 5.438 s to 5.768 s. The lower wall time in that run (457.7 s versus 595.8 s) is explained by a 150.2 s versus 228.0 s warm transformer setup, not by the cache; the paired exports remained exactly equal. Conditioning caching is therefore not enabled for MatLat. [Cache comparison](../.benchmarks/phase5/matlat-cache-vs-candidate.json)

The measured backend is available in production through `PA_MATLAT_LINEAR_TABLE=/absolute/path/to/matlat-linear.json`. A short `pa.py matlat` run with that variable completed and exported its GLB; without the variable the original native backend remains active. The table must match the current hardware/software fingerprint, and non-BF16 requests raise an error instead of silently changing backend or precision.

## Production entrypoint and GPU trace blocker

The rocprofv3-wrapped `pa.py d3dv3 phase5 … --resolution 512` launch exited 1 after a `SIGSEGV` in the profiler-launched child process. The crash occurred at interpreter/library initialization (`llvm::DenseMapBase::LookupBucketFor` during `libtriton`/LLVM loading), before Direct3D-V3 sampling. The sampled major faults were concentrated in dynamic-loader and library initialization. This is a blocker for attaching rocprofv3 to the `pa.py` entrypoint in this environment, not a measured pipeline failure; the exact upstream fault was not fixed. The production causal GPU traces were captured with the in-process PyTorch profiler instead. [Trace failure](../.benchmarks/phase5/entrypoint/run.log) · [Fault sample report](../.benchmarks/phase5/entrypoint/fault-report.txt)

The same `pa.py d3dv3` entrypoint, mesh, seed 2026, image, 512 resolution and Phase 5 environment were then run without rocprofv3. It completed 15 steps at roughly 1.0 s per steady step and exported a 153,903-vertex / 307,766-face GLB in a 22 s stage. The dispatcher and the 512 conditioning cache were active in that run. [Untraced entrypoint log](../.benchmarks/phase5/entrypoint/untraced.log)

After the checkpoint directories moved, the SSD snapshot was restored on `/dev/sda1`. All ten file hashes match the original Phase 5 snapshot. The CLI now forwards its positional seed to the runner. A separate 512 smoke run recorded seed `12345`, used the HIP voxelizer, completed all 15 FP16 steps, reused 952 conditioning projections and exported a 343,982-face GLB. [SSD verification log](../.benchmarks/phase5/restage-ssd.log) · [CLI timing JSON](../.benchmarks/phase5/current-entrypoint/timings.json)

## Regression status

The complete application suite passed with 345 passed and one environment-gated skip (81 subtests). The torch-rdna2 suite passed all 140 tests and 331 subtests with the repository's documented `TR2_ALLOW_SGPR_SPILL=1` compatibility setting for this compiler. Without that setting, the pre-existing strict build gate fails on `diffusion/rdna2_attention_v3.hip` with 24 SGPR spills; this is unrelated to the Phase 5 changes and remains a toolchain gate mismatch. [Final application suite](../.benchmarks/phase5/regressions-phase51-final2.log) · [Final compatibility suite](../.benchmarks/phase5/rdna2-compat-phase51.log) · [Status JSON](../.benchmarks/phase5/final-regression-status.json)

The current-tree rerun supplied the moved Sprint3D lantern fixture and used the existing Hunyuan3D-Part venv for `fpsample`. It passed all 347 application tests and 81 subtests. The current torch-rdna2 compatibility run passed all 140 tests and 331 subtests. [Current application suite](../.benchmarks/phase5/regressions-current-with-fixtures.log) · [Current compatibility suite](../.benchmarks/phase5/rdna2-current-tree.log)

## Strict SGPR gate result (Phase 5.1)

Rerun independently with the installed `/opt/rocm/bin/hipcc` (HIP 7.17.0, AMD clang 24.0.0git): strict gate **1 failed, 139 passed**; documented compatibility configuration **140 passed**. The failing translation units are `diffusion/rdna2_attention_v3.hip` (24 kernels with 2–12 SGPR spills each) and `diffusion/rdna2_attention_v4.hip` (18 kernels with 26–28 spills each). Their maximum SGPR counts are 107, maximum VGPR counts 226/256 and scratch usage is zero bytes per lane in every kernel; VGPR spills, warnings and build return codes are also clean. No threshold was weakened.

The kernel sources, `scripts/build.py` and `test_build_gate.py` are byte-identical to `HEAD` and predate Phase 5. Recompiling the unchanged `HEAD` source with the same compiler and flags reproduced 24 SGPR-spill kernels, 228 total spilled SGPRs and zero scratch, so this is a compiler/build-gate mismatch rather than a Phase 5 regression. [Evidence JSON](../.benchmarks/phase5/sgpr-gate-evidence.json) · [Strict log](../.benchmarks/phase5/sgpr-strict.log) · [Compatibility log](../.benchmarks/phase5/sgpr-compat.log) · [HEAD recompile log](../.benchmarks/phase5/sgpr-head-recompile.log)

## Full-pipeline checkpoint storage (Phase 5.1)

The inventory resolves every checkpoint path through symlinks and labels the physical partition. The apparent Direct3D-V3 path under `/mnt/ssd` resolves to Hugging Face blobs on `/dev/sdb1` (`ROTA=1`, ext4); the DINO snapshot is a symlink to a blob on the same rotational disk. The staged Phase 5 copies and the rest of the checked model tree are on `/dev/sda1` (`ROTA=0`, ext4) with 407 GiB free. Unique checkpoint storage in the audited roots is 234.9 GiB; Direct3D-V3 is 13.9 GiB and the DINO blob 3.1 GiB. Seven exact-size/sample-hash duplicate groups were found; the largest are 1.59 GiB CLIP and 1.13 GiB DINOv3 copies shared between HYMotion/Trellis2/Pixal3D. Hi3D's separate `Hi3Dv1.0` snapshot directory is not installed; only `hi3d_v1.safetensors` is present. [Storage JSON](../.benchmarks/phase5/storage-audit.json)

Measured loading costs rank Direct3D-V3 first: 341.83 s cold eager HDD including duplicate BF16 rereads versus 37.66 s staged SSD. MatLat transformer setup is 226.65 s native, 228.02 s adaptive and 150.17 s on a warm page cache. No other integration has a paired loading measurement in this report. The recommended SSD staging order is therefore Direct3D-V3 + DINO first, then MatLat's SD3.5/MatDiff weights if MatLat is used often; the existing tool copies verified bytes without deleting or replacing source snapshots. Other duplicate groups can be deduplicated later but have no measured load stall.

## Phase 5.1 isolation and stabilization

All A–F runs used the same coarse mesh, RGBA front view, seed 2026, 15 BF16 steps at 1024, CFG and sampling settings, HIP voxelizer and production resolution. Each run saved its 512-stage mesh and 1024 SDF. A second unmodified A run (`A-repeat`) was added as a stability control. [Run matrix](../.benchmarks/phase5/phase51-matrix/matrix.json) · [Geometry comparisons](../.benchmarks/phase5/phase51-isolation.json) · [Performance summary](../.benchmarks/phase5/phase51-performance.json)

| Variant | Loading s | Denoising s | Steady step s | Stage s | Process s | SDF RMSE vs A | Faces | IoU front / left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A Phase 4 widened | 155.4 | 191.7 | 12.78 | 225.5 | 383.0 | — | 1,228,172 | — |
| A unmodified repeat | 28.0 | 195.4 | 12.77 | 199.8 | 257.4 | 0.00610 | 1,228,288 | 0.99983 / 0.99879 |
| B staged loading only | 56.0 | 191.7 | 12.78 | 195.3 | 278.5 | 0.00497 | 1,228,520 | 0.99986 / 0.99939 |
| C SSD staging only | 52.2 | 191.6 | 12.77 | 196.0 | 277.9 | 0.00628 | 1,227,680 | 0.99979 / 0.99892 |
| C SSD, `posix_fadvise` eviction | 56.1 | 192.6 | 12.81 | 207.5 | 282.5 | not compared | not compared | not compared |
| D adaptive 1024 only | 93.8 | 97.1 | 6.47 | 101.6 | 225.2 | 0.00421 | 1,228,448 | 0.99986 / 0.99946 |
| E conditioning cache only | 28.2 | 179.6 | 11.87 | 184.1 | 240.6 | 0.00516 | 1,228,796 | 0.99979 / 0.99912 |
| F combined Phase 5 | 22.1 | 90.9 | 6.03 | 94.4 | 141.1 | 0.00440 | 1,227,524 | 0.99986 / 0.99899 |

Every 512-stage mesh had exactly equal vertices and faces. All SDF differences appeared during 1024 denoising. Crucially, the unmodified A repeat differed from A by SDF max 0.9902, mean 0.00176, RMSE 0.00610, 0.088% sign changes and 116 faces, with p95 bidirectional surface deviation 0.000026. Each A-to-variant error is at or below that baseline repeat: loading policy, SSD copies, adaptive projections and the exact conditioning cache therefore did **not** introduce a measurable geometry change. The differences propagate from BF16 denoising through marching cubes into small face-count and normal-detail changes. The source of the run-to-run 1024 nondeterminism remains unresolved and is not attributed to Phase 5. [Matched renders](../.benchmarks/phase5/phase51-stability-render.png) and per-variant sheets are next to the isolation JSON.

Warm/cold accounting from the same matrix: A's first load was 125.1 s plus a 30.3 s denoiser reload, while the identical warm repeat was 26.9 s plus 1.1 s. Staged loading and SSD staging each removed about 100 s from the first full stage in this sequence, AdaptiveLinear removed about 95 s of denoising, and the exact 1024 conditioning cache removed about 12 s. The combined variant saved 242 s of process wall in this stage-only comparison. The advisory page-cache eviction before the cold SSD run did not produce a larger load cost (44.6 s model load), so that run is reported but not used as a cold-storage claim. The earlier full-cascade 902→438 s improvement remains partitioned as approximately 304 s checkpoint loading and 114 s denoising; it is not a GPU-only result.

The `pa.py d3dv3` defaults are staged loading and a 2 GiB conditioning cache budget per denoiser stage, validated on the 60-CU RX 6800. The two changes stayed within measured baseline repeat variance at 1024. SSD model paths remain explicit via `PA_D3DV3_MODEL_DIR` and `PA_D3DV3_ENCODER_DIR`. The adaptive 1024 table and the combined Phase 5 profile stay opt-in because widening changes BF16 rounding order. Rollback uses `PA_D3DV3_MODEL_LOAD=eager` and `PA_D3DV3_CONTEXT_CACHE_MIB=0`. `PA_D3DV3_LINEAR=widened` selects the Phase 4 projection backend. MatLat uses its measured backend only with `PA_MATLAT_LINEAR_TABLE`. Cache tests cover distinct conditioning tensors, changed weights across sessions, precision and device changes, and allocator release. A `pa.py d3dv3` run with default loading and cache settings showed 952 conditioning-cache hits and exported the expected GLB. [Cache tests](../tests/test_d3dv3_phase5.py) · [Default entrypoint verification](../.benchmarks/phase5/entrypoint/defaults-verify.log)

Ranked remaining costs in the optimized full cascade are unchanged from the prior measurement: 1536 denoising (270 s), 1024 denoising (91 s), checkpoint loading (38 s), 512 denoising (16 s), DINO encoding (11 s) and mesh export (1.5 s). The unresolved 206 s historical sampling step and the rocprofv3 `pa.py` launch crash remain open; neither is claimed as fixed. The strict SGPR build gate remains red under this compiler despite unchanged source, and the documented compatibility configuration remains the supported path.

### Exact production launch commands

The benchmark fixture supplies `phase5_views/front.png` and an isolated output directory through `COMFY_DIR`. Set `COMFY_DIR` to your normal ComfyUI root and use your asset name and mesh for other inputs.

```bash
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
ssd=/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD
fixture="$PWD/.benchmarks/phase5/entrypoint/comfy"
mesh="$PWD/.benchmarks/phase4/inputs/coarse.glb"

# Staged loading and exact K/V reuse with the Phase 4 widened backend.
export PA_D3DV3_MODEL_DIR="$ssd/model" PA_D3DV3_ENCODER_DIR="$ssd/encoder"
COMFY_DIR="$fixture" PA_D3DV3_LINEAR=widened \
  "$py" pa.py d3dv3 phase5 "$mesh" 2026 --resolution 1536

# Phase 4 rollback with the original storage and backend.
env -u PA_D3DV3_ENCODER_DIR -u PA_D3DV3_1024_LINEAR COMFY_DIR="$fixture" \
  PA_D3DV3_MODEL_DIR="$PWD/ComfyUI/models/direct3d_v3/Direct3D-V3" \
  PA_D3DV3_MODEL_LOAD=eager PA_D3DV3_CONTEXT_CACHE_MIB=0 PA_D3DV3_LINEAR=widened \
  "$py" pa.py d3dv3 phase5 "$mesh" 2026 --resolution 1536

# Opt-in adaptive 1024 path (offline table required).
COMFY_DIR="$fixture" PA_D3DV3_LINEAR=widened PA_D3DV3_1024_LINEAR=adaptive \
  PA_D3DV3_LINEAR_TABLE="$PWD/.benchmarks/phase5/candidate-linear-1024.json" \
  "$py" pa.py d3dv3 phase5 "$mesh" 2026 --resolution 1536

# MatLat with the independently validated BF16 table.
PA_MATLAT_LINEAR_TABLE="$PWD/.benchmarks/phase5/matlat-linear.json" \
  "$py" pa.py matlat name mesh.obj --prompt 'description' --seed 42 --steps 30
```

To reproduce the Phase 5.1 isolation matrix, run `dev/run_phase51_variants.py` with the same image, coarse mesh and output root, then `dev/compare_phase51_variants.py` and `dev/summarize_phase51_performance.py` on its `matrix.json`. All three tools skip runs that already have a successful `run.json`.
