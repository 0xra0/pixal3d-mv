# Direct3D-V3 Phase 4 on gfx1030

The GPU available for this work is a Navi 21 RX 6800 with 60 CUs and 16 GiB, PCI subsystem `148c:2407`. The requested RX 6800 XT has 72 CUs. The results below are for the local RX 6800. PyTorch reports 30 WGPs, PyTorch 2.12.0, HIP 7.2.26053 and bundled rocBLAS 5.2.0.dabb6df2b9. Build logs identify the separately installed ROCm 10.2 HIP toolchain.

## Historical 1536 regression

Both Phase 2 and Phase 3 already ran the 1536 denoiser in BF16. The sparse inputs had 23,873 and 23,929 tokens respectively, a 0.23% change. At the precision of the progress logs, Phase 2 took 496 s to sample and 509 s for stage 1536. Phase 3 took 678 s to sample and 688 s for stage 1536. Step 6 alone took about 206 s in Phase 3, against 33 s in Phase 2 and 34 s in the other Phase 3 profile. The remaining Phase 3 steps were 32–34 s each. About 172–173 s of the 179 s delta came from that one stall. The historical evidence comes from progress logs, leaving the system-level cause unresolved. The historical 902 s measures the sum of stage timings, before final export and separate from model initialization.

The new full reference run had an independent stall at step 4. It took 45.56 s while other steps ran in 32.65–33.79 s. Six successive two-second samples during step 4 showed GPU utilization from 6% down to 0%, while the host's 10-second full I/O pressure average rose from 29.11% to 49.06%. The fixed-geometry baseline stayed within 33.78–34.24 s across all 15 steps. The new telemetry establishes that the GPU can go idle during host pressure on the current workload. The earlier 206-second step has timing evidence only. [Full reference telemetry](../.benchmarks/phase4/full-baseline/telemetry.jsonl)

A two-step reference replay from the FP32-derived 1024 cache produced the historical 23,873-token shape and ran its second BF16 step in 32.96 s. The corresponding BF16-derived replay had 23,904 tokens and took 34.06 s for the second step. [FP32-derived geometry control](../.benchmarks/phase4/prior-geometry-profile/timings.json)

## Representative 1536 trace

Two BF16 sampling steps from the same 1024 mesh used for the A/B run, with 23,904 sparse patches and 9,221 reference tokens. The trace truncates sampling to two steps for inspection. The A/B timings use the original 15 steps and CFG settings. Kineto recorded 15,044 GPU dispatches with 68.27 s of GPU kernel time. The first and second step host timestamps were 35.87 s and 34.06 s. Synchronized initial model loading was 163.21 s on this cold invocation. Image encoding was 12.20 s, including 8.48 s of DINO attention, voxelization 1.81 s and mesh extraction 1.06 s. Encoder offload was 0.18 s for 1.68 GB and denoiser offload 1.01 s for 2.49 GB. These costs are outside the sampling steps. [Trace and exact shape summary](../.benchmarks/phase4/bf16-1536.summary.json)

| GPU work in two steps | Dispatches | GPU seconds |
| --- | ---: | ---: |
| GEMMs and linear bias copies | 3,536 | 48.460 |
| Most frequent Tensile BF16 kernel, `MT64x32x8` | 1,516 | 47.963 |
| D96 cross-attention | 68 | 7.658 |
| D96 regular and shifted self-attention | 152 | 7.259 |
| LayerNorm | 624 | 2.289 |
| RMSNorm | 288 | 0.714 |
| Complex RoPE rotation and phase kernels | 228 | 0.120 |
| GELU, including the trunk and pixel MLPs | 264 | 0.104 |
| SiLU | 452 | 0.006 |

The D96 varlen attention uses the locally installed Fable `flash_attn` implementation. The trunk has 17 blocks, each with two split-head spatial windows and one cross-attention dispatch. The two decoder blocks each add two window-attention dispatches. Spatial sparsity is implemented by token selection, sorting, gather/scatter and packed attention. Sparse convolution accounted for zero dispatches. GPU `aten::index` took 88.9 ms over the two steps. Kineto recorded 783.5 ms in `copy_` GPU dispatches, 435.8 ms in concatenations, and 14,548 GPU allocation events totaling 576.8 GB of logical allocated bytes over the trace. Allocator reuse limits live memory to a much smaller quantity. The largest recorded allocation was 391.6 MB. The FP32 RoPE and normalization inputs, transposes, contiguous gathers, bias broadcasts and decoder modulation workspaces explain much of the transient traffic.

The 363 `hipMemcpyWithStream` calls consumed 66.30 s of host API duration. This overlaps the GPU kernels. The host repeatedly waits for outstanding work while creating sequence-length metadata, partitioning sparse windows, and copying scalars. GPU dispatch occupancy was 68.27 s across about 70.9 s of measured sampling, leaving little room for a launch-only optimization in this trace. The main 23,904×1,536×1,536 GEMM performs about 113 GFLOP with a minimum of 152 MB of operand and output traffic. Its arithmetic intensity and the SGEMM timings motivated targeting GEMM execution first. The byte figure is a lower bound based on operand and output sizes.

Separate rocprofv3 `FETCH_SIZE` and `WRITE_SIZE` passes on that GEMM measured roughly 528 MB read and 75 MB written per BF16 dispatch, with an estimated 20 GB/s combined rate. SGEMM read roughly 1,296 MB and wrote 146 MB per dispatch, at an estimated 145 GB/s combined. The figures cover GEMM dispatches and exclude the widening and output casts. Both rates sit below the RX 6800's nominal 512 GB/s interface bandwidth. The faster SGEMM moves more memory per dispatch, which supports prioritizing the execution path and tile utilization. [Memory counters](../.benchmarks/phase4/pmc-split/summary.json)

### GEMMs

`M,N,K` below are the PyTorch row-major dimensions for `X @ W.T`. Activations are contiguous `[M,K]` with strides `[K,1]`. Stored weights are contiguous `[N,K]`, giving the `[K,N]` view strides `[1,K]`. rocBLAS presents these as `T,N` on `(N,M,K)`, `lda=ldb=K`, `ldc=ldd=N`, `alpha=1`, BF16 A/B/C/D and FP32 accumulation. `beta=1` reads broadcast bias for `addmm`; `beta=0` applies to `mm`. The raw replay log includes the short decoder tail, per-pixel MLP and timestep GEMMs, plus the separate FP16 encoder operations. [rocBLAS replay log](../.benchmarks/phase4/bf16-1536.rocblas.bench)

| M,N,K | Work | GEMM calls | Cumulative GPU seconds |
| --- | --- | ---: | ---: |
| 23,904, 1,536, 1,536 | Q/K/V, outputs and related 1,536-wide projections | 440 | 15.403 |
| 23,904, 6,144, 1,536 | Trunk MLP expansion | 68 | 8.766 |
| 1,024, 24,576, 1,536 | Decoder AdaLN modulation | 368 | 8.080 |
| 23,904, 1,536, 6,144 | Trunk MLP contraction | 68 | 7.413 |
| 9,221, 1,536, 5,120 | Cross-attention reference K/V | 136 | 4.905 |
| 23,904, 1,536, 3,072 | Skip projections | 32 | 1.908 |

## torch-rdna2 audit and selection

| Operator | Captured workload and numerical contract |
| --- | --- |
| INT8 and GGUF linears | `int8_gemm_dequant`, ConvRot and Q8×W4 use integer dot products and scale/dequantization. These kernels change the input numerical contract even with BF16 output. |
| SDPA and packed FlashAttention | The packed varlen API takes D64/D128, while Direct3D uses D96. The BF16 fast paths convert operands to FP16 in applicable kernels. The existing D96 Fable path already handles the model's packed inputs. |
| Block and brick sparse attention | Sage paths approximate QK with INT8 and use FP16 PV. The model already builds exact sparse windows and uses varlen attention over their packed tokens. |
| Fused head RMSNorm/RoPE | Accepts BF16, widens to FP32 and applies RMSNorm before split-half rotation. Direct3D uses interleaved complex rotation, casts to BF16, then applies RMSNorm. The order, pairing and rounding point differ. The standalone native RMSNorm fast path is FP16. |
| Causal convolution and direct convolutions | The native FP16 kernels have no matching convolution dispatch in the 1536 denoiser. |
| Experimental Wave32 BF16 linear | Packed 16-byte BF16 loads, LDS grouping along K, 128×64 output tile and 8×4 per-lane accumulation. The compiler reported 62 VGPRs, 6,144 bytes of LDS, zero spill, and zero scratch. It beat tuned BF16 rocBLAS on the measured shapes. FP32 rocBLAS SGEMM including widening and final BF16 conversion beat it on all eight measured shapes. |

The selected implementation uses the optimized rocBLAS SGEMM already available through PyTorch. BF16 inputs and checkpoint weights are widened without losing information. Bias stays in FP32 up to the single BF16 output rounding. Projection, GELU and the rest of the model keep their existing BF16 boundaries. SGEMM can change the FP32 summation order. The benchmark compares the default BF16 path, tuned BF16 rocBLAS, packed BF16 NN, SGEMM with runtime widening or prepacked FP32 weights, and the Wave32 prototype. Storing full FP32 weights gives only a small extra kernel speedup, so production uses temporary widening and lets the PyTorch allocator reuse storage. The projection policy covers the observed large trunk, reference and full decoder chunk geometries. Small projections and other shapes use the standard linear path. [Kernel timings and numerical errors](../.benchmarks/phase4/linear.json)

The widened two-step trace measured 37.24 s of GPU dispatch time. Linear GEMMs and bias copies dropped from 48.46 s to 16.24 s. `copy_` kernels increased from 0.78 s to 1.97 s as the widening and rounding work moved outside GEMM. Cross- and self-attention together stayed at about 14.9 s. [Widened trace summary](../.benchmarks/phase4/widened-profile/summary.json)

## Paired validation

Both runs used the same cached BF16 stage-1024 GLB, reference alpha image, seed 2026, 15 steps, guidance 4.0, CFG interval `[0.1, 0.9]`, clamp `[-1, 1]`, and HIP voxelizer. The widened run dispatched 11,100 selected projections. Run wall time includes model initialization, stage work and final GLB export. The outer harness also includes process startup and SDF serialization. [Paired report](../.benchmarks/phase4/quality.json)

| Metric | Reference BF16 | Widened BF16 | Speedup |
| --- | ---: | ---: | ---: |
| First complete denoising step | 34.24 s | 19.14 s | 1.79× |
| Steady median step | 33.91 s | 18.70 s | 1.81× |
| All 15 denoising steps | 510.19 s | 281.65 s | 1.81× |
| 1536 stage | 523.57 s | 294.27 s | 1.78× |
| Cached replay wall time | 533.25 s | 303.77 s | 1.76× |
| PyTorch peak allocated VRAM | 8.09 GB | 8.09 GB | |
| PyTorch peak reserved VRAM | 8.25 GB | 8.25 GB | |
| Sampled whole-device peak VRAM | 9.13 GB | 9.12 GB | |
| Peak host RSS | 12.272 GiB | 12.272 GiB | |

Identical sparse coordinates cover 12,238,848 SDF values. Both outputs had zero NaN or Inf. The SDF RMSE was 0.00358, p95 absolute error 0.0078125, maximum absolute error 0.1992, and sign changes 0.136%. The bidirectional p95 surface deviation was at most 0.0000206 model units, or 0.00198% of the bounding-box diagonal, from 50,000 samples per direction. Paired silhouette IoU was 0.999924 front/back and 0.999595 side. Front IoU against the reference alpha was 0.84037 versus 0.84040. The four-view render shows the same frame, relief and narrow side profile. The top row is the reference and the bottom row is the candidate. [Paired renders](../.benchmarks/phase4/quality.png)

The candidate produced 3,712,618 faces versus 3,715,170 for the reference, a 0.069% decrease. Both meshes were non-watertight. Boundary edges went from 26 to 21, nonmanifold edges from 412 to 431, connected vertex components from 1,243 to 1,284, and Euler characteristic from −14,790 to −14,859. Largest-component vertex share was 98.83% versus 98.85%. The optimization preserves close geometry on this asset, with measurable topology differences. [Topology metrics](../.benchmarks/phase4/quality.json)

The second widened replay had a 293.87 s stage, 281.52 s denoising and the same 18.70 s steady-step median. The two replays produced byte-identical SDF archives and GLBs. All four silhouette IoUs were 1.0, and topology counts were identical. [Repeatability report](../.benchmarks/phase4/stability.json)

### Full cascade

Both runs started from the original coarse mesh with the same image and settings. The generated stage-1024 meshes yielded 23,941 and 23,939 stage-1536 tokens, respectively. The cached replay above controls the 1536 input for the strict comparison. Model loading varied across the full runs, so stage totals give the controlled throughput comparison. [Full cascade report](../.benchmarks/phase4/full-quality.json)

| Metric | Reference BF16 | Widened BF16 |
| --- | ---: | ---: |
| 512 stage | 21.83 s | 21.70 s |
| 1024 stage | 196.39 s | 196.28 s |
| 1536 stage | 525.74 s | 292.39 s |
| All three stages | 743.97 s | 510.37 s |
| Model load | 92.02 s | 45.34 s |
| Total wall time, including model load and export | 841.81 s | 558.25 s |
| PyTorch peak allocated VRAM | 8.158 GB | 8.158 GB |
| Peak host RSS | 19.272 GiB | 19.288 GiB |

Widened projection reduced the full cascade stage total by 233.60 s, or 31.4%. Wall time was 1.51× faster in these invocations. The 512 and 1024 timing differences together were 0.25 s. [Reference timings](../.benchmarks/phase4/full-baseline/timings.json) · [Widened timings](../.benchmarks/phase4/full-widened/timings.json)

The full cascade outputs had paired front IoU 0.99769, paired side IoU 0.99248, maximum bidirectional p95 deviation 0.0494% of the bounding-box diagonal, and 3,875,006 versus 3,743,644 faces. These measurements include changes in the independently generated intermediate meshes. [Full cascade renders](../.benchmarks/phase4/full-quality.png)

## Production selection

`PA_D3DV3_LINEAR=widened` enables the measured torch-rdna2 operator through the existing `pa.py d3dv3` entry point. The default selects the reference BF16 path. The opt-in applies at 1536 on gfx1030, inside the shape and precision constraints above. The HIP voxelizer, HIP rasterizer, stage dtypes, fallback policies and generation parameters follow the existing pipeline. The requested XT needs its own performance and quality measurements before changing the default there.

The regression run passed 41 tests covering widened BF16 exponent range, dispatch and restoration, the native Wave32 tail, the HIP voxelizer, the HIP rasterizer and Hi3D. [Pytest log](../.benchmarks/phase4/regressions.log)

## Reproduction

Run from the project root with the existing Direct3D model and ROCm environment. The cached geometry, reference image and coarse mesh used in the experiment are in `.benchmarks/phase4/inputs`. Each benchmark run writes an input hash, command, stage and step timings, resource peaks and sysfs telemetry. Output directories must be new.

```bash
export PYTHONPATH="$PWD/dev/d3dv3/Direct3D-V3:/mnt/ssd/ComfyUI/.runtime-deps"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=/mnt/ssd/conda-envs/ComfyUI/bin/python3.12
inputs=.benchmarks/phase4/inputs

PA_D3DV3_LINEAR=reference "$py" dev/d3dv3/bench_phase4.py \
  "$inputs/front.png" "$inputs/cached-1024-bf16.glb" .benchmarks/phase4/repro-baseline \
  --cached-1024 --save-sdf
PA_D3DV3_LINEAR=widened "$py" dev/d3dv3/bench_phase4.py \
  "$inputs/front.png" "$inputs/cached-1024-bf16.glb" .benchmarks/phase4/repro-widened \
  --cached-1024 --save-sdf
"$py" dev/d3dv3/compare_phase4.py .benchmarks/phase4/repro-baseline \
  .benchmarks/phase4/repro-widened "$inputs/front.png" .benchmarks/phase4/repro-quality.json
```

For full cascade timings, pass `"$inputs/coarse.glb"` and omit `--cached-1024`. For a short GPU trace, add `--trace-steps 2` to a cached replay. Its output includes a Chrome GPU trace and rocBLAS replay arguments.

```bash
"$py" dev/d3dv3/summarize_phase4_trace.py \
  .benchmarks/phase4/repro-profile/torch.json .benchmarks/phase4/repro-profile/rocblas.bench \
  .benchmarks/phase4/repro-profile/summary.json --d3dv3-depth 17

"$py" dev/torch-rdna2/scripts/build_bf16_linear.py
PYTHONPATH="$PWD/dev/torch-rdna2/python" "$py" dev/torch-rdna2/scripts/bench_bf16_linear.py \
  --tune --shape 1024,24576,1536,1 --shape 23904,1536,1536,0 \
  --shape 23904,6144,1536,1 --shape 23904,1536,6144,1 --shape 9221,1536,5120,0 \
  --shape 1024,1536,4096,1 --shape 1024,4096,1536,1 --shape 23904,1536,3072,1 \
  --output .benchmarks/phase4/repro-linear.json

PYTHONPATH="$PWD/dev/torch-rdna2/python" /opt/rocm/bin/rocprofv3 \
  --pmc FETCH_SIZE --pmc WRITE_SIZE --kernel-include-regex 'Cijk_Alik_Bljk_' \
  --output-format csv --output-directory .benchmarks/phase4/repro-pmc --output-file linear \
  -- "$py" dev/torch-rdna2/scripts/bench_bf16_linear.py --shape 23904,1536,1536,0 \
  --repeats 1 --output .benchmarks/phase4/repro-pmc-linear.json

"$py" -m pytest -q tests/test_d3dv3_phase4.py tests/test_hip_voxelizer.py \
  tests/test_supratex.py tests/test_hi3d.py
```
