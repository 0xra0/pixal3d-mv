# FlashAttention for gfx1030 (RX 6800) — setup, fix log and measurements

Date: 2026-12-06. Everything below was done on this machine (Ryzen 7 5700X, RX 6800 16 GB,
Void Linux, ROCm 10.2 userland in /opt/rocm, torch 2.12.0+rocm7.2 in /mnt/ssd/conda-envs/ComfyUI).

## What was broken (found on the way)

The rig could not even import torch — ComfyUI was down entirely:

1. `torch/lib/*.so` in site-packages were symlinks to a deleted `/mnt/sata/anaconda3/envs/ComfyUI`
   (env was moved to /mnt/ssd). Fixed the symlinks; then `torch/include` turned out to be the same
   broken symlink (stripped env).
2. The installed torch is a **2.12.0 build for ROCm 7.2** (`torch.version.hip=7.2.26053`) whose
   RUNPATH is `$ORIGIN:/opt/rocm-7.2.0/lib:/opt/rocm/lib64:/opt/rocm/lib`. The system ROCm was
   upgraded to 10.2 on Nov 24, which deleted `/opt/rocm-7.2.0` — taking `libhipblaslt.so.1` and
   `libaotriton_v2.so.0.10.0` with it. torch hard-NEEDs both → ImportError.
3. `libtorch_cpu.so` and `libtorch_python.so` were from **mismatched builds** (CPU lib built with
   MPI/blis, python lib expecting its `_ZTIN4c10d15ProcessGroupMPIE` typeinfo) → undefined symbol.
4. The env's own `lib/libstdc++.so.6` (GLIBCXX up to 3.4.33) shadowed the system 6.0.36 that
   /opt/rocm 10.2's libs need (GLIBCXX_3.4.35).

## The fix: make torch self-contained from the official wheel

- Downloaded the official `torch-2.12.0+rocm7.2` wheel (6.2 GB,
  `dev/wheels/torch-2.12.0+rocm7.2-cp312-cp312-manylinux_2_28_x86_64.whl`, kept for recovery).
- Copied its **entire `torch/lib`** (all bundled ROCm 7.2 libs incl. libhipblaslt, libaotriton_v2,
  librocblas+TensileLibrary, MIOpen, aotriton.images, ~6.3 GB) into site-packages `torch/lib` as
  real files. Wheel libs carry `RPATH=$ORIGIN`, so torch now imports with **no LD_LIBRARY_PATH
  tricks** and survives future system ROCm upgrades. Old broken symlinks archived in
  `torch/lib/.bak-mixed-20261206/`.
- Also copied the wheel's `torch/include` into site-packages, and pointed the conda env's
  `$PREFIX/include/{ATen,c10,caffe2,torch}` at those headers via symlinks (the stale May-2026
  copies there broke `#pragma once` dedup and are archived in
  `include/.torch-headers-old-20261206/`).

Result: `import torch` works, fp16 matmul on the GPU works, ComfyUI boots.

## flash-attention-rdna2 (2kiss) — build and install

Checkout: `dev/flash-attention-rdna2` (upstream main, 2026-07-20). Upstream ships only Windows
PowerShell build scripts; the kernels are plain HIP and the repo already carries hipified host
files, so a Linux build needed only:

- `package/setup_linux.py` — same sources as upstream `setup.py`, with `-std=c++17` instead of
  `/std:c++17` plus explicit `-I<torch>/include` and `-I/opt/rocm-7.2.0/include` (torch 2.12's
  `cpp_extension.include_paths()` no longer emits the plain torch include dir, and ROCm 10.2 no
  longer ships hipBLASLt headers — they were generated from ROCm/rocm-libraries@ad84daa into
  `/opt/rocm-7.2.0/include/hipblaslt`).
- **Upstream ABI bug found and fixed**: `kernels/backward.hip` defines an extra trailing
  `int probe;` in `BwdParams` that the shipped host header `package/csrc/fa_iface.h` lacked.
  The host passes the struct by value, so the kernel read 4 bytes of stack garbage for `probe`
  — and `probe=1` means "skip the second GEMM, result is wrong". Symptom: forward/varlen/decode
  exact, backward wrong by O(1). Fixed in `fa_iface.h` (field added, zero-init by `BwdParams pr{}`).
  The standalone `hipcc backward.hip -DFA_STANDALONE` gate was green all along, which localized
  the bug to the wrapper ABI.
- Install: `dev/fable_attn_build.sh build|install` — builds `fable_attn._C` with
  `PYTORCH_ROCM_ARCH=gfx1030`, stages `fable_attn` 0.2.0 plus the compat distribution
  `flash_attn` 2.8.3+fable.0.2.0 (upstream package name so `transformers`/ComfyUI metadata
  checks pass). The previously installed dead upstream `flash_attn 2.8.3.post1` is archived in
  `site-packages/.replaced-*`.

Gates: `package/tests/run_checks.py` — **ALL GREEN** (fp64-oracle parity for every head_dim,
mask, window, GQA, varlen, paged KV cache, backward, determinism, install_as_flash_attn).

## torch-rdna2 (unixyo) — build and install

Checkout: `dev/torch-rdna2`, installed editable (`pip install --no-build-isolation --no-deps -e .`).

- Build: `scripts/build.py --jobs 6` produced `librdna2_kernels.so` (52.7 MB, 3258 code objects,
  links ONLY `libamdhip64.so.7` + C runtime) and the host-g++ `_C.abi3.so`.
- One accommodation: the newer ROCm 10.2 clang reallocates a few **SGPR** spills in
  `diffusion/rdna2_attention_v{3,4}.hip` that the author's toolchain did not produce (VGPR/scratch
  stay at 0). Gated behind `TR2_ALLOW_SGPR_SPILL=1` in `scripts/build.py` and
  `tests/test_build_gate.py`; VGPR spills and scratch still fail the gate hard.
- Tests: **140/140 OK**. `python -m torch_rdna2 doctor`: gfx1030 tier=universal_rdna2, 60 CU
  verified, MIOpen guards OK.

## Measured speed (fp16, RX 6800)

`dev/bench_fa_gfx1030.py` (one process per case, explicit fp32 chunked oracle):

| case | torch SDPA | fable_attn | torch_rdna2 |
|---|---|---|---|
| B2 H24 S4096 D128 full | 113.8 ms (3.6 TF/s) | 31.2 ms (13.2 TF/s) | **27.7 ms (14.9 TF/s)** |
| B2 H24 S4096 D128 causal | 135.7 ms (1.5 TF/s) | 17.4 ms (11.9 TF/s) | **14.5 ms (14.2 TF/s)** |
| B1 H16 S8192 D128 full | 168.2 ms (3.3 TF/s) | 44.5 ms (12.4 TF/s) | **37.4 ms (14.7 TF/s)** |
| B1 H16 S8192 D128 causal | 199.2 ms (1.4 TF/s) | 22.7 ms (12.1 TF/s) | **18.8 ms (14.6 TF/s)** |
| B4 H10 S1024 D64 causal | 5.96 ms (0.9 TF/s) | 1.03 ms (5.2 TF/s) | **0.70 ms (7.7 TF/s)** |
| B1 H24 S2048 D128 causal | 23.7 ms (1.1 TF/s) | 2.40 ms (10.8 TF/s) | **1.90 ms (13.6 TF/s)** |

Accuracy vs the fp32 oracle is at fp16-rounding level for all three (max err ≤ 1.3e-3 on |out|<4).
torch_rdna2 is fastest everywhere; fable_attn adds the full FA-2 surface (varlen, paged KV,
backward, rotary) that ComfyUI/transformers call directly.

### End-to-end A/B through the real pipeline

**Qwen-Image 2.1 front view (warm server, same prompt):**

| attention path | generation time |
|---|---|
| default `sub quadratic` (ComfyUI custom path, no SDPA) | **348 s** |
| `--use-flash-attention` (fable_attn via ComfyUI wrapper) | 874 s — **2.5× SLOWER** |
| `--use-pytorch-cross-attention` (+ torch_rdna2 bridge) | 381–383 s |

Why flash loses here: Qwen-Image attention passes masks; ComfyUI's `attention_flash` refuses
masks (`Mask must not be set for Flash attention`, 64 exceptions per run) and falls back to SDPA
with full logging overhead. The winning kernel never gets the masked calls.
The torch_rdna2 bridge changes nothing for Qwen-Image because its default path never calls SDPA
(and its SDPA calls are fp32 — the bridge is fp16-only by default).

**Pixal3D/Trellis2 mesh stage (`pa.py mesh lantern`, same views, warm caches):**

| config | GPU prompt time |
|---|---|
| default (no bridge) | **12:43 (763 s)** |
| torch_rdna2 bridge, run 1 (first mesh on the fixed torch) | 24:02 (1442 s) |
| torch_rdna2 bridge, run 2 (warm) | 18:55 (1135 s) — still **1.5× slower** |

Why: the Trellis2/Pixal3D checkpoints are **BF16** (`*_bf16_mv_Q8_0.gguf`). The bridge's fp16-only
override declines every call, and its `_fused_sdp_choice` implementation steers declined calls to
`SDPBackend.MATH` — worse than the native choice for these shapes. The bridge is therefore
**opt-in** (`PA_RDNA2_BRIDGE=1`) and only makes sense for fp16 models/custom nodes; with
`sdpa_allow_bf16_fp32=True` bf16 could be routed through FP16-compute, which torch-rdna2 itself
does not recommend as a default (accuracy tradeoff).

**Ideogram 4.6 Dev GGUF Q8_0 (`pa.py ideo` / `dev/ideogram_multiview.py`, 1024², turbo 12 steps):**

| attention path | step time |
|---|---|
| default `sub quadratic` | **9.8 s/step** (277 s prompt) |
| `--use-flash-attention` (`PA_FLASH_ATTN=1`) | **42.0 s/step** — **4.3× slower** |

No `Flash Attention failed` warnings appeared, so ComfyUI did call `fable_attn`; its BF16
packed-sequence kernel is simply much slower than the sub-quadratic path at this shape.
Keep flash off for Ideogram 4.6 as well.

**Fastest measured pipeline config = stock ComfyUI defaults** (sub-quadratic attention, no flags):
front 348 s, mesh 12:43, Ideogram 4.6 9.8 s/step.

## Integration decisions (as wired now)

- `launch_comfy_qwen.sh`: **no attention flag by default** (sub-quadratic attention is the
  fastest measured path for both pipeline stages and Ideogram 4.6). `PA_FLASH_ATTN=1` opts into
  `--use-flash-attention` for maskless models that benefit from it.
- `/mnt/ssd/ComfyUI/custom_nodes/torch_rdna2_gfx1030_bridge.py`: **off by default**
  (`PA_RDNA2_BRIDGE=1` enables). It accelerates fp16 SDPA callers only; the bf16 Trellis2 models
  lose with it (see mesh A/B above). Delete the file to remove the option entirely.
- `pa.py check` gained a flash-attention line (probes `flash_attn` import + a real kernel call
  on the GPU; `2.8.3+fable.0.2.0 ok`).

## Two more rig breakages found (and fixed) during the mesh A/B

1. **Python TLS was broken machine-wide for the conda env**: the env's OpenSSL was compiled
   against the old `/mnt/sata/anaconda3/envs/ComfyUI` prefix, so `ssl.get_default_verify_paths()`
   pointed at a deleted `cert.pem` — every python HTTPS fetch failed (`torch.hub`, ComfyUI-Manager,
   anything urllib). Fixed with `export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` in
   `launch_best_cpu_vae.sh`.
2. **Real NAF (TRELLIS2_REAL_NAF=1) could not load**: `torch.hub.load("valeoai/NAF")` failed on
   GitHub API rate-limit (torch 2.12 hub bug: `KeyError: 'Authorization'` in
   `_validate_not_a_forked_repo`) and the node's local fallback looks at
   `~/.cache/torch/hub/valeoai_NAF_main` while this box's hub dir is `$XDG_CACHE_HOME/torch/hub`.
   Fixed without touching Trellis2 code: the repo is cloned and `naf_release.pth` downloaded into
   the hub cache (both `~/.cache/torch/hub/` and `$XDG_CACHE_HOME/torch/hub/` have
   `valeoai_NAF_main` + `checkpoints/naf_release.pth`). With `TRELLIS2_NAF_STRICT=1` the mesh stage
   refused to run without this — it now loads (`[Trellis2] NAF ready: type=NAF`).

After these two fixes, full mesh runs complete end-to-end: `pa.py mesh lantern` produced
`lantern_0000N_.glb`, QA/judge JSON+PNG and `GameAssets/lantern/review.html`.

## 2026-12-06 later: natten default switched to the packaged natten-rocm

The Trellis2 real-NAF path now uses the packaged **natten-rocm** drop-in
(github.com/0xra0/natten-rocm, v0.21.0, installed editable in the env) instead of the inline
`_natten_flex.py` shim in the Trellis2 checkout:

- `launch_comfy_qwen.sh` default: `TRELLIS2_NATTEN_IMPL=rocm` (`flex` and `shim` still selectable).
- `image_conditioned_proj.py` accepts `rocm`/`auto` → `import natten; natten.install()`.
- `pa_runtime.NAF_ENV` accepts `rocm` or `flex` for the strict-NAF preflight.
- `pa.py check` gained a natten line (`0.21.0 flex`).
- Upstream fixes applied in the clone: `pyproject.toml` gained `requires-python` (pip metadata
  generation failed without it), and `natten/patch.py` `install()` is now re-entrant — the second
  NAF instantiation re-imports the patched module from `sys.modules` and calls `install()` again,
  which previously died with `AttributeError: module 'natten' has no attribute 'install'`.
- Validation: packaged `na2d` is **bitwise identical** to the inline `_natten_flex` at pipeline
  shapes (H64/K7/d2, H128/K9/d14, H96/K7/d6 — max diff 0.000e+00); paired same-seed mesh A/B:
  **986 s (rocm) vs 1008 s (inline flex)** — within run noise; both builds passed the quality
  gates. The two pre-existing repo test quirks (`test_bands.py` small-band guard edge case,
  `test_module_forward_cpu` — flex_attention has no CPU path here) do not affect the pipeline.

## Recovery notes

- torch libs: rerun `dev/extract_rocm72.sh` (extracts from the kept wheel) if `torch/lib` is ever
  wiped again; the env is self-contained afterwards.
- fable_attn rebuild: `dev/fable_attn_build.sh build && dev/fable_attn_build.sh install`.
- torch-rdna2 rebuild: `TR2_ALLOW_SGPR_SPILL=1 python -B scripts/build.py --jobs 6` in its checkout.
