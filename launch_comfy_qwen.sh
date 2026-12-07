#!/usr/bin/env bash
set -euo pipefail
# Your normal ComfyUI launch plus --cache-none, which is what stops Qwen filling RAM and
# hanging at "Requested to load QwenImage21" (see README.md). All flags live in
# /mnt/ssd/ComfyUI/launch_best_cpu_vae.sh - keep them there, this stays an env line plus one exec.
# COMFY_PORT is shared with pa.py's URL, so export it once to move the port.
# Real NAF via FlexAttention (FP32); without these Trellis2 falls back to bilinear DummyNAF on AMD.
# TRELLIS2_NATTEN_IMPL=rocm (default): the packaged natten-rocm drop-in (github.com/0xra0/natten-rocm,
# installed in the env). "flex" = the inline _natten_flex.py in the Trellis2 checkout (bitwise-identical
# to rocm at pipeline shapes), "shim" = pure-torch chunked fallback.
# TRELLIS2_NAF_STRICT=1 turns every bilinear stand-in (DummyNAF, CPU bilinear projection) into an error;
# pa.py mesh reads this server's environment and refuses to submit without it.
export TRELLIS2_REAL_NAF="${TRELLIS2_REAL_NAF:-1}" TRELLIS2_NATTEN_IMPL="${TRELLIS2_NATTEN_IMPL:-rocm}"
# MIOPEN_FIND_MODE=3 (fast find): gfx1030 MIOpen's default algo cache picks WRONG
# convolution algos for some shapes (BEN3's DPT head: first call right, cached
# calls wrong by 3.37 max, nondeterministic per-process). Fast-find is exact:
# BEN3 mask IoU vs alpha 0.84-0.94 and rerun-identical. Costs nothing.
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-3}"
# MediaPipe's face landmarker (SAFE-Hair) initialises a GL context even on the CPU
# delegate and aborts the whole server with X11 GLX BadAccess on this rig. CPU only.
export MEDIAPIPE_DISABLE_GPU="${MEDIAPIPE_DISABLE_GPU:-1}"
# MediaPipe's landmarker still initialises an EGL/GLX context inside the server and
# the X11 GLX access either kills the server or deadlocks the node (X Error BadAccess).
# Nothing else in this stack needs X11, so drop the display for the server process.
unset DISPLAY
export TRELLIS2_NAF_STRICT="${TRELLIS2_NAF_STRICT:-1}"
# FlashAttention for gfx1030 (fable_attn HIP kernels) is installed, but ComfyUI's
# --use-flash-attention path REFUSES masks and pays an exception per masked call —
# a measured 2.5x SLOWDOWN on Qwen-Image (874 s vs 348 s, see dev/FLASH_ATTENTION_GFX1030.md).
# Keep it off by default; PA_FLASH_ATTN=1 opts in for maskless models.
FLASH_ARGS=()
if [ "${PA_FLASH_ATTN:-0}" = "1" ]; then FLASH_ARGS=(--use-flash-attention); fi
exec /mnt/ssd/ComfyUI/launch_best_cpu_vae.sh --cache-none --disable-smart-memory "${FLASH_ARGS[@]}" "$@"
