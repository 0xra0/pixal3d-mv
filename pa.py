"""PixelArtistry Pixal3D multiview pipeline: image or text -> turnaround sheet -> 4 views -> GLB.
ComfyUI must be running with --cache-none (launch_comfy_qwen.sh). See README.md.

  pa.py front <name> "<object description>" [seed]     text -> front view (01, ~4 min)
  pa.py sheet <name> <front.png> "<object description>" [seed]   front view -> 2048x1024 turnaround sheet (02, ~10 min)
  pa.py split <name> <sheet.png>                        sheet -> ComfyUI/input/<name>_views/{front,left,back,right}.png
                                                        (halo removed; views_qa.json = mirror/scale consistency check)
  pa.py views <name> <front.png> "<object description>" [seed]   left/back/right generated one by one from the
                                                        front (shared seed), cut out, scaled to the front's height
  pa.py mesh  <name> [seed] [--tries N] [mesh flags]     4 views -> original GLB + automatic production GameAssets/<name>/
                                                        (refuses a server without strict real NAF; scores each GLB
                                                        against the views; --tries N rerolls failing GLBs, keeps the best)
  pa.py retarget <name> <rig.glb> <motion.bvh>        Mixamo humanoid + FloodDiffusion2 or Kimodo SOMA -> GLB and
                                                        Blender scene in output/Retarget/<name>/ (requires Blender)
  pa.py flooddiffusion2 <name> "<motion>" ["<next motion>" ...] [--frames N] [--seed N] [--rig rig.glb]
                                                        Text -> BVH, MP4 and NPZ in output/FloodDiffusion2/<name>/
                                                        (standalone, run setup_flooddiffusion2.sh once first)
  pa.py hymotion <name> "<motion>" [--rig mixamo.glb] [--model lite|standard] [--duration N] [--seed N]
                                                        Tencent HY-Motion 1.0 text -> 3D motion in output/HYMotion/<name>/
                                                        (NPZ + FBX, animated GLB with --rig; run setup_hymotion.sh once first)
  pa.py kimodo <name> ["<motion>"] [--constraints FILE] [--duration N] [--seed N] [--bvh] [--rig character.glb]
                                                        NVIDIA Kimodo text and/or constraints -> output/Kimodo/<name>/
                                                        (NPZ + BVH/CSV; run setup_kimodo.sh once first)
  pa.py hunyuanpart <name> <mesh.glb|obj|ply|stl> [--points N] [--prompts N] [--prompt-bs N] [--xpart]
                                                        P3-SAM segmentation and optional XPart reconstruction
                                                        in ComfyUI/output/Hunyuan3D-Part/<name>/ (setup_hunyuanpart.sh)
  pa.py meshanythingv2 <name> <dense.glb|obj|ply|stl> [--mc] [--mc-level 7|8] [--seed N] [--sampling]
                                                        Dense mesh -> artist-style low-poly GLB in
                                                        ComfyUI/output/MeshAnythingV2/<name>/
                                                        (standalone, run setup_meshanythingv2.sh once first)
  pa.py garmentgen <name> [--image front.png] [--text "..."] [--precision bf16|fp16|fp32] [--resolution N]
                                                        SwiftTailor text/image -> sewing pattern -> garment GLB in
                                                        ComfyUI/output/GarmentGen/<name>/
                                                        (standalone, run setup_garmentgen.sh once first)
  pa.py garmentparticles <name> [--text "..."] [--mode text|uncond] [--samples N] [--steps N]
                                                        GarmentParticles text/uncond -> 3D particle clouds and
                                                        sewing patterns in ComfyUI/output/GarmentParticles/<name>/
                                                        (standalone, run setup_garmentparticles.sh once first)
  pa.py matlat <name> <mesh.glb|obj> --prompt "..." [--steps N] [--guidance F] [--seed N]
                                                        MatLat mesh + text -> PBR-textured GLB in
                                                        ComfyUI/output/MatLat/<name>/
                                                        (standalone, run setup_matlat.sh once first)
  pa.py infinigen <name> <generator> [generator ...] [--seed N] [--threads N] [--keep-obj]
                                                        Infinigen generator chain + seed -> procedural PBR GLB in
                                                        ComfyUI/output/Infinigen/<name>/
                                                        (standalone, run setup_infinigen.sh once first)
  pa.py spatialgen <name> [--scene scene_00000] [--mode i2s|t2s] [--prompt "..."] [--seed N]
                                                        SpatialGen layout + image/text -> multi-view scene point clouds in
                                                        ComfyUI/output/SpatialGen/<name>/ (run setup_spatialgen.sh once first)
  pa.py cuacd <name> <mesh.glb> [--threshold 0.05] [--preprocess auto|on|off] [--parts]
                                                        cuacd mesh -> convex collision GLB in
                                                        ComfyUI/output/CuACD/<name>/ (run setup_cuacd.sh once first; NVIDIA GPU)
  pa.py meshopt <name> <mesh.glb> [--compress] [--simplify R] [--precision N] [--no-quantize]
                                                        meshoptimizer/gltfpack GLB -> optimized GLB in
                                                        ComfyUI/output/MeshOptimizer/<name>/ (run setup_meshoptimizer.sh once first)
  pa.py gltfval <name> <asset.glb|gltf> [--max-issues N] [--ignore CODE] [--fail-on none|error|warning|info|hint]
                                                        Khronos glTF-Validator -> JSON validation report in
                                                        ComfyUI/output/glTFValidator/<name>/ (run setup_gltfvalidator.sh once first)
  pa.py motionbricks <name> [--model soma|unitree_g1] [--segments N] [--clip FILE] [--targets T1,T2,...]
                                                        motionbricks (ONNX/AMD PR#4) -> NPZ + BVH motion clips in
                                                        ComfyUI/output/MotionBricks/<name>/ (run setup_motionbricks.sh once first)
  pa.py anigen <name> <image.png> [--ss-flow DIR] [--slat-flow DIR] [--seed N] [--joints-density N]
                                                        AniGen single image -> rigged GLB + skeleton in
                                                        ComfyUI/output/Anigen/<name>/ (run setup_anigen.sh)
  pa.py rdmesh <name> <mesh.glb|fbx> <video.mp4> [--num-traj N] [--seed N]
                                                        Tencent Hunyuan R-DMesh video-guided 4D mesh -> ComfyUI/output/RDMesh/<name>/
                                                        (animated GLB, run setup_rdmesh.sh once first)
  pa.py worldsculpt <name> <scene_dir> [--instances obj01,obj02] [--prepare-only] [--max-views N]
                                                        Calibrated scene + masks + boxes -> output/3D/<name>_worldsculpt.glb
                                                        (standalone geometry, run setup_worldsculpt.sh once first)
  pa.py sprint3d <name> <rgba.png> [--resolution 1024|1536] [--seed N] [--geometry-only]
                                                        One cutout -> vertex-colored output/3D/<name>_sprint3d.glb
                                                        (standalone, run setup_sprint3d.sh once first)
  pa.py autoremesher <name> [mesh.glb] [--target-quads N] [--require-watertight]
                                                        Quad-dominant OBJ + triangulated GLB + topology report
                                                        (CPU, run setup_autoremesher.sh once first)
  pa.py curiomesh <name> [mesh.glb] [--faces N] [--mode auto|balanced|organic|patch|dirty|texture] [--pure-quads]
                                                        GLB -> all-quad low-poly output/3D/<name>_curio.glb + report
                                                        (no Blender/server; run setup_curiomesh.sh once first)
  pa.py pbrgen <name> <image.png> [--delight F] [--depth-contrast F] [--normal-strength F]
                                                        [--roughness-base F] [--metalness-strength F] [--ao-strength F]
                                                        One image -> 6 AI-free PBR maps -> output/PBRGen/<name>/
                                                        (no weights/server; run setup_pbrgen.sh once first)
  pa.py supratex <name> <mesh.glb> <rgba.png> [--pbr-dir DIR] [--texture-size N] [--seed N]
                                                        Mesh + cutout -> PBR-textured output/3D/<name>_supratex.glb
                                                        (2.1B completion only, no Qwen; run setup_supratex.sh once first)
  pa.py lato2 <name> <mesh.glb|image.png> [--vert-num N] [--seed N] [--vflow-steps N] [--tflow-steps N]
                                                        Mesh or image -> topology-aware output/3D/<name>_lato2.glb
                                                        (V-Flow + T-Flow on gfx1030; run setup_lato2.sh once first)
  pa.py motion2mixamo <name> <video|image> <rig.fbx> [--smplx FILE] [--device cuda] [--image]
                                                        Single-person clip + Mixamo rig -> animated GLB in
                                                        output/Motion2Mixamo/<name>/ (needs gated SMPL-X + Mixamo FBX)
  pa.py meshaxiom <name> <image> [--face-budget N] [--seed N] [--background auto|alpha|keep|remove]
                                                        One image -> output/3D/<name>_meshaxiom.glb
                                                        [--miku] also bake a PBR GLB with MIKU (setup_miku.sh)
                                                        (standalone, run setup_meshaxiom.sh once first)
  pa.py watertight <name> [mesh.glb] [--preset default|pixel|pixel-2k] [--resolution N]
                                                        WTiVo geometry only -> output/3D/<name>_watertight.glb
                                                        (standalone ROCm, run setup_wtivo.sh once first)
  pa.py prep  <name> [mesh.glb] [faces]                 Blender headless: game-ready pass -> output/3D/<name>_lp.glb
                                                        (default: newest raw mesh, 40000 triangles, full repair)
                                                        flags: --repair off|light|full  --angle DEG  --unwrap keep|smart
                                                               --formats glb,obj,fbx,blend --faces N --materials bake|discard
  pa.py asset <name> [mesh] [--preset prop --engine generic]   all seven stages -> output/GameAssets/<name>/
  pa.py fix   <name> [mesh.glb]                         same pass without decimation (game-ready <name>_game.glb)
  pa.py sculpt <name> [mesh.glb] [voxel]               quad cage .glb/.obj + 3-level multires .blend, Smart UV cage
                                                        (voxel = fraction of diagonal, default 0.0015; smaller = denser)
  pa.py texture <name> [mesh.glb] [1024|2048]           UltraTex PBR re-texture (04) -> ComfyUI/output/UltraTex/
                                                        (prefers cleaned low-poly mesh; prepares external inputs as needed;
                                                        1024 test, 2048 final; keeps the Smart UV layout)
  pa.py d3dv3 <name> [mesh.glb] [seed] [--resolution 512|1024|1536]
                                                        Direct3D-V3 refinement (DreamTechAI, runs locally on ROCm
                                                        with per-stage dtypes; needs an RGBA front view)
                                                        -> output/3D/<name>_d3dv3.glb, no textures
  pa.py cutout <name> [image.png]                       BEN3 background removal (PramaLLC, works on gfx1030 in fp32;
                                                        needs MIOPEN_FIND_MODE=3, see launch script)
                                                        -> input/<name>_cutout.png (RGBA), backups at .prev
  pa.py hair   <name> [image.png] [seed] [--strands N]  SAFE-Hair: 3D strand hair from one photo (NeurIPS 2026,
                                                        runs on gfx1030 with the launch-script env)
                                                        -> output/3D/<name>_hair.glb (tubes, vertex colours)
  pa.py upscale <name> [image.png] [x2|x4] [--creativity N] [--tile N]
                                                        Kandinsky ImageSR 2.0 one-step diffusion SR (works on
                                                        gfx1030; creativity 0 = closest to input)
                                                        -> output/KandinskySR/<name>_sr_<factor>.png
  pa.py ideo <name> "<prompt>" [seed] [--preset turbo|default|quality] [--size N] [--steps N]
                                                        Ideogram 4.6 GGUF text-to-image (local, ROCm; single-pass,
                                                        Qwen3-VL-8B text encoder, Flux2 VAE; run setup_ideogram.sh
                                                        once first). Structured JSON prompts supported.
                                                        -> output/Ideogram46/<name>.png
  pa.py sam31 <name> <image.png> "<object>" [--threshold N] [--refine N] [--ckpt NAME]
                                                        SAM 3.1 open-vocabulary segmentation (ComfyUI native nodes):
                                                        text prompt -> detected-object mask -> RGBA cutout on the
                                                        original image; run setup_sam31.sh once first (1.75 GB
                                                        checkpoint). Multi-object syntax: "cake:2, window:4".
                                                        -> input/<name>_sam31.png (RGBA)
  pa.py alpha <name> "<prompt>" [seed] [--size N] [--steps N] [--adapter NAME]
                                                        AlphaAnything: text -> single transparent RGBA layer
                                                        (FLUX.2 Klein + t2rgba adapter, native ComfyUI nodes);
                                                        run setup_alphaanything.sh once first, then restart ComfyUI.
                                                        -> output/AlphaAnything/<name>.png (RGBA)
  pa.py marigold <name> <image.png> [--modality depth|normals|albedo] [--checkpoint NAME] [--max-side N] [--seed N]
                                                        Marigold V2: one image -> depth (colormap), surface normals,
                                                        or albedo in one diffusion step. Uses the rig's Qwen-Image-Edit
                                                        GGUF + Qwen VAE; run setup_marigold.sh once first, then restart
                                                        ComfyUI. -> output/MarigoldV2/<name>.png
  pa.py moge <name> <image.png> [--mode depth_colored|depth|normal|mask|mesh] [--checkpoint NAME]
                                                        MoGe monocular geometry (ComfyUI native nodes): one image ->
                                                        colored/raw depth, normal, mask preview, or a textured GLB;
                                                        run setup_moge.sh once first. -> output/MoGe/<name>.png|.glb
  pa.py pbrfusion4 <name> <image.png> [--intensity-blend F] [--opengl] [--no-optimize]
                                                        [--bilateral-d N] [--sigma-color F] [--sigma-space F] [--scharr F]
                                                        PBRFusion4: one baked texture -> depth, filtered depth, normal,
                                                        Scharr normal and intensity maps (deterministic, no seed);
                                                        run setup_pbrfusion4.sh once first, then restart ComfyUI.
                                                        -> output/PBRFusion4/<name>_<kind>.png (5 files)
  pa.py miku <name> <mesh.glb> <reference.png> [--seed N] [--steps N] [--pbr-steps N]
                                               [--pbr-mode pack|nonpack] [--resolution N] [--render-size N]
                                               [--texture-size N] [--guidance F] [--prompt TEXT]
                                               [--offload none|model|sequential] [--albedo-only] [--mv-only]
                                               [--no-glb] [--turbo]
                                               MIKU (SIGGRAPH Asia 2026): reference image + mesh -> albedo/MR maps
                                               baked into a PBR GLB; standalone CUDA pipeline on ROCm, not ComfyUI.
                                               Defaults to 512px views with tiled VAE decode (setup_miku.sh patch).
                                               Run setup_miku.sh once first. -> output/Miku/<name>/
  pa.py skintokens <name> <mesh.glb> [--seed N] [--num-beams N] [--top-k N] [--top-p F] [--temperature F]
                                                        [--repetition-penalty F] [--use-skeleton] [--bones NAME]
                                                        [--postprocess] [--style NAME] [--checkpoint NAME]
                                                        SkinTokens/TokenRig: character mesh -> predicted skeleton +
                                                        skin weights -> rigged GLB (no motion generated). Run setup_skintokens.sh once,
                                                        then restart ComfyUI. -> output/SkinTokens/<name>.glb
  pa.py hi3d  <name> [mesh.glb] [seed] [--resolution 512|1024|1536] [--steps N] [--cpu-offload] [--offline]
                                                        Hi3D v1.0 geometry refinement (hi3d-official/Hi3Dv1.0, CUDA-only
                                                        in its own env; setup_hi3d.sh) -> output/3D/<name>_hi3d.glb,
                                                        no textures; refine from the newest raw mesh, then prep/texture
  pa.py all   <name> <image.png | "text:<desc>"> "<object description>" [seed]   everything in one go
                                                        (ends with automatic cleanup; PA_NO_FIX=1 skips it)
                                                        --resume reuses stages recorded in PixelArtistry/<name>.run.json
                                                        --separate-views uses `views` instead of one sheet; --tries N
  pa.py prompts <name> "<object description>"           dry run: print the exact prompt, negative and CFG that front,
                                                        sheet and each separate view would send (no ComfyUI needed)
  --detail-spec spec.json (any generation command)      details by scale (large/medium/small/materials), per view
                                                        (front/left/back/right) and an avoid list; see
                                                        examples/detail_spec_example.json
  pa.py parts <name> [mesh.glb] [--device cpu|cuda]     name the mesh's parts from the views (<name>_parts.json:
                                                        Florence-2 + SAM per view, cast onto faces) -> output/3D/<name>_parts/
  pa.py check                                     is the rig intact? models, MV fix, UltraTex pin, server up

The object description is a short noun phrase, e.g. "a steel longsword with a leather grip".
<name> must be one word (letters, digits or _). Every stage prints the seed it used; pass it back
to replay a good roll. PA_MAX_WAIT (seconds) caps one ComfyUI wait before erroring (default 5400).
launch_comfy_qwen.sh's server and pa.py both read COMFY_PORT (default 8188); export it once to move the port.
Before each stage pa.py unloads the previous stage's models and checks free RAM/VRAM (PA_MIN_RAM_GB,
PA_MIN_VRAM_GB override the floors); PA_ALLOW_BILINEAR_NAF=1 accepts a server without strict real NAF.
"""
import argparse, glob, json, os, random, shutil, subprocess, sys, time, urllib.error, urllib.request
import signal
import tempfile
import threading
from mesh_config import add_options, validate
from asset_config import parse_asset
import pa_runtime as rt

HERE = os.path.dirname(os.path.abspath(__file__))
COMFY = os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")
PORT = os.environ.get("COMFY_PORT", "8188")   # launch_best_cpu_vae.sh reads the same variable, so server and pa.py agree
URL = f"http://127.0.0.1:{PORT}"
PY = os.environ.get("COMFY_PYTHON", "/mnt/ssd/conda-envs/ComfyUI/bin/python3.12")
# UltraTex attention by resolution (views tests, RX 6800, 2026-11-07, s/step and front band score; ref 0.884):
#   1024: sparse bands the chest (1.913), dense is clean and faster (0.731, 37 s vs 53 s).
#   1536: both clean (dense 0.731, sparse 0.749), but dense is 53% slower (238 s vs 155 s).
#   2048: dense runs out of VRAM in step 1, so only sparse works.
DENSE_MAX_RES = 1024
MAX_WAIT = int(os.environ.get("PA_MAX_WAIT", 5400))   # seconds to wait for one prompt; a 1024 UltraTex run on a 20k LOD0 takes ~61 min
# Hi3D v1.0 (hi3d-official/Hi3Dv1.0) refinement: coarse GLB + front view -> refined geometry GLB (no textures).
# NVIDIA-CUDA-only (torch 2.5.0+cu124, flash-attn, spconv-cu120, compute 8.0+) in its own env, so it never imports
# next to the ROCm ComfyUI stack; pa.py shells out to that env and setup_hi3d.sh clones, downloads and builds it.
HI3D_ROOT = os.path.join(os.path.dirname(HERE), "Hi3Dv1.0")
HI3D_PYTHON = os.environ.get("PA_HI3D_PYTHON", os.path.join(HI3D_ROOT, ".venv", "bin", "python"))
HI3D_MODEL = os.environ.get("PA_HI3D_MODEL", os.path.join(HI3D_ROOT, "models", "Hi3Dv1.0"))
HI3D_ENCODERS = (("--dino-model", "dinov2-large"), ("--clip-model", "clip-vit-large-patch14"))   # beside the weights
HI3D_FILES = ("model_index.json", "scheduler/scheduler_config.json", "vae/config.json", "vae/model.safetensors",
              "transformer_512/config.json", "transformer_512/model.safetensors",
              "transformer_1024/config.json", "transformer_1024/model.safetensors")   # what sparc3d's loader requires
ENCODER_FILES = ("config.json", "model.safetensors")

from pa_prompt_support import configure_from_argv, apply_prompt_settings, prompt_fingerprint

FRONT_PROMPT = ("{desc}. A single object, front view, orthographic, centered, the whole object in frame, "
                "upright, flat even studio lighting, plain white background, no shadow, no text.")
# Generic version of the sword prompt that worked: exact 90° steps, static object, same heights in every panel.
SHEET_PROMPT = (
    "Turn the object in <image1> ({desc}) into an orthographic 3D modeling reference sheet: a single horizontal "
    "row of four equal-width tall panels, evenly spaced. From left to right: 1) front view, identical to <image1>. "
    "2) left side view, an exact 90° profile. 3) back view, exactly 180°, the same outline as the front view. "
    "4) right side view, an exact 90° profile, mirror of view 2. The camera orbits a completely static object at "
    "the same height: the object never turns toward the camera. Identical shapes, colors, materials and scale in "
    "all views, each view centered in its panel, top and bottom at the same heights in every panel, no overlap "
    "between views. Flat, even lighting, plain white background, no text, no labels.")
# One view at a time (item 8): the front image is the shared reference, the seed is shared too.
VIEW_PROMPT = (
    "Show the object in <image1> ({desc}) from {where}. The same static object: identical shape, proportions, "
    "colors, materials and scale as <image1>. Orthographic camera at the same height as in <image1>, the whole "
    "object in frame, upright, centered, flat even studio lighting, plain white background, no shadow, no text.")
VIEW_WHERE = {"left": "its left side: an exact 90 degree side profile",
              "back": "behind: an exact 180 degree back view with the same outline as the front, mirrored",
              "right": "its right side: an exact 90 degree side profile, the mirror image of the left side view"}


def wf(name):
    with open(os.path.join(HERE, "workflows", name)) as stream:
        return json.load(stream)


def new_seed(seed=None, bits=2 ** 48):
    """Pass a seed to replay a good roll; otherwise pick a random one. Echo it either way."""
    seed = int(seed) if seed else random.randrange(bits)
    print(f"  seed {seed}")
    return seed


_last_stage = None


def prepare_stage(stage):
    """Unload the previous stage's models (once per stage change), then refuse to start without the memory it needs."""
    global _last_stage
    if stage == _last_stage:
        return
    if rt.free_models(URL):
        print(f"  unloaded models before {stage}")
    _last_stage = stage
    problem = rt.memory_problem(URL, stage)
    if problem:
        sys.exit(f"not starting {stage}: {problem}")


def comfy_died(message):
    path, lines = rt.log_tail(COMFY, PORT)
    tail = "".join(lines) or "(log not found)\n"
    sys.exit(f"{message}\nRAM available now: {rt.ram_available_gib():.1f} GiB. Last lines of {path}:\n{tail}"
             "earlyoom kills ComfyUI without a traceback; a HIP OOM or a Python error shows above.")


def run(prompt, stage=None):
    """Submit an API prompt, wait, return the list of output file paths (absolute)."""
    if stage:
        prepare_stage(stage)
    req = urllib.request.Request(URL + "/prompt", json.dumps({"prompt": prompt}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req, timeout=30))["prompt_id"]
    except urllib.error.HTTPError as e:  # prompt rejected: the response body says why
        sys.exit(f"prompt rejected: {e.read() or e}")
    except urllib.error.URLError as e:   # server down or unreachable
        sys.exit(f"ComfyUI not reachable: {e.reason}")
    t0 = time.time()
    while True:
        time.sleep(5)
        try:
            h = json.load(urllib.request.urlopen(f"{URL}/history/{pid}", timeout=30))
        except (urllib.error.URLError, OSError):
            # earlyoom kills ComfyUI mid-run (exit 144, no error): say that, don't raise a traceback
            comfy_died(f"ComfyUI died or became unreachable while {pid} ran: check --cache-none and free RAM")
        if pid in h:
            break
        elapsed = time.time() - t0
        if elapsed > MAX_WAIT:
            sys.exit(f"no result after {elapsed:.0f}s for {pid}: it may still be running; poll {URL}/history/{pid} or raise PA_MAX_WAIT")
        print(f"\r  running {elapsed:.0f}s", end="", flush=True)
    st = h[pid]["status"]
    print(f"\r  {st.get('status_str')} in {time.time() - t0:.0f}s")
    for m in st.get("messages", []):
        if m[0] == "execution_error":
            detail = m[1]
            if "NAF" in str(detail.get("exception_message", "")):
                print("  real NAF failed inside Pixal3D (TRELLIS2_NAF_STRICT stopped a bilinear fallback)")
            sys.exit(json.dumps(detail)[:2000])
    files = []
    for o in h[pid]["outputs"].values():
        for k in ("images", "3d", "result"):
            for it in o.get(k) or []:
                if isinstance(it, dict) and "filename" in it:
                    files.append(os.path.join(COMFY, it.get("type", "output"), it.get("subfolder", ""), it["filename"]))
                elif isinstance(it, str) and it.endswith((".glb", ".obj", ".ply")):
                    files.append(it if os.path.isabs(it) else os.path.join(COMFY, "output", it))
    for f in files:
        print("  ->", f)
    return files


def front(name, desc, seed=None):
    p = wf("01_front.json")
    apply_prompt_settings(p, "front", FRONT_PROMPT.format(desc=desc))
    p["7"]["inputs"]["seed"] = new_seed(seed)
    p["9"]["inputs"]["filename_prefix"] = f"PixelArtistry/{name}_01_front"
    return run(p, "front")


def sheet(name, image, desc, seed=None):
    dst = f"pa_{name}_front.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("02_sheet.json")
    p["10"]["inputs"]["image"] = dst
    apply_prompt_settings(p, "sheet", SHEET_PROMPT.format(desc=desc))
    p["7"]["inputs"]["seed"] = new_seed(seed)
    p["9"]["inputs"]["filename_prefix"] = f"PixelArtistry/{name}_02_sheet"
    return run(p, "sheet")


def show_prompts(desc):
    """Dry run: the exact Qwen prompt, negative and CFG each generation stage would send. No ComfyUI needed."""
    jobs = [("front", "01_front.json", "front", FRONT_PROMPT.format(desc=desc), None),
            ("sheet", "02_sheet.json", "sheet", SHEET_PROMPT.format(desc=desc), None)]
    jobs += [(f"view {v}", "02_sheet.json", "sheet", VIEW_PROMPT.format(desc=desc, where=VIEW_WHERE[v]), v)
             for v in VIEW_WHERE]
    for label, workflow, stage, positive, view in jobs:
        p = wf(workflow)
        apply_prompt_settings(p, stage, positive, view=view)
        i = p["5"]["inputs"]
        print(f"===== {label}: {len(i['prompt'].split())} words, cfg {float(p['7']['inputs']['cfg']):g}\n{i['prompt']}\n"
              f"----- negative\n{i['negative_prompt'] or '(none)'}\n")


def split(name, sheet_png):
    out = os.path.join(COMFY, "input", f"{name}_views")
    subprocess.run([PY, os.path.join(HERE, "split_sheet.py"), sheet_png, out], check=True)
    print("  views ->", out, "(look at them before meshing!)")
    return out


def views(name, image, desc, seed=None):
    """Item 8: left, back and right generated separately from the front image, then cut out and normalised."""
    dst = f"pa_{name}_front.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    seed = new_seed(seed)
    paths = [os.path.abspath(image)]
    for view in ("left", "back", "right"):
        p = wf("02_sheet.json")
        p["10"]["inputs"]["image"] = dst
        apply_prompt_settings(p, "sheet", VIEW_PROMPT.format(desc=desc, where=VIEW_WHERE[view]), view=view)
        p["6"]["inputs"]["width"] = p["6"]["inputs"]["height"] = 1024
        p["7"]["inputs"]["seed"] = seed
        p["9"]["inputs"]["filename_prefix"] = f"PixelArtistry/{name}_02_{view}"
        print(f"  {view} view")
        paths.append(run(p, "view")[0])
    out = os.path.join(COMFY, "input", f"{name}_views")
    subprocess.run([PY, os.path.join(HERE, "split_sheet.py"), "--views", out, *paths], check=True)
    print("  views ->", out, "(look at them before meshing!)")
    return out


def qa_json(*args):
    """Run view_qa.py in the ComfyUI env (numpy/PIL/trimesh). Returns its report, or None if it could not run."""
    try:
        r = subprocess.run([PY, os.path.join(HERE, "view_qa.py"), *args], capture_output=True, text=True, timeout=600)
        return json.loads(r.stdout) if r.returncode in (0, 2) else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def check_views(views_dir):
    """Item 2: warn before reconstruction when the four views disagree (Pixal3D will average the conflict)."""
    report = qa_json("check", views_dir)
    if report is None:
        print("  view check could not run")
    elif report["passed"]:
        print(f"  views consistent (mirror IoU front/back {report['mirror_iou']['front_back']:.2f}, "
              f"left/right {report['mirror_iou']['left_right']:.2f})")
    else:
        for issue in report["issues"]:
            print("  VIEW WARNING:", issue)
    return report


def mesh_qa(views_dir, glb):
    """Items 5 + 13: silhouettes from the view cameras vs the views, fragments/holes/non-manifold, score."""
    report = qa_json("mesh", views_dir, glb)
    if report is None:
        print("  mesh QA could not run")
        return None
    print("  mesh QA: score {:.3f}, IoU ".format(report["score"]) +
          " ".join(f"{v} {r['iou']:.2f}" for v, r in report["views"].items()))
    for issue in report["issues"]:
        print("  MESH WARNING:", issue)
    with open(os.path.splitext(glb)[0] + ".qa.json", "w") as stream:
        json.dump(report, stream, indent=1)
    return report


def mesh_judge(views_dir, glb, name):
    """An LLM compares clay renders of the mesh with the views (mesh_judge.py): silhouettes cannot see a melted
    star, a missing back plate or front relief copied onto the back. PA_JUDGE lists the backends in order
    (default strata,agy,codex; the first that answers judges); PA_JUDGE=off skips it. None when nobody judged."""
    backends = os.environ.get("PA_JUDGE", "strata,agy,codex")
    if backends == "off":
        return None
    try:
        r = subprocess.run([PY, os.path.join(HERE, "mesh_judge.py"), views_dir, glb, "--backends", backends,
                            "--name", name], capture_output=True, text=True, timeout=1800,
                           env=dict(os.environ, LD_LIBRARY_PATH=TORCH_LIBS + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
        result = json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as error:
        print(f"  mesh judge could not run ({type(error).__name__}); falling back to the silhouette check")
        return None
    with open(os.path.splitext(glb)[0] + ".judge.json", "w") as stream:
        json.dump(result, stream, indent=1)
    if not result.get("verdict"):
        print("  mesh judge: no backend answered (" +
              "; ".join(f"{k}: {v}" for k, v in result.get("skipped", {}).items()) + "); falling back to the silhouette check")
        return None
    print(f"  mesh judge ({result['backend']}): {result['verdict'].upper()} {result['score']:g}/10  sheet {result['sheet']}")
    for problem in result["problems"]:
        print("    -", problem)
    return result


def candidate_rank(c):
    """Judged candidates by the judge (pass first, then score), the silhouette score breaking ties."""
    judge, qa = c["judge"], c["qa"]
    return (judge["verdict"] == "pass" if judge else False, judge["score"] if judge else -1.0,
            qa["score"] if qa else float("-inf"))


TORCH_LIBS = "/mnt/ssd/ComfyUI/.runtime-deps/llama_cpp/lib:/opt/rocm/lib"   # what launch_best_cpu_vae.sh exports


def parts(name, glb=None, device="cpu"):
    """Item 4: name the mesh's parts from the views. Florence-2 finds each part of <name>_parts.json in each
    view, SAM cuts it out, and the view cameras cast those labels onto the faces -> output/3D/<name>_parts/.
    Detection is cached until the spec or the views change, so a new mesh only re-runs the cheap labelling."""
    spec = os.path.join(HERE, f"{name}_parts.json")
    if not os.path.exists(spec):
        sys.exit(f"missing {spec}; list the parts to find, e.g.\n"
                 '  {"parts": [{"name": "skull", "prompt": "skull", "kind": "ornament", "max": 2}]}\n'
                 "  kinds: plate, ornament, round, gem, chain")
    glb = glb or newest_mesh(name)
    views_dir = os.path.join(COMFY, "input", f"{name}_views")
    out = os.path.join(COMFY, "output", "3D", f"{name}_parts")
    script = os.path.join(HERE, "parts.py")
    inputs = [spec] + [os.path.join(views_dir, f"{v}.png") for v in ("front", "left", "back", "right")]
    labels = [os.path.join(out, f"labels_{v}.png") for v in ("front", "left", "back", "right")]
    if all(os.path.exists(x) for x in labels) and \
            min(map(os.path.getmtime, labels)) > max(map(os.path.getmtime, inputs)):
        print("  part detection cached in", out)
    else:
        print(f"  detecting parts in the views (Florence-2 + SAM on {device})")
        env = dict(os.environ, LD_LIBRARY_PATH=TORCH_LIBS + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        subprocess.run([PY, script, "detect", views_dir, spec, out, "--device", device], check=True, env=env)
    r = subprocess.run([PY, script, "label", glb, spec, out], check=True, capture_output=True, text=True)
    report = json.loads(r.stdout)
    for part, info in report["parts"].items():
        print(f"  {part:<12} {info['kind']:<9} {info['faces']:>8} faces  {info['area_share']:6.1%} of the area")
    for part in report["missing"]:
        print(f"  PARTS WARNING: {part} was not found in any view (check its prompt in {os.path.basename(spec)})")
    print("  parts ->", os.path.join(out, "parts.glb"), "(transfer_<view>.png: views vs mesh labels)")
    return out


def naf_preflight():
    """Item 1: refuse to reconstruct on a server that would use the bilinear DummyNAF stand-in."""
    problems = rt.naf_problems(rt.server_env(PORT))
    if problems is None:
        print("  NAF check: cannot read the server's environment (not running, or not local); relying on TRELLIS2_NAF_STRICT")
    elif problems and os.environ.get("PA_ALLOW_BILINEAR_NAF") != "1":
        sys.exit("ComfyUI is not running strict real NAF: " + ", ".join(problems) +
                 "\nRestart it with launch_comfy_qwen.sh (or set PA_ALLOW_BILINEAR_NAF=1 to accept bilinear features).")
    elif problems:
        print("  NAF check: accepting a non-strict server (PA_ALLOW_BILINEAR_NAF=1):", ", ".join(problems))
    else:
        print("  NAF check: strict real NAF")




def _pa_recover_fresh_glb(name, started_ns):
    """Recover an exporter-written GLB not listed in ComfyUI history.

    Never return an older run, a malformed GLB, or a processed game asset.
    """
    import struct
    root = os.path.join(COMFY, "output", "3D")
    pattern = os.path.join(root, f"{name}_*.glb")
    matches = []
    for path in glob.glob(pattern):
        try:
            stat = os.stat(path)
            if stat.st_mtime_ns < started_ns - 2_000_000_000 or stat.st_size < 24:
                continue
            if path.endswith(("_lp.glb", "_game.glb", "_repaired.glb")):
                continue
            with open(path, "rb") as stream:
                header = stream.read(20)
            if len(header) != 20 or header[:4] != b"glTF":
                continue
            version, size = struct.unpack("<II", header[4:12])
            if version != 2 or size != stat.st_size:
                continue
            matches.append((stat.st_mtime_ns, path))
        except (OSError, ValueError):
            continue
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        print("  GLB recovery ambiguous: multiple fresh exports:",
              *[p for _, p in sorted(matches)], sep="\n    ")
    return None
def generate(name, seed):
    """One Pixal3D reconstruction. Returns (raw GLB or None, all output files)."""
    p = wf("03_mesh.json")
    # Pixal3D's left_image camera (node 2, az270) sees the object's right side and right_image (node 4, az90)
    # its left: the object faces -Y and az90 sits at +X. Fed by name, the sides told it the front was the back.
    for nid, view in zip("1234", ("front", "right", "back", "left")):
        p[nid]["inputs"]["image"] = f"{name}_views/{view}.png"
    p["6"]["inputs"]["seed"] = seed
    p["8"]["inputs"]["filename_prefix"] = f"3D/{name}"
    _pa_mesh_started_ns = time.time_ns()
    files = run(p, "mesh")
    if not any(isinstance(f, str) and f.lower().endswith(".glb") for f in files):
        _pa_fresh = _pa_recover_fresh_glb(name, _pa_mesh_started_ns)
        if _pa_fresh:
            print("  GLB export recovered from this run ->", _pa_fresh)
            files.append(_pa_fresh)
    return next((f for f in reversed(files) if f.lower().endswith(".glb")), None), files


def mesh(name, seed=None, mesh_options=None, tries=1):
    """Item 6: up to `tries` reconstructions with fresh seeds; stop at the first that passes mesh QA,
    else keep the best-scoring one (never simply the latest)."""
    views_dir = os.path.join(COMFY, "input", f"{name}_views")
    for view in ("front", "left", "back", "right"):
        if not os.path.exists(os.path.join(views_dir, f"{view}.png")):
            sys.exit(f"missing ComfyUI/input/{name}_views/{view}.png - run split first")
    naf_preflight()
    check_views(views_dir)
    candidates = []
    for attempt in range(max(1, int(tries))):
        if tries > 1:
            print(f"  reconstruction {attempt + 1}/{tries}")
        used = new_seed(seed if attempt == 0 else None, 2 ** 31)
        glb, files = generate(name, used)
        if not glb:
            print("  Pixal3D returned no GLB for seed", used)
            continue
        qa = mesh_qa(views_dir, glb)
        verdict = mesh_judge(views_dir, glb, name)
        candidates.append({"seed": used, "glb": glb, "files": files, "qa": qa, "judge": verdict})
        if verdict:   # an LLM looked at it: its verdict decides, the silhouette score only breaks ties
            if verdict["verdict"] == "pass":
                break
        elif qa is None or qa["passed"]:
            break
    if not candidates:
        sys.exit("Pixal3D returned no GLB; refusing to process an unrelated older generation")
    best = max(candidates, key=candidate_rank)
    if len(candidates) > 1:
        judged = f"judge {best['judge']['score']:g}/10, " if best["judge"] else ""
        print(f"  keeping seed {best['seed']} ({judged}score {best['qa']['score']:.3f}) of {len(candidates)} reconstructions")
    if best["judge"] and best["judge"]["verdict"] != "pass":
        print(f"  MESH WARNING: no reconstruction passed the {best['judge']['backend']} judge; keeping the best-rated one")
    rt.record(COMFY, name, "mesh", seed=best["seed"], outputs=[best["glb"]], qa_passed=bool(best["qa"] and best["qa"]["passed"]),
              judge=best["judge"],
              candidates=[{"seed": c["seed"], "glb": c["glb"], "score": c["qa"] and c["qa"]["score"],
                           "judge": c["judge"] and {k: c["judge"][k] for k in ("verdict", "score", "backend")}}
                          for c in candidates])
    return finish(name, best["glb"], best["files"], mesh_options)


def finish(name, raw, files, mesh_options=None):
    """Production processing of a chosen raw reconstruction; records the asset stage for --resume."""
    if os.environ.get("PA_NO_FIX") == "1":
        print("  PA_NO_FIX=1: keeping raw generation only")
        return files
    if os.environ.get("PA_LEGACY_PREP") == "1":
        allowed = {"faces", "repair", "angle", "unwrap", "formats", "uv_angle", "uv_method", "uv_merge_faces", "dust_size", "source_up", "yaw", "texture_size", "uv_margin_px",
                   "weld_distance", "hole_max_edges", "hole_max_diameter", "min_component_faces", "smooth_iterations",
                   "smooth_factor", "voxel_size", "materials", "strict"}
        return [prep(name, raw, **{k: v for k, v in (mesh_options or {}).items() if k in allowed})] + files
    lod0 = asset(name, raw, **(mesh_options or {}))
    rt.record(COMFY, name, "asset", source=raw, outputs=[lod0])
    return [lod0] + files


def asset(name, glb=None, **options):
    """Complete seven-stage production build, returning the canonical LOD0 GLB."""
    glb = glb or newest_mesh(name)
    directory = os.path.join(COMFY, "output", "GameAssets", name)
    os.makedirs(os.path.dirname(directory), exist_ok=True)
    args = [os.environ.get("BLENDER_BIN", "blender"), "-b", "--factory-startup", "--disable-autoexec",
            "--python-exit-code", "1", "--python", os.path.join(HERE, "build_asset.py"), "--",
            os.path.abspath(glb), directory, "--name", name]
    for key, value in options.items():
        if key == "uv_relax":
            if not value:
                args.append("--no-uv-relax")
            continue
        if value is None or value is False:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.append(",".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value))
    started = time.time_ns()
    log = directory + ".build.log"
    try:
        returncode = run_asset_process(args, log, int(os.environ.get("PA_ASSET_TIMEOUT", 7200)))
    except FileNotFoundError:
        sys.exit("Blender not found; install Blender 4.2+ or set BLENDER_BIN")
    except subprocess.TimeoutExpired:
        sys.exit("Production build timed out; inspect the staging report and increase PA_ASSET_TIMEOUT if needed")
    try:
        path = os.path.join(directory, "asset_report.json")
        with open(path) as stream:
            report = json.load(stream)
        fresh = os.stat(path).st_mtime_ns >= started
        output = os.path.join(directory, report["lods"][0]["files"]["glb"])
    except (OSError, ValueError, KeyError, IndexError):
        report, fresh, output = {}, False, ""
    if returncode or not fresh or report.get("status") not in ("exported", "review_required") or \
            not report.get("validation_passed") or not os.path.isfile(output):
        with open(log) as stream:
            detail = stream.read()[-4500:]
        sys.exit(f"Production asset build failed. See {log}\n" + detail)
    if report["status"] == "review_required":
        print("  NOT production-ready - review these before shipping:")
        for issue in report.get("quality", {}).get("issues", []):
            if issue.get("severity") != "info":
                print("   -", issue.get("code"), ":", issue.get("message"))
    keep_source(glb, directory)
    print("  production asset ->", directory)
    print("  report ->", path)
    print("  review ->", os.path.join(directory, "review.html"))
    print("  engine check:", report.get("engine_check", {}).get("status", "not_run"))
    return output


def keep_source(glb, directory):
    """Item 10: the untouched generated high-poly (and its QA) beside the LODs; the .blend keeps the cleaned high."""
    source = os.path.join(directory, "source")
    os.makedirs(source, exist_ok=True)
    for path in (glb, os.path.splitext(glb)[0] + ".qa.json"):
        if os.path.isfile(path):
            shutil.copy2(path, source)


def run_asset_process(args, log, timeout):
    """Stream stage progress, retain the complete log, and kill the process group on timeout."""
    timed_out = False
    with open(log, "w") as stream:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   start_new_session=os.name != "nt")
        def stop():
            nonlocal timed_out
            timed_out = True
            try:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
        timer = threading.Timer(timeout, stop)
        timer.daemon = True
        timer.start()
        try:
            for line in process.stdout:
                stream.write(line)
                if line.startswith(("ASSET", "PREP WARNING", "HI3D")):
                    print(" ", line.rstrip(), flush=True)
            returncode = process.wait()
        except BaseException:
            stop()
            process.wait()
            raise
        finally:
            timer.cancel()
            process.stdout.close()
        if timed_out:
            raise subprocess.TimeoutExpired(args, timeout)
    return returncode


def newest_mesh(name):
    """Newest raw GLB for <name> (skips the processed _lp, _game and _hi3d outputs)."""
    glbs = sorted((g for g in glob.glob(os.path.join(COMFY, "output", "3D", f"{name}_*.glb"))
                   if not g.endswith(("_lp.glb", "_game.glb", "_repaired.glb", "_hi3d.glb", "_watertight.glb")) and
                   not os.path.exists(os.path.splitext(g)[0] + ".report.json")), key=os.path.getmtime)
    if not glbs:
        sys.exit(f"no ComfyUI/output/3D/{name}_*.glb - run mesh first or pass the GLB path")
    return glbs[-1]


def sprint3d(name, image, resolution=1024, seed=0, geometry_only=False):
    """Run Sprint3D in an isolated Comfy Python process without the server."""
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if not 0 <= seed < 2**63:
        sys.exit("--seed must be between 0 and 2^63 - 1")
    root = os.environ.get("PA_SPRINT3D_ROOT", os.path.join(HERE, "dev", "sprint3d"))
    src = os.path.join(root, "sprint3d", "src")
    if not os.path.isfile(os.path.join(src, "sprint3d", "config.py")) or not os.path.isfile(
            os.path.join(root, "students", "students.json")):
        sys.exit("missing Sprint3D source or weights - run setup_sprint3d.sh first")

    nodes = os.path.join(COMFY, "custom_nodes")
    paths = [src, os.path.join(COMFY, ".runtime-deps"), COMFY, os.path.join(nodes, "ComfyUI-Trellis2-GGUF"),
             os.path.join(nodes, "ComfyUI-Trellis2"), nodes, os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)), COMFY_DIR=COMFY,
               PA_SPRINT3D_ROOT=root, HF_HUB_OFFLINE="1", MIOPEN_FIND_MODE="3",
               ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="sdpa", TRELLIS2_REAL_NAF="1",
               TRELLIS2_NAF_STRICT="1", PYTORCH_ALLOC_CONF="expandable_segments:False")
    env.setdefault("TRELLIS2_NATTEN_IMPL", "rocm")
    env.setdefault("OMP_NUM_THREADS", "6")
    folder = os.path.join(COMFY, "output", "3D")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"{name}_sprint3d.glb")
    print(f"  Sprint3D: {resolution}, seed {seed}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        glb = os.path.join(tmp, "mesh.glb")
        args = [PY, "-u", os.path.join(HERE, "sprint3d_runner.py"), name, image, glb,
                str(seed), str(resolution), "geometry" if geometry_only else "color"]
        result = subprocess.run(args, env=env)
        if result.returncode or not os.path.isfile(glb) or not os.path.getsize(glb):
            sys.exit("Sprint3D failed - see the log above")
        os.replace(glb, out)
    print("  GLB:", out)
    return out


def curiomesh(name, glb=None, faces=8000, mode="auto", pure_quads=False):
    """Retopologize a GLB into an all-quad low-poly mesh with CurioMesh TRIAD-Q."""
    glb = glb or newest_mesh(name)
    if not os.path.isfile(glb):
        sys.exit(f"no such mesh: {glb}")
    root = os.environ.get("PA_CURIOMESH_ROOT", os.path.join(HERE, "dev", "curiomesh"))
    if not os.path.isfile(os.path.join(root, "triadq", "engine.py")):
        sys.exit("missing CurioMesh source - run setup_curiomesh.sh first")
    folder = os.path.join(COMFY, "output", "3D")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"{name}_curio.glb")
    env = dict(os.environ, PA_CURIOMESH_ROOT=root, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    args = [PY, "-u", os.path.join(HERE, "curiomesh_runner.py"), os.path.abspath(glb), out, str(faces), mode]
    if pure_quads:
        args.append("pure-quads")
    print(f"  CurioMesh: {os.path.basename(glb)} -> {faces} faces, {mode} mode", flush=True)
    result = subprocess.run(args, env=env)
    if result.returncode or not os.path.isfile(out) or not os.path.getsize(out):
        sys.exit("CurioMesh failed - see the log above")
    report = os.path.splitext(out)[0] + ".report.json"
    if os.path.isfile(report):
        print("  report:", report)
    print("  GLB:", out)
    return out


def pbrgen(name, image, delight=0.0, depth_contrast=1.0, depth_smooth=1, invert_depth=False,
           normal_strength=2.0, normal_blur=0, detail_mix=0.35, invert_normal_y=False,
           roughness_base=0.5, roughness_contrast=1.2, invert_roughness=True,
           metalness_threshold=0.65, metalness_strength=0.0, ao_strength=1.2, ao_radius=8):
    """Generate six AI-free PBR maps from one image -> output/PBRGen/<name>/ (standalone)."""
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    root = os.environ.get("PA_PBRGEN_ROOT", os.path.join(HERE, "dev", "pbrgen"))
    if not os.path.isfile(os.path.join(root, "pbr_material_node.py")):
        sys.exit("missing PBR Material Generator source - run setup_pbrgen.sh first")
    out = os.path.join(COMFY, "output", "PBRGen", name)
    os.makedirs(out, exist_ok=True)
    opts = dict(delight=float(delight), depth_contrast=float(depth_contrast), depth_smooth=int(depth_smooth),
                invert_depth=bool(invert_depth), normal_strength=float(normal_strength), normal_blur=int(normal_blur),
                detail_mix=float(detail_mix), invert_normal_y=bool(invert_normal_y),
                roughness_base=float(roughness_base), roughness_contrast=float(roughness_contrast),
                invert_roughness=bool(invert_roughness), metalness_threshold=float(metalness_threshold),
                metalness_strength=float(metalness_strength), ao_strength=float(ao_strength), ao_radius=int(ao_radius))
    env = dict(os.environ, PBRGEN_OPTS=json.dumps(opts))
    args = [PY, "-u", os.path.join(HERE, "pbrgen_runner.py"), root, os.path.abspath(image), out]
    print(f"  PBRGen: {os.path.basename(image)} -> output/PBRGen/{name}/", flush=True)
    result = subprocess.run(args, env=env)
    if result.returncode or not os.path.isfile(os.path.join(out, "pbrgen.json")):
        sys.exit("PBRGen failed - see the log above")
    print("  maps:", ", ".join(os.listdir(out)))
    return out


def supratex(name, glb, image, pbr_dir=None, texture_size=2048, seed=42):
    """Run SUPRA-Tex texture completion on an existing mesh (no Qwen stage), standalone."""
    if not os.path.isfile(glb):
        sys.exit(f"no such mesh: {glb}")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    root = os.environ.get("PA_SUPRATEX_ROOT", os.path.join(HERE, "dev", "supra"))
    src = os.path.join(root, "comfy")
    weights = os.path.join(root, "weights")
    if not os.path.isfile(os.path.join(src, "supratex_nodes.py")) or not os.path.isfile(
            os.path.join(weights, "completion", "config.json")):
        sys.exit("missing SUPRA-Tex source or weights - run setup_supratex.sh first")
    pbr_dir = pbr_dir or os.path.join(COMFY, "output", "PBRGen", name)
    for map_name in ("base_color.png", "roughness.png", "metalness.png"):
        if not os.path.isfile(os.path.join(pbr_dir, map_name)):
            sys.exit(f"missing PBR map {pbr_dir}/{map_name} - run `pa.py pbrgen {name} {image}` first")
    vae_root = os.path.join(COMFY, "models", "microsoft", "TRELLIS.2-4B", "ckpts")
    if not os.path.isfile(os.path.join(vae_root, "shape_enc_next_dc_f16c32_fp16.safetensors")):
        sys.exit(f"missing TRELLIS.2 VAEs at {vae_root}")
    folder = os.path.join(COMFY, "output", "3D")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"{name}_supratex.glb")
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite: {out}")

    paths = [src, os.path.join(COMFY, ".runtime-deps"), COMFY,
             os.path.join(COMFY, "custom_nodes"), os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)), COMFY_DIR=COMFY,
               HF_HUB_OFFLINE="1", MIOPEN_FIND_MODE="3", ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="sdpa",
               SUPRATEX_LOW_VRAM="1", PYTORCH_ALLOC_CONF="expandable_segments:False")
    env.setdefault("OMP_NUM_THREADS", "6")
    print(f"  SUPRA-Tex: {os.path.basename(glb)} + {os.path.basename(image)} -> {texture_size}px", flush=True)
    args = [PY, "-u", os.path.join(HERE, "supra_runner.py"), os.path.abspath(glb), os.path.abspath(image),
            os.path.abspath(pbr_dir), out, str(texture_size), str(seed), vae_root, weights]
    result = subprocess.run(args, env=env)
    if result.returncode or not os.path.isfile(out) or not os.path.getsize(out):
        sys.exit("SUPRA-Tex failed - see the log above")
    print("  GLB:", out)
    return out


def lato2(name, mesh, vert_num=2000, seed=42, vflow_steps=24, tflow_steps=50):
    """Run LATO.2 V-Flow + T-Flow mesh generation on the rig's ROCm GPU."""
    if not os.path.isfile(mesh):
        sys.exit(f"no such mesh: {mesh}")
    root = os.environ.get("PA_LATO2_ROOT", os.path.join(HERE, "dev", "lato2"))
    if not os.path.isfile(os.path.join(root, "scripts", "e2e_inference.py")) or not os.path.isfile(
            os.path.join(root, "ckpt", "vflow.pt")):
        sys.exit("missing LATO.2 source or checkpoints - run setup_lato2.sh first")
    folder = os.path.join(COMFY, "output", "3D")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"{name}_lato2.glb")
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite: {out}")

    paths = [HERE, root, os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)),
               ROCM_HOME="/opt/rocm", PYTORCH_ROCM_ARCH="gfx1030",
               EGL_PLATFORM="surfaceless", HF_HUB_OFFLINE="1",
               SSL_CERT_FILE=os.environ.get("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt"))
    env.setdefault("OMP_NUM_THREADS", "6")
    print(f"  LATO.2: {os.path.basename(mesh)} -> {vert_num} verts", flush=True)
    args = [PY, "-u", os.path.join(HERE, "lato2_runner.py"), os.path.abspath(mesh), out,
            "--vert-num", str(vert_num), "--seed", str(seed),
            "--vflow-steps", str(vflow_steps), "--tflow-steps", str(tflow_steps)]
    result = subprocess.run(args, env=env)
    if result.returncode or not os.path.isfile(out) or not os.path.getsize(out):
        sys.exit("LATO.2 failed - see the log above")
    print("  GLB:", out)
    return out


def motion2mixamo(name, source, rig, smplx=None, device="cuda", image=False, no_preview=False):
    """Retarget video/still motion onto a Mixamo character (Motion2MixamoRig)."""
    if not os.path.isfile(source):
        sys.exit(f"no such input: {source}")
    if not os.path.isfile(rig):
        sys.exit(f"no such Mixamo rig FBX: {rig}")
    root = os.environ.get("PA_M2MR_ROOT", os.path.join(HERE, "dev", "motion2mixamo"))
    if not os.path.isfile(os.path.join(root, ".venv", "bin", "python")):
        sys.exit("Motion2MixamoRig is not set up - run setup_motion2mixamo.sh first")
    out_dir = os.path.join(COMFY, "output", "Motion2Mixamo", name)
    if os.path.isfile(os.path.join(out_dir, "mixamo_character.glb")):
        sys.exit(f"refusing to overwrite: {out_dir}")

    args = [os.path.join(root, ".venv", "bin", "python"), "-u", os.path.join(HERE, "motion2mixamo_runner.py"),
            os.path.abspath(source), os.path.abspath(rig), out_dir,
            "--device", device]
    if smplx:
        args += ["--smplx", os.path.abspath(smplx)]
    if image:
        args.append("--image")
    if no_preview:
        args.append("--no-preview")
    print(f"  Motion2MixamoRig: {os.path.basename(source)} + {os.path.basename(rig)} -> {out_dir}", flush=True)
    result = subprocess.run(args)
    if result.returncode or not os.path.isfile(os.path.join(out_dir, "mixamo_character.glb")):
        sys.exit("Motion2MixamoRig failed - see the log above")
    print("  GLB:", os.path.join(out_dir, "mixamo_character.glb"))
    return out_dir


def meshaxiom(name, image, face_budget=4000, seed=2026082301, background="auto"):
    """Run MeshAxiom-Base Exact in its own process and keep its per-run geometry reports."""
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if not 100 <= face_budget <= 30000:
        sys.exit("--face-budget must be between 100 and 30000")
    if not 0 <= seed < 2**63:
        sys.exit("--seed must be between 0 and 2^63 - 1")
    root = os.environ.get("PA_MESHAXIOM_ROOT", os.path.join(HERE, "dev", "meshaxiom"))
    src = os.path.join(root, "MeshAxiom", "src")
    config = os.path.join(root, "MeshAxiom-Base", "config-sequential.json")
    if not os.path.isfile(os.path.join(src, "meshaxiom", "cli.py")) or not os.path.isfile(config):
        sys.exit("missing MeshAxiom source or model config - run setup_meshaxiom.sh first")

    # Upstream requires an empty directory and records absolute artifact paths in its reports.
    runs = os.path.join(COMFY, "output", "MeshAxiom", name)
    os.makedirs(runs, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix=f"{seed}_", dir=runs)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    env.setdefault("MIOPEN_FIND_MODE", "3")
    args = [PY, "-m", "meshaxiom.cli", "generate", "--config", config, "--image", image,
            "--face-budget", str(face_budget), "--seed", str(seed), "--background", background, "--output", run_dir]
    print(f"  MeshAxiom: {face_budget} target faces, seed {seed} -> {run_dir}", flush=True)
    # The CLI also stores its verbose stdout JSON in result.json. Keep errors on stderr.
    result = subprocess.run(args, env=env, stdout=subprocess.DEVNULL)
    glb = os.path.join(run_dir, "mesh.glb")
    if result.returncode or not os.path.isfile(glb) or not os.path.getsize(glb):
        sys.exit(f"MeshAxiom failed - see {run_dir} and the log above")
    out = os.path.join(COMFY, "output", "3D", f"{name}_meshaxiom.glb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(glb, out)
    print("  GLB:", out)
    return out


def meshaxiom_miku(name, image, *, reuse_mesh=None, front_axis="+x", miku_seed=0, miku_steps=10,
                   pbr_steps=20, pbr_mode="pack", texture_size=1024, **geometry):
    """Generate geometry once, then let MIKU unwrap and texture the aligned copy."""
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if min(miku_steps, pbr_steps) < 1 or not 0 <= miku_seed < 2**63:
        sys.exit("MIKU step counts must be positive and --miku-seed must be between 0 and 2^63 - 1")
    if reuse_mesh and geometry:
        sys.exit("--reuse-mesh cannot be combined with --face-budget, --background or --seed")
    if reuse_mesh is None:
        miku_runner()  # Catch missing weights before running the geometry model.
        source = meshaxiom(name, image, **geometry)
    else:
        source = reuse_mesh
    if not os.path.isfile(source):
        sys.exit(f"no such mesh: {source}")

    # A fresh output directory keeps earlier runs and debug maps out of this bake.
    root = os.path.join(HERE, "output", "Miku", name)
    os.makedirs(root, exist_ok=True)
    run = tempfile.mkdtemp(prefix="meshaxiom_", dir=root)
    aligned = os.path.join(run, "aligned.glb")
    result = subprocess.run([PY, os.path.join(HERE, "meshaxiom_miku.py"), source, aligned, front_axis])
    if result.returncode:
        sys.exit("MeshAxiom mesh preparation failed - see the log above")
    baked = miku(name, aligned, image, seed=miku_seed, steps=miku_steps, pbr_steps=pbr_steps,
                 pbr_mode=pbr_mode, texture_size=texture_size, out_dir=run)
    if not os.path.getsize(baked):
        sys.exit("MIKU exported an empty GLB")
    out = os.path.join(COMFY, "output", "3D", f"{name}_meshaxiom_miku.glb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(baked, out)
    print("  PBR GLB:", out)
    return out


def hi3d_arguments(rest):
    """hi3d CLI: [mesh.glb] [seed] [--resolution 512|1024|1536] [--steps N] [--cpu-offload] [--offline] [--local] [--chain]."""
    rest, flags, i = list(rest), {}, 0
    while i < len(rest):
        item = rest[i]
        if item.startswith(("--resolution=", "--steps=")):
            key, _, value = item[2:].partition("=")
            flags[key] = value
            del rest[i]
        elif item in ("--resolution", "--steps"):
            if i + 1 >= len(rest):
                sys.exit(f"{item} needs a number after it")
            flags[item[2:]] = rest[i + 1]
            del rest[i:i + 2]
        elif item in ("--cpu-offload", "--offline", "--local", "--chain"):
            flags[item[2:]] = True
            del rest[i]
        else:
            i += 1
    glbs = [x for x in rest if x.lower().endswith(".glb")]
    other = [x for x in rest if not x.lower().endswith(".glb")]
    if len(glbs) > 1 or len(other) > 1 or any(not x.isdigit() for x in other):
        sys.exit("hi3d takes [mesh.glb] [seed] --resolution 512|1024|1536 --steps N --cpu-offload --offline --local --chain")
    try:
        resolution, steps = int(flags.get("resolution", 1024)), int(flags.get("steps", 25))
    except ValueError:
        sys.exit("--resolution and --steps must be whole numbers")
    if resolution not in (512, 1024, 1536):
        sys.exit("--resolution must be 512, 1024 or 1536")
    if steps < 1:
        sys.exit("--steps needs a positive whole number")
    return dict(glb=glbs[0] if glbs else None, seed=int(other[0]) if other else 0, resolution=resolution, steps=steps,
                cpu_offload=bool(flags.get("cpu-offload")), offline=bool(flags.get("offline")),
                local=bool(flags.get("local")), chain=bool(flags.get("chain")))


def hi3d(name, glb=None, resolution=1024, steps=25, seed=0, cpu_offload=False, offline=False, local=False, chain=False):
    """Hi3D v1.0 refinement: coarse GLB + front view -> output/3D/<name>_hi3d.glb (no textures).

    Default engine: the official sparc3d pipeline in its own CUDA env (setup_hi3d.sh; NVIDIA-only).
    --local: the ComfyUI-Hi3D nodes on this box's ROCm ComfyUI server (Aero-Ex ComfyUI-Hi3D,
    hi3d_v1.safetensors) - pure-PyTorch sparse decoder over comfy.ldm.trellis2, no spconv needed,
    so it runs on the RX 6800. --chain (local only) runs the release chain 512 -> 1024 -> 1536."""
    if local:
        return hi3d_local(name, glb, resolution, steps, seed, chain)
    if not os.path.isfile(HI3D_PYTHON):
        sys.exit(f"no Hi3D env python at {HI3D_PYTHON} - run setup_hi3d.sh (README: Hi3D refinement)")
    glb = glb or newest_mesh(name)
    out = os.path.join(COMFY, "output", "3D", f"{name}_hi3d.glb")
    if not os.path.isfile(glb):
        sys.exit(f"no such mesh: {glb}")
    if os.path.abspath(glb) == os.path.abspath(out):
        sys.exit(f"{out} is this command's own output - refine from a raw mesh instead")
    ref = os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(ref):
        sys.exit(f"no reference view {ref} - run sheet+split (or views) first")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    args = [HI3D_PYTHON, os.path.join(HERE, "hi3d_refine.py"), "--image", ref, "--coarse", os.path.abspath(glb),
            "--output", out, "--model", HI3D_MODEL, "--resolution", str(resolution), "--steps", str(steps),
            "--seed", str(seed)]
    for flag, encoder in HI3D_ENCODERS:   # local copies when setup_hi3d.sh got them; otherwise Hi3D uses the Hub
        path = os.path.join(os.path.dirname(HI3D_MODEL), encoder)
        if os.path.isfile(os.path.join(path, "config.json")):
            args += [flag, path]
    args += ["--cpu-offload"] if cpu_offload else []
    args += ["--offline"] if offline else []
    print("  mesh:", glb, f"-> Hi3D refine {resolution}, seed {seed}")
    log = os.path.splitext(out)[0] + ".hi3d.log"
    started = time.time_ns()
    try:
        returncode = run_asset_process(args, log, int(os.environ.get("PA_HI3D_TIMEOUT", 14400)))
    except subprocess.TimeoutExpired:
        sys.exit("Hi3D timed out (PA_HI3D_TIMEOUT). Coarse mesh is unchanged.")
    except OSError as e:
        sys.exit(f"Hi3D env python failed to start: {e} - is {HI3D_PYTHON} a working python? Rerun setup_hi3d.sh")
    report_path = os.path.splitext(out)[0] + ".report.json"
    try:
        with open(report_path) as stream:
            report = json.load(stream)
        fresh = os.stat(report_path).st_mtime_ns >= started
    except (OSError, ValueError):
        report, fresh = {}, False
    if returncode or not fresh or report.get("status") != "refined" or not os.path.isfile(out):
        with open(log) as stream:
            detail = stream.read()[-3000:]
        sys.exit(f"Hi3D refinement failed. See {log}\n" + detail)
    print(f"  {report.get('coarse_faces')} -> {report.get('faces')} faces in {report.get('seconds')}s "
          f"on {report.get('cuda_device')}")
    print("  next: pa.py prep", name, out, "  then  pa.py texture", name, out)
    return out


def hi3d_local(name, glb=None, resolution=1024, steps=25, seed=0, chain=False):
    """Hi3D v1.0 refinement on this box: the ComfyUI-Hi3D nodes through the ROCm ComfyUI server.
    Coarse GLB + front view -> output/3D/<name>_hi3d.glb (geometry only, coarse mesh's frame kept:
    VAEDecodeHi3D fits the decode back into the voxelized mesh's bounds)."""
    glb = glb or newest_mesh(name)
    if not os.path.isfile(glb):
        sys.exit(f"no such mesh: {glb}")
    ref = os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(ref):
        sys.exit(f"no reference view {ref} - run sheet+split (or views) first")
    ckpt = os.environ.get("PA_HI3D_CKPT", "hi3d_v1.safetensors")
    if not os.path.isfile(os.path.join(COMFY, "models", "checkpoints", ckpt)):
        sys.exit(f"no Hi3D weights models/checkpoints/{ckpt} - get them from HF Aero-Ex/ComfyUI-Hi3D "
                 "(hi3d_v1.safetensors fp16 7.7 GB or hi3d_v1_int8.safetensors 4.3 GB)")
    glb_in = f"pa_{name}_coarse.glb"
    ref_in = f"pa_{name}_hi3d_ref.png"
    shutil.copy(glb, os.path.join(COMFY, "input", "3d", glb_in))
    shutil.copy(ref, os.path.join(COMFY, "input", ref_in))
    p = wf("hi3d_chain.json" if chain else "hi3d_refine.json")
    p["1"]["inputs"]["ckpt_name"] = ckpt
    p["4"]["inputs"]["image"] = ref_in
    p["9"]["inputs"]["model_file"] = f"3d/{glb_in}"
    p["13"]["inputs"]["seed"] = new_seed(seed)
    p["13"]["inputs"]["steps"] = steps
    if chain:
        for node in ("21", "24"):
            p[node]["inputs"]["seed"] = seed
            p[node]["inputs"]["steps"] = steps
        p["26"]["inputs"]["filename_prefix"] = f"3d/hi3d_{name}"
    else:
        p["11"]["inputs"]["resolution"] = resolution  # remesh res must match refine res (1024 remesh wedged the gfx ring)
        p["12"]["inputs"]["resolution"] = str(resolution)
        p["15"]["inputs"]["filename_prefix"] = f"3d/hi3d_{name}"
    print("  mesh:", glb, "->", ("Hi3D chain 512->1024->1536" if chain else f"Hi3D refine {resolution}"),
          f", {steps} steps/pass, seed {p['13']['inputs']['seed']}")
    files = run(p, "hi3d")
    produced = [f for f in files if f.endswith(".glb")]
    if not produced:
        sys.exit("Hi3D refinement produced no GLB")
    out = os.path.join(COMFY, "output", "3D", f"{name}_hi3d.glb")
    if os.path.exists(out):
        shutil.copy2(out, out + ".prev")  # keep the last result (a rerun must not destroy it)
    if os.path.abspath(produced[-1]) != os.path.abspath(out):
        shutil.move(produced[-1], out)
    print("  next: pa.py prep", name, out, "  then  pa.py texture", name, out)
    return out


def d3dv3(name, glb=None, resolution=1536, seed=2026):
    """Direct3D-V3 refinement: coarse GLB + RGBA front view -> output/3D/<name>_d3dv3.glb.

    Runs the official DreamTechAI Direct3D-V3 1.1 cascade (512 -> 1024 -> 1536)
    directly in the ComfyUI env - no server needed. The DINOv3 encoder pass uses a chunked-SDPA
    wrapper (this torch build only ships the math SDPA backend). The input view must be
    RGBA - BiRefNet background removal NaNs under fp16 autocast on this GPU.
    See dev/D3DV3_ROCM.md."""
    glb = glb or newest_mesh(name)
    if not os.path.isfile(glb):
        sys.exit(f"no such mesh: {glb}")
    ref = os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(ref):
        sys.exit(f"no reference view {ref} - run sheet+split (or views) first")
    from PIL import Image
    if Image.open(ref).mode != "RGBA":
        sys.exit(f"{ref} is not RGBA - Direct3D-V3 needs an alpha view (BiRefNet is broken on gfx1030)")
    repo = os.environ.get("PA_D3DV3_REPO", os.path.join(HERE, "dev", "d3dv3", "Direct3D-V3-1.1"))
    runner = os.path.join(HERE, "dev", "d3dv3", "run_d3dv3_cascade.py")
    for p in (repo, runner):
        if not os.path.exists(p):
            sys.exit(f"missing {p} - see the Direct3D-V3 1.1 setup in dev/D3DV3_ROCM.md")
    vox_lib = os.path.join(HERE, "dev", "torch-rdna2", "python", "torch_rdna2",
                           "_lib", "librdna2_voxelize.so")
    if not os.path.isfile(vox_lib):
        sys.exit(f"missing {vox_lib} - run: python dev/torch-rdna2/scripts/build_voxelizer.py")
    model_dir = os.path.abspath(os.path.expanduser(os.environ.get(
        "PA_D3DV3_MODEL_DIR", os.path.join(COMFY, "models", "direct3d_v3", "Direct3D-V3-1.1"))))
    if not os.path.isdir(model_dir):
        sys.exit(f"no Direct3D-V3 weights at {model_dir} - see dev/D3DV3_ROCM.md")
    out = os.path.join(COMFY, "output", "3D", f"{name}_d3dv3.glb")
    if os.path.exists(out):
        shutil.copy2(out, out + ".prev")  # a rerun must not destroy the last result
    py = sys.executable
    env = dict(os.environ, PYTHONPATH=f"{COMFY}/.runtime-deps:{repo}", PA_D3DV3_MODEL_DIR=model_dir,
               PA_D3DV3_MODEL_LOAD=os.environ.get("PA_D3DV3_MODEL_LOAD", "staged"),
               PA_D3DV3_CONTEXT_CACHE_MIB=os.environ.get("PA_D3DV3_CONTEXT_CACHE_MIB", "2048"),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if fable_dir := env.get("PA_D3DV3_FABLE_DIR"):
        fable_dir = os.path.abspath(os.path.expanduser(fable_dir))
        if not os.path.isfile(os.path.join(fable_dir, "fable_attn", "__init__.py")):
            sys.exit(f"no fable_attn package under {fable_dir}")
        env["PYTHONPATH"] = f"{fable_dir}:{env['PYTHONPATH']}"
    local_encoder = os.path.join(COMFY, "models", "direct3d_v3", "Phase5-SSD", "encoder")
    if not env.get("PA_D3DV3_ENCODER_DIR") and os.path.isfile(os.path.join(local_encoder, "model.safetensors")):
        env["PA_D3DV3_ENCODER_DIR"] = local_encoder
    for key in ("PA_D3DV3_ENCODER_DIR", "PA_D3DV3_LINEAR_TABLE"):
        if env.get(key):
            env[key] = os.path.abspath(os.path.expanduser(env[key]))
    print("  mesh:", glb, "->", f"Direct3D-V3 cascade -> {resolution}", f", seed {seed}")
    r = subprocess.run([py, runner, ref, glb, out, str(resolution), "--seed", str(seed)], cwd=repo, env=env)
    if r.returncode != 0 or not os.path.isfile(out):
        sys.exit("Direct3D-V3 cascade failed - see the log above")
    print("  next: pa.py prep", name, out, "  then  pa.py texture", name, out)
    return out


def cutout(name, image=None):
    """BEN3 background removal: any RGB image -> RGBA cutout in ComfyUI/input/<name>_cutout.png.

    BEN3 (PramaLLC, DINOv3-ViT-B/16 + DPT multi-hypothesis head) replaces the broken-on-gfx1030
    BiRefNet: mask IoU vs alpha 0.84-0.94, run-to-run identical in fp32. fp16 is NOT safe here
    (nondeterministic on some inputs), so the workflow pins precision fp32. The server needs
    MIOPEN_FIND_MODE=3 (launch_comfy_qwen.sh) or the DPT convs silently corrupt.
    """
    image = image or os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if not os.path.isfile(os.path.join(COMFY, "models", "BEN3", "ben3.pth")):
        sys.exit("no BEN3 weights models/BEN3/ben3.pth - download PramaLLC/BEN3/ben3.pth (0.46 GB)")
    dst = f"pa_{name}_cutout_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("ben3_cutout.json")
    p["2"]["inputs"]["image"] = dst
    p["4"]["inputs"]["filename_prefix"] = f"ben3/{name}_cutout"
    print("  image:", image)
    files = run(p, "cutout")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("BEN3 cutout produced no PNG")
    out = os.path.join(COMFY, "input", f"{name}_cutout.png")
    if os.path.exists(out):
        shutil.copy2(out, out + ".prev")
    if os.path.abspath(produced[-1]) != os.path.abspath(out):
        shutil.move(produced[-1], out)
    from PIL import Image as PImage
    mode = PImage.open(out).mode
    print("  cutout:", out, f"({mode})")
    if mode != "RGBA":
        print("  WARNING: output is not RGBA - check the BEN3 node output type")
    print("  next: pa.py asset", name, out, " (or use it wherever an RGBA view is needed)")
    return out


def hair(name, image=None, seed=0, max_strands=12000):
    """SAFE-Hair: single photo -> 3D strand hair as a GLB -> output/3d/<name>_hair.glb.

    Runs the ComfyUI-SAFE-Hair nodes (DINOv2 conditioner, one-step scalp-field decode,
    curl synthesis, test-time refine against the photo's hair mask, per-point colours
    sampled from the photo). ~50 s. Needs the one-time USC-HairSalon template build
    (3.5 GB download, deleted after the build) - the loader does it automatically.
    gfx1030 requirements: MIOPEN_FIND_MODE=3, MEDIAPIPE_DISABLE_GPU=1 and no DISPLAY
    (all set in launch_comfy_qwen.sh); warmup patches for the MIOpen first-call
    corruption; mediapipe must be 0.10.x (1.3.0 SIGKILLs itself). See
    dev/SAFE_HAIR_ROCM.md. Output frame: metres, y up, face towards +z, template head
    origin - move/scale onto the character's head.
    """
    image = image or os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    from PIL import Image as PImage
    if PImage.open(image).mode == "RGBA":
        image = cutout(name, image)  # a transparency render reads as an empty photo: flatten it first
    dst = f"pa_{name}_safehair_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("safe_hair.json")
    p["2"]["inputs"]["image"] = dst
    p["4"]["inputs"]["seed"] = new_seed(seed, bits=2 ** 32)  # SAFE-Hair caps the seed at uint32
    p["5"]["inputs"]["filename_prefix"] = f"3d/{name}_hair"
    p["5"]["inputs"]["max_strands"] = int(max_strands)
    print("  image:", image, f", seed {p['4']['inputs']['seed']}, max_strands {max_strands}")
    files = run(p, "hair")
    produced = [f for f in files if f.endswith(".glb")]
    if not produced:
        sys.exit("SAFE-Hair produced no GLB")
    out = os.path.join(COMFY, "output", "3D", f"{name}_hair.glb")
    if os.path.exists(out):
        shutil.copy2(out, out + ".prev")
    if os.path.abspath(produced[-1]) != os.path.abspath(out):
        shutil.move(produced[-1], out)
    print("  hair:", out)
    return out


def upscale(name, image=None, factor="x2", creativity=0, tile=1024, out_size=None):
    """Kandinsky ImageSR 2.0: one-step diffusion super-resolution, x2 or x4 -> output/KandinskySR/.

    Works on gfx1030 as-is (fp8 weights dequantize to bf16 per matmul; only the math SDPA
    backend exists here and that is enough). Per-tile blend keeps any input size. Creativity
    0 stays closest to the input: measured on this rig x2/c0 beats bicubic by +0.23 dB
    (downscale round-trip); x4/c0 is parity, and deep x4 on tiny inputs invents detail
    (generative by design). ~70 s for a 1024 tile run warm. See dev/KANDINSR_ROCM.md.
    """
    if image is None:
        image = os.path.join(COMFY, "input", f"{name}_views", "front.png")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    dst = f"pa_{name}_sr_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("kandinsky_sr_x4.json")
    p["1"]["inputs"]["image"] = dst
    p["4"]["inputs"]["upscale_factor"] = factor
    p["4"]["inputs"]["creativity"] = int(creativity)
    p["4"]["inputs"]["tile_size"] = int(tile)
    p["5"]["inputs"]["filename_prefix"] = f"kandsr/{name}"
    print("  image:", image, f", {factor}, creativity {creativity}, tile {tile}")
    files = run(p, "upscale")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("Kandinsky SR produced no PNG")
    out_dir = os.path.join(COMFY, "output", "KandinskySR")
    os.makedirs(out_dir, exist_ok=True)
    from PIL import Image as PImage
    img = PImage.open(produced[-1])
    if out_size:
        img = img.resize((int(out_size), int(out_size)), PImage.LANCZOS)
    out = os.path.join(out_dir, f"{name}_sr_{factor}.png")
    img.save(out)
    print("  upscaled:", out, img.size)
    return out


# Ideogram 4.6 samples tune mu with the resolution preset: Turbo 12 steps / mu 0.5,
# Default 20 / mu 0.0, Quality 48 / mu 0.0 (from Rebel AI's published workflow).
IDEOGRAM_PRESETS = {"turbo": (12, 0.5, 1.75), "default": (20, 0.0, 1.75), "quality": (48, 0.0, 1.5)}


def ideo(name, prompt, seed=None, preset="turbo", width=1024, height=1024, steps=None, unet=None):
    """Ideogram 4.6 GGUF text-to-image -> output/Ideogram46/<name>.png.

    Local ROCm path: GGUF UNET + the rig's Qwen3-VL-8B text encoder + Flux2 VAE, single-pass
    BasicGuider (CFG 1), Ideogram4Scheduler. Run setup_ideogram.sh once first. Structured JSON
    prompts (Ideogram's caption format) are supported by passing a JSON string as `prompt`.
    See dev/IDEOGRAM46_ROCM.md.
    """
    preset = preset.lower()
    if preset not in IDEOGRAM_PRESETS:
        sys.exit(f"unknown Ideogram preset {preset!r}; choose from {', '.join(IDEOGRAM_PRESETS)}")
    p = wf("ideogram46_t2i.json")
    p["4"]["inputs"]["text"] = prompt
    p["7"]["inputs"]["noise_seed"] = new_seed(seed)
    pst, mu, std = IDEOGRAM_PRESETS[preset]
    p["10"]["inputs"]["steps"] = int(steps) if steps is not None else pst
    p["10"]["inputs"]["mu"] = mu
    p["10"]["inputs"]["std"] = std
    for nid in ("9", "10"):
        p[nid]["inputs"]["width"] = int(width)
        p[nid]["inputs"]["height"] = int(height)
    if unet:
        p["1"]["inputs"]["unet_name"] = unet
    p["13"]["inputs"]["filename_prefix"] = f"Ideogram46/{name}"
    print("  prompt:", prompt[:120], f"[{preset}, {p['10']['inputs']['steps']} steps, {width}x{height}]")
    files = run(p, "ideo")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("Ideogram produced no PNG")
    out_dir = os.path.join(COMFY, "output", "Ideogram46")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.png")
    shutil.copy2(produced[-1], out)
    print("  image:", out)
    return out


def sam31(name, image, objects, threshold=0.5, refine=2, ckpt=None):
    """SAM 3.1 open-vocabulary segmentation -> input/<name>_sam31.png (RGBA cutout on the original image).

    Uses ComfyUI's native SAM3 nodes (v0.38+): CheckpointLoaderSimple auto-detects the SAM3.1
    architecture, CLIPTextEncode embeds the object phrase (max 32 tokens; "obj:N" limits
    detections), SAM3_Detect produces the mask, InvertMask + JoinImageWithAlpha apply it as
    alpha. Run setup_sam31.sh once first. See dev/SAM31_ROCM.md.
    """
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if not os.path.isfile(os.path.join(COMFY, "models", "checkpoints", "sam3.1_multiplex_fp16.safetensors")):
        sys.exit("no SAM 3.1 checkpoint - run setup_sam31.sh once first")
    dst = f"pa_{name}_sam31_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("sam31_segment.json")
    p["1"]["inputs"]["image"] = dst
    p["3"]["inputs"]["text"] = objects
    p["4"]["inputs"]["threshold"] = float(threshold)
    p["4"]["inputs"]["refine_iterations"] = int(refine)
    if ckpt:
        p["2"]["inputs"]["ckpt_name"] = ckpt
    p["7"]["inputs"]["filename_prefix"] = f"SAM31/{name}"
    print("  image:", image, f"objects: {objects!r}, threshold {threshold}, refine {refine}")
    files = run(p, "sam31")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("SAM 3.1 produced no PNG")
    out = os.path.join(COMFY, "input", f"{name}_sam31.png")
    if os.path.exists(out):
        shutil.copy2(out, out + ".prev")
    if os.path.abspath(produced[-1]) != os.path.abspath(out):
        shutil.move(produced[-1], out)
    from PIL import Image as PImage
    mode = PImage.open(out).mode
    print("  segmented:", out, f"({mode})")
    if mode != "RGBA":
        print("  WARNING: output is not RGBA - check JoinImageWithAlpha")
    return out


ALPHA_DEFAULT_ADAPTER = "flux2_klein_base_9b_t2rgba"


def alpha(name, prompt, seed=None, size=1024, steps=4, adapter=ALPHA_DEFAULT_ADAPTER):
    """AlphaAnything text-to-RGBA -> output/AlphaAnything/<name>.png (single transparent layer).

    Uses supElement's native ComfyUI nodes with WLuLi's t2rgba adapter on the rig's FLUX.2 Klein
    GGUF, Flux2 VAE and Qwen3-8B text encoder. Run setup_alphaanything.sh once first and restart
    ComfyUI so the new nodes register. See dev/ALPHAANYTHING_ROCM.md.
    """
    pack = os.path.join(COMFY, "custom_nodes", "ComfyUI_Alpha_Anything")
    if not os.path.isdir(pack):
        sys.exit("no AlphaAnything node pack - run setup_alphaanything.sh once first, then restart ComfyUI")
    adapter_dir = os.path.join(COMFY, "models", "alphaanything", adapter)
    if not all(os.path.isfile(os.path.join(adapter_dir, f)) for f in
               ("adapter_config.json", "pytorch_lora_weights.safetensors", "alpha_decoder.safetensors")):
        sys.exit(f"no AlphaAnything adapter {adapter!r} - run setup_alphaanything.sh once first")
    p = wf("alphaanything_t2rgba.json")
    p["4"]["inputs"]["text"] = prompt
    p["5"]["inputs"]["adapter"] = adapter
    p["6"]["inputs"]["seed"] = new_seed(seed)
    p["6"]["inputs"]["steps"] = int(steps)
    p["9"]["inputs"]["width"] = int(size)
    p["9"]["inputs"]["height"] = int(size)
    p["8"]["inputs"]["filename_prefix"] = f"AlphaAnything/{name}"
    print("  prompt:", prompt[:120], f"[{adapter}, {steps} steps, {size}x{size}]")
    files = run(p, "alpha")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("AlphaAnything produced no PNG")
    out_dir = os.path.join(COMFY, "output", "AlphaAnything")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.png")
    shutil.copy2(produced[-1], out)
    from PIL import Image as PImage
    mode = PImage.open(out).mode
    print("  image:", out, f"({mode})")
    if mode != "RGBA":
        print("  WARNING: output is not RGBA - check AlphaAnythingVaeDecode")
    return out


# Marigold V2: released depth parameterizations whose values shrink with distance.
MARIGOLD_DISPARITY = {"Disparity-base", "Disparity-layered"}
MARIGOLD_MODALITIES = ("depth", "normals", "albedo")
MARIGOLD_DEFAULT_DEPTH = "Log-stage2"
MARIGOLD_EMBED_PREFIX = {"depth": "qwen_edit_2509_qwen_depth_realimg512",
                         "normals": "qwen_edit_2509_qwen_normals_dummy512",
                         "albedo": "qwen_edit_2509_qwen_albedo_rgb_dummy512"}


MOGE_DEFAULT_MODEL = "moge_2_vitl_normal_fp16.safetensors"
MOGE_RENDER_MODES = ("depth_colored", "depth", "normal", "mask")
MOGE_RENDER_NODES = ("4", "5")
MOGE_MESH_NODES = ("6", "7")

# The node emits five images in this order; SaveImage nodes 3..7 mirror the indices.
PBRFUSION4_KINDS = ("depth", "depth_filtered", "normal", "normal_scharr", "intensity")

SKINTOKENS_DEFAULT_MODEL = "skintokens_bf16.safetensors"
SKINTOKENS_BONE_NAMES = ("articulated", "mixamo", "ue5", "vroid")
SKINTOKENS_STYLES = ("articulation", "vroid", "rignet")


def skintokens(name, mesh, seed=0, num_beams=10, top_k=5, top_p=0.95, temperature=1.0,
               repetition_penalty=2.0, use_skeleton=False, bone_names="articulated",
               postprocess=False, skeleton_style="articulation", model=SKINTOKENS_DEFAULT_MODEL):
    """SkinTokens/TokenRig auto-rigging: mesh -> rigged GLB -> output/SkinTokens/<name>.glb.

    Aero-Ex's dependency-free ComfyUI port predicts a skeleton and per-vertex skin weights
    from a character mesh with Qwen3-0.6B + a SkinTokens FSQ VAE. glTF input keeps its
    materials, textures and node hierarchy; only bones/skin are added. Run setup_skintokens.sh
    once first and restart ComfyUI. See dev/SKINTOKENS_ROCM.md.
    """
    if not os.path.isfile(mesh):
        sys.exit(f"no such mesh: {mesh}")
    if bone_names not in SKINTOKENS_BONE_NAMES:
        sys.exit(f"unknown bone_names {bone_names!r}; choose from {', '.join(SKINTOKENS_BONE_NAMES)}")
    if skeleton_style not in SKINTOKENS_STYLES:
        sys.exit(f"unknown skeleton_style {skeleton_style!r}; choose from {', '.join(SKINTOKENS_STYLES)}")
    pack = os.path.join(COMFY, "custom_nodes", "ComfyUI-SkinTokens")
    if not os.path.isdir(pack):
        sys.exit("no SkinTokens node pack - run setup_skintokens.sh once first, then restart ComfyUI")
    if not os.path.isfile(os.path.join(COMFY, "models", "checkpoints", model)):
        sys.exit(f"no SkinTokens checkpoint {model!r} - run setup_skintokens.sh once first")
    dst = f"pa_{name}_skintokens_in.glb"
    shutil.copy(mesh, os.path.join(COMFY, "input", "3d", dst))
    p = wf("skintokens_rig.json")
    p["1"]["inputs"]["model_file"] = f"3d/{dst}"
    p["2"]["inputs"]["model_name"] = model
    gen = p["3"]["inputs"]
    gen["seed"] = int(seed) % (1 << 64)
    gen["num_beams"] = int(num_beams)
    gen["top_k"] = int(top_k)
    gen["top_p"] = float(top_p)
    gen["temperature"] = float(temperature)
    gen["repetition_penalty"] = float(repetition_penalty)
    gen["use_skeleton"] = bool(use_skeleton)
    gen["bone_names"] = bone_names
    gen["postprocess"] = bool(postprocess)
    gen["skeleton_style"] = skeleton_style
    p["4"]["inputs"]["filename_prefix"] = f"3d/skintokens_{name}"
    print("  mesh:", mesh, f"[model {model}, seed {seed}, {num_beams} beams, bones {bone_names}, style {skeleton_style}]")
    files = run(p, "skintokens")
    produced = [f for f in files if f.lower().endswith(".glb")]
    if not produced:
        sys.exit("SkinTokens produced no GLB")
    out_dir = os.path.join(HERE, "output", "SkinTokens")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.glb")
    shutil.copy2(produced[-1], out)
    print("  rigged mesh:", out)
    print("  SkinTokens adds bones and weights. For Blender playback, animate the rig or retarget a clip to it.")
    return out


def pbrfusion4(name, image, intensity_blend=0.30, opengl_normal=False, optimize=True,
               bilateral_d=10, bilateral_sigma_color=50.0, bilateral_sigma_space=50.0, scharr_scale_xy=1.0):
    """PBRFusion4 baked-texture maps -> output/PBRFusion4/<name>_<kind>.png (5 images).

    One image -> depth, bilateral-filtered depth, normal, Scharr normal and intensity maps.
    Deterministic (no seed). Run setup_pbrfusion4.sh once first and restart ComfyUI.
    See dev/PBRFUSION4_ROCM.md.
    """
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    pack = os.path.join(COMFY, "custom_nodes", "COMFYUI-PBRFusion4")
    if not os.path.isdir(pack):
        sys.exit("no PBRFusion4 node pack - run setup_pbrfusion4.sh once first, then restart ComfyUI")
    model = os.path.join(COMFY, "models", "pbrfusion4", "PBRFusion4.safetensors")
    if not os.path.isfile(model):
        sys.exit("no PBRFusion4 checkpoint - run setup_pbrfusion4.sh once first")
    dst = f"pa_{name}_pbrfusion4_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("pbrfusion4_depth_normal.json")
    p["1"]["inputs"]["image"] = dst
    gen = p["2"]["inputs"]
    gen["intensity_blend"] = float(intensity_blend)
    gen["opengl_normal"] = bool(opengl_normal)
    gen["optimize"] = bool(optimize)
    gen["bilateral_d"] = int(bilateral_d)
    gen["bilateral_sigma_color"] = float(bilateral_sigma_color)
    gen["bilateral_sigma_space"] = float(bilateral_sigma_space)
    gen["scharr_scale_xy"] = float(scharr_scale_xy)
    for i, kind in enumerate(PBRFUSION4_KINDS):
        p[str(3 + i)]["inputs"]["filename_prefix"] = f"PBRFusion4/{name}_{kind}"
    print("  image:", image, f"[blend {intensity_blend}, {'OpenGL' if opengl_normal else 'DirectX'} normals, "
          f"optimize {optimize}]")
    files = run(p, "pbrfusion4")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("PBRFusion4 produced no PNG")
    out_dir = os.path.join(HERE, "output", "PBRFusion4")
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for kind in PBRFUSION4_KINDS:
        match = next((f for f in produced if os.path.basename(f).startswith(f"{name}_{kind}_")), None)
        if match is None:
            sys.exit(f"PBRFusion4 produced no {kind} map")
        dest = os.path.join(out_dir, f"{name}_{kind}.png")
        shutil.copy2(match, dest)
        out.append(dest)
    print("  images:", ", ".join(out))
    return out


def moge(name, image, mode="depth_colored", model=MOGE_DEFAULT_MODEL, resolution=9, fov=0.0,
         batch_size=1, decimation=1, threshold=0.04, texture=True):
    """MoGe monocular geometry (native ComfyUI nodes) -> output/MoGe/<name>.png or .glb.

    One image -> geometry packet -> either a rendered depth/normal/mask preview or a
    triangulated textured mesh. Run setup_moge.sh once first to fetch the weights.
    See dev/MOGE_ROCM.md.
    """
    mode = mode.lower()
    mesh = mode == "mesh"
    if not mesh and mode not in MOGE_RENDER_MODES:
        sys.exit(f"unknown MoGe mode {mode!r}; choose from {', '.join(MOGE_RENDER_MODES)}, mesh")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    model_path = os.path.join(COMFY, "models", "geometry_estimation", model)
    if not os.path.isfile(model_path):
        sys.exit(f"no MoGe checkpoint {model!r} - run setup_moge.sh once first")
    dst = f"pa_{name}_moge_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("moge_geometry.json")
    p["1"]["inputs"]["image"] = dst
    p["2"]["inputs"]["model_name"] = model
    p["3"]["inputs"]["resolution_level"] = int(resolution)
    p["3"]["inputs"]["fov_x_degrees"] = float(fov)
    p["3"]["inputs"]["batch_size"] = int(batch_size)
    if mesh:
        p["6"]["inputs"]["decimation"] = int(decimation)
        p["6"]["inputs"]["discontinuity_threshold"] = float(threshold)
        p["6"]["inputs"]["texture"] = bool(texture)
        p["7"]["inputs"]["filename_prefix"] = f"MoGe/{name}"
        for nid in MOGE_RENDER_NODES:
            del p[nid]
        ext = ".glb"
    else:
        p["4"]["inputs"]["output"] = "normal_opengl" if mode == "normal" else mode
        p["5"]["inputs"]["filename_prefix"] = f"MoGe/{name}"
        for nid in MOGE_MESH_NODES:
            del p[nid]
        ext = ".png"
    detail = f"mesh, decimation {decimation}" if mesh else f"{mode}, resolution {resolution}"
    print("  image:", image, f"[model {model}, {detail}]")
    files = run(p, "moge")
    produced = [f for f in files if f.lower().endswith(ext)]
    if not produced:
        sys.exit(f"MoGe produced no {ext.lstrip('.').upper()}")
    out_dir = os.path.join(HERE, "output", "MoGe")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}{ext}")
    shutil.copy2(produced[-1], out)
    print("  image:" if not mesh else "  mesh:", out)
    return out


def marigold(name, image, modality="depth", depth_checkpoint=MARIGOLD_DEFAULT_DEPTH,
             max_side=1024, seed=2025, lora=None, unet=None, vae=None):
    """Marigold V2 single-step depth/normals/albedo -> output/MarigoldV2/<name>.png.

    Frozen Qwen-Image-Edit GGUF DiT + a modality LoRA with its fine-tuned VAE decoder;
    the LoRA checkpoint stands in for the text encoder through precomputed prompt embeddings.
    Run setup_marigold.sh once first and restart ComfyUI. See dev/MARIGOLDV2_ROCM.md.
    """
    modality = modality.lower()
    if modality not in MARIGOLD_MODALITIES:
        sys.exit(f"unknown Marigold modality {modality!r}; choose from {', '.join(MARIGOLD_MODALITIES)}")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    if modality == "depth" and lora is None:
        lora = f"marigoldv2-depth-{depth_checkpoint}.safetensors"
    elif lora is None:
        lora = f"marigoldv2-{modality}.safetensors"
    pack = os.path.join(COMFY, "custom_nodes", "ComfyUI-Marigold-v2")
    if not os.path.isdir(pack):
        sys.exit("no Marigold V2 node pack - run setup_marigold.sh once first, then restart ComfyUI")
    lora_path = os.path.join(COMFY, "models", "loras", lora)
    if not os.path.isfile(lora_path):
        sys.exit(f"no Marigold LoRA {lora!r} - run setup_marigold.sh once first")
    embed_dir = os.path.join(COMFY, "models", "marigold-v2", "Marigold-V2", "qwen_text_embeddings")
    prefix = MARIGOLD_EMBED_PREFIX[modality]
    if not all(os.path.isfile(os.path.join(embed_dir, f"{prefix}_prompt_{suffix}.pt"))
               for suffix in ("embeds", "mask")):
        sys.exit(f"no Marigold prompt embeddings for {modality} - run setup_marigold.sh once first")
    dst = f"pa_{name}_marigold_in.png"
    shutil.copy(image, os.path.join(COMFY, "input", dst))
    p = wf("marigold_v2_predict.json")
    p["1"]["inputs"]["image"] = dst
    if unet:
        p["2"]["inputs"]["unet_name"] = unet
    if vae:
        p["3"]["inputs"]["vae_name"] = vae
    p["4"]["inputs"]["lora_name"] = lora
    p["4"]["inputs"]["modality"] = modality
    p["4"]["inputs"]["depth_parameterization"] = ("disparity" if depth_checkpoint in MARIGOLD_DISPARITY
                                                   else "log_or_linear")
    p["5"]["inputs"]["max_side"] = int(max_side)
    p["5"]["inputs"]["encoder_seed"] = int(seed)
    if modality == "depth":
        p["7"]["inputs"]["images"] = ["6", 0]  # raw depth -> Spectral_r colormap
    else:
        # Predict's `image` is already the normals/albedo visualization; the colorizer
        # rejects non-depth raw predictions.
        for nid in ("6",):
            del p[nid]
        p["7"]["inputs"]["images"] = ["5", 0]
    p["7"]["inputs"]["filename_prefix"] = f"MarigoldV2/{name}"
    print("  image:", image, f"[{modality}/{depth_checkpoint if modality == 'depth' else modality}, "
          f"max_side {max_side}, seed {seed}]")
    files = run(p, "marigold")
    produced = [f for f in files if f.endswith(".png")]
    if not produced:
        sys.exit("Marigold V2 produced no PNG")
    out_dir = os.path.join(HERE, "output", "MarigoldV2")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.png")
    shutil.copy2(produced[-1], out)
    print("  image:", out)
    return out


MIKU_REPO = os.environ.get("PA_MIKU_REPO", os.path.join(HERE, "dev", "miku", "MIKU"))
MIKU_PBR_MODES = ("pack", "nonpack")


def miku_runner():
    if not os.path.isdir(MIKU_REPO):
        sys.exit("no MIKU checkout - run setup_miku.sh once first")
    if not os.path.isfile(os.path.join(MIKU_REPO, "miku", "vae_utils.py")):
        sys.exit("MIKU 512px tiled-VAE patch missing - rerun setup_miku.sh")
    runner = os.path.join(MIKU_REPO, "infer_miku.py")
    if not os.path.isfile(runner):
        sys.exit(f"missing {runner} - rerun setup_miku.sh")
    weights = os.path.join(MIKU_REPO, "checkpoints")
    required = ("albedo/pytorch_lora_weights.safetensors", "pbr/pytorch_lora_weights.safetensors",
                "pbr/dino_linear.pt", "dinov2/dinov2_vitl14_reg4_pretrain.pth",
                "flux2-klein-base-9b/model_index.json")
    missing = [r for r in required if not os.path.isfile(os.path.join(weights, r))]
    if missing:
        sys.exit("missing MIKU weights: " + ", ".join(missing) + " - run setup_miku.sh once first")
    return runner


def miku(name, mesh, image, seed=0, steps=10, pbr_steps=20, pbr_mode="pack",
         resolution=512, render_size=512, texture_size=1024, guidance=None,
         prompt=None, albedo_only=False, mv_only=False, no_glb=False, turbo=False,
         offload="sequential", config=None, out_dir=None):
    """MIKU PBR generation: reference image + mesh -> UV albedo/MR maps baked into a PBR GLB.

    MIKU (DreamTechAI/MIKU, SIGGRAPH Asia 2026) is a standalone CUDA pipeline, not a ComfyUI
    node pack: albedo prediction -> metallic/roughness -> UV baking/inpainting -> OBJ/GLB export.
    This runs its own infer_miku.py in the ComfyUI env with the ROCm HIP kernel fixes from
    setup_miku.sh, then copies the GLB and the albedo/roughness/metallic maps into
    output/Miku/<name>/. See dev/MIKU_ROCM.md. Run setup_miku.sh once first.
    Views default to 512px. Setup applies the tiled VAE decode patch (32 latent pixels /
    256px output): a single full-size fp16 decoder convolution resets gfx1030 here.
    """
    if not os.path.isfile(mesh):
        sys.exit(f"no such mesh: {mesh}")
    if not os.path.isfile(image):
        sys.exit(f"no such image: {image}")
    # MIKU runs with cwd=MIKU_REPO; resolve caller-relative input paths first.
    mesh, image = os.path.abspath(mesh), os.path.abspath(image)
    if pbr_mode not in MIKU_PBR_MODES:
        sys.exit(f"unknown pbr_mode {pbr_mode!r}; choose from {', '.join(MIKU_PBR_MODES)}")
    runner = miku_runner()
    out_dir = out_dir or os.path.join(HERE, "output", "Miku", name)
    os.makedirs(out_dir, exist_ok=True)
    out_obj = os.path.join(out_dir, "textured_mesh.obj")
    args = [PY, runner, "--mesh", mesh, "--image", image, "--output", out_obj,
            "--seed", str(seed), "--steps", str(steps), "--pbr-steps", str(pbr_steps),
            "--pbr-mode", pbr_mode, "--resolution", str(resolution),
            "--render-size", str(render_size), "--texture-size", str(texture_size)]
    if guidance is not None:  # otherwise keep the config's value (Turbo uses 1.0)
        args += ["--guidance", str(guidance)]
    if config:
        config_path = config if os.path.isabs(config) else os.path.join(MIKU_REPO, config)
        args += ["--config", config_path]
    elif turbo:
        args += ["--config", os.path.join(MIKU_REPO, "cfgs", "miku_turbo.yaml")]
    elif os.path.isfile(os.path.join(MIKU_REPO, "cfgs", "miku_gfx1030.yaml")):
        # gfx1030 has math-only SDPA; the default 2048px canvas OOMs on 16 GB.
        args += ["--config", os.path.join(MIKU_REPO, "cfgs", "miku_gfx1030.yaml")]
    if prompt:
        args += ["--prompt", prompt]
    if albedo_only:
        args.append("--albedo-only")
    if mv_only:
        args.append("--mv-only")
    if no_glb:
        args.append("--no-glb")
    if offload:
        args += ["--offload", offload]
    # dev/miku/sitecustomize.py disables peft 0.19's broken gptqmodel probe (gptqmodel is
    # installed here without optimum, and that probe raises instead of returning False
    # during MIKU's LoRA load). It must come first on PYTHONPATH so Python imports it.
    miku_env_dir = os.path.join(HERE, "dev", "miku")
    env = dict(os.environ, PYTHONPATH=f"{miku_env_dir}{os.pathsep}{MIKU_REPO}{os.pathsep}{COMFY}/.runtime-deps"
               f"{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
               ROCM_HOME="/opt/rocm-10.2.0", PYTORCH_ROCM_ARCH="gfx1030",
               # gfx1030 MIOpen's cached algo selection faults on the fp16 VAE decode
               # convolutions (the same issue that broke InvSR/BEN3); fast-find is exact.
               MIOPEN_FIND_MODE="3",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print("  mesh:", mesh, "reference:", image,
          f"[seed {seed}, {steps} albedo / {pbr_steps} PBR steps, {pbr_mode}, {texture_size}px UV]", flush=True)
    r = subprocess.run(args, cwd=MIKU_REPO, env=env)
    if r.returncode != 0:
        sys.exit("MIKU inference failed - see the log above")
    # infer_miku.py writes textured_mesh.glb next to the OBJ plus loose PNG maps in the debug dir.
    glb = os.path.join(out_dir, "textured_mesh.glb")
    if os.path.exists(glb):
        shutil.copy2(glb, os.path.join(out_dir, f"{name}_pbr.glb"))  # don't destroy the last result
        print("  GLB:", glb)
    else:
        # Some MIKU versions name the export after --output; find any fresh GLB under the out dir.
        found = [path for path in glob.glob(os.path.join(out_dir, "*.glb")) if os.path.abspath(path) != mesh]
        if not found:
            sys.exit("MIKU produced no GLB - check the inference log")
        glb = max(found, key=os.path.getmtime)
    for kind in ("albedo", "roughness", "metallic"):
        # maps may sit next to the OBJ or in <stem>_debug/. Match the suffix, not just
        # the kind anywhere in the name: MIKU also writes a combined
        # `textured_mesh_metallic_roughness.png`, which must not become either map.
        # Exclude this integration's own copies from earlier runs: otherwise a rerun
        # picks the stale `<name>_<kind>.png` and copies it onto itself.
        dest = os.path.join(out_dir, f"{name}_{kind}.png")
        candidates = glob.glob(os.path.join(out_dir, f"*{kind}.png")) + \
                     glob.glob(os.path.join(out_dir, "**", f"*{kind}.png"), recursive=True)
        candidates = [p for p in candidates if os.path.abspath(p) != os.path.abspath(dest)]
        if kind == "roughness":
            candidates = [p for p in candidates if "metallic" not in os.path.basename(p).lower()]
        if kind == "albedo" and not candidates:
            # MIKU's UV albedo atlas is exported as <output stem>.png, without "albedo".
            atlas = os.path.join(out_dir, "textured_mesh.png")
            if os.path.isfile(atlas):
                candidates = [atlas]
        if candidates:
            shutil.copy2(max(candidates, key=os.path.getmtime), dest)
    print("  output:", out_dir)
    return glb


def prep(name, glb=None, faces=40000, repair="full", angle=35, unwrap="smart", formats=("glb",), **options):
    """Repair -> triangle budget -> final normals -> Smart UV -> PBR transfer -> export."""
    glb = glb or newest_mesh(name)
    out = os.path.join(COMFY, "output", "3D", f"{name}_lp.glb")
    if os.path.abspath(glb) == os.path.abspath(out):
        out = os.path.join(COMFY, "output", "3D", f"{name}_lp_repaired.glb")
    return blender_pass(name, glb, out, faces=faces, repair=repair, angle=angle,
                        unwrap=unwrap, formats=formats, **options)


def fix(name, glb=None, repair="full", angle=35, unwrap="smart", formats=("glb", "obj", "fbx"), faces=0, **options):
    """Game-ready fix without decimation: full repair, normals, Smart UV, multi-format export."""
    glb = glb or newest_mesh(name)
    out = os.path.join(COMFY, "output", "3D", f"{name}_game.glb")
    if os.path.abspath(glb) == os.path.abspath(out):
        out = os.path.join(COMFY, "output", "3D", f"{name}_game_repaired.glb")
    return blender_pass(name, glb, out, faces=faces, repair=repair, angle=angle,
                        unwrap=unwrap, formats=formats, **options)


def sculpt(name, glb=None, voxel=0.0015, quads=25000, levels=3):
    """Sculpt base: drop floaters, voxel remesh to a closed manifold, QuadriFlow cage + multires detail; Smart UV on the cage (levels inherit it)."""
    glb = glb or newest_mesh(name)
    out = os.path.join(COMFY, "output", "3D", f"{name}_sculpt.glb")
    return blender_pass(name, glb, out, faces=0, repair="full", angle=0, unwrap="smart", formats=("glb", "obj", "blend"),
                        voxel_size=voxel, min_component_faces=200, materials="discard",
                        quad_faces=quads, multires=levels if quads else 0)


def blender_pass(name, glb, out, faces, repair, angle, unwrap, formats, **options):
    # blender -b takes its Python home from the first python3.13 on PATH; uv's static one in ~/.local/bin breaks it
    env = dict(os.environ, PATH=":".join(p for p in os.environ.get("PATH", "").split(":") if not p.endswith("/.local/bin")))
    print("  mesh:", glb)
    formats = tuple(dict.fromkeys(("glb",) + tuple(formats)))
    args = [os.environ.get("BLENDER_BIN", "blender"), "-b", "--factory-startup", "--disable-autoexec",
            "--python-exit-code", "1", "--python", os.path.join(HERE, "prep_mesh.py"),
            "--", os.path.abspath(glb), out, "--faces", str(faces)]
    args += ["--repair", repair, "--angle", str(angle), "--unwrap", unwrap, "--formats", ",".join(formats)]
    for key, value in options.items():
        if value is None or value is False:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    started = time.time_ns()
    try:
        r = subprocess.run(args, env=env, capture_output=True, text=True,
                           timeout=int(os.environ.get("PA_BLENDER_TIMEOUT", 3600)))
    except FileNotFoundError:
        sys.exit("Blender not found. Install Blender 4.2+ or set BLENDER_BIN to its executable.")
    except subprocess.TimeoutExpired:
        sys.exit("Blender timed out (PA_BLENDER_TIMEOUT). Original mesh is unchanged.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = os.path.splitext(out)[0] + ".blender.log"
    with open(log, "w") as stream:
        stream.write(r.stdout + "\n" + r.stderr)
    stats = [line for line in r.stdout.splitlines() if line.startswith("PREP OK")]
    report_path = os.path.splitext(out)[0] + ".report.json"
    try:
        with open(report_path) as stream:
            report = json.load(stream)
        fresh = os.stat(report_path).st_mtime_ns >= started
    except (OSError, ValueError):
        report, fresh = {}, False
    if (r.returncode or not stats or not fresh or report.get("status") != "exported" or
            not report.get("validation_passed") or not os.path.isfile(out)):
        sys.exit(f"Blender cleanup failed; see {log}\n" + r.stdout[-2500:] + r.stderr[-2000:])
    for line in r.stdout.splitlines():
        if line.startswith(("PREP OK", "PREP WARNING")):
            print(" ", line)
    return out


def workflow_drift(workflow, info):
    """Node/input mismatches between an API workflow and the server's /object_info (ComfyUI renames inputs)."""
    problems = []
    for nid, node in workflow.items():
        spec = info.get(node.get("class_type"))
        if spec is None:
            problems.append(f"node {nid}: {node.get('class_type')} not installed")
            continue
        required, optional = spec["input"].get("required", {}), spec["input"].get("optional", {})
        given = {key.split(".")[0] for key in node.get("inputs", {})}  # autogrow inputs arrive as images.image_1
        for key in required:
            autogrow = isinstance(required[key][0], str) and required[key][0].startswith("COMFY_AUTOGROW")
            if key not in given and not autogrow:
                problems.append(f"node {nid} {node['class_type']}: missing input {key}")
        for key in sorted(given - required.keys() - optional.keys()):
            problems.append(f"node {nid} {node['class_type']}: unknown input {key}")
    return problems


def check():
    """One-command rig check (run it after a reboot or a ComfyUI update).
    Prints one line per item and returns the number of problems, so pa.py check exits 1."""
    bad = []
    blender = os.environ.get("BLENDER_BIN", "blender")
    if shutil.which(blender):
        print("ok   Blender: " + blender)
    else:
        print("MISSING Blender (install 4.2+ or set BLENDER_BIN)")
        bad.append("Blender")
    M = os.path.join(COMFY, "models")
    for rel in ("diffusion_models/qwen-image-2.1-Q8_0.gguf", "vae/qwen_image_2.1_vae_bf16.safetensors",
                "vae/trellis_2_texture_vae_bf16.safetensors", "vae/trellis_2_shape_vae_bf16.safetensors",
                "clip_vision/dino_v3_L_naf_fp32.safetensors", "text_encoders/Qwen3-VL-8B-Instruct-Q8_0.gguf",
                "text_encoders/Qwen3-VL-8B-Instruct-mmproj-F16.gguf", "diffusion_models/flux-2-klein-base-9b-Q8_0.gguf",
                "text_encoders/Qwen3-8B-Q8_0.gguf", "vae/flux2-vae.safetensors", "loras/ultratex_flux2.safetensors",
                "loras/ultratex_flux2_mr.safetensors", "ultratex/ultratex_flux2_decoder.pt",
                "background_removal/birefnet.safetensors", "background_removal/isnet-general-use.onnx",
                "checkpoints/sam3.1_multiplex_fp16.safetensors",
                "alphaanything/flux2_klein_base_9b_t2rgba/alpha_decoder.safetensors",
                "loras/marigoldv2-depth-Log-stage2.safetensors",
                "geometry_estimation/moge_2_vitl_normal_fp16.safetensors",
                "pbrfusion4/PBRFusion4.safetensors",
                "checkpoints/skintokens_bf16.safetensors",
                "marigold-v2/Marigold-V2/qwen_text_embeddings/qwen_edit_2509_qwen_depth_realimg512_prompt_embeds.pt",
                "marigold-v2/Marigold-V2/qwen_text_embeddings/qwen_edit_2509_qwen_normals_dummy512_prompt_embeds.pt",
                "marigold-v2/Marigold-V2/qwen_text_embeddings/qwen_edit_2509_qwen_albedo_rgb_dummy512_prompt_embeds.pt"):
        # same two places setup_models.sh accepts: models/<type>/ and the models/unet/ fallback
        ok = any(os.path.exists(os.path.join(M, d, rel)) for d in ("", "unet"))
        print(("ok   " if ok else "MISSING ") + rel)
        bad += [rel] if not ok else []
    node = os.path.join(COMFY, "custom_nodes", "ComfyUI-Trellis2-GGUF")
    src = "".join(open(f).read() for f in (os.path.join(node, "trellis2_gguf", "pipelines", "trellis2_image_to_3d.py"),
                                           os.path.join(node, "model_manager.py")) if os.path.exists(f))
    for needle in ("def run_pixal3d_multiview", "def get_proj_cond_shape_mv",
                   "if getattr(self, 'isPixal3D', False):", "Pixal3D-GGUF-MV"):
        print(("ok   " if needle in src else "MISSING ") + f"trellis2 node: {needle}")
        bad += [needle] if needle not in src else []
    head = subprocess.run(["git", "-C", os.path.join(COMFY, "custom_nodes", "ComfyUI-UltraTex"),
                           "log", "--oneline", "-1"], capture_output=True, text=True).stdout
    print(("ok   " if "8137da5" in head else "CHECK  ") + "ComfyUI-UltraTex pinned at 8137da5, the commit PixelArtistry's "
          f"workflows target (got {head.strip() or 'no clone'})")
    bad += ["ultratex pin"] if "8137da5" not in head else []
    # FlashAttention for gfx1030 (fable_attn HIP kernels + flash_attn compat name).
    # The pipeline's ComfyUI runs with --use-flash-attention; this catches a broken env
    # (missing libhipblaslt/aotriton after a ROCm upgrade, or the compat name uninstalled).
    try:
        probe = subprocess.run([PY, "-c",
                                "import torch, flash_attn, importlib.metadata as md;"
                                "from flash_attn import flash_attn_func;"
                                "q = torch.randn(1, 64, 2, 64, device='cuda', dtype=torch.float16);"
                                "o = flash_attn_func(q, q, q, causal=True); torch.cuda.synchronize();"
                                "print(md.version('flash_attn'), 'ok' if o.numel() else 'EMPTY')"],
                               capture_output=True, text=True, timeout=300,
                               env=dict(os.environ, LD_PRELOAD="/usr/lib/libstdc++.so.6"))
        ok = probe.returncode == 0 and "ok" in probe.stdout
        detail = probe.stdout.strip() or (probe.stderr.strip().splitlines() or ["error"])[-1]
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, detail = False, f"probe failed: {e}"
    print(("ok   " if ok else "CHECK  ") + "flash attention (gfx1030): " + detail)
    bad += ["flash attention"] if not ok else []
    # natten for the real NAF: the packaged natten-rocm drop-in is the default
    # (TRELLIS2_NATTEN_IMPL=rocm); the inline _natten_flex/_natten_shim stay as fallbacks.
    try:
        probe = subprocess.run([PY, "-c",
                                "import natten;"
                                "assert natten.__version__ >= '0.21', natten.__version__;"
                                "print(natten.__version__, natten._DEFAULT_BACKEND if hasattr(natten, '_DEFAULT_BACKEND') else 'patched')"],
                               capture_output=True, text=True, timeout=120)
        ok = probe.returncode == 0
        detail = probe.stdout.strip() or (probe.stderr.strip().splitlines() or ["error"])[-1]
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, detail = False, f"probe failed: {e}"
    print(("ok   " if ok else "CHECK  ") + "natten (rocm drop-in for real NAF): " + detail)
    bad += ["natten"] if not ok else []
    try:
        urllib.request.urlopen(URL + "/system_stats", timeout=5)
        print("ok   ComfyUI server reachable at " + URL)
        info = json.load(urllib.request.urlopen(URL + "/object_info", timeout=60))
        for name in sorted(os.listdir(os.path.join(HERE, "workflows"))):
            problems = workflow_drift(wf(name), info)
            print(("ok   " if not problems else "DRIFT  ") + f"workflow {name}" + "".join("\n       " + p for p in problems))
            bad += problems
    except (urllib.error.URLError, OSError) as e:
        print(f"DOWN   ComfyUI server at {URL}: {e} - start it with launch_comfy_qwen.sh")
        bad += ["server down"]
    # Hi3D v1.0 refinement is optional and CUDA-only (setup_hi3d.sh): without its env it is a note, not a problem.
    if not os.path.isfile(HI3D_PYTHON):
        print("note  hi3d refinement not set up (optional, CUDA-only; bash setup_hi3d.sh)")
    else:
        try:
            probe = subprocess.run([HI3D_PYTHON, "-c", "import sparc3d, torch; print(torch.cuda.is_available())"],
                                   capture_output=True, text=True, timeout=120)
            ok = probe.returncode == 0 and probe.stdout.strip() == "True"
            detail = "env imports sparc3d, cuda=" + (probe.stdout.strip() or
                                                     (probe.stderr.strip().splitlines() or ["error"])[-1])
        except (OSError, subprocess.TimeoutExpired) as e:
            ok, detail = False, f"env probe failed: {e}"
        print(("ok   " if ok else "CHECK  ") + "hi3d " + detail)
        bad += ["hi3d env"] if not ok else []
        local = [("model files", HI3D_MODEL, HI3D_FILES)]
        local += [(encoder, os.path.join(os.path.dirname(HI3D_MODEL), encoder), ENCODER_FILES)
                  for _, encoder in HI3D_ENCODERS]
        for label, directory, files in local:
            if not os.path.isdir(directory):
                print(f"note  hi3d {label} not local ({directory}); Hi3D takes it from the Hub")
                continue
            missing = [f for f in files if not os.path.isfile(os.path.join(directory, f))]
            print(("ok   " if not missing else "MISSING ") + f"hi3d {label}: " + (", ".join(missing) or "complete"))
            bad += [f"hi3d {label}: {f}" for f in missing]
    if bad:
        print(f"{len(bad)} problem{'s' if len(bad) != 1 else ''} above")
    else:
        print("all checks passed")
    return len(bad)


def texture(name, glb=None, res=1024):
    """UltraTex: re-texture a mesh from the front view (PBR albedo + ORM). res 1024 = test, 2048 = final (~4x slower)."""
    if not glb:
        lp = os.path.join(COMFY, "output", "3D", f"{name}_lp.glb")
        game = os.path.join(COMFY, "output", "3D", f"{name}_game.glb")
        # Prefer the game triangle budget over an old high-resolution _game output.
        manifest = os.path.join(COMFY, "output", "GameAssets", name, "asset_report.json")
        try:
            with open(manifest) as stream:
                production = json.load(stream)
            glb = os.path.join(os.path.dirname(manifest), production["lods"][0]["files"]["glb"])
        except (OSError, ValueError, KeyError, IndexError):
            glb = lp if os.path.exists(lp) else game if os.path.exists(game) else newest_mesh(name)
    ref = f"{name}_views/front.png"
    if not os.path.exists(os.path.join(COMFY, "input", ref)):
        sys.exit(f"missing ComfyUI/input/{ref} - run split first")
    # Check provenance, not the filename suffix. Explicit external models also get the pass.
    try:
        report_path = os.path.splitext(glb)[0] + ".report.json"
        with open(report_path) as stream:
            report = json.load(stream)
        report_root = os.path.abspath(os.path.join(os.path.dirname(report_path), report.get("portable_root", "")))
        outputs = [p if os.path.isabs(p) else os.path.join(report_root, p) for p in report.get("outputs", [])]
        prepared = (report.get("status") == "exported" and report.get("validation_passed") and
                    report.get("options", {}).get("unwrap") == "smart" and
                    os.path.abspath(glb) in map(os.path.abspath, outputs) and
                    os.path.getmtime(report_path) >= os.path.getmtime(glb))
    except (OSError, ValueError):
        prepared = False
    if not prepared:
        glb = prep(name, glb, materials="discard")
    print("  mesh:", glb)
    p = wf("04_texture.json")
    p["1"]["inputs"]["image"] = ref
    p["2"]["inputs"]["glb_path"] = os.path.abspath(glb)
    p["14"]["inputs"]["uv_mode"] = "keep_existing"
    seed = new_seed(None, 2 ** 31)
    for nid in ("18", "20"):  # albedo and metal/rough passes must share resolution and seed
        p[nid]["inputs"]["resolution"] = int(res)
        p[nid]["inputs"]["seed"] = seed
        p[nid]["inputs"]["attention"] = "comfy_default" if int(res) <= DENSE_MAX_RES else "ultratex_sparse"
        # UltraTex's own advice on out-of-memory: raise memory_factor (0 = auto, 12 with token chunking)
        p[nid]["inputs"]["memory_factor"] = float(os.environ.get("PA_TEXTURE_MEMORY_FACTOR",
                                                                 p[nid]["inputs"]["memory_factor"]))
    p["23"]["inputs"]["filename_prefix"] = f"UltraTex/{name}"
    # The generated view atlas and the normal views it was conditioned on: what to look at when a texture is wrong.
    p["30"]["inputs"]["filename_prefix"] = f"UltraTex/{name}_views"
    p["31"]["inputs"]["filename_prefix"] = f"UltraTex/{name}_normals"
    return run(p, "texture")


def mesh_arguments(rest, command):
    parser = argparse.ArgumentParser(prog=f"pa.py {command}")
    parser.add_argument("items", nargs="*")
    add_options(parser, faces=0 if command == "fix" else 40000,
                formats="glb,obj,fbx" if command == "fix" else "glb")
    args = parser.parse_args(rest)
    items = args.items
    del args.items
    if command in ("prep", "fix"):
        paths = [x for x in items if not x.isdigit()]
        counts = [x for x in items if x.isdigit()]
        if len(paths) > 1 or len(counts) > 1:
            parser.error("expected at most one input mesh and one triangle count")
        if counts and not any(x == "--faces" or x.startswith("--faces=") for x in rest):
            args.faces = int(counts[0])
        source = paths[0] if paths else None
    else:
        if len(items) > 1 or (items and not items[0].isdigit()):
            parser.error("expected at most one numeric seed")
        source = items[0] if items else None
    return source, vars(validate(parser, args))


def production_arguments(rest, command):
    items = list(rest)
    source = items.pop(0) if items and not items[0].startswith("--") else None
    if command in ("mesh", "all") and source is not None and not source.isdigit():
        sys.exit("Expected a numeric seed before production options")
    options = vars(parse_asset(["generated.glb", "output", "--name", "asset", *items]))
    for key in ("src", "dst", "name"):
        options.pop(key)
    return source, options


def pa_flags(rest):
    """Strip pa-level flags before the production options parser sees them."""
    rest, tries, resume, separate = list(rest), 1, False, False
    for flag in ("--resume", "--separate-views"):
        while flag in rest:
            rest.remove(flag)
            resume, separate = resume or flag == "--resume", separate or flag == "--separate-views"
    for i, item in enumerate(rest):
        if item == "--tries" or item.startswith("--tries="):
            value = item.split("=", 1)[1] if "=" in item else (rest[i + 1] if i + 1 < len(rest) else "")
            if not value.isdigit() or int(value) < 1:
                sys.exit("--tries needs a positive whole number")
            del rest[i:i + (1 if "=" in item else 2)]
            tries = int(value)
            break
    return rest, tries, resume, separate


def all_stages(name, src, desc, rest):
    """Everything in one go. --resume reuses each stage recorded in PixelArtistry/<name>.run.json when it ran
    with the same inputs and its files still exist; a regenerated stage invalidates everything after it."""
    rest, tries, resume, separate = pa_flags(rest)
    seed, options = production_arguments(rest, "all")
    if src.startswith("text:"):
        done = resume and rt.reusable(COMFY, name, "front", desc=src[5:], seed=seed, prompts=prompt_fingerprint())
        if done:
            img = done["outputs"][0]
            print("  resume: front view", img)
        else:
            img = front(name, src[5:], seed)[0]
            rt.record(COMFY, name, "front", desc=src[5:], seed=seed, prompts=prompt_fingerprint(), outputs=[img])
    else:
        done, img = False, src
    views_dir = os.path.join(COMFY, "input", f"{name}_views")
    view_inputs = dict(image=os.path.abspath(img), desc=desc, separate=separate, seed=seed,
                       prompts=prompt_fingerprint())
    done = done is not False and resume and rt.reusable(COMFY, name, "views", **view_inputs)
    if done:
        print("  resume: views", views_dir)
    else:
        if separate:
            views(name, img, desc, seed)
        else:
            split(name, sheet(name, img, desc, seed)[0])
        rt.record(COMFY, name, "views", **view_inputs,
                  outputs=[os.path.join(views_dir, f"{v}.png") for v in ("front", "left", "back", "right")])
    made = done and rt.reusable(COMFY, name, "mesh")
    if not made:
        return mesh(name, seed, options, tries)
    raw = made["outputs"][0]
    print("  resume: reconstruction", raw)
    built = rt.reusable(COMFY, name, "asset", source=raw)
    if built:
        print("  resume: production asset already built ->", built["outputs"][0])
        return built["outputs"]
    return finish(name, raw, [raw], options)


if __name__ == "__main__":
    configure_from_argv(sys.argv)
    a = sys.argv[1:]
    if not a or a[0] not in ("check", "front", "sheet", "split", "views", "mesh", "prep", "fix", "sculpt", "asset",
                             "texture", "hi3d", "d3dv3", "cutout", "hair", "upscale", "ideo", "sam31", "alpha",
                             "marigold", "moge", "pbrfusion4", "skintokens", "miku", "meshaxiom", "sprint3d", "worldsculpt",
                             "flooddiffusion2", "retarget", "watertight", "wtivo",
                             "autoremesher", "hymotion", "kimodo", "hunyuanpart", "meshanythingv2", "garmentgen", "garmentparticles", "matlat", "infinigen", "spatialgen", "cuacd", "meshopt", "gltfval", "motionbricks", "anigen", "rdmesh", "curiomesh", "pbrgen", "supratex", "lato2", "motion2mixamo",
                             "parts", "prompts", "all") or (a[0] != "check" and len(a) < 2):
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "check":
        sys.exit(1 if check() else 0)
    name = a[1]
    help_requested = cmd in ("watertight", "wtivo", "autoremesher", "hymotion", "kimodo", "hunyuanpart", "meshanythingv2", "garmentgen", "garmentparticles", "matlat", "infinigen", "spatialgen", "cuacd", "meshopt", "gltfval", "motionbricks", "anigen", "rdmesh") and name in ("-h", "--help")
    if not help_requested and not (name[:1].isalpha() and all(c.isalnum() or c == "_" for c in name)):
        sys.exit(f"<name> must be one word of letters, digits or _: got {name!r}")
    if cmd == "front":
        front(name, a[2], next((x for x in a[3:] if x.isdigit()), None))
    elif cmd == "sheet":
        sheet(name, a[2], a[3], next((x for x in a[4:] if x.isdigit()), None))
    elif cmd == "prompts":
        show_prompts(a[2] if len(a) > 2 else name)
    elif cmd == "split":
        split(name, a[2])
    elif cmd == "views":
        views(name, a[2], a[3], next((x for x in a[4:] if x.isdigit()), None))
    elif cmd == "mesh":
        rest, tries, _, _ = pa_flags(a[2:])
        seed, options = production_arguments(rest, cmd)
        mesh(name, seed, options, tries)
    elif cmd in ("watertight", "wtivo", "autoremesher", "hymotion", "kimodo", "hunyuanpart", "meshanythingv2", "garmentgen", "garmentparticles", "matlat", "infinigen", "spatialgen", "cuacd", "meshopt", "gltfval", "motionbricks", "anigen", "rdmesh"):
        runner = {"autoremesher": "autoremesher.py", "hymotion": "hymotion.py",
                  "kimodo": "kimodo_runner.py", "hunyuanpart": "hunyuanpart.py",
                  "meshanythingv2": "meshanythingv2.py", "garmentgen": "garmentgen.py",
                  "garmentparticles": "garmentparticles.py", "matlat": "matlat.py",
                  "infinigen": "infinigen.py", "spatialgen": "spatialgen.py",
                  "cuacd": "cuacd_runner.py", "meshopt": "meshoptimizer_runner.py",
                  "gltfval": "gltfvalidator_runner.py",
                  "motionbricks": "motionbricks_runner.py",
                  "anigen": "anigen_runner.py", "rdmesh": "rdmesh.py"}.get(cmd, "watertight.py")
        sys.exit(subprocess.call([PY, "-u", os.path.join(HERE, runner), *a[1:]],
                                 env=dict(os.environ, COMFY_DIR=COMFY)))
    elif cmd == "retarget":
        from pathlib import Path
        from retarget import retarget
        parser = argparse.ArgumentParser(prog="pa.py retarget <name>", allow_abbrev=False)
        parser.add_argument("rig", type=Path, help="SkinTokens humanoid GLB rigged with --bones mixamo")
        parser.add_argument("motion", type=Path, help="FloodDiffusion2 or Kimodo SOMA BVH in centimetres")
        retarget(name, **vars(parser.parse_args(a[2:])), comfy=COMFY)
    elif cmd == "flooddiffusion2":
        sys.exit(subprocess.call([PY, "-u", os.path.join(HERE, "flooddiffusion2.py"), *a[1:]],
                                 env=dict(os.environ, COMFY_DIR=COMFY)))
    elif cmd == "worldsculpt":
        from worldsculpt import run_worldsculpt
        run_worldsculpt(name, a[2:], python=PY, comfy=COMFY)
    elif cmd == "sprint3d":
        parser = argparse.ArgumentParser(prog="pa.py sprint3d <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("image", help="single image with a transparent background")
        parser.add_argument("--resolution", type=int, choices=(1024, 1536), help="target resolution (default 1024)")
        parser.add_argument("--seed", type=int, help="fine shape and texture seed (default 0)")
        parser.add_argument("--geometry-only", action="store_true", help="skip the texture student")
        sprint3d(name, **vars(parser.parse_args(a[2:])))
    elif cmd == "curiomesh":
        parser = argparse.ArgumentParser(prog="pa.py curiomesh <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("glb", nargs="?", help="source mesh (default: newest <name>_*.glb)")
        parser.add_argument("--faces", type=int, help="target face count (default 8000)")
        parser.add_argument("--mode", choices=("auto", "balanced", "organic", "patch", "dirty", "texture"),
                            help="retopo method (default auto)")
        parser.add_argument("--pure-quads", action="store_true", help="force all quads with closure repair")
        curiomesh(name, **vars(parser.parse_args(a[2:])))
    elif cmd == "pbrgen":
        parser = argparse.ArgumentParser(prog="pa.py pbrgen <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("image", help="source image (RGBA alpha composited on white)")
        parser.add_argument("--delight", type=float, help="albedo de-lighting strength 0..1 (default 0)")
        parser.add_argument("--depth-contrast", type=float, help="depth contrast (default 1.0)")
        parser.add_argument("--depth-smooth", type=int, help="depth smoothing kernel (default 1)")
        parser.add_argument("--invert-depth", action="store_true", help="invert the depth map")
        parser.add_argument("--normal-strength", type=float, help="normal Sobel strength (default 2.0)")
        parser.add_argument("--normal-blur", type=int, help="macro normal blur (default 0)")
        parser.add_argument("--detail-mix", type=float, help="micro detail mix 0..1 (default 0.35)")
        parser.add_argument("--invert-normal-y", action="store_true", help="flip normal Y for DirectX")
        parser.add_argument("--roughness-base", type=float, help="base roughness 0..1 (default 0.5)")
        parser.add_argument("--roughness-contrast", type=float, help="roughness contrast (default 1.2)")
        parser.add_argument("--no-invert-roughness", action="store_true", help="do not derive roughness from inverted depth")
        parser.add_argument("--metalness-threshold", type=float, help="luminance threshold 0..1 (default 0.65)")
        parser.add_argument("--metalness-strength", type=float, help="metalness amount 0..1 (default 0, map is black)")
        parser.add_argument("--ao-strength", type=float, help="ambient occlusion strength (default 1.2)")
        parser.add_argument("--ao-radius", type=int, help="AO blur radius (default 8)")
        ns = parser.parse_args(a[2:])
        d = vars(ns)
        d["invert_roughness"] = not d.pop("no_invert_roughness", False)
        pbrgen(name, **d)
    elif cmd == "supratex":
        parser = argparse.ArgumentParser(prog="pa.py supratex <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("glb", help="mesh aligned with the image (Pixal3D/Sprint3D output)")
        parser.add_argument("image", help="reference cutout with a transparent background")
        parser.add_argument("--pbr-dir", help="PBR maps dir (default: output/PBRGen/<name>)")
        parser.add_argument("--texture-size", type=int, choices=(1024, 2048, 4096), help="atlas size (default 2048)")
        parser.add_argument("--seed", type=int, help="completion seed (default 42)")
        supratex(name, **vars(parser.parse_args(a[2:])))
    elif cmd == "lato2":
        parser = argparse.ArgumentParser(prog="pa.py lato2 <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("mesh", help="input mesh (.glb/.obj/.ply) or image (.png/.jpg/.webp)")
        parser.add_argument("--vert-num", type=int, help="target vertex count (default 2000)")
        parser.add_argument("--seed", type=int, help="sampling seed (default 42)")
        parser.add_argument("--vflow-steps", type=int, help="V-Flow Euler steps (default 24)")
        parser.add_argument("--tflow-steps", type=int, help="T-Flow Euler steps (default 50)")
        lato2(name, **vars(parser.parse_args(a[2:])))
    elif cmd == "motion2mixamo":
        parser = argparse.ArgumentParser(prog="pa.py motion2mixamo <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("source", help="single-person video or still image")
        parser.add_argument("rig", help="Mixamo character FBX (Binary, T-pose)")
        parser.add_argument("--smplx", help="path to SMPLX_NEUTRAL.npz")
        parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="extraction device (default cuda)")
        parser.add_argument("--image", action="store_true", help="source is a still image")
        parser.add_argument("--no-preview", action="store_true", help="skip preview videos/images")
        motion2mixamo(name, **vars(parser.parse_args(a[2:])))
    elif cmd == "meshaxiom":
        parser = argparse.ArgumentParser(prog="pa.py meshaxiom <name>", allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument("image")
        parser.add_argument("--face-budget", type=int, help="target triangles, 100 to 30000 (default 4000)")
        parser.add_argument("--seed", type=int, help="vertex sampling seed (default 2026082301)")
        parser.add_argument("--background", choices=("auto", "alpha", "keep", "remove"))
        parser.add_argument("--miku", action="store_true", help="unwrap and bake PBR maps after MeshAxiom")
        group = parser.add_argument_group("MIKU options (require --miku)")
        group.add_argument("--reuse-mesh", metavar="GLB", help="use an existing MeshAxiom GLB instead of generating it")
        group.add_argument("--front-axis", choices=("+x", "-x", "+z", "-z"), help="source GLB front (default +x)")
        group.add_argument("--miku-seed", type=int, help="albedo sampling seed (default 0)")
        group.add_argument("--miku-steps", type=int, help="albedo steps (default 10)")
        group.add_argument("--pbr-steps", type=int, help="metallic and roughness steps (default 20)")
        group.add_argument("--pbr-mode", choices=MIKU_PBR_MODES, help="PBR inference mode (default pack)")
        group.add_argument("--texture-size", type=int, choices=(512, 1024, 2048, 4096), help="UV atlas size (default 1024)")
        opts = vars(parser.parse_args(a[2:]))
        if opts.pop("miku", False):
            meshaxiom_miku(name, **opts)
        else:
            if opts.keys() - {"image", "face_budget", "seed", "background"}:
                parser.error("MIKU options require --miku")
            meshaxiom(name, **opts)
    elif cmd == "asset":
        source, options = production_arguments(a[2:], cmd)
        raw = os.path.abspath(source or newest_mesh(name))
        if rt.pick(COMFY, name, raw):
            print("  run record: mesh pick ->", raw)
        rt.record(COMFY, name, "asset", source=raw, outputs=[asset(name, raw, **options)])
    elif cmd in ("prep", "fix"):
        source, options = mesh_arguments(a[2:], cmd)
        (prep if cmd == "prep" else fix)(name, source, **options)
    elif cmd == "sculpt":
        rest = a[2:]
        glb = next((x for x in rest if not x.replace(".", "", 1).isdigit()), None)
        voxel = next((float(x) for x in rest if x.replace(".", "", 1).isdigit()), 0.0015)
        sculpt(name, glb, voxel)
    elif cmd == "texture":
        rest = a[2:]
        res = int(next((x for x in rest if x in ("1024", "1536", "2048")), 1024))
        glb = next((x for x in rest if os.path.splitext(x)[1].lower() in
                    (".glb", ".gltf", ".obj", ".ply", ".fbx", ".stl", ".blend")), None)
        texture(name, glb, res)
    elif cmd == "hi3d":
        hi3d(name, **hi3d_arguments(a[2:]))
    elif cmd == "d3dv3":
        rest = a[2:]
        res = int(next((x for x in rest if x in ("512", "1024", "1536")), 1536))
        seed = int(next((x for x in rest if x.isdigit() and x not in ("512", "1024", "1536")), 2026))
        glb = next((x for x in rest if os.path.splitext(x)[1].lower() in
                    (".glb", ".gltf", ".obj", ".ply", ".fbx", ".stl", ".blend")), None)
        d3dv3(name, glb, res, seed)
    elif cmd == "cutout":
        rest = a[2:]
        img = next((x for x in rest if os.path.splitext(x)[1].lower() in
                    (".png", ".jpg", ".jpeg", ".webp")), None)
        cutout(name, img)
    elif cmd == "hair":
        rest = a[2:]
        img = next((x for x in rest if os.path.splitext(x)[1].lower() in
                    (".png", ".jpg", ".jpeg", ".webp")), None)
        strands = int(rest[rest.index("--strands") + 1]) if "--strands" in rest else 12000
        seed = int(next((x for x in rest if x.isdigit() and "--" not in x and x != "0" or x == "0" and x.isdigit()), 0))
        hair(name, img, seed, strands)
    elif cmd == "upscale":
        rest = a[2:]
        img = next((x for x in rest if os.path.splitext(x)[1].lower() in
                    (".png", ".jpg", ".jpeg", ".webp")), None)
        factor = next((x for x in rest if x in ("x1", "x2", "x4")), "x2")
        creat = int(rest[rest.index("--creativity") + 1]) if "--creativity" in rest else 0
        tile = int(rest[rest.index("--tile") + 1]) if "--tile" in rest else 1024
        upscale(name, img, factor, creat, tile)
    elif cmd == "ideo":
        rest = a[2:]
        prompt = a[2]
        value_flags = {"--preset", "--size", "--steps", "--unet"}
        seed = next((x for i, x in enumerate(rest) if x.isdigit() and
                     (i == 0 or rest[i - 1] not in value_flags)), None)
        preset = rest[rest.index("--preset") + 1] if "--preset" in rest else "turbo"
        size = int(rest[rest.index("--size") + 1]) if "--size" in rest else 1024
        steps = int(rest[rest.index("--steps") + 1]) if "--steps" in rest else None
        unet = rest[rest.index("--unet") + 1] if "--unet" in rest else None
        ideo(name, prompt, seed, preset, size, size, steps, unet)
    elif cmd == "sam31":
        rest = a[2:]
        threshold = float(next((x.split("=", 1)[1] for x in rest if x.startswith("--threshold=")), 0.5))
        refine = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--refine=")), 2))
        ckpt = next((x.split("=", 1)[1] for x in rest if x.startswith("--ckpt=")), None)
        sam31(name, a[2], a[3] if len(a) > 3 else "object", threshold, refine, ckpt)
    elif cmd == "alpha":
        rest = a[3:]
        adapter = next((x.split("=", 1)[1] for x in rest if x.startswith("--adapter=")), ALPHA_DEFAULT_ADAPTER)
        size = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--size=")), 1024))
        steps = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--steps=")), 4))
        seed = next((x for x in rest if x.isdigit() and not x.startswith("--")), None)
        alpha(name, a[2], seed, size, steps, adapter)
    elif cmd == "marigold":
        rest = a[3:]
        value_flags = {"--modality", "--checkpoint", "--max-side", "--seed", "--lora", "--unet", "--vae"}
        modality = next((x.split("=", 1)[1] for x in rest if x.startswith("--modality=")), "depth")
        checkpoint = next((x.split("=", 1)[1] for x in rest if x.startswith("--checkpoint=")), MARIGOLD_DEFAULT_DEPTH)
        max_side = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--max-side=")), 1024))
        seed = int(next((x.split("=", 1)[1] for x in rest if x.startswith("--seed=")), 2025))
        lora = next((x.split("=", 1)[1] for x in rest if x.startswith("--lora=")), None)
        unet = next((x.split("=", 1)[1] for x in rest if x.startswith("--unet=")), None)
        vae = next((x.split("=", 1)[1] for x in rest if x.startswith("--vae=")), None)
        marigold(name, a[2], modality, checkpoint, max_side, seed, lora, unet, vae)
    elif cmd == "moge":
        rest = a[3:]
        def mv(flag, default):
            return next((x.split("=", 1)[1] for x in rest if x.startswith(flag + "=")), default)
        mode = mv("--mode", "depth_colored")
        checkpoint = mv("--checkpoint", MOGE_DEFAULT_MODEL)
        resolution = int(mv("--resolution", 9))
        fov = float(mv("--fov", 0.0))
        batch_size = int(mv("--batch-size", 1))
        decimation = int(mv("--decimation", 1))
        threshold = float(mv("--threshold", 0.04))
        texture = mv("--texture", "true").lower() != "false"
        moge(name, a[2], mode, checkpoint, resolution, fov, batch_size,
             decimation=decimation, threshold=threshold, texture=texture)
    elif cmd == "pbrfusion4":
        rest = a[3:]
        def mv(flag, default):
            return next((x.split("=", 1)[1] for x in rest if x.startswith(flag + "=")), default)
        pbrfusion4(name, a[2], intensity_blend=float(mv("--intensity-blend", 0.30)),
                   opengl_normal="--opengl" in rest, optimize="--no-optimize" not in rest,
                   bilateral_d=int(mv("--bilateral-d", 10)),
                   bilateral_sigma_color=float(mv("--sigma-color", 50.0)),
                   bilateral_sigma_space=float(mv("--sigma-space", 50.0)),
                   scharr_scale_xy=float(mv("--scharr", 1.0)))
    elif cmd == "skintokens":
        rest = a[3:]
        def skv(flag, default):
            return next((x.split("=", 1)[1] for x in rest if x.startswith(flag + "=")), default)
        glb = next((x for x in rest if x.lower().endswith((".glb", ".gltf", ".obj", ".stl"))), a[2])
        skintokens(name, glb, seed=int(skv("--seed", 0)), num_beams=int(skv("--num-beams", 10)),
                   top_k=int(skv("--top-k", 5)), top_p=float(skv("--top-p", 0.95)),
                   temperature=float(skv("--temperature", 1.0)),
                   repetition_penalty=float(skv("--repetition-penalty", 2.0)),
                   use_skeleton="--use-skeleton" in rest, bone_names=skv("--bones", "articulated"),
                   postprocess="--postprocess" in rest, skeleton_style=skv("--style", "articulation"),
                   model=skv("--checkpoint", SKINTOKENS_DEFAULT_MODEL))
    elif cmd == "miku":
        rest = a[4:]
        def mkv(flag, default):
            return next((x.split("=", 1)[1] for x in rest if x.startswith(flag + "=")), default)
        miku(name, a[2], a[3], seed=int(mkv("--seed", 0)), steps=int(mkv("--steps", 10)),
             pbr_steps=int(mkv("--pbr-steps", 20)), pbr_mode=mkv("--pbr-mode", "pack"),
             resolution=int(mkv("--resolution", 512)), render_size=int(mkv("--render-size", 512)),
             texture_size=int(mkv("--texture-size", 1024)),
             guidance=float(mkv("--guidance", "2.0")) if any(x.startswith("--guidance=") for x in rest) else None,
             prompt=mkv("--prompt", None), albedo_only="--albedo-only" in rest,
             mv_only="--mv-only" in rest, no_glb="--no-glb" in rest, turbo="--turbo" in rest,
             offload=mkv("--offload", "sequential"), config=mkv("--config", None))
    elif cmd == "parts":
        rest = a[2:]
        device = rest[rest.index("--device") + 1] if "--device" in rest else "cpu"
        glb = next((x for x in rest if x.lower().endswith(".glb")), None)
        parts(name, glb, device)
    else:
        all_stages(name, a[2], a[3], a[4:])
