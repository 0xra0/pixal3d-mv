"""Judge finished assets' textures with the local Strata Swift model, as one separate step.

  judge_queue.py [ASSET_DIR ...] [--views DIR] [--all]

Without asset dirs: every ComfyUI/output/GameAssets/<name> whose texture verdict is missing or older than
its asset_report.json (--all: every one). Strata and ComfyUI cannot share the 16 GB GPU, so this
  1. renders every asset's side-lit views first (Blender, CPU; mesh_judge.lit_renders),
  2. refuses to start while ComfyUI (Pixal3D / UltraTex) or witcher3.exe is running,
  3. uses a Strata server that is already up, or starts Swift (STRATA_CONFIG, default
     strata-swift-iq3_s-ram8.json) in its own process group and waits for /health,
  4. judges each asset with the strata backend only (mesh_judge.judge_texture),
  5. stops the server it started (its whole process group, so the engine child goes too).
Verdicts: /mnt/ssd/work/judge/<name>/texture_verdict.json; run summary: /mnt/ssd/work/judge/summary.json.
Views: --views, else ComfyUI/input/<name>_views, trimming _suffixes (vampire_chestplate_v3_lc -> _v3_views).
Run it with the ComfyUI env's python (PIL, numpy, trimesh).
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_judge   # noqa: E402

COMFY = os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")
STRATA = "/mnt/ssd/Strata"
CONFIG = os.environ.get("STRATA_CONFIG", os.path.join(STRATA, "strata-swift-iq3_s-ram8.json"))
URL = os.environ.get("STRATA_URL", "http://127.0.0.1:8099").rstrip("/")
SKIP = {"vampire_chestplate_ab"}          # the user keeps this asset untouched
START_TIMEOUT = int(os.environ.get("STRATA_START_TIMEOUT", 1200))


def views_for(name, override=None):
    if override:
        return override
    parts = name.split("_")
    while parts:
        candidate = os.path.join(COMFY, "input", "_".join(parts) + "_views")
        if all(os.path.exists(os.path.join(candidate, f"{v}.png")) for v in mesh_judge.VIEWS):
            return candidate
        parts.pop()
    return None


def pending(all_assets):
    root = os.path.join(COMFY, "output", "GameAssets")
    for name in sorted(os.listdir(root)):
        report = os.path.join(root, name, "asset_report.json")
        if name in SKIP or name.endswith(".previous") or not os.path.isfile(report):
            continue
        verdict = os.path.join(mesh_judge.JUDGE_ROOT, name, "texture_verdict.json")
        if all_assets or not os.path.exists(verdict) or os.path.getmtime(verdict) < os.path.getmtime(report):
            yield os.path.join(root, name)
            continue
        with open(verdict) as stream:
            if json.load(stream).get("verdict") is None:      # no backend answered last time
                yield os.path.join(root, name)


def gpu_users():
    """Processes that hold or will grab the GPU: ComfyUI (Pixal3D, UltraTex) and the game."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as stream:
                cmd = stream.read().replace(b"\0", b" ").decode(errors="replace")
            with open(f"/proc/{pid}/comm") as stream:
                comm = stream.read().strip()
        except OSError:
            continue
        if comm == "witcher3.exe" or ("ComfyUI" in cmd and "main.py" in cmd):
            found.append(f"{pid} {comm}")
    return found


def healthy():
    try:
        urllib.request.urlopen(URL + "/health", timeout=3).read()
        return True
    except OSError:
        return False


def start_strata(log):
    port = URL.rsplit(":", 1)[-1]
    process = subprocess.Popen([os.path.join(STRATA, ".venv/bin/python"), os.path.join(STRATA, "serve/server.py"),
                                "--engine", "strata", "--config", CONFIG, "--port", port],
                               cwd=STRATA, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + START_TIMEOUT
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Strata exited with {process.returncode}; see {log.name}")
        if healthy():
            return process
        time.sleep(5)
    stop_strata(process)
    raise RuntimeError(f"Strata not healthy after {START_TIMEOUT} s; see {log.name}")


def stop_strata(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def main(argv):
    override, all_assets, assets = None, False, []
    it = iter(argv)
    for a in it:
        if a == "--views":
            override = next(it)
        elif a == "--all":
            all_assets = True
        else:
            assets.append(os.path.abspath(a))
    assets = assets or list(pending(all_assets))
    if not assets:
        print("QUEUE nothing to judge")
        return 0
    jobs = []
    for asset in assets:
        name = os.path.basename(os.path.normpath(asset))
        views = views_for(name, override)
        if not views:
            print(f"QUEUE skip {name}: no reference views found; pass --views", flush=True)
            continue
        out = os.path.join(mesh_judge.JUDGE_ROOT, name)
        mesh_judge.lit_renders(asset, out)
        print(f"QUEUE rendered {name}", flush=True)
        jobs.append((name, views, asset, out))
    if not jobs:
        return 1
    busy = gpu_users()
    if busy and not healthy():
        print(f"QUEUE GPU busy ({', '.join(busy)}); renders are ready, run again when it is free", flush=True)
        return 2
    os.makedirs(mesh_judge.JUDGE_ROOT, exist_ok=True)
    process = None
    summary = {}
    with open(os.path.join(mesh_judge.JUDGE_ROOT, "strata.log"), "a") as log:
        try:
            if not healthy():
                print("QUEUE starting Strata", CONFIG, flush=True)
                process = start_strata(log)
            for name, views, asset, out in jobs:
                what = name.replace("_", " ")
                result = mesh_judge.judge_texture(views, asset, ["strata"], what, out)
                summary[name] = {k: result.get(k) for k in ("verdict", "score", "problems", "skipped")}
                print(f"QUEUE {name}: {result.get('verdict')} {result.get('score')} {result.get('problems')}", flush=True)
        finally:
            if process is not None:
                stop_strata(process)
                print("QUEUE stopped Strata", flush=True)
    with open(os.path.join(mesh_judge.JUDGE_ROOT, "summary.json"), "w") as stream:
        json.dump(summary, stream, indent=2)
    return 0 if all(v["verdict"] for v in summary.values()) else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
