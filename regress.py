"""Fixed regression set for kit changes: rebuild the calibration assets with the current kit, measure them
the same way every time, and compare two measurements.

  regress.py rebuild [NAME ...]            rebuild into /mnt/ssd/work/regress/builds/<name> (Blender, CPU;
                                           no GPU stage, but long: run when the PC is free)
  regress.py measure LABEL [--from DIR]    metrics of every set asset -> /mnt/ssd/work/regress/LABEL.json
                                           (DIR default: the live ComfyUI/output/GameAssets)
  regress.py compare OLD.json NEW.json     per-asset changes; exit 1 when anything got worse

Metrics per asset: dense inverted 64x64 normal-map blocks per LOD (asset_bake's normal_inverted metric),
QA issue codes, status, and the texture judge's verdict from /mnt/ssd/work/judge/<name>/texture_verdict.json
(judge_queue.py) when there is one. Nothing is written into the asset folders.
vampire_chestplate_ab is left out on purpose (the user keeps it untouched).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = "/mnt/ssd/ComfyUI/output/GameAssets"
ROOT = "/mnt/ssd/work/regress"
JUDGE = "/mnt/ssd/work/judge"
SET = ("medallion_necklace", "medallion_necklace_v2", "medallion_pendant_v3", "vampire_chestplate",
       "vampire_chestplate_v2", "vampire_chestplate_v3", "vampire_chestplate_v3_fix", "vampire_chestplate_v3_lc",
       "vampire_chestplate_v3lr")
FIXED_INPUTS = ("src", "dst", "name")


def build_argv(options):
    """pa.py asset's option -> CLI conversion, so a rebuild sees what the original build saw."""
    argv = []
    for key, value in options.items():
        if key in FIXED_INPUTS:
            continue
        if key == "uv_relax":
            if not value:
                argv.append("--no-uv-relax")
            continue
        if value is None or value is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.append(",".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value))
    return argv


def checked_argv(report, destination):
    """The rebuild argv, after checking that the kit's own parser reads it back as the recorded options."""
    sys.path.insert(0, HERE)
    from asset_config import parse_asset
    options = report["options"]
    argv = [report["source"], destination, "--name", options["name"]] + build_argv(options)
    parsed = vars(parse_asset(argv))
    differs = {k: (options.get(k), v) for k, v in parsed.items()
               if k not in FIXED_INPUTS and json.loads(json.dumps(v)) != options.get(k)}
    if differs:
        raise ValueError(f"options do not round-trip: {differs}")
    return argv


def rebuild(names):
    local_bin = os.path.expanduser("~/.local/bin")
    env = dict(os.environ, PATH=os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep)
                                                if p.rstrip("/") != local_bin))
    for name in names:
        with open(os.path.join(LIVE, name, "asset_report.json")) as stream:
            report = json.load(stream)
        destination = os.path.join(ROOT, "builds", name)
        try:
            argv = checked_argv(report, destination)
        except (ValueError, KeyError, SystemExit) as error:
            print(f"SKIP {name}: {error}", flush=True)
            continue
        if not os.path.isfile(report["source"]) or (report["options"].get("texture_from")
                                                    and not os.path.isfile(report["options"]["texture_from"])):
            print(f"SKIP {name}: source or --texture-from file is gone", flush=True)
            continue
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        log = destination + ".build.log"
        started = time.time()
        with open(log, "w") as stream:
            code = subprocess.call(["blender", "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code",
                                    "1", "--python", os.path.join(HERE, "build_asset.py"), "--"] + argv,
                                   stdout=stream, stderr=subprocess.STDOUT, env=env)
        print(f"{'BUILT' if code == 0 else 'FAILED'} {name} in {time.time() - started:.0f} s, log {log}", flush=True)


def dense_blocks(path):
    """asset_bake's metric from a saved tangent normal map (8-bit, z = blue)."""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    size = rgb.shape[0]
    missed = rgb.max(-1) < 1e-6
    block = size // 64
    inverted = ((rgb[..., 2] < .5) & ~missed)[:64 * block, :64 * block]
    return int((inverted.reshape(64, block, 64, block).mean((1, 3)) > .5).sum())


def measure(label, folder):
    result = {"label": label, "folder": folder, "time": time.strftime("%Y-%m-%d %H:%M"), "assets": {}}
    for name in SET:
        directory = os.path.join(folder, name)
        try:
            with open(os.path.join(directory, "asset_report.json")) as stream:
                report = json.load(stream)
        except OSError:
            result["assets"][name] = {"missing": True}
            continue
        blocks = [dense_blocks(os.path.join(directory, lod["textures"]["normal_lod0"])) for lod in report["lods"]]
        entry = {"status": report.get("status"), "inverted_blocks": blocks,
                 "issues": sorted({i["code"] for i in report.get("quality", {}).get("issues", [])}),
                 "collapsed_skin_vertices": report.get("repair", {}).get("collapsed_skin_vertices")}
        verdict = os.path.join(JUDGE, name, "texture_verdict.json")
        if os.path.exists(verdict) and os.path.getmtime(verdict) >= os.path.getmtime(os.path.join(directory, "asset_report.json")):
            with open(verdict) as stream:
                judged = json.load(stream)
            entry["texture_judge"] = {k: judged.get(k) for k in ("verdict", "score", "problems", "backend")}
        result["assets"][name] = entry
        print(name, json.dumps(entry), flush=True)
    os.makedirs(ROOT, exist_ok=True)
    path = os.path.join(ROOT, label + ".json")
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)
    print("MEASURED", path)


def compare(old_path, new_path):
    with open(old_path) as a, open(new_path) as b:
        old, new = json.load(a)["assets"], json.load(b)["assets"]
    worse = False
    for name in SET:
        a, b = old.get(name, {}), new.get(name, {})
        if a.get("missing") or b.get("missing"):
            print(f"{name}: missing in {'old' if a.get('missing') else 'new'}")
            continue
        notes = []
        if b["inverted_blocks"][0] > a["inverted_blocks"][0]:
            notes.append(f"WORSE LOD0 inverted blocks {a['inverted_blocks'][0]} -> {b['inverted_blocks'][0]}")
            worse = True
        elif b["inverted_blocks"] != a["inverted_blocks"]:
            notes.append(f"inverted blocks {a['inverted_blocks']} -> {b['inverted_blocks']}")
        added, removed = set(b["issues"]) - set(a["issues"]), set(a["issues"]) - set(b["issues"])
        if added:
            notes.append(f"WORSE new issues {sorted(added)}")
            worse = True
        if removed:
            notes.append(f"issues gone {sorted(removed)}")
        ja, jb = a.get("texture_judge", {}).get("verdict"), b.get("texture_judge", {}).get("verdict")
        if ja == "pass" and jb == "fail":
            notes.append(f"WORSE texture judge pass -> fail: {b['texture_judge'].get('problems')}")
            worse = True
        elif ja != jb:
            notes.append(f"texture judge {ja} -> {jb}")
        print(f"{name}: {'; '.join(notes) or 'same'}")
    return 1 if worse else 0


def main(argv):
    if not argv:
        sys.exit(__doc__)
    if argv[0] == "rebuild":
        names = argv[1:] or SET
        unknown = [n for n in names if n not in SET]
        if unknown:
            sys.exit(f"not in the regression set: {unknown}")
        rebuild(names)
    elif argv[0] == "measure" and len(argv) >= 2:
        folder = argv[argv.index("--from") + 1] if "--from" in argv else LIVE
        measure(argv[1], folder)
    elif argv[0] == "compare" and len(argv) == 3:
        return compare(argv[1], argv[2])
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
