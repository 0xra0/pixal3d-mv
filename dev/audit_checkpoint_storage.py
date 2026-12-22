#!/usr/bin/env python3
"""Resolve full-pipeline checkpoint paths and report their physical storage."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from collections import defaultdict

MIN_BYTES = 64 << 20
SAMPLE_BYTES = 1 << 20

ROOTS = {
    "Direct3D-V3": ["/mnt/ssd/ComfyUI/models/direct3d_v3/Direct3D-V3"],
    "DINO (Direct3D-V3)": ["/mnt/sata/system/cache/huggingface/hub/models--facebook--dinov3-vith16plus-pretrain-lvd1689m"],
    "TRELLIS/TRELLIS.2": ["/mnt/ssd/ComfyUI/models/Trellis2"],
    "Pixal3D": ["/mnt/ssd/ComfyUI/models/Pixal3D-GGUF", "/mnt/ssd/ComfyUI/models/Pixal3D-GGUF-MV"],
    "Hi3D": ["/mnt/sata/projects/Hi3Dv1.0/models/Hi3Dv1.0", "/mnt/ssd/ComfyUI/models/checkpoints/hi3d_v1.safetensors"],
    "SpatialGen": ["/mnt/sata/projects/pixal3d-mv/dev/spatialgen/SpatialGen"],
    "SUPRA-Tex": ["/mnt/sata/projects/pixal3d-mv/dev/supra/weights", "/mnt/sata/projects/pixal3d-mv/dev/supra/comfy/supratex/models", "/mnt/ssd/ComfyUI/models/ultratex"],
    "HYMotion": ["/mnt/ssd/ComfyUI/models/HY-Motion"],
    "MIKU": ["/mnt/sata/projects/pixal3d-mv/dev/miku/MIKU/checkpoints"],
    "MatLat": ["/mnt/sata/projects/pixal3d-mv/dev/matlat/MatLat/checkpoints",
               "/mnt/sata/projects/pixal3d-mv/dev/matlat/MatLat/sd35",
               "/mnt/sata/projects/pixal3d-mv/dev/matlat/MatLat/vae_sd35"],
    "MotionBricks": ["/mnt/ssd/ComfyUI/models/diffusion_models", "/mnt/ssd/ComfyUI/models/text_encoders"],
    "Other installed models": ["/mnt/ssd/ComfyUI/models/checkpoints", "/mnt/ssd/ComfyUI/models/diffusion_models",
                               "/mnt/ssd/ComfyUI/models/text_encoders", "/mnt/ssd/ComfyUI/models/vae",
                               "/mnt/ssd/ComfyUI/models/clip_vision", "/mnt/ssd/ComfyUI/models/unet"],
}


def link_chain(path):
    chain = [str(path)]
    current = path
    seen = set()
    while current.is_symlink():
        target = Path(os.readlink(current))
        if not target.is_absolute():
            target = (current.parent / target).resolve(strict=False)
        chain.append(str(target))
        key = str(target)
        if key in seen or len(chain) > 20:
            break
        seen.add(key)
        current = target
    return chain


def mount_info(resolved):
    path = Path(resolved)
    st = path.stat()
    major, minor = os.major(st.st_dev), os.minor(st.st_dev)
    block = Path(f"/sys/dev/block/{major}:{minor}")
    name = block.resolve().name if block.exists() else None
    disk = block.resolve().parent.name if block.exists() else None
    rotational = None
    if disk and (Path("/sys/block") / disk / "queue/rotational").exists():
        rotational = (Path("/sys/block") / disk / "queue/rotational").read_text().strip()
    best = ""
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mountpoint = fields[4]
        if str(path).startswith(mountpoint) and len(mountpoint) > len(best):
            best = mountpoint
    return {"mount": best or None, "device": f"/dev/{name}" if name else f"{major}:{minor}",
            "rotational": rotational, "major_minor": f"{major}:{minor}"}


def sample_hash(path):
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as stream:
        digest.update(stream.read(SAMPLE_BYTES))
        if size > 2 * SAMPLE_BYTES:
            stream.seek(-SAMPLE_BYTES, os.SEEK_END)
            digest.update(stream.read(SAMPLE_BYTES))
    return digest.hexdigest()


def file_record(path):
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", str(resolved)], text=True).strip()
    return {"apparent_path": str(path), "resolved_path": str(resolved), "symlink_chain": link_chain(path),
            "bytes": stat.st_size, "filesystem": fs, "storage": mount_info(str(resolved)),
            "sample_sha256_first_last_1mib": sample_hash(resolved)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", action="append", default=[], help="category=path; repeatable override")
    args = parser.parse_args()
    roots = {key: list(value) for key, value in ROOTS.items()}
    for override in args.root:
        category, _, path = override.partition("=")
        roots.setdefault(category, []).append(path)
    files = defaultdict(list)
    aliases = []
    missing = []
    for category, paths in roots.items():
        for raw in paths:
            root = Path(raw)
            if not root.exists():
                missing.append(str(root))
                continue
            candidates = [root] if root.is_file() else (p for p in root.rglob("*") if p.is_file() and p.stat().st_size >= MIN_BYTES)
            seen = set()
            for path in candidates:
                try:
                    record = file_record(path)
                    if record["resolved_path"] in seen:
                        aliases.append({"category": category,
                                        "apparent_path": record["apparent_path"],
                                        "resolved_path": record["resolved_path"],
                                        "symlink_chain": record["symlink_chain"]})
                        continue
                    seen.add(record["resolved_path"])
                    files[category].append(record)
                except (OSError, RuntimeError) as exc:
                    missing.append(f"{path}: {exc}")
    by_sample = defaultdict(list)
    for category, records in files.items():
        for record in records:
            by_sample[(record["bytes"], record["sample_sha256_first_last_1mib"])].append(
                {"category": category, "apparent_path": record["apparent_path"],
                 "resolved_path": record["resolved_path"]})
    duplicates = []
    for (size, digest), paths in by_sample.items():
        resolved = {path["resolved_path"] for path in paths}
        if len(resolved) > 1:
            seen_paths, unique_paths = set(), []
            for path in paths:
                if path["apparent_path"] not in seen_paths:
                    seen_paths.add(path["apparent_path"])
                    unique_paths.append(path)
            duplicates.append({"bytes": size, "sample_sha256": digest, "paths": unique_paths})
    totals = defaultdict(int)
    unique = {}
    for category, records in files.items():
        totals[category] = sum(record["bytes"] for record in records)
        for record in records:
            unique[record["resolved_path"]] = record["bytes"]
    vfs = os.statvfs("/mnt/ssd")
    report = {"schema": 1, "min_file_bytes": MIN_BYTES, "missing_roots": missing,
              "roots": roots, "totals_bytes": dict(totals), "unique_bytes": sum(unique.values()),
              "files_by_category": dict(files), "symlink_aliases": aliases,
              "duplicate_candidates": duplicates,
              "ssd_capacity": {"mnt_ssd": {
                  "total_bytes": vfs.f_blocks * vfs.f_frsize,
                  "free_bytes": vfs.f_bavail * vfs.f_frsize,
                  "free_bytes_root": vfs.f_bfree * vfs.f_frsize}}}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for category, size in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"{category}: {size / 2**30:.1f} GiB", flush=True)
    print(f"duplicate candidates: {len(duplicates)}", flush=True)


if __name__ == "__main__":
    main()
