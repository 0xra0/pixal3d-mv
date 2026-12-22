#!/usr/bin/env python3
"""Run the paired A-F Direct3D-V3 isolation matrix without redoing valid runs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSD = Path("/mnt/ssd/ComfyUI/models/direct3d_v3/Phase5-SSD")
TABLE = ROOT / ".benchmarks/phase5/candidate-linear-1024.json"
COMMON = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PA_D3DV3_PROFILE": "1",
          "PA_D3DV3_1024_DTYPE": "bf16", "PA_D3DV3_VOXELIZER": "hip"}
VARIANTS = {
    "A-reference": {},
    "B-staged": {"PA_D3DV3_MODEL_LOAD": "staged"},
    "C-ssd": {"PA_D3DV3_MODEL_DIR": str(SSD / "model"), "PA_D3DV3_ENCODER_DIR": str(SSD / "encoder")},
    "D-adaptive": {"PA_D3DV3_1024_LINEAR": "adaptive", "PA_D3DV3_LINEAR_TABLE": str(TABLE)},
    "E-cache": {"PA_D3DV3_CONTEXT_CACHE_MIB": "2048"},
    "F-combined": {"PA_D3DV3_MODEL_LOAD": "staged", "PA_D3DV3_MODEL_DIR": str(SSD / "model"),
                   "PA_D3DV3_ENCODER_DIR": str(SSD / "encoder"), "PA_D3DV3_1024_LINEAR": "adaptive",
                   "PA_D3DV3_LINEAR_TABLE": str(TABLE), "PA_D3DV3_CONTEXT_CACHE_MIB": "2048"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--variants", nargs="*", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in args.variants:
        directory = args.output_root / name
        run_file = directory / "run.json"
        if run_file.exists():
            data = json.loads(run_file.read_text())
            if data.get("return_code") == 0:
                print(f"reusing {directory}", flush=True)
                summary[name] = data
                continue
        env = dict(os.environ)
        for key in ("PA_D3DV3_MODEL_DIR", "PA_D3DV3_ENCODER_DIR", "PA_D3DV3_MODEL_LOAD",
                    "PA_D3DV3_1024_LINEAR", "PA_D3DV3_LINEAR_TABLE", "PA_D3DV3_CONTEXT_CACHE_MIB"):
            env.pop(key, None)
        env.update(COMMON)
        env.update(VARIANTS[name])
        command = [args.python, str(ROOT / "dev/d3dv3/bench_phase4.py"),
                   str(args.image.resolve()), str(args.geometry.resolve()), str(directory),
                   "--resolution", "1024", "--save-sdf", "--save-stages",
                   "--telemetry-detail", "--interval", str(args.interval)]
        print(f"running {name}: {VARIANTS[name]}", flush=True)
        result = subprocess.run(command, env=env)
        data = json.loads(run_file.read_text())
        data["variant"] = name
        data["variant_options"] = VARIANTS[name]
        data["exit_code"] = result.returncode
        run_file.write_text(json.dumps(data, indent=2) + "\n")
        summary[name] = data
        (args.output_root / "matrix.json").write_text(json.dumps(summary, indent=2) + "\n")
        if result.returncode:
            raise SystemExit(f"{name} failed with {result.returncode}")
    (args.output_root / "matrix.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
