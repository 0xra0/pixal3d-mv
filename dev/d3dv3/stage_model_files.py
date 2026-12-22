#!/usr/bin/env python3
"""Copy the exact Direct3D-V3 and DINO checkpoints to faster local storage."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_files(model, encoder, output):
    model_config = model / "config.json"
    index_file = json.loads(model_config.read_text()).get("model_index", "model_index.json")
    index = model / index_file
    folders = json.loads(index.read_text())
    relative = ["config.json", index_file]
    for resolution in (512, 1024, 1536):
        folder = Path(folders[f"shape_transformers_{resolution}"])
        relative.extend([folder / "config.json", folder / "model.safetensors"])
    if any(Path(rel).is_absolute() or ".." in Path(rel).parts for rel in relative):
        raise ValueError("Model index paths must stay within the snapshot")
    copies = [(model / rel, Path("model") / rel) for rel in relative]
    copies.extend((encoder / name, Path("encoder") / name) for name in ("config.json", "model.safetensors"))
    if output.exists():
        raise FileExistsError(output)
    sources = [(source.resolve(strict=True), dest) for source, dest in copies]
    if shutil.disk_usage(output.parent).free < sum(source.stat().st_size for source, _ in sources):
        raise OSError(f"Insufficient free space on {output.parent} for checkpoints")

    manifest = {}
    with tempfile.TemporaryDirectory(prefix=".direct3d-stage-", dir=output.parent) as temp:
        build = Path(temp) / "files"
        for source, dest in sources:
            target = build / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            sha256 = digest(target)
            if sha256 != digest(source):
                raise OSError(f"Checkpoint copy checksum mismatch: {source}")
            manifest[str(dest)] = {"source": str(source), "bytes": target.stat().st_size, "sha256": sha256}
            print(f"Verified {dest}", flush=True)
        (build / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        build.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("output", type=Path, help="New directory on the destination filesystem")
    args = parser.parse_args()
    stage_files(args.model, args.encoder, args.output)


if __name__ == "__main__":
    main()
