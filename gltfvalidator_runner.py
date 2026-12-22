"""Validate a glTF/GLB asset with the pinned Khronos glTF-Validator."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PA_GLTFVAL_ROOT", HERE / "dev/gltfvalidator")).expanduser().resolve()
LEVELS = ("none", "error", "warning", "info", "hint")

# Severity rank and the matching count key in the validator report. Higher is more severe.
_LEVELS = {
    "error": (4, "numErrors"),
    "warning": (3, "numWarnings"),
    "info": (2, "numInfos"),
    "hint": (1, "numHints"),
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        prog="pa.py gltfval", allow_abbrev=False,
        description="Khronos glTF-Validator: validate a glTF/GLB asset and publish the report.")
    parser.add_argument("name")
    parser.add_argument("asset", type=Path, help="input .glb or .gltf")
    parser.add_argument("--max-issues", type=int, default=0,
                        help="maximum issues to report, 0 means unlimited (default 0)")
    parser.add_argument("--ignore", action="append", default=[], metavar="CODE",
                        help="ignore an issue code (repeatable)")
    parser.add_argument("--fail-on", choices=LEVELS, default="none",
                        help="exit non-zero at this severity (default none = report only)")
    a = parser.parse_args(argv)
    if a.max_issues < 0:
        parser.error("--max-issues must be >= 0")
    if not a.asset.is_file():
        parser.error("asset must be an existing file")
    a.asset = a.asset.resolve()
    return a


def check_install():
    root = ROOT
    node = root / "node/bin/node"
    helper = root / "validate.js"
    if not node.exists() or not helper.is_file():
        raise RuntimeError("run ./setup_gltfvalidator.sh first")
    return root


def command(args, asset, root):
    """Return the node invocation; the JSON payload is written to stdin."""
    payload = {
        "asset": str(asset), "uri": asset.name,
        "maxIssues": args.max_issues, "ignoredIssues": args.ignore,
    }
    return [str(root / "node/bin/node"), str(root / "validate.js")], json.dumps(payload)


def validate(args, asset, root):
    if isinstance(root, str):
        root = Path(root)
    cmd, payload = command(args, asset, root)
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"glTF-Validator failed: {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"glTF-Validator returned invalid JSON: {exc}") from exc


def should_fail(counts, fail_on):
    """True when any issue is at least as severe as the --fail-on threshold."""
    if fail_on == "none":
        return False
    threshold = _LEVELS[fail_on][0]
    return any(counts.get(key, 0) > 0
               for rank, key in _LEVELS.values() if rank >= threshold)


def publish(args, out, report):
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"{args.name}.report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    issues = report.get("issues", {})
    meta = dict(name=args.name, asset=str(args.asset), tool="gltf-validator",
                validator_version=report.get("validatorVersion"),
                max_issues=args.max_issues, ignore=args.ignore, fail_on=args.fail_on,
                numErrors=issues.get("numErrors", 0), numWarnings=issues.get("numWarnings", 0),
                numInfos=issues.get("numInfos", 0), numHints=issues.get("numHints", 0))
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"glTF-Validator report: {report_path}", flush=True)
    return out


def run(args, output):
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    root = check_install()
    report = validate(args, args.asset, root)
    result = publish(args, output, report)
    if should_fail(report.get("issues", {}), args.fail_on):
        issues = report.get("issues", {})
        raise RuntimeError(
            f"validation issues exceed --fail-on {args.fail_on}: "
            f"{issues.get('numErrors', 0)} errors, {issues.get('numWarnings', 0)} warnings, "
            f"{issues.get('numInfos', 0)} infos, {issues.get('numHints', 0)} hints "
            f"(report saved in {result})")
    return result


def main():
    args = arguments()
    output = Path(os.environ.get("COMFY_DIR", "/mnt/ssd/ComfyUI")) / "output/glTFValidator" / args.name
    run(args, output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"glTF-Validator: {exc}") from exc
