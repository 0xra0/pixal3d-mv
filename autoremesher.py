"""Run AutoRemesher headlessly, keeping its polygon OBJ alongside a GLB."""
import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import trimesh

from curiomesh_runner import transfer_colors


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="pa.py autoremesher", allow_abbrev=False,
                                     description="Remesh in scene coordinates. UVs, materials and rigs are discarded.")
    parser.add_argument("name")
    parser.add_argument("mesh", nargs="?", type=Path, help="default: newest raw GLB for name")
    parser.add_argument("--require-watertight", action="store_true",
                        help="reject open, non-manifold or inconsistently wound output")
    parser.add_argument("--target-quads", "--faces", type=int, default=8000, help="approximate goal (default 8000)")
    parser.add_argument("--proxy-faces", type=int, help="simplify a dense input to this many triangles first")
    controls = {
        "edge-scaling": (1, 4, 1.0),
        "sharp-edge": (30, 180, 90.0),
        "smooth-normal": (0, 180, 0.0),
        "adaptivity": (0, 1, 1.0),
        "anisotropy": (0, 1, 1.0),
    }
    for flag, (low, high, default) in controls.items():
        parser.add_argument("--" + flag, type=float, default=default, help=f"{low}..{high} (default {default})")
    args = parser.parse_args(argv)
    if not 1 <= args.target_quads <= 1_000_000:
        parser.error("--target-quads must be between 1 and 1000000")
    if args.proxy_faces is not None and args.proxy_faces < 4:
        parser.error("--proxy-faces must be at least 4")
    options = {"target-quads": args.target_quads}
    for flag, (low, high, _) in controls.items():
        value = getattr(args, flag.replace("-", "_"))
        if not low <= value <= high:
            parser.error(f"--{flag} must be between {low} and {high}")
        options[flag] = value
    return args, options


def triangulated(vertices, polygons, edges):
    """Avoid using a neighboring polygon's edge as an internal GLB diagonal."""
    used = set(edges)
    triangles = []
    for face in polygons:
        for _ in face:
            diagonals = [(min(face[0], v), max(face[0], v)) for v in face[2:-1]]
            if used.isdisjoint(diagonals):
                used.update(diagonals)
                triangles.extend((face[0], a, b) for a, b in zip(face[1:], face[2:]))
                break
            face = face[1:] + face[:1]
        else:
            # All diagonals already exist. A center vertex keeps the boundary intact.
            center = len(vertices)
            vertices.append(np.mean([vertices[v] for v in face], axis=0))
            triangles.extend((center, a, b) for a, b in zip(face, face[1:] + face[:1]))
    return trimesh.Trimesh(vertices, triangles, process=False)


def read_result(path):
    """The native writer emits plain XYZ and one-based polygon indices."""
    vertices, polygons = [], []
    edges = Counter()
    seen = set()
    duplicates = 0
    with path.open() as obj:
        for line in obj:
            if line.startswith("v "):
                vertices.append(list(map(float, line.split()[1:])))
            elif line.startswith("f "):
                face = [int(i) - 1 for i in line.split()[1:]]
                if len(face) < 3 or min(face) < 0 or max(face) >= len(vertices) or len(set(face)) != len(face):
                    raise ValueError("invalid polygon in AutoRemesher OBJ")
                key = tuple(sorted(face))
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                polygons.append(face)
                for a, b in zip(face, face[1:] + face[:1]):
                    edges[min(a, b), max(a, b)] += 1
    points = np.asarray(vertices)
    if not polygons or points.shape != (len(vertices), 3) or not np.isfinite(points).all():
        raise ValueError("empty or malformed AutoRemesher OBJ")
    if duplicates:
        with path.open("w") as obj:
            for vertex in vertices:
                print("v", *vertex, file=obj)
            for face in polygons:
                print("f", *(v + 1 for v in face), file=obj)
    mesh = triangulated(vertices.copy(), polygons, edges)
    counts = Counter(map(len, polygons))
    degrees = Counter(edges.values())
    stats = {
        "vertices": len(vertices), "polygons": len(polygons), "quads": counts[4], "duplicates_removed": duplicates,
        "triangles": counts[3], "ngons": len(polygons) - counts[3] - counts[4],
        "boundary_edges": degrees[1], "nonmanifold_edges": len(edges) - degrees[1] - degrees[2],
        "glb_triangles": len(mesh.faces), "glb_watertight": bool(mesh.is_watertight),
        "glb_winding_consistent": bool(mesh.is_winding_consistent),
    }
    return mesh, stats


def remesh(source, base, binary, options, require_watertight=False, proxy_faces=None):
    if source.resolve() in (base.with_suffix(".obj").resolve(), base.with_suffix(".glb").resolve()):
        raise ValueError("choose a different name to keep the source mesh intact")
    mesh = trimesh.load_scene(source, process=False).to_mesh()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("expected a nonempty, finite triangle mesh")
    # UV/normal seams in a GLB would otherwise be interpreted as separate islands.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces):
        raise ValueError("no usable triangles")
    print(f"AutoRemesher | {len(mesh.faces):,} triangles | target {options['target-quads']:,} quads")
    proxy = mesh
    if proxy_faces is not None and len(mesh.faces) > proxy_faces:
        proxy = mesh.simplify_quadric_decimation(face_count=proxy_faces)
        proxy.update_faces(proxy.nondegenerate_faces())
        proxy.remove_unreferenced_vertices()
        if not len(proxy.faces):
            raise ValueError("empty simplified input, increase --proxy-faces")
        print(f"Simplified input | {len(proxy.faces):,} triangles")
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as work:
        tmp = Path(work)
        original, obj = tmp / "input.obj", tmp / "result.obj"
        proxy.export(original, include_texture=False, include_color=False, include_normals=False)
        cmd = [binary, "--input", original, "--output", obj]
        for flag, value in options.items():
            cmd.extend(["--" + flag, str(value)])
        tail = deque(maxlen=15)
        with subprocess.Popen(cmd, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            progress = -1
            for line in proc.stdout:
                tail.append(line)
                percent, sep, _ = line.partition("% done.")
                # Concurrent native island logs can interleave numbers on a line.
                if sep and percent.isdigit() and progress < int(percent) <= 100:
                    progress = int(percent)
                    print(line.strip())
        if proc.returncode or not obj.is_file():
            raise RuntimeError(f"AutoRemesher failed (exit {proc.returncode})\n{''.join(tail)}")
        output, stats = read_result(obj)
        ratio = float(output.area / mesh.area)
        stats.update(source=str(source), input_triangles=len(mesh.faces), proxy_triangles=len(proxy.faces),
                     surface_area_ratio=ratio, options=options)
        print(f"OBJ | {stats['quads']:,} quads, {stats['triangles']:,} triangles, {stats['ngons']:,} n-gons")
        print(f"Output surface area is {ratio:.1%} of the input. Removed {stats['duplicates_removed']} duplicate faces.")
        if (stats["boundary_edges"] or stats["nonmanifold_edges"] or
                not stats["glb_watertight"] or not stats["glb_winding_consistent"]):
            warning = (f"OBJ has {stats['boundary_edges']} boundary and {stats['nonmanifold_edges']} "
                       f"non-manifold edges. GLB watertight={stats['glb_watertight']}, "
                       f"consistent winding={stats['glb_winding_consistent']}")
            if require_watertight:
                raise ValueError("Rejected output. " + warning)
            print("Warning:", warning)
        if mesh.visual.kind == "vertex":
            output.visual.vertex_colors = transfer_colors(mesh, output.vertices, mesh.visual.vertex_colors)
        output.export(tmp / "result.glb")
        (tmp / "result.report.json").write_text(json.dumps(stats, indent=2) + "\n")
        for suffix in (".obj", ".glb", ".report.json"):
            path = (tmp / ("result" + suffix)).replace(base.with_suffix(suffix))
            print(path)


def main():
    from pa import COMFY, newest_mesh

    args, options = arguments()
    source = args.mesh or Path(newest_mesh(args.name))
    root = Path(os.environ.get("PA_AUTOREMESHER_ROOT", Path(__file__).resolve().parent / "dev/autoremesher"))
    binary = root / "build/autoremesher"
    if not source.is_file():
        raise SystemExit(f"no such mesh: {source}")
    if not os.access(binary, os.X_OK):
        raise SystemExit("missing AutoRemesher executable - run ./setup_autoremesher.sh first")
    base = Path(COMFY) / "output/3D" / f"{args.name}_autoremesher"
    try:
        remesh(source, base, binary, options, args.require_watertight, args.proxy_faces)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
