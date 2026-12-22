"""Check appearance and topology independently of the inference graph."""
import json
from pathlib import Path
import struct
import sys
import numpy as np
import trimesh

source = Path(sys.argv[1])
with source.open("rb") as stream:
    signature, version, _ = struct.unpack("<4sII", stream.read(12))
    size, kind = struct.unpack("<I4s", stream.read(8))
    assert signature == b"glTF" and version == 2 and kind == b"JSON"
    gltf = json.loads(stream.read(size))
mesh = trimesh.load_mesh(source, process=False)
assert len(mesh.vertices) and len(mesh.faces)
assert np.isfinite(mesh.vertices).all()
mesh.merge_vertices(merge_tex=True, merge_norm=True)
mesh.update_faces(mesh.nondegenerate_faces())
mesh.remove_unreferenced_vertices()
edges_by_incidence = np.bincount(mesh.edges_unique_inverse)
parts = sorted((len(faces) for faces in trimesh.graph.connected_components(
    mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))),reverse=True)
materials = [m.get("pbrMetallicRoughness",{}) for m in gltf.get("materials",[])]
info = dict(triangles=len(mesh.faces),welded_vertices=len(mesh.vertices),
            boundary_edges=int(np.count_nonzero(edges_by_incidence==1)),
            edges_incident_to_more_than_two_faces=int(np.count_nonzero(edges_by_incidence>2)),
            component_count=len(parts),largest_components=parts[:8],
            bounds=mesh.bounds.tolist(),
            embedded_images=len(gltf.get("images",[])),
            has_base_color_atlas=any("baseColorTexture" in m for m in materials),
            has_metal_rough_atlas=any("metallicRoughnessTexture" in m for m in materials),
            has_skin=bool(gltf.get("skins")))
print(json.dumps(info,indent=2))
