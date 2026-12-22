"""Exercise actual Sprint3D CPU reconstruction without loading the GPU models."""
import unittest

try:
    import numpy as np
    import trimesh
    from sprint3d_mesh import rebuild_surface
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Run with Comfy Python for {error.name}") from error


class SprintMeshTests(unittest.TestCase):
    def test_cracked_plate_and_narrow_loop(self):
        # Small through-hole in a broad plate and a genuine opening in a
        # narrow link. Both have closed boundary loops in the projection.
        plate = trimesh.creation.annulus(r_min=.009, r_max=.21, height=.08, sections=48)
        link = trimesh.creation.torus(major_radius=.044, minor_radius=.012)
        link.apply_translation([0, .25, 0])
        source = trimesh.util.concatenate((plate, link))
        points, faces = trimesh.remesh.subdivide_to_size(source.vertices, source.faces, max_edge=.009)
        # Duplicate triangles and a missing patch also break edge incidence.
        centers = points[faces].mean(axis=1)
        faces = faces[np.linalg.norm(centers - [.11, 0, .04], axis=1) > .01]
        faces = np.vstack((faces, faces[:15]))
        verts, tris = rebuild_surface(points.astype('float32'), faces.astype('int32'), 256)
        result = trimesh.Trimesh(verts, tris, process=False)
        self.assertTrue(result.is_volume)
        self.assertTrue(result.is_watertight)
        self.assertTrue(result.is_winding_consistent)
        # Rays through the center and missing patch must hit the repaired
        # plate. The opening in the link must remain clear.
        rays = [[0, 0, .5], [.11, 0, .5], [0, .25, .5], [.044, .25, .5]]
        hits = result.ray.intersects_any(rays, [[0, 0, -1]] * len(rays))
        self.assertEqual(hits.tolist(), [True, True, False, True])
