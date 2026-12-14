"""CPU surface reconstruction for Sprint3D's unoriented dual-grid triangles."""

import cv2
import numpy as np
from meshlib import mrmeshpy as mr, mrmeshnumpy as mn


def _exterior(mesh, pitch):
    # Unsigned offsets also enclose inward-facing skins. Drop these and specks
    # before shrinking, or the original cracks reappear between the two skins.
    keep = mr.MeshComponents.getLargeByAreaComponents(mesh, 150 * pitch**2, mr.UndirectedEdgeBitSet())
    mesh.deleteFaces(mesh.topology.getValidFaces() - keep)
    mesh.pack()
    for part in mr.MeshComponents.getAllComponents(mesh):
        if mesh.volume(part) < 0:
            mesh.deleteFaces(part)
    mesh.pack()
    return mesh


def _wrap(mesh, pitch, radius, margin):
    params = mr.OffsetParameters()
    params.voxelSize = pitch
    params.signDetectionMode = mr.SignDetectionMode.Unsigned
    outer = _exterior(mr.offsetMesh(mesh, radius * pitch, params), pitch)
    params.signDetectionMode = mr.SignDetectionMode.OpenVDB
    return _exterior(mr.offsetMesh(outer, (margin - radius) * pitch, params), pitch)


def _wide_regions(vertices, surface):
    """Keep the larger gap fill off narrow details such as chain links.

    Sprint3D's normalized decoder coordinates are in [-0.5, 0.5], with
    the reference image in the XY plane. Work on a 512-pixel silhouette.
    """
    def project(points):
        x, y = np.rint((points[:, :2] + .5) * 511).astype(np.int32).clip(0, 511).T
        return y, x

    mask = np.zeros((512, 512), np.uint8)
    mask[project(vertices)] = 1
    # Bridge gaps in the vertex samples, then exclude details < 27 pixels wide.
    for op, size in ((cv2.MORPH_CLOSE, 13), (cv2.MORPH_OPEN, 27)):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.morphologyEx(mask, op, kernel, borderValue=0)
    return mask[project(surface)].astype(bool)


def rebuild_surface(vertices, faces, resolution):
    """Close broad perforations and fine cracks separately, before color baking."""
    pitch = 1 / (resolution * 7 / 8)
    mesh = mn.meshFromFacesVerts(faces, vertices)
    broad = _wrap(mesh, pitch, 11, .45)
    points = mn.getNumpyVerts(broad)
    triangles = mn.getNumpyFaces(broad.topology)
    wide = _wide_regions(vertices, points)
    if wide.all():
        surface = broad
    else:
        if wide.any():
            mesh.addMesh(mn.meshFromFacesVerts(triangles[wide[triangles].all(axis=1)], points))
        surface = _wrap(mesh, pitch, 1.5, .65)

    budget = 1_000_000
    count = surface.topology.numValidFaces()
    if count > budget:
        settings = mr.DecimateSettings()
        settings.maxDeletedFaces = count - budget
        settings.packMesh = True
        mr.decimateMesh(surface, settings)
    if not surface.topology.numValidFaces() or surface.topology.findNumHoles():
        raise ValueError("Sprint3D could not reconstruct a closed surface")
    return mn.getNumpyVerts(surface), mn.getNumpyFaces(surface.topology)
