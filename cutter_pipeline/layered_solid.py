"""Build a printable mesh from flat shapes stacked in layers.

A grid cutter is only that: a few flat outlines, each solid between two
heights. Extruding every piece and merging them with a 3D boolean engine gives
the same solid, but on a 40x40 grid it needs several times the memory, and it
fails when one piece happens not to come out closed.

Here all the outlines share one set of flat triangles, and each layer only says
which of them are solid. Neighbouring layers therefore meet at the same points,
which is what keeps the mesh closed.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPolygon
from shapely.geometry.base import BaseGeometry

# Points are rounded to this. It is far below what a printer can show, and just
# coarse enough that two different points stay different in an STL file, which
# stores 32-bit numbers, for parts up to a metre across.
SNAP_MM = 1e-4
_Z_DECIMALS = 4


class Slab(NamedTuple):
    """A flat shape that is solid from ``z0`` up to ``z1``."""

    shape: BaseGeometry
    z0: float
    z1: float


def _layers(slabs: list[Slab]) -> tuple[np.ndarray, list[BaseGeometry]]:
    """Cut the stack at every height where something starts or ends. Returns
    those heights and the outline of the solid between each pair of them."""
    slabs = [Slab(s.shape, round(s.z0, _Z_DECIMALS), round(s.z1, _Z_DECIMALS)) for s in slabs]
    slabs = [s for s in slabs if s.z1 > s.z0 and s.shape.area > 0]
    if not slabs:
        raise ValueError("Nothing to build: every layer is empty.")
    heights = sorted({z for s in slabs for z in (s.z0, s.z1)})
    sections = [
        shapely.union_all([MultiPolygon(), *(s.shape for s in slabs if s.z0 <= low and s.z1 >= high)])
        for low, high in zip(heights, heights[1:])
    ]
    return np.array(heights), sections


def _shared_triangles(sections: list[BaseGeometry]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the plane into regions along every section's outline, and each
    region into triangles. Returns points (n, 2), counter-clockwise triangles
    (m, 3), and the number of the region each triangle belongs to."""
    outlines = shapely.union_all([s.boundary for s in sections], grid_size=SNAP_MM)
    regions = shapely.get_parts(shapely.polygonize(shapely.get_parts(outlines)))
    # Each triangle is a closed ring: three corners, then the first one again.
    corners, region = shapely.get_coordinates(
        shapely.constrained_delaunay_triangles(regions), return_index=True
    )
    corners, region = corners.reshape(-1, 4, 2)[:, :3], region[::4]

    grid = np.round(corners.reshape(-1, 2) / SNAP_MM)
    points, index = np.unique(grid[:, 0] + 1j * grid[:, 1], return_inverse=True)
    points = np.column_stack([points.real, points.imag]) * SNAP_MM
    faces = index.reshape(-1, 3)

    clockwise = _doubled_areas(points, faces) < 0
    faces[clockwise] = faces[clockwise][:, ::-1]
    return points, faces, region


def _doubled_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Twice the area of each triangle, negative if it runs clockwise."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    ab, ac = b - a, c - a
    return ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]


def _solid_regions(
    sections: list[BaseGeometry], points: np.ndarray, faces: np.ndarray, region: np.ndarray
) -> list[np.ndarray]:
    """For each section, which regions are inside it. A region is inside or
    outside as a whole, so only its largest triangle has to be looked up."""
    by_size = np.argsort(-_doubled_areas(points, faces), kind="stable")
    present, first = np.unique(region[by_size], return_index=True)
    x, y = points[faces[by_size[first]]].mean(axis=1).T

    solid = []
    for section in sections:
        shapely.prepare(section)
        inside = np.zeros(region.max() + 1, dtype=bool)
        inside[present] = shapely.contains_xy(section, x, y)
        solid.append(inside)
    return solid


def _neighbours(edges: np.ndarray, owner: np.ndarray, n_points: int) -> np.ndarray:
    """For each directed edge, the triangle on its other side, or -1."""
    code = edges[:, 0] * n_points + edges[:, 1]
    opposite = edges[:, 1] * n_points + edges[:, 0]
    order = np.argsort(code)
    found = np.minimum(np.searchsorted(code, opposite, sorter=order), len(code) - 1)
    return np.where(code[order[found]] == opposite, owner[order[found]], -1)


def mesh_from_slabs(slabs: list[Slab]) -> trimesh.Trimesh:
    """One closed mesh around everything the slabs cover. They may overlap."""
    heights, sections = _layers(slabs)
    points, faces, region = _shared_triangles(sections)
    solid = _solid_regions(sections, points, faces, region)
    n = len(points)

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    neighbour = _neighbours(edges, owner, n)

    # The points are repeated at every height; point i at height k is k * n + i.
    out = []
    below = np.zeros(len(faces), dtype=bool)
    for k in range(len(heights)):
        above = solid[k][region] if k < len(solid) else np.zeros(len(faces), dtype=bool)
        # Solid that ends at this height is capped on top, solid that starts
        # here on the underside.
        out.append(faces[below & ~above] + k * n)
        out.append(faces[above & ~below][:, ::-1] + k * n)
        # A wall stands wherever a solid triangle has no solid neighbour.
        walls = edges[above[owner] & ~((neighbour >= 0) & above[neighbour])]
        a, b = walls[:, 0] + k * n, walls[:, 1] + k * n
        out.append(np.column_stack([a, b, b + n]))
        out.append(np.column_stack([a, b + n, a + n]))
        below = above

    # Few points are used at every height, so only list the ones that are.
    used, triangles = np.unique(np.concatenate(out), return_inverse=True)
    vertices = np.column_stack([points[used % n], heights[used // n]])
    return trimesh.Trimesh(vertices, triangles.reshape(-1, 3), process=False)
