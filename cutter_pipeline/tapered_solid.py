"""Solids with straight sides that end in a smooth slope.

The cutting edge, the brace on the rim and the walls around holes are all one
outline that slopes into a slightly bigger or smaller one. Stacking thin slices
gives the same shape with steps in it, and those show in the print.
"""

from __future__ import annotations

import mapbox_earcut
import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

# Far below what a printer can show. It clears the crumbs offsetting leaves.
_TIDY_MM = 0.003
_SPACING_MM = 0.5
# A very long outline gets wider spacing instead of a huge file.
_MAX_POINTS = 3000


def polygons(shape: BaseGeometry) -> list[Polygon]:
    """The polygons in ``shape``, however many there are."""
    return [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and g.area > 0]


def tapered_solid(base: Polygon, tip: Polygon | None, z0: float, z1: float, z2: float) -> trimesh.Trimesh:
    """A closed solid shaped like ``base`` from ``z0`` to ``z1``, then sloping
    to ``tip`` at ``z2``. Leave ``tip`` out for straight sides up to ``z1``.

    ``tip`` has to follow the same outline, a constant distance in or out. Holes
    in either shape are ignored.
    """
    low = _ring(base)
    rings = [(low, z0), (low, z1)] if z1 > z0 else [(low, z0)]
    if tip is not None:
        low, high = _matched(low, _ring(tip))
        rings = [(low, z) for _, z in rings] + [(high, z2)]

    points, faces, below = [], [], None
    count = 0
    for ring, z in rings:
        # Where one outline turns a corner the other rounds, several points of
        # one meet a single point of the other. Number those once.
        new = np.any(ring != np.roll(ring, 1, axis=0), axis=1)
        index = count + (np.cumsum(new) - 1) % new.sum()
        points.append(np.column_stack([ring[new], np.full(new.sum(), z)]))
        if below is None:
            faces.append(_cap(ring[new])[:, ::-1])
        else:
            a, b = below, np.roll(below, -1)
            c, d = index, np.roll(index, -1)
            faces += [np.column_stack([a, b, d]), np.column_stack([a, d, c])]
        below = index
        top = count + _cap(ring[new])
        count += int(new.sum())
    faces.append(top)

    triangles = np.concatenate(faces)
    flat = (triangles == np.roll(triangles, 1, axis=1)).any(axis=1)
    return trimesh.Trimesh(np.concatenate(points), triangles[~flat], process=False)


def _ring(shape: Polygon) -> np.ndarray:
    """The outline counter-clockwise, with points close together."""
    outline = Polygon(shape.exterior)
    tidy = outline.simplify(_TIDY_MM)
    ring = orient(tidy if not tidy.is_empty else outline).exterior
    return shapely.get_coordinates(ring.segmentize(_spacing(ring.length)))[:-1]


def _spacing(length: float) -> float:
    return max(_SPACING_MM, length / _MAX_POINTS)


def _matched(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pair every point of ``low`` with the nearest point along ``high``, and
    add pairs where that would skip a corner of ``high``."""
    near, away = _nearest(low, high)
    # Start where the two run closest, which is never on a part that one of
    # them leaves out.
    start = int(np.argmin(away))
    low, near = np.roll(low, -start, axis=0), np.roll(near, -start)
    low_at, high_at = _along(low), _along(high)
    length, origin = high_at[-1], near[0]
    near = np.append((near - origin) % length, length)
    # Close to the start, "just before" and "just after" are a full lap apart.
    lead = near / length - low_at / low_at[-1]
    near[lead > 0.5] = 0.0
    near[lead < -0.5] = length
    near = np.maximum.accumulate(near)

    corners = np.sort((high_at[:-1] - origin) % length)
    gap = np.minimum(np.searchsorted(near, corners, side="right"), len(near) - 1) - 1
    width = np.diff(near)[gap]
    skipped = width > 1.5 * _spacing(length)
    corners, gap, width = corners[skipped], gap[skipped], width[skipped]
    beside = low_at[gap] + (corners - near[gap]) / width * np.diff(low_at)[gap]

    on_low = np.concatenate([low_at[:-1], beside])
    on_high = np.concatenate([near[:-1], corners])
    order = np.lexsort((on_high, on_low))
    return (
        _points_at(low, low_at, on_low[order]),
        _points_at(high, high_at, (on_high[order] + origin) % length),
    )


def _along(ring: np.ndarray) -> np.ndarray:
    """How far along the outline each point is, and then the full length."""
    return np.append(0.0, np.cumsum(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)))


def _nearest(points: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where along ``ring`` the nearest place to each point is, and how far
    away it is."""
    step = np.roll(ring, -1, axis=0) - ring
    sides = shapely.linestrings(np.stack([ring, ring + step], axis=1))
    side = shapely.STRtree(sides).nearest(shapely.points(points))
    share = ((points - ring[side]) * step[side]).sum(axis=1) / (step[side] ** 2).sum(axis=1)
    share = np.clip(share, 0.0, 1.0)
    away = np.linalg.norm(ring[side] + share[:, None] * step[side] - points, axis=1)
    return _along(ring)[side] + share * np.linalg.norm(step[side], axis=1), away


def _points_at(ring: np.ndarray, along: np.ndarray, places: np.ndarray) -> np.ndarray:
    closed = np.vstack([ring, ring[:1]])
    return np.round(np.column_stack([np.interp(places, along, closed[:, i]) for i in range(2)]), 4)


def _cap(ring: np.ndarray) -> np.ndarray:
    """Triangles filling a flat counter-clockwise outline."""
    triangles = mapbox_earcut.triangulate_float64(ring, np.array([len(ring)], dtype=np.uint32))
    triangles = triangles.reshape(-1, 3).astype(np.int64)
    # They all turn the same way. Look at the whole, because a single one can be
    # too thin to tell, and one the wrong way round leaves the solid open.
    a, b, c = (ring[triangles[:, i]] for i in range(3))
    ab, ac = b - a, c - a
    clockwise = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() < 0
    return triangles[:, ::-1] if clockwise else triangles
