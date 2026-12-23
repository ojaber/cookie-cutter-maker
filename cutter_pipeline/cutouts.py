"""Holes in a cookie: the walls that cut them, and the bars that hold the walls.

The wall around a hole touches nothing else in the cutter, so on its own it
would print as a loose ring. Bars across the grip side join it to the outer
wall. They lie flat on the print bed and stop well short of the cutting edge,
so they need no supports and stay clear of the dough.
"""

from __future__ import annotations

from typing import NamedTuple

import trimesh
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cutter_pipeline.tapered_solid import polygons, tapered_solid

# The thinnest strip of dough worth leaving between two walls. Anything less
# tears, or stays stuck in the cutter.
MIN_DOUGH_MM = 2.0
# The narrowest gap left inside a hole's own wall.
MIN_OPENING_MM = 1.0
BAR_WIDTH_MM = 3.0


class HoleReport(NamedTuple):
    """What became of the holes that were asked for."""

    kept: int
    left_out: int


def usable_holes(holes: list[Polygon], cookie: BaseGeometry, wall_mm: float) -> list[Polygon]:
    """The holes that can be cut out of ``cookie``, biggest first: wide enough
    for a wall, with enough dough left around each one."""
    room = cookie.buffer(-MIN_DOUGH_MM)
    usable: list[Polygon] = []
    for hole in sorted(holes, key=lambda h: -h.area):
        if hole.buffer(-(wall_mm + MIN_OPENING_MM / 2)).is_empty or not room.contains(hole):
            continue
        if all(hole.distance(other) >= MIN_DOUGH_MM for other in usable):
            usable.append(hole)
    return usable


def _bars(hole: Polygon, reach: BaseGeometry) -> list[BaseGeometry]:
    """A cross through the hole, out to the outer wall on all four sides."""
    middle = hole.centroid if hole.contains(hole.centroid) else hole.representative_point()
    x0, y0, x1, y1 = reach.bounds
    half = BAR_WIDTH_MM / 2
    bars = []
    for strip in (
        box(x0, middle.y - half, x1, middle.y + half),
        box(middle.x - half, y0, middle.x + half, y1),
    ):
        # A strip can leave a curved shape and come back in. Only the stretch
        # through the hole is needed.
        pieces = getattr(strip.intersection(reach), "geoms", None) or [strip.intersection(reach)]
        bars.extend(p for p in pieces if p.area > 0 and p.distance(middle) == 0)
    return bars


class HoleSolids(NamedTuple):
    """Add ``walls``, take ``hollows`` out, then add ``bars``."""

    walls: list[trimesh.Trimesh]
    hollows: list[trimesh.Trimesh]
    bars: list[trimesh.Trimesh]


def hole_solids(
    holes: list[Polygon],
    reach: BaseGeometry,
    *,
    wall_mm: float,
    tip_mm: float,
    total_h_mm: float,
    taper_h_mm: float,
    bar_h_mm: float,
) -> HoleSolids:
    """The walls around ``holes`` and the bars that hold them.

    ``reach`` is how far out the bars go. It should end inside the outer wall,
    so that joining the two gives one piece.
    """
    # The side facing the dough stays straight, like the outer wall's. The
    # slope is on the inside, and runs on past the top for a clean cut.
    walls = [tapered_solid(h, None, 0.0, total_h_mm, total_h_mm) for h in holes]
    hollows = []
    for middle in (g for h in holes for g in polygons(h.buffer(-wall_mm, join_style=1))):
        if taper_h_mm > 0 and tip_mm < wall_mm:
            wider = middle.buffer(1.1 * (wall_mm - tip_mm), join_style=1)
            straight_h, end = total_h_mm - taper_h_mm, total_h_mm + 0.1 * taper_h_mm
            hollows.append(tapered_solid(middle, wider, -1.0, straight_h, end))
        else:
            hollows.append(tapered_solid(middle, None, -1.0, total_h_mm + 1.0, total_h_mm + 1.0))
    # Never more than half the height, or the bars would press into the dough.
    bar_h = min(max(bar_h_mm, 2.0), total_h_mm / 2)
    bars = [
        tapered_solid(bar, None, 0.0, bar_h, bar_h)
        for hole in holes for piece in _bars(hole, reach) for bar in polygons(piece)
    ]
    return HoleSolids(walls, hollows, bars)
