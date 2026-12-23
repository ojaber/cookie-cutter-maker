"""A border round the drawing.

A cutter cuts one piece. A word is several, and so is a paw print, so a border
wide enough to join them makes one cookie of the lot. Round a single shape it
is a plain margin.

A border is given as a percentage of the finished cookie's longer side, because
a trace has no size in millimetres until the cookie gets its width.
"""

from __future__ import annotations

import math

import shapely
from shapely.geometry import Polygon

from cutter_pipeline.tapered_solid import polygons

MAX_BORDER = 15.0
# A border nobody asked for is at least the first of these, so that it looks
# meant, and at most the second. Parts further apart than that are more likely
# two drawings than one.
_LEAST, _MOST = 3.0, 8.0
_STEP = 0.5
# The narrowest bridge between two parts that will hold in dough.
_BRIDGE = 7.0


def _longest(parts: list[Polygon]) -> float:
    x0, y0, x1, y1 = shapely.total_bounds(parts)
    return max(x1 - x0, y1 - y0)


def add_border(parts: list[Polygon], percent: float, quad_segs: int = 16) -> tuple[Polygon, list[Polygon]]:
    """The outline ``percent`` round ``parts``, and the parts it holds.

    Parts too far apart for the border to join stay apart. The group with the
    most in it is used, and the border is measured on that.
    """
    share = percent / 100
    while True:
        width = share * _longest(parts) / (1 - 2 * share)
        # The finest detail does not show through a border. Without it, and grown
        # one by one, a page of letters takes far less memory.
        plain = shapely.simplify(parts, 0.02 * width)
        # Going out further and coming back fills the nooks between letters.
        nook = 1.2 * width
        grown = shapely.union_all(shapely.buffer(plain, width + nook, quad_segs=quad_segs))
        grown = grown.buffer(-nook, quad_segs=quad_segs)
        groups = [(g, [p for p in parts if g.intersects(p)]) for g in polygons(grown)]
        outline, inside = max(groups, key=lambda g: sum(Polygon(p.exterior).area for p in g[1]))
        if len(inside) == len(parts):
            return outline, inside
        parts = inside


def holds(inside: list[Polygon], parts: list[Polygon]) -> bool:
    """Whether every one of ``parts`` is among ``inside``."""
    return {id(p) for p in parts} <= {id(p) for p in inside}


def joining_border(parts: list[Polygon], main: int) -> float | None:
    """The smallest border that makes one sound cookie out of the first ``main``
    of ``parts``, along with any smaller ones near them. None if it takes more
    than a border should."""
    rough = [p.simplify(0.002) for p in parts]

    def joins(percent: float) -> bool:
        outline, inside = add_border(rough, percent, quad_segs=4)
        if not holds(inside, rough[:main]):
            return False
        sound = outline.buffer(-_BRIDGE / 200 * _longest([outline]), quad_segs=4)
        return any(all(g.intersects(p) for p in inside) for g in polygons(sound))

    low, high = math.ceil(_LEAST / _STEP), math.floor(_MOST / _STEP)
    if not joins(high * _STEP):
        return None
    while low < high:
        middle = (low + high) // 2
        if joins(middle * _STEP):
            high = middle
        else:
            low = middle + 1
    return high * _STEP
