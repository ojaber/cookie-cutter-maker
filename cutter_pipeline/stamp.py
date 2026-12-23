"""A stamp for the lines inside a drawing.

A cutter only cuts round the outside, so an eye or a door is lost. The stamp is
a second piece: a plate that drops into the cutter, with those lines raised on
it to press into the dough.
"""

from __future__ import annotations

from pathlib import Path

import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

from cutter_pipeline.layered_solid import Slab, mesh_from_slabs
from cutter_pipeline.stl_cutter import cookie_shape
from cutter_pipeline.tapered_solid import polygons

NO_LINES = "There are no lines inside this shape."

PLATE_MM = 3.0
# Between the stamp and the cutter, all the way round.
GAP_MM = 0.5
# Thinner lines than this break off, and dough gets stuck in smaller gaps.
MIN_LINE_MM = 1.0
_MIN_GAP_MM = 0.6
_MARGIN_MM = 0.4


def stamp_to_stl(
    outline: Polygon,
    lines: list[Polygon],
    out_path: str,
    *,
    target_width_mm: float,
    depth_mm: float = 2.0,
    cleanup_mm: float = 0.5,
    tip_smooth_mm: float = 0.6,
    keep_holes: bool = False,
) -> None:
    """Write the stamp that goes with a cutter made from the same settings. It
    lies on its back, so it prints without supports."""
    cookie, scale = cookie_shape(outline, target_width_mm, max(cleanup_mm, tip_smooth_mm))
    plate = max(polygons(cookie.buffer(-GAP_MM)), key=lambda g: g.area, default=None)
    if plate is None:
        raise ValueError(NO_LINES)

    def thick_enough(line: Polygon) -> Polygon:
        width = 2 * line.area / line.length   # of a long thin shape
        return line.buffer((MIN_LINE_MM - width) / 2) if width < MIN_LINE_MM else line

    raised = shapely.union_all([
        thick_enough(affinity.scale(line, scale, scale, origin=(0, 0))) for line in lines
    ] or [MultiPolygon()])
    raised = raised.buffer(_MIN_GAP_MM / 2).buffer(-_MIN_GAP_MM / 2)
    raised = raised.intersection(plate.buffer(-_MARGIN_MM))
    if keep_holes:
        for ring in outline.interiors:
            hole = affinity.scale(Polygon(ring), scale, scale, origin=(0, 0))
            raised = raised.difference(hole.buffer(MIN_LINE_MM))
    raised = MultiPolygon([g for g in polygons(raised) if g.area >= MIN_LINE_MM**2 / 2])
    if raised.is_empty:
        raise ValueError(NO_LINES)

    mesh = mesh_from_slabs([Slab(plate, 0.0, PLATE_MM), Slab(raised, 0.0, PLATE_MM + max(0.5, depth_mm))])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
