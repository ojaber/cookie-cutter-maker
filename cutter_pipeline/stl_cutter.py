from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path

import shapely
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from cutter_pipeline.cutouts import HoleReport, hole_solids, usable_holes
from cutter_pipeline.tapered_solid import polygons, tapered_solid

MIN_WALL_MM = 0.45
# One line of a 0.25 mm nozzle. A 0.4 mm one prints it as about 0.4.
MIN_EDGE_MM = 0.25
# How far the brace on the rim runs on into the wall, so the two become one.
_OVERLAP_MM = 0.2
# The narrowest space outside the cookie worth keeping open.
_MIN_POCKET_MM = 2.0


def _combine(solids: list[trimesh.Trimesh], cuts: Sequence[trimesh.Trimesh] = ()) -> trimesh.Trimesh:
    """Merge closed solids into one and take the cuts out of it."""
    try:
        mesh = trimesh.boolean.union(solids) if len(solids) > 1 else solids[0]
        return trimesh.boolean.difference([mesh, *cuts]) if cuts else mesh
    except ValueError as exc:
        raise ValueError("Could not build this shape. Try a wider cutter or a thinner wall.") from exc


def _round_corners(poly, r: float):
    """Round the convex (outer) corners of a polygon by radius ``r`` using a
    morphological opening (erode then dilate with round joins).

    Falls back to the original polygon if rounding would erode too much (e.g.
    thin features on a delicate outline), so it never destroys geometry.
    """
    if r <= 0:
        return poly
    opened = poly.buffer(-r, join_style=1).buffer(r, join_style=1)
    if opened.is_empty or opened.area < 0.6 * poly.area:
        return poly
    return opened


def _fill_tight_corners(shape: Polygon, r: float) -> Polygon:
    """Round the inner corners of ``shape`` by radius ``r``. The wall has to
    reach into them, and it would end in a sliver."""
    if r <= 0:
        return shape
    filled = shape.buffer(r, join_style=1).buffer(-r, join_style=1)
    if not any(g.interiors for g in polygons(filled)):
        return filled
    # That also shut a gap leading to a space, like the mouth of a C, and the
    # space would be lost. Leave those gaps as they are.
    closed = max(polygons(filled), key=lambda g: g.area)
    shut = [
        g for g in polygons(filled.difference(shape))
        if g.distance(closed.exterior) < 1e-6 and any(g.distance(ring) < 1e-6 for ring in closed.interiors)
    ]
    opened = filled.difference(shapely.union_all(shut)).buffer(0)
    return shape if any(g.interiors for g in polygons(opened)) else opened


def _brace(wall: Polygon, z: float, height: float, out: float, wall_mm: float) -> trimesh.Trimesh | None:
    """The slope that joins the wall to the rim: ``out`` wide on top of the rim
    and down to nothing ``height`` further up the wall."""
    if height <= 0 or out <= 0:
        return None
    # In a narrow gap, like the mouth of a C, the two sides would meet and put
    # a floor across the space behind it. Make the brace smaller instead.
    while any(g.interiors for g in polygons(wall.buffer(1.1 * out, join_style=1))):
        out, height = out / 2, height / 2
        if out < _OVERLAP_MM / 4:
            return None
    inside = min(_OVERLAP_MM, wall_mm / 3)
    tip = max(polygons(wall.buffer(-inside, join_style=1)), key=lambda g: g.area, default=None)
    if tip is None:
        return None
    return tapered_solid(wall.buffer(out, join_style=1), tip, z, z, z + height * (1 + inside / out))


def _pocket_cuts(
    wall: Polygon, rim: Polygon, slope: float, rim_h: float, straight_h: float, total_h: float
) -> list[trimesh.Trimesh]:
    """What to take out where the wall runs all the way round a space outside
    the cookie, like the middle of a C with a narrow mouth.

    The space gets the same sloped edge as the rest of the wall, and stays open
    through the rim where there is room. A sliver is left solid.
    """
    cuts = []
    for ring in wall.interiors:
        for space in polygons(Polygon(ring).buffer(0)):
            if space.buffer(-_MIN_POCKET_MM / 2).is_empty:
                continue
            past = 0.1 * (total_h - straight_h)   # runs on for a clean cut
            wider = space.buffer(1.1 * slope, join_style=1) if slope > 0 and past > 0 else None
            top = total_h + (past if wider is not None else 1.0)
            cuts.append(tapered_solid(space, wider, rim_h, straight_h if wider is not None else top, top))
    if rim_h > 0:
        for ring in rim.interiors:
            cuts += [tapered_solid(g, None, -1.0, rim_h + _OVERLAP_MM, rim_h) for g in polygons(Polygon(ring).buffer(0))]
    return cuts


def cookie_shape(outline: Polygon, width_mm: float, smooth_mm: float) -> tuple[Polygon, float]:
    """The cookie itself in millimetres, and how much bigger that is."""
    minx, _, maxx, _ = outline.bounds
    if maxx <= minx:
        raise ValueError("Invalid polygon bounds")
    scale = width_mm / (maxx - minx)
    cookie = max(polygons(ring_to_mm(outline.exterior, scale, smooth_mm)), key=lambda g: g.area, default=None)
    if cookie is None:
        raise ValueError("Invalid polygon bounds")
    return Polygon(cookie.exterior), scale


def ring_to_mm(ring, scale: float, smooth_mm: float) -> Polygon:
    shape = Polygon([(x * scale, y * scale) for x, y in ring.coords]).buffer(0)
    return _fill_tight_corners(shape, smooth_mm)


def polygon_to_cookie_cutter_stl(
    polygon: Polygon,
    out_path: str,
    target_width_mm: float = 95.0,
    wall_mm: float = 1.0,
    total_h_mm: float = 25.0,
    flange_h_mm: float = 7.226,
    flange_out_mm: float = 5.0,
    flange_chamfer_mm: float = 0.5,
    flange_corner_radius_mm: float = 0.0,
    bevel_h_mm: float = 2.0,
    bevel_top_wall_mm: float = 0.5,
    bottom_wall_mm: float = None,
    cutting_wall_h_mm: float = None,
    cleanup_mm: float = 0.5,
    drop_holes: bool = True,
    min_component_area_mm2: float = 25.0,
    tip_smooth_mm: float = 0.6,
) -> HoleReport:
    """Write the cutter to ``out_path``. Returns how many of the outline's
    holes it cuts, which is none when ``drop_holes`` is set.

    The cookie is ``polygon``, ``target_width_mm`` wide. The wall stands around
    it, so its thickness takes nothing away from the cookie.
    """
    # Normalise orientation so exterior is CCW (helps keep triangle winding consistent)
    poly = orient(polygon.buffer(0), sign=1.0)
    if poly.is_empty:
        raise ValueError("Empty polygon")

    wall_mm = max(wall_mm, MIN_WALL_MM)
    # A flange taller than the cutter would float above the walls.
    flange_h_mm = max(0.0, min(flange_h_mm, total_h_mm))
    smooth_mm = max(cleanup_mm, tip_smooth_mm)
    cookie, scale = cookie_shape(poly, target_width_mm, smooth_mm)
    wall = cookie.buffer(wall_mm, join_style=1)

    # Offset the flange with mitre joins (sharp corners by default), then round
    # the outer corners only by the explicit corner-radius slider. This matches
    # the grid cutter's behavior so both are controlled solely by the slider.
    rim = wall.buffer(flange_out_mm, join_style=2, mitre_limit=2.0).buffer(0)
    outer_flange = _round_corners(Polygon(rim.exterior), flange_corner_radius_mm)

    # If user supplied cutting-edge controls, they override the built-in bevel defaults.
    if bottom_wall_mm is not None and cutting_wall_h_mm is not None:
        bevel_top_wall_mm = bottom_wall_mm
        bevel_h_mm = cutting_wall_h_mm

    bevel_h_mm = max(0.0, min(bevel_h_mm, total_h_mm))
    # Keep cutter tips from becoming unprintably thin/brittle.
    target_top_wall = min(max(bevel_top_wall_mm, MIN_EDGE_MM), wall_mm)

    # The side facing the cookie is one straight cut from top to bottom. All
    # the shaping happens on the outside.
    slope = wall_mm - target_top_wall if bevel_h_mm > 0 else 0.0
    straight_h = total_h_mm - bevel_h_mm if slope > 0 else total_h_mm
    outside = Polygon(wall.exterior)
    edge = outside.buffer(-slope, join_style=1) if slope > 0 else None
    solids = [tapered_solid(outside, edge, 0.0, straight_h, total_h_mm)]
    has_rim = flange_out_mm > 0 and flange_h_mm > 0
    if has_rim:
        solids.append(tapered_solid(outer_flange, None, 0.0, flange_h_mm, flange_h_mm))
        brace_h = min(flange_chamfer_mm, total_h_mm - flange_h_mm)
        solids.append(_brace(outside, flange_h_mm, brace_h, min(flange_chamfer_mm, flange_out_mm), wall_mm))

    cuts = _pocket_cuts(wall, rim, slope, flange_h_mm if has_rim else -1.0, straight_h, total_h_mm)
    cuts.append(tapered_solid(cookie, None, -1.0, total_h_mm + 1.0, total_h_mm + 1.0))
    mesh = _combine([m for m in solids if m is not None], cuts)

    wanted = [] if drop_holes else [
        h for h in (ring_to_mm(ring, scale, smooth_mm) for ring in poly.interiors) if h.geom_type == "Polygon"
    ]
    holes = usable_holes(wanted, cookie, wall_mm)
    if holes:
        extra = hole_solids(
            holes,
            cookie.buffer(wall_mm / 2),
            wall_mm=wall_mm,
            tip_mm=target_top_wall,
            total_h_mm=total_h_mm,
            taper_h_mm=bevel_h_mm,
            bar_h_mm=flange_h_mm,
        )
        mesh = _combine([_combine([mesh, *extra.walls], extra.hollows), *extra.bars])

    # Fix normals and enforce outward-facing winding so slicers don't see the mesh inside-out
    if not mesh.is_winding_consistent:
        mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out))
    return HoleReport(kept=len(holes), left_out=0 if drop_holes else len(poly.interiors) - len(holes))
