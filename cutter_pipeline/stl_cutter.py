from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path

import shapely
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from cutter_pipeline.cutouts import HoleReport, hole_solids, usable_holes
from cutter_pipeline.tapered_solid import polygons, tapered_solid

MIN_BEVEL_TOP_WALL_MM = 0.45
# How far the brace on the rim runs on into the wall, so the two become one.
_OVERLAP_MM = 0.2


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


def _brace(wall: Polygon, z: float, height: float, out: float, wall_mm: float) -> trimesh.Trimesh | None:
    """The slope that joins the wall to the rim: ``out`` wide on top of the rim
    and down to nothing ``height`` further up the wall."""
    if height <= 0 or out <= 0:
        return None
    inside = min(_OVERLAP_MM, wall_mm / 3)
    tip = max(polygons(wall.buffer(-inside, join_style=1)), key=lambda g: g.area, default=None)
    if tip is None:
        return None
    return tapered_solid(wall.buffer(out, join_style=1), tip, z, z, z + height * (1 + inside / out))


def _edge_outline(wall: Polygon, inset: float) -> Polygon | None:
    """The outside of the cutting edge: ``wall`` drawn in by ``inset``.

    Where the shape is too narrow for that, like the tip of a tail, it keeps
    its full width. Drawing it in would lose that part of the cookie.
    """
    drawn_in = wall.buffer(-inset, join_style=1)
    lost = wall.difference(drawn_in.buffer(inset * 1.05, join_style=1)).buffer(-0.02).buffer(0.02)
    narrow = [g for g in polygons(lost) if g.length > 4 * inset]
    keep = [g.buffer(2 * inset, join_style=1).intersection(wall) for g in narrow]
    parts = polygons(shapely.union_all([drawn_in, *keep]))
    return parts[0] if len(parts) == 1 else None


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
    holes it cuts, which is none when ``drop_holes`` is set."""
    # Normalise orientation so exterior is CCW (helps keep triangle winding consistent)
    poly = orient(polygon.buffer(0), sign=1.0)
    if poly.is_empty:
        raise ValueError("Empty polygon")

    minx, miny, maxx, maxy = poly.bounds
    w = maxx - minx
    if w <= 0:
        raise ValueError("Invalid polygon bounds")
    wall_mm = max(wall_mm, MIN_BEVEL_TOP_WALL_MM)
    # A flange taller than the cutter would float above the walls.
    flange_h_mm = max(0.0, min(flange_h_mm, total_h_mm))
    scale = target_width_mm / w

    def to_mm(ring) -> Polygon:
        shape = Polygon([(x * scale, y * scale) for x, y in ring.coords]).buffer(0)
        if cleanup_mm > 0:
            shape = shape.buffer(cleanup_mm, join_style=1, cap_style=2).buffer(
                -cleanup_mm, join_style=1, cap_style=2
            )
        if tip_smooth_mm > 0:
            # Smooth high-curvature tips so the inner offset doesn't collapse to nothing
            shape = shape.buffer(tip_smooth_mm, join_style=1, cap_style=1).buffer(
                -tip_smooth_mm, join_style=1, cap_style=1
            )
        return shape

    scaled = to_mm(poly.exterior)
    if scaled.geom_type == "MultiPolygon":
        scaled = max(scaled.geoms, key=lambda g: g.area)

    # Ensure inner offset doesn't collapse; grow outline if needed to preserve minimum wall.
    grow = 0.0
    for _ in range(10):
        inner = scaled.buffer(-(wall_mm), join_style=1, cap_style=2).buffer(0)
        if not inner.is_empty and inner.area > 0:
            break
        grow += 0.5
        scaled = scaled.buffer(0.5, join_style=1, cap_style=2).buffer(0)
    else:
        raise ValueError("Too narrow at this size. Try a wider cutter or a thinner wall.")

    # Offset the flange with mitre joins (sharp corners by default), then round
    # the outer corners only by the explicit corner-radius slider. This matches
    # the grid cutter's behavior so both are controlled solely by the slider.
    outer_flange = _round_corners(
        scaled.buffer(flange_out_mm, join_style=2, mitre_limit=2.0).buffer(0),
        flange_corner_radius_mm,
    )

    # If user supplied cutting-edge controls, they override the built-in bevel defaults.
    if bottom_wall_mm is not None and cutting_wall_h_mm is not None:
        bevel_top_wall_mm = bottom_wall_mm
        bevel_h_mm = cutting_wall_h_mm

    bevel_h_mm = max(0.0, min(bevel_h_mm, total_h_mm))
    # Keep cutter tips from becoming unprintably thin/brittle.
    target_top_wall = min(max(bevel_top_wall_mm, MIN_BEVEL_TOP_WALL_MM), wall_mm)

    edge = None
    if bevel_h_mm > 0 and target_top_wall < wall_mm:
        edge = _edge_outline(scaled, wall_mm - target_top_wall)
    straight_h = total_h_mm if edge is None else total_h_mm - bevel_h_mm
    solids = [tapered_solid(scaled, edge, 0.0, straight_h, total_h_mm)]
    if flange_out_mm > 0 and flange_h_mm > 0:
        solids.append(tapered_solid(outer_flange, None, 0.0, flange_h_mm, flange_h_mm))
        brace_h = min(flange_chamfer_mm, total_h_mm - flange_h_mm)
        solids.append(_brace(scaled, flange_h_mm, brace_h, min(flange_chamfer_mm, flange_out_mm), wall_mm))

    # The cookie side is one straight cut from top to bottom.
    openings = [g for g in polygons(inner) if g.area > 0.5] or polygons(inner)
    cuts = [tapered_solid(g, None, -1.0, total_h_mm + 1.0, total_h_mm + 1.0) for g in openings]
    mesh = _combine([m for m in solids if m is not None], cuts)

    wanted = [] if drop_holes else [h for h in map(to_mm, poly.interiors) if h.geom_type == "Polygon"]
    holes = usable_holes(wanted, inner, wall_mm)
    if holes:
        extra = hole_solids(
            holes,
            scaled.buffer(-wall_mm / 2),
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
