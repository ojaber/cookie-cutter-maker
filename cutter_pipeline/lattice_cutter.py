"""Generate STL cookie cutters from lattice / grid line geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from cutter_pipeline.lattice_extractor import LatticeGeometry
from cutter_pipeline.layered_solid import Slab, mesh_from_slabs
from cutter_pipeline.stl_cutter import MIN_EDGE_MM, MIN_WALL_MM

# One step per 0.5 mm up to the web app's tallest edge, 20 mm. A taller edge
# gets taller steps: they are too narrow to see in a print, and the mesh grows
# with the square of their number.
MAX_TAPER_STEPS = 40


def _round_corners(poly, r: float):
    """Round the convex (outer) corners of a polygon by radius ``r`` using a
    morphological opening (erode then dilate with round joins).

    Falls back to the original polygon if rounding would erode too much (e.g.
    thin features), so it never destroys delicate geometry.
    """
    if r <= 0:
        return poly
    opened = poly.buffer(-r, join_style=1).buffer(r, join_style=1)
    if opened.is_empty or opened.area < 0.6 * poly.area:
        return poly
    return opened


def _create_lattice_chamfer(
    wall_face: Polygon,
    base_z: float,
    chamfer_h_mm: float,
    chamfer_out_mm: float,
) -> list[Slab]:
    """Build a triangular brace in the inner corner where the grid walls meet
    the top of the flange shelf.

    The brace sits on the flange top (z=``base_z``) where it is widest
    (extending ``chamfer_out_mm`` outward from the grid wall face) and shrinks
    to zero width at z=``base_z`` + ``chamfer_h_mm`` up the wall, forming a
    fillet that braces the wall-to-flange junction.

    Returns one slab per height step.
    """
    if chamfer_h_mm <= 0 or chamfer_out_mm <= 0:
        return []

    steps = max(2, int(np.ceil(chamfer_h_mm / 0.3)))
    slabs: list[Slab] = []
    for i in range(steps):
        z0 = base_z + chamfer_h_mm * (i / steps)
        z1 = base_z + chamfer_h_mm * ((i + 1) / steps)
        t_mid = (i + 0.5) / steps
        width = chamfer_out_mm * (1.0 - t_mid)
        if width <= 1e-6:
            continue
        ring = wall_face.buffer(width, join_style=2).difference(wall_face)
        slabs.append(Slab(ring, z0, z1))

    return slabs


def lattice_to_cookie_cutter_stl(
    lattice: LatticeGeometry,
    out_path: str,
    target_width_mm: float = 95.0,
    wall_mm: float = 1.0,
    total_h_mm: float = 25.0,
    flange_h_mm: float = 7.226,
    flange_out_mm: float = 5.0,
    flange_chamfer_mm: float = 0.5,
    flange_all_lines: bool = False,
    flange_corner_radius_mm: float = 0.0,
    bottom_wall_mm: float = None,
    cutting_wall_h_mm: float = None,
) -> str:
    wall_mm = max(wall_mm, MIN_WALL_MM)
    # A flange taller than the cutter would float above the walls.
    flange_h_mm = max(0.0, min(flange_h_mm, total_h_mm))

    min_x, min_y, max_x, max_y = lattice.bounds
    grid_w_px = max_x - min_x
    grid_h_px = max_y - min_y
    if grid_w_px <= 0 or grid_h_px <= 0:
        raise ValueError("Invalid lattice bounds.")

    scale = target_width_mm / grid_w_px

    def to_mm(x: float, y: float) -> tuple[float, float]:
        return ((x - min_x) * scale, (y - min_y) * scale)

    segments: list[LineString] = []
    for x in lattice.x_lines:
        segments.append(LineString([to_mm(x, lattice.y_lines[0]), to_mm(x, lattice.y_lines[-1])]))
    for y in lattice.y_lines:
        segments.append(LineString([to_mm(lattice.x_lines[0], y), to_mm(lattice.x_lines[-1], y)]))

    # Determine if bottom taper is active
    use_taper = (
        bottom_wall_mm is not None
        and cutting_wall_h_mm is not None
        and bottom_wall_mm < wall_mm
    )
    if use_taper:
        cutting_wall_h_mm = max(0.0, min(cutting_wall_h_mm, total_h_mm))
        bottom_wall_mm = max(bottom_wall_mm, MIN_EDGE_MM)

    def _make_lattice_union(half_wall: float):
        polys = [
            seg.buffer(half_wall, cap_style=2, join_style=2)
            for seg in segments
        ]
        return unary_union(polys)

    if use_taper:
        # Full-thickness section from z=0 to z=(total_h_mm - cutting_wall_h_mm)
        full_h = total_h_mm - cutting_wall_h_mm
        slabs = [Slab(_make_lattice_union(wall_mm / 2), 0.0, full_h)]
        # Taper slices: full wall at z=full_h, thin at z=total_h_mm (cutting tip)
        taper_steps = min(max(2, int(np.ceil(cutting_wall_h_mm / 0.5))), MAX_TAPER_STEPS)
        for step in range(taper_steps):
            t0 = step / taper_steps
            t1 = (step + 1) / taper_steps
            cur_wall = wall_mm + (bottom_wall_mm - wall_mm) * (t0 + t1) / 2
            slabs.append(
                Slab(
                    _make_lattice_union(cur_wall / 2),
                    full_h + cutting_wall_h_mm * t0,
                    full_h + cutting_wall_h_mm * t1,
                )
            )
    else:
        slabs = [Slab(_make_lattice_union(wall_mm / 2), 0.0, total_h_mm)]

    outer = Polygon(
        [
            to_mm(lattice.x_lines[0], lattice.y_lines[0]),
            to_mm(lattice.x_lines[-1], lattice.y_lines[0]),
            to_mm(lattice.x_lines[-1], lattice.y_lines[-1]),
            to_mm(lattice.x_lines[0], lattice.y_lines[-1]),
        ]
    )
    if flange_all_lines:
        # Flange shelf and chamfer follow every internal and external grid line.
        wall_face = _make_lattice_union(wall_mm / 2)
        shelf_half = wall_mm / 2 + flange_out_mm
        web = _make_lattice_union(shelf_half)
        # The boundary line shelves use flat caps, so they leave the four outer
        # corner quadrants unfilled (a notched corner). Fill only those quadrants
        # so the corners are solid.
        x0, y0, x1, y1 = outer.bounds
        corner_fills = [
            box(x0 - shelf_half, y0 - shelf_half, x0, y0),
            box(x1, y0 - shelf_half, x1 + shelf_half, y0),
            box(x0 - shelf_half, y1, x0, y1 + shelf_half),
            box(x1, y1, x1 + shelf_half, y1 + shelf_half),
        ]
        flange_ring = unary_union([web, *corner_fills])
        # Round only the outer perimeter corners; clip the webbed union to a
        # rounded outer mask so internal cell junctions stay intact.
        if flange_corner_radius_mm > 0:
            mask = _round_corners(
                outer.buffer(wall_mm / 2 + flange_out_mm, join_style=2),
                flange_corner_radius_mm,
            )
            flange_ring = flange_ring.intersection(mask)
    else:
        # Flange shelf and chamfer only on the outer border.
        wall_face = outer.buffer(wall_mm / 2, join_style=2)
        flange_outer = _round_corners(
            outer.buffer(flange_out_mm, join_style=2), flange_corner_radius_mm
        )
        flange_ring = flange_outer.difference(wall_face)
    if not flange_ring.is_empty:
        # Flange sits at z=0 (build plate / base).
        slabs.append(Slab(flange_ring, 0.0, flange_h_mm))
        # Add a solid chamfer brace at the wall-to-flange junction so it
        # isn't a sharp 90-degree stress point. When flange_all_lines is on,
        # wall_face is the full grid mesh, so the chamfer naturally follows
        # the outer border AND every internal cell wall.
        if flange_chamfer_mm > 0:
            chamfer_out = min(flange_chamfer_mm, flange_out_mm)
            # Brace sits on top of the flange shelf and rises up the wall,
            # without exceeding the wall's remaining height.
            chamfer_h = min(flange_chamfer_mm, max(0.0, total_h_mm - flange_h_mm))
            slabs.extend(
                _create_lattice_chamfer(wall_face, flange_h_mm, chamfer_h, chamfer_out)
            )

    body = mesh_from_slabs(slabs)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body.export(str(out))
    return str(out)


def lattice_height_mm(lattice: LatticeGeometry, target_width_mm: float) -> float:
    min_x, min_y, max_x, max_y = lattice.bounds
    grid_w_px = max_x - min_x
    grid_h_px = max_y - min_y
    if grid_w_px <= 0:
        return target_width_mm
    return target_width_mm * (grid_h_px / grid_w_px)
