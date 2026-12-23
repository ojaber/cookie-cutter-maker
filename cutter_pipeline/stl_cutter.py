from __future__ import annotations
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from cutter_pipeline.cutouts import HoleReport, cutout_solid, usable_holes

MIN_BEVEL_TOP_WALL_MM = 0.45


def _union_solids(meshes: list) -> "trimesh.Trimesh | None":
    """Boolean-union a list of watertight primitive solids into one manifold
    mesh. Each input must be a closed (watertight) solid; the result is a single
    watertight, manifold ``Trimesh`` suitable for 3D printing.

    Falls back to a plain concatenation if the boolean backend is unavailable or
    fails, so STL generation never hard-crashes.
    """
    solids = [m for m in meshes if m is not None and len(m.faces) > 0]
    if not solids:
        return None
    if len(solids) == 1:
        return solids[0]
    try:
        result = trimesh.boolean.union(solids)
    except MemoryError:
        # Not a backend failure: gluing the parts together instead would hand
        # back a broken cutter without saying so.
        raise
    except Exception:
        result = trimesh.util.concatenate(solids)
        result.merge_vertices()
        return result
    if isinstance(result, trimesh.Scene):
        result = trimesh.util.concatenate(result.dump())
    return result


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


def _sample_ring(coords, n: int):
    if coords[0] != coords[-1]:
        coords = list(coords) + [coords[0]]
    line = LineString(coords)
    return [line.interpolate(line.length * (i / n)).coords[0] for i in range(n)]


def _create_chamfer(
    wall_face: Polygon,
    base_z: float,
    chamfer_h_mm: float,
    chamfer_out_mm: float,
) -> trimesh.Trimesh | None:
    """Build a SOLID chamfer brace in the inner corner where the cutting wall
    meets the top of the flange shelf.

    Widest on the flange top (z=``base_z``, extending ``chamfer_out_mm`` outward
    from the wall) and shrinking to zero at z=``base_z`` + ``chamfer_h_mm``,
    forming a chamfer that braces the wall-to-flange junction. Built as stacked
    extruded ring slices so the result is a watertight solid the slicer unions
    with the rest.
    """
    if chamfer_h_mm <= 0 or chamfer_out_mm <= 0:
        return None

    steps = max(2, int(np.ceil(chamfer_h_mm / 0.3)))
    meshes: list[trimesh.Trimesh] = []
    for i in range(steps):
        z0 = base_z + chamfer_h_mm * (i / steps)
        z1 = base_z + chamfer_h_mm * ((i + 1) / steps)
        t_mid = (i + 0.5) / steps
        width = chamfer_out_mm * (1.0 - t_mid)
        if width <= 1e-6:
            continue
        ring = wall_face.buffer(width, join_style=1).difference(wall_face)
        if ring.is_empty:
            continue
        ring_parts = list(ring.geoms) if ring.geom_type == "MultiPolygon" else [ring]
        for part in ring_parts:
            if part.is_empty:
                continue
            mesh = trimesh.creation.extrude_polygon(part, z1 - z0, engine="earcut")
            mesh.apply_translation([0, 0, z0])
            meshes.append(mesh)

    if not meshes:
        return None
    # Union rather than concatenate: the slices only touch face to face, so
    # gluing them leaves shared edges with four faces on them and the brace is
    # not one solid.
    return _union_solids(meshes)


def _align_ring_phase(reference: np.ndarray, ring: np.ndarray) -> np.ndarray:
    # Keep vertex indexing consistent between neighboring rings to avoid twisted strips.
    distances = np.linalg.norm(ring - reference[0], axis=1)
    shift = int(np.argmin(distances))
    return np.roll(ring, -shift, axis=0)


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
    samples: int = 520,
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
        parts = [g for g in scaled.geoms if g.area >= min_component_area_mm2]
        if not parts:
            parts = [max(scaled.geoms, key=lambda g: g.area)]
        scaled = parts[0]

    # Ensure inner offset doesn't collapse; grow outline if needed to preserve minimum wall.
    grow = 0.0
    for _ in range(10):
        inner = scaled.buffer(-(wall_mm), join_style=1, cap_style=2).buffer(0)
        if not inner.is_empty and inner.area > 0:
            break
        grow += 0.5
        scaled = scaled.buffer(0.5, join_style=1, cap_style=2).buffer(0)
    else:
        raise ValueError("Inner offset collapsed. Increase target_width_mm or reduce wall_mm.")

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
    bevel_start_z = total_h_mm - bevel_h_mm

    def _sample(coords):
        return np.array(_sample_ring(coords, samples))

    def _offset_outer(poly: Polygon, delta: float) -> Polygon | None:
        if delta <= 0:
            return poly
        out = poly.buffer(-delta, join_style=1, cap_style=2).buffer(0)
        if out.is_empty:
            return None
        if out.geom_type == "MultiPolygon":
            out = max(out.geoms, key=lambda g: g.area)
        if out.is_empty or out.area <= 0:
            return None
        return out

    use_taper = bevel_h_mm > 0 and target_top_wall < wall_mm
    top_outer = None
    if use_taper:
        top_outer = _offset_outer(scaled, wall_mm - target_top_wall)
        if top_outer is None or top_outer.area <= inner.area:
            use_taper = False

    if use_taper:
        outer = orient(scaled, sign=1.0)
        inner_oriented = orient(inner, sign=1.0)
        top_outer = orient(top_outer, sign=1.0)

        outer_ring = _sample(list(outer.exterior.coords))
        inner_ring = _sample(list(inner_oriented.exterior.coords))[::-1]

        rings: list[tuple[np.ndarray, float]] = []

        def add_ring(ring: np.ndarray, z: float) -> int:
            rings.append((ring, z))
            return (len(rings) - 1) * samples

        def strip(a_off: int, b_off: int, flip: bool = False):
            faces = []
            for i in range(samples):
                a0 = a_off + i
                a1 = a_off + ((i + 1) % samples)
                b0 = b_off + i
                b1 = b_off + ((i + 1) % samples)
                if not flip:
                    faces.append([a0, a1, b1])
                    faces.append([a0, b1, b0])
                else:
                    faces.append([a0, b1, a1])
                    faces.append([a0, b0, b1])
            return faces

        taper_depth_mm = wall_mm - target_top_wall
        taper_steps = max(2, int(np.ceil(bevel_h_mm / 0.25)))
        outer_sections: list[tuple[np.ndarray, float]] = [(outer_ring, 0.0)]
        if bevel_start_z > 0:
            outer_sections.append((outer_ring, bevel_start_z))

        prev_ring = outer_ring
        for step in range(1, taper_steps + 1):
            t = step / taper_steps
            z = bevel_start_z + (bevel_h_mm * t)
            delta = taper_depth_mm * t
            section_poly = _offset_outer(outer, delta)
            if section_poly is None or section_poly.area <= inner.area:
                section_poly = top_outer
            section_poly = orient(section_poly, sign=1.0)
            section_ring = _sample(list(section_poly.exterior.coords))
            section_ring = _align_ring_phase(prev_ring, section_ring)
            outer_sections.append((section_ring, z))
            prev_ring = section_ring

        outer_ids = [add_ring(ring, z) for ring, z in outer_sections]
        inner_ids = [add_ring(inner_ring, 0.0)]
        if bevel_start_z > 0:
            inner_ids.append(add_ring(inner_ring, bevel_start_z))
        inner_ids.append(add_ring(inner_ring, total_h_mm))

        # Close the gap between the outer and inner rings at each end. Without
        # these the body is a bare tube: the boolean union below refuses an
        # open mesh, quietly falls back to gluing the wall, flange and chamfer
        # together as three overlapping shells, and the exported STL is left
        # with a hole you can see straight through in any viewer that culls
        # back faces.
        def annulus(outer_off: int, inner_off: int, outer_xy, inner_xy, flip: bool):
            # The inner ring is wound opposite the outer one, which is what
            # keeps the wall normals facing the right way. Matching the two
            # index-for-index would therefore twist the cap into a bowtie, so
            # walk the inner ring backwards from whichever vertex sits nearest
            # the start of the outer one.
            k = int(np.argmin(np.linalg.norm(inner_xy - outer_xy[0], axis=1)))
            out = []
            for i in range(samples):
                a0 = outer_off + i
                a1 = outer_off + ((i + 1) % samples)
                b0 = inner_off + ((k - i) % samples)
                b1 = inner_off + ((k - i - 1) % samples)
                if not flip:
                    out.append([a0, a1, b1])
                    out.append([a0, b1, b0])
                else:
                    out.append([a0, b1, a1])
                    out.append([a0, b0, b1])
            return out

        faces = []
        for a, b in zip(outer_ids, outer_ids[1:]):
            faces += strip(a, b, flip=False)
        for a, b in zip(inner_ids, inner_ids[1:]):
            faces += strip(b, a, flip=True)
        # Bottom (sits on the bed) and top (the cutting edge).
        faces += annulus(outer_ids[0], inner_ids[0], outer_ring, inner_ring, flip=True)
        faces += annulus(outer_ids[-1], inner_ids[-1], outer_sections[-1][0], inner_ring, flip=False)

        verts = np.vstack([np.column_stack([r, np.full((samples, 1), z)]) for r, z in rings])
        body = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    else:
        # A polygon with a hole extrudes to a closed annular prism, caps
        # included. Keep them: `_union_solids` needs every input to be a solid.
        extrude_kwargs = {"engine": "earcut"}
        body_poly = Polygon(scaled.exterior.coords, holes=[inner.exterior.coords])
        body = trimesh.creation.extrude_polygon(body_poly, total_h_mm, **extrude_kwargs)

    flange_poly = Polygon(outer_flange.exterior.coords, holes=[scaled.exterior.coords])
    flange = trimesh.creation.extrude_polygon(flange_poly, flange_h_mm, engine="earcut")

    # Add a solid chamfer brace at the wall-to-flange junction if requested.
    parts_to_join = [body, flange]
    if flange_chamfer_mm > 0:
        chamfer_out = min(flange_chamfer_mm, flange_out_mm)
        # Brace sits on top of the flange shelf and rises up the wall,
        # without exceeding the wall's remaining height.
        chamfer_h = min(flange_chamfer_mm, max(0.0, total_h_mm - flange_h_mm))
        chamfer = _create_chamfer(scaled, flange_h_mm, chamfer_h, chamfer_out)
        if chamfer is not None:
            parts_to_join.append(chamfer)

    wanted = [] if drop_holes else [h for h in map(to_mm, poly.interiors) if h.geom_type == "Polygon"]
    holes = usable_holes(wanted, inner, wall_mm)
    if holes:
        parts_to_join.append(cutout_solid(
            holes,
            scaled.buffer(-wall_mm / 2),
            wall_mm=wall_mm,
            tip_mm=target_top_wall,
            total_h_mm=total_h_mm,
            taper_h_mm=bevel_h_mm,
            bar_h_mm=flange_h_mm,
        ))
    mesh = _union_solids(parts_to_join)

    # Fix normals and enforce outward-facing winding so slicers don't see the mesh inside-out
    if not mesh.is_winding_consistent:
        mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out))
    return HoleReport(kept=len(holes), left_out=0 if drop_holes else len(poly.interiors) - len(holes))
