"""Dispatch STL generation based on traced topology."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from shapely import affinity

from cutter_pipeline.lattice_cutter import lattice_height_mm, lattice_to_cookie_cutter_stl
from cutter_pipeline.stamp import NO_LINES, stamp_to_stl
from cutter_pipeline.stl_cutter import polygon_to_cookie_cutter_stl
from cutter_pipeline.trace_outline import TraceResult

# Binary STL, which is what the cutters are exported as: a header and triangle
# count, then one of these per triangle.
_STL_HEADER_BYTES = 84
_STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")])


def _footprint_mm(stl_path: str) -> dict:
    """Measured XY extents of the mesh that was just written.

    This is what actually gets printed, and it is wider than the requested
    width: the wall and the grip rim stand outside the outline (a grid's walls
    straddle its lines by half their thickness). Reporting the requested
    width alone understates the part — a 3x4 grid of 30 mm cells is 90 mm
    between wall centrelines but prints 95 mm wide with the default rim.
    """
    try:
        # Read the vertices straight out of the file. Loading it back as a mesh
        # rebuilds the whole thing, which added 90 MB to the peak of a large
        # grid.
        triangles = np.memmap(stl_path, dtype=_STL_TRIANGLE, mode="r", offset=_STL_HEADER_BYTES)
        xy = triangles["vertices"][..., :2]
        width, height = (xy.max(axis=(0, 1)) - xy.min(axis=(0, 1))).tolist()
        return {"footprint_w_mm": width, "footprint_h_mm": height}
    except Exception:
        # Purely informational — never fail a generation over it.
        return {}


def _mirrored(traced: TraceResult) -> TraceResult:
    """The same shape flipped left to right."""
    if traced.lattice is not None:
        x0, _, x1, _ = traced.lattice.bounds
        x_lines = [x0 + x1 - x for x in reversed(traced.lattice.x_lines)]
        return replace(traced, lattice=replace(traced.lattice, x_lines=x_lines))
    if traced.polygon is not None:
        x0, _, x1, _ = traced.polygon.bounds
        flip = [-1, 0, 0, 1, x0 + x1, 0]
        return replace(
            traced,
            polygon=affinity.affine_transform(traced.polygon, flip),
            lines=[affinity.affine_transform(g, flip) for g in traced.lines],
        )
    return traced


def generate_stl_from_trace(
    traced: TraceResult,
    stl_path: str,
    *,
    target_width_mm: float = 95.0,
    wall_mm: float = 1.0,
    total_h_mm: float = 25.0,
    flange_h_mm: float = 7.226,
    flange_out_mm: float = 5.0,
    flange_chamfer_mm: float = 0.5,
    flange_all_lines: bool = False,
    flange_corner_radius_mm: float = 0.0,
    bevel_h_mm: float = 2.0,
    bevel_top_wall_mm: float = 0.5,
    bottom_wall_mm: float = None,
    cutting_wall_h_mm: float = None,
    cleanup_mm: float = 0.5,
    tip_smooth_mm: float = 0.6,
    drop_holes: bool = True,
    min_component_area_mm2: float = 25.0,
    mirror: bool = False,
) -> dict:
    """Build the cutter. Its cookie comes out the way round the source looks,
    or flipped left to right with ``mirror``."""
    if mirror:
        traced = _mirrored(traced)
    if traced.topology == "lattice":
        if traced.lattice is None:
            raise ValueError("Lattice topology selected but no lattice geometry was traced.")
        lattice_to_cookie_cutter_stl(
            traced.lattice,
            stl_path,
            target_width_mm=target_width_mm,
            wall_mm=wall_mm,
            total_h_mm=total_h_mm,
            flange_h_mm=flange_h_mm,
            flange_out_mm=flange_out_mm,
            flange_chamfer_mm=flange_chamfer_mm,
            flange_all_lines=flange_all_lines,
            flange_corner_radius_mm=flange_corner_radius_mm,
            bottom_wall_mm=bottom_wall_mm,
            cutting_wall_h_mm=cutting_wall_h_mm,
        )
        return {
            "height_mm": lattice_height_mm(traced.lattice, target_width_mm),
            "cols": traced.cols,
            "rows": traced.rows,
            **_footprint_mm(stl_path),
        }

    if traced.polygon is None:
        raise ValueError("Single-shape topology selected but no polygon was traced.")

    holes = polygon_to_cookie_cutter_stl(
        traced.polygon,
        stl_path,
        target_width_mm=target_width_mm,
        wall_mm=wall_mm,
        total_h_mm=total_h_mm,
        flange_h_mm=flange_h_mm,
        flange_out_mm=flange_out_mm,
        flange_chamfer_mm=flange_chamfer_mm,
        flange_corner_radius_mm=flange_corner_radius_mm,
        bevel_h_mm=bevel_h_mm,
        bevel_top_wall_mm=bevel_top_wall_mm,
        bottom_wall_mm=bottom_wall_mm,
        cutting_wall_h_mm=cutting_wall_h_mm,
        cleanup_mm=cleanup_mm,
        tip_smooth_mm=tip_smooth_mm,
        drop_holes=drop_holes,
        min_component_area_mm2=min_component_area_mm2,
    )
    meta = {"height_mm": None, "cols": None, "rows": None, **_footprint_mm(stl_path)}
    if not drop_holes:
        meta.update(holes_kept=holes.kept, holes_left_out=holes.left_out)
    return meta


def generate_stamp_from_trace(
    traced: TraceResult,
    stl_path: str,
    *,
    target_width_mm: float = 95.0,
    depth_mm: float = 2.0,
    cleanup_mm: float = 0.5,
    tip_smooth_mm: float = 0.6,
    drop_holes: bool = True,
    mirror: bool = False,
    **_cutter_only,
) -> dict:
    """Build the stamp that fits the cutter these same settings make."""
    if traced.polygon is None or not traced.lines:
        raise ValueError(NO_LINES)
    if mirror:
        traced = _mirrored(traced)
    stamp_to_stl(
        traced.polygon,
        traced.lines,
        stl_path,
        target_width_mm=target_width_mm,
        depth_mm=depth_mm,
        cleanup_mm=cleanup_mm,
        tip_smooth_mm=tip_smooth_mm,
        keep_holes=not drop_holes,
    )
    return _footprint_mm(stl_path)
