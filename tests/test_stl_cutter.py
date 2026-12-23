from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from cutter_pipeline.stl_cutter import polygon_to_cookie_cutter_stl


def _min_top_wall_mm(mesh: trimesh.Trimesh) -> float:
    zmax = mesh.vertices[:, 2].max()
    top_xy = mesh.vertices[np.isclose(mesh.vertices[:, 2], zmax)][:, :2]
    if len(top_xy) < 4:
        return 0.0
    center = top_xy.mean(axis=0)
    radii = np.linalg.norm(top_xy - center, axis=1)
    order = np.argsort(radii)
    split = len(top_xy) // 2
    inner = top_xy[order[:split]]
    outer = top_xy[order[split:]]
    if len(inner) == 0 or len(outer) == 0:
        return 0.0
    d2 = ((outer[:, None, :] - inner[None, :, :]) ** 2).sum(axis=2)
    nearest = np.sqrt(d2.min(axis=1))
    return float(nearest.min())


def test_polygon_to_cookie_cutter_stl(tmp_path: Path) -> None:
    square = box(0, 0, 1, 1)
    out_path = tmp_path / "cutter.stl"

    polygon_to_cookie_cutter_stl(
        square,
        str(out_path),
        target_width_mm=80.0,
        wall_mm=1.2,
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        cleanup_mm=0.4,
        tip_smooth_mm=0.5,
        drop_holes=True,
        min_component_area_mm2=10.0,
    )

    assert out_path.exists()
    mesh = trimesh.load(out_path, force="mesh")

    assert mesh.vertices.shape[0] > 0
    # X extent should at least match target width (flange grows it further).
    assert mesh.extents[0] >= 80.0


def test_taper_reduces_top_wall_thickness(tmp_path: Path) -> None:
    square = box(0, 0, 1, 1)
    out_path = tmp_path / "taper.stl"

    polygon_to_cookie_cutter_stl(
        square,
        str(out_path),
        target_width_mm=60.0,
        wall_mm=1.0,
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        cleanup_mm=0.0,
        tip_smooth_mm=0.0,
        drop_holes=True,
        min_component_area_mm2=1.0,
        bevel_h_mm=2.0,
        bevel_top_wall_mm=0.5,
    )

    mesh = trimesh.load(out_path, force="mesh")
    # The wall is 1.0 mm up to 18 mm, then slopes evenly to 0.5 mm at the top,
    # all of it on the outside.
    for z, outer, inner in ((17.9, 60.0, 58.0), (18.5, 59.75, 58.0), (19.0, 59.5, 58.0), (19.99, 59.0, 58.0)):
        outline = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        widths = sorted(np.ptp(np.asarray(ring)[:, 0]) for ring in outline.discrete)
        assert widths == pytest.approx([inner, outer], abs=0.02), z


def test_taper_top_wall_has_minimum_guard(tmp_path: Path) -> None:
    square = box(0, 0, 1, 1)
    out_path = tmp_path / "taper_guard.stl"

    polygon_to_cookie_cutter_stl(
        square,
        str(out_path),
        target_width_mm=60.0,
        wall_mm=1.0,
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        cleanup_mm=0.0,
        tip_smooth_mm=0.0,
        drop_holes=True,
        min_component_area_mm2=1.0,
        bevel_h_mm=2.0,
        bevel_top_wall_mm=0.2,  # Should clamp up to 0.45mm minimum.
    )

    mesh = trimesh.load(out_path, force="mesh")
    min_top_wall = _min_top_wall_mm(mesh)
    assert min_top_wall >= 0.43, f"Top wall guard failed, got {min_top_wall:.3f}mm"


def test_flange_corner_radius_rounds_corners(tmp_path: Path) -> None:
    square = box(0, 0, 1, 1)
    sharp_path = tmp_path / "sharp.stl"
    round_path = tmp_path / "round.stl"

    polygon_to_cookie_cutter_stl(
        square,
        str(sharp_path),
        target_width_mm=80.0,
        wall_mm=1.2,
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        flange_corner_radius_mm=0.0,
        cleanup_mm=0.0,
        tip_smooth_mm=0.0,
        drop_holes=True,
        min_component_area_mm2=1.0,
    )
    polygon_to_cookie_cutter_stl(
        square,
        str(round_path),
        target_width_mm=80.0,
        wall_mm=1.2,
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        flange_corner_radius_mm=4.0,
        cleanup_mm=0.0,
        tip_smooth_mm=0.0,
        drop_holes=True,
        min_component_area_mm2=1.0,
    )

    assert sharp_path.exists() and round_path.exists()
    sharp = trimesh.load(sharp_path, force="mesh")
    rounded = trimesh.load(round_path, force="mesh")
    # Rounding the corners trims the outer flange footprint, so the bounding
    # box of the rounded version should be no larger than the sharp one and the
    # geometry should differ.
    assert rounded.extents[0] <= sharp.extents[0] + 1e-6
    assert not np.allclose(sorted(sharp.extents), sorted(rounded.extents)) or (
        len(rounded.vertices) != len(sharp.vertices)
    )


def test_wall_thickness_has_minimum_guard(tmp_path: Path) -> None:
    square = box(0, 0, 1, 1)
    out_path = tmp_path / "wall_guard.stl"

    polygon_to_cookie_cutter_stl(
        square,
        str(out_path),
        target_width_mm=60.0,
        wall_mm=0.3,  # Should clamp up to 0.45mm minimum.
        total_h_mm=20.0,
        flange_h_mm=6.0,
        flange_out_mm=5.0,
        cleanup_mm=0.0,
        tip_smooth_mm=0.0,
        drop_holes=True,
        min_component_area_mm2=1.0,
        bevel_h_mm=2.0,
        bevel_top_wall_mm=0.2,
    )

    mesh = trimesh.load(out_path, force="mesh")
    min_top_wall = _min_top_wall_mm(mesh)
    assert min_top_wall >= 0.43, f"Wall guard failed, got {min_top_wall:.3f}mm"
