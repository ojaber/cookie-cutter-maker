"""Grids are meshed straight from their flat layers, with no 3D booleans."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import Point, Polygon, box

from app.worker import TOO_BIG, JobRejected, WorkerPool
from cutter_pipeline import lattice_cutter
from cutter_pipeline.lattice_cutter import lattice_to_cookie_cutter_stl
from cutter_pipeline.lattice_extractor import LatticeGeometry
from cutter_pipeline.layered_solid import Slab, mesh_from_slabs

RIM_ON_EVERY_LINE = {
    "target_width_mm": 95.0, "wall_mm": 1.4, "total_h_mm": 15.0, "flange_h_mm": 3.5,
    "flange_out_mm": 2.5, "flange_corner_radius_mm": 1.5, "flange_all_lines": True,
}


def _exact_volume(slabs: list[Slab]) -> float:
    """Area times height, layer by layer: no mesh involved."""
    heights = sorted({z for s in slabs for z in (s.z0, s.z1)})
    return sum(
        shapely.union_all([s.shape for s in slabs if s.z0 <= a and s.z1 >= b]).area * (b - a)
        for a, b in zip(heights, heights[1:])
    )


def _lattice(xs: list[float], ys: list[float]) -> LatticeGeometry:
    return LatticeGeometry(xs, ys, (xs[0], ys[0], xs[-1], ys[-1]))


@pytest.mark.parametrize(
    "slabs",
    [
        [Slab(box(0, 0, 10, 10), 0, 5)],
        [Slab(box(0, 0, 10, 10), 0, 2), Slab(box(3, 3, 6, 6), 0, 9)],  # overlapping
        [Slab(box(3, 3, 6, 6), 0, 5), Slab(box(0, 0, 10, 10), 5, 7)],  # overhang
        [Slab(box(0, 0, 10, 10).difference(Point(5, 5).buffer(3)), 0, 4)],  # hole
        [Slab(box(0, 0, 1, 1), 0, 1), Slab(box(5, 5, 6, 6), 0, 3)],  # two bodies
        [Slab(box(0, 0, 4, 4), 0, 1), Slab(box(0, 0, 4, 4), 3, 4)],  # gap between
        [Slab(box(0, 0, 4, 4), 0, 1), Slab(Polygon(), 0, 3), Slab(box(0, 0, 9, 9), 2, 2)],
    ],
)
def test_mesh_is_closed_and_has_the_exact_volume(slabs):
    mesh = mesh_from_slabs(slabs)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(_exact_volume([s for s in slabs if s.shape.area]), rel=1e-4)


def test_nothing_to_build_is_a_value_error():
    with pytest.raises(ValueError):
        mesh_from_slabs([Slab(Polygon(), 0, 5), Slab(box(0, 0, 1, 1), 2, 2)])


@pytest.mark.parametrize(
    "xs,ys",
    [
        # Spacings like the ones that come out of tracing a picture. The flange
        # of each was extruded with a crack in it, so the merge gave up and the
        # file held overlapping loose parts.
        ([0.0, 288.9, 571.6], [0.0, 61.9]),
        ([0.0, 142.7], [0.0, 78.9, 299.4]),
        ([0.0, 113.381], [0.0, 202.749]),
    ],
)
def test_uneven_grid_is_one_closed_solid(xs, ys, tmp_path: Path, monkeypatch):
    seen = []
    monkeypatch.setattr(lattice_cutter, "mesh_from_slabs", lambda s: seen.extend(s) or mesh_from_slabs(s))
    out = tmp_path / "grid.stl"
    lattice_to_cookie_cutter_stl(_lattice(xs, ys), str(out), **RIM_ON_EVERY_LINE)
    mesh = trimesh.load(out, force="mesh")
    assert mesh.is_watertight
    assert len(mesh.split()) == 1
    assert mesh.volume == pytest.approx(_exact_volume(seen), rel=1e-4)


def test_random_uneven_grids_are_closed(tmp_path: Path):
    rng = np.random.default_rng(7)
    out = tmp_path / "grid.stl"
    for i in range(60):
        xs, ys = ([0.0, *np.cumsum(rng.uniform(2, 40, rng.integers(1, 6))).tolist()] for _ in "xy")
        settings = {
            **RIM_ON_EVERY_LINE,
            "flange_all_lines": bool(i % 2),
            "flange_chamfer_mm": [0.0, 0.5, 1.5][i % 3],
            "flange_corner_radius_mm": [0.0, 1.5, 5.0][i // 3 % 3],
            "bottom_wall_mm": 0.1,
            "cutting_wall_h_mm": [2.0, 15.0][i // 9 % 2],
        }
        lattice_to_cookie_cutter_stl(_lattice(xs, ys), str(out), **settings)
        assert trimesh.load(out, force="mesh").is_watertight, (xs, ys, settings)


@pytest.mark.parametrize(
    "cells,cell_mm,settings",
    [
        # The largest grid there is. It used to need 580 MB, and was refused.
        (40, 12.0, {"flange_all_lines": True}),
        # A very tall taper, which must not turn into hundreds of layers.
        (2, 30.0, {"total_h_mm": 300.0, "cutting_wall_h_mm": 300.0, "bottom_wall_mm": 0.45, "wall_mm": 3.0}),
    ],
)
def test_big_jobs_fit_the_default_memory_limit(cells, cell_mm, settings, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REMBG_ENABLED", "false")
    pool = WorkerPool(size=1, job_memory_mb=360, timeout_seconds=120)
    try:
        trace = pool.run("trace_grid", cells, cells, cell_mm, 0.0, str(tmp_path / "g.svg"))["trace"]
        info = pool.run("build_cutter", trace, str(tmp_path / "g.stl"), 95.0, settings)
        assert info["footprint_w_mm"] > cells * cell_mm
    finally:
        for worker in pool._idle:
            worker.stop()


def test_running_out_of_memory_is_reported_as_too_big(tmp_path: Path, monkeypatch):
    """shapely raises its own error for this, not MemoryError."""
    monkeypatch.setenv("REMBG_ENABLED", "false")
    pool = WorkerPool(size=1, job_memory_mb=24, timeout_seconds=60)
    try:
        trace = pool.run("trace_grid", 40, 40, 12.0, 0.0, str(tmp_path / "g.svg"))["trace"]
        with pytest.raises(JobRejected, match=TOO_BIG[:30]):
            pool.run("build_cutter", trace, str(tmp_path / "g.stl"), 95.0, {"flange_all_lines": True})
    finally:
        for worker in pool._idle:
            worker.stop()
