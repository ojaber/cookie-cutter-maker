"""The cookie is the outline, at the width that was asked for.

The wall used to stand inside the outline. It took 2.8 mm off the width, and
thin lettering lost up to half its dough or fell into pieces.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from cutter_pipeline.jobs import build_cutter, trace_model
from cutter_pipeline.stl_cutter import polygon_to_cookie_cutter_stl
from cutter_pipeline.trace_outline import TraceResult
from cutter_pipeline.trace_meta import trace_result_to_dict

UI = dict(
    wall_mm=1.4, total_h_mm=15.0, flange_h_mm=3.5, flange_out_mm=2.5, flange_corner_radius_mm=1.5,
    bottom_wall_mm=0.45, cutting_wall_h_mm=4.0, cleanup_mm=0.0, tip_smooth_mm=0.6,
)


def _letter_c(mouth: float) -> Polygon:
    ring = Point(0, 0).buffer(47.5, 64).difference(Point(0, 0).buffer(33, 64))
    return ring.difference(box(0, -mouth / 2, 60, mouth / 2))


def _stroke(width: float) -> Polygon:
    wave = [(x, 14 * math.sin(x / 9)) for x in np.linspace(0, 90, 200)]
    return LineString(wave).buffer(width / 2)


SHAPES = {
    "square": box(0, 0, 60, 60),
    "thin stroke": _stroke(2.0),
    "tail": Point(0, 0).buffer(30).union(box(0, -0.8, 60, 0.8)),
    "c": _letter_c(12.0),
    "c, mouth shut by the wall": _letter_c(2.0),
    "c, mouth shut by smoothing": _letter_c(0.8),
}


def _loops(path, z: float) -> list[Polygon]:
    section = trimesh.load(path).section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    return sorted((Polygon(ring[:, :2]) for ring in section.discrete), key=lambda p: -p.area)


def _cookie(path, like: Polygon) -> Polygon:
    """The opening at the cutting edge that matches ``like`` best."""
    return min(_loops(path, 14.99)[1:], key=lambda p: p.symmetric_difference(like).area)


@pytest.mark.parametrize("wall_mm", [0.8, 1.4, 2.4])
@pytest.mark.parametrize("name", SHAPES)
def test_the_cookie_is_the_outline(tmp_path, name, wall_mm):
    shape = SHAPES[name]
    out = tmp_path / "c.stl"
    polygon_to_cookie_cutter_stl(shape, str(out), target_width_mm=95.0, **{**UI, "wall_mm": wall_mm})
    scale = 95.0 / np.ptp(shape.bounds[::2])
    wanted = affinity.scale(shape, scale, scale, origin=(0, 0))
    cookie = _cookie(out, wanted)

    assert np.ptp(cookie.bounds[::2]) == pytest.approx(95.0, abs=0.05)
    assert cookie.symmetric_difference(wanted).area < 0.01 * wanted.area
    mesh = trimesh.load(out)
    assert mesh.is_watertight and mesh.body_count == 1
    # The wall and the rim are around it.
    assert mesh.extents[0] == pytest.approx(95.0 + 2 * (wall_mm + 2.5), abs=0.1)


@pytest.mark.parametrize("mouth", [2.0, 0.8])
def test_the_middle_of_a_c_stays_open(tmp_path, mouth):
    """The wall closes the mouth, and the space behind it is not cookie. Left
    solid it would squash the dough."""
    out = tmp_path / "c.stl"
    polygon_to_cookie_cutter_stl(_letter_c(mouth), str(out), target_width_mm=95.0, **UI)
    for z in (1.0, 9.0, 14.99):
        assert len(_loops(out, z)) == 3, z   # outside, cookie, and the middle
    middle = _loops(out, 14.99)[1:]
    assert any(p.contains(Point(0, 0)) and p.area > 0.9 * math.pi * 32**2 for p in middle)


@pytest.mark.parametrize("wall_mm", [0.8, 1.0, 1.4])
@pytest.mark.parametrize("gap", [0.02, 0.3, 0.9, 1.0, 1.1, 4.0])
def test_nothing_is_printed_in_mid_air(tmp_path, wall_mm, gap):
    """With ``gap`` left between the walls in the mouth of the C, the brace on
    the rim used to close it and put a floor across the middle."""
    out = tmp_path / "c.stl"
    polygon_to_cookie_cutter_stl(
        _letter_c(2 * wall_mm + gap), str(out), target_width_mm=95.0, **{**UI, "wall_mm": wall_mm}
    )
    mesh = trimesh.load(out)
    assert mesh.is_watertight and mesh.body_count == 1
    hanging = (mesh.face_normals[:, 2] < -0.75) & (mesh.triangles_center[:, 2] > 0.05)
    assert mesh.area_faces[hanging].sum() < 1.0


@pytest.mark.parametrize("edge_up", [True, False], ids=["on its rim", "on its cutting edge"])
@pytest.mark.parametrize("holes", [False, True], ids=["filled", "with holes"])
@pytest.mark.parametrize("shape", [
    Point(0, 0).buffer(40).difference(Point(5, 0).buffer(12)),
    LineString([(0, 0), (90, 0)]).buffer(7).difference(Point(20, 0).buffer(4)).difference(Point(70, 0).buffer(4)),
], ids=["ring", "narrow"])
def test_an_uploaded_cutter_gives_the_same_cookie(tmp_path, shape, holes, edge_up):
    first, second = tmp_path / "1.stl", tmp_path / "2.stl"
    trace = trace_result_to_dict(TraceResult(
        polygon=affinity.scale(shape, 0.01, 0.01, origin=(0, 0)), lattice=None, topology="single",
        topology_requested="auto", topology_detected="single", contour_count=1, cols=None, rows=None,
        grid_hint=None, svg_path="", svg_file="",
    ))
    settings = {**UI, "drop_holes": not holes}
    build_cutter(trace, str(first), 80.0, settings)
    openings = _loops(first, 14.99)
    if not edge_up:
        mesh = trimesh.load(first)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
        mesh.export(first)

    read = trace_model(str(first), str(tmp_path / "t.svg"), {})
    assert read["topology"] == "single"
    assert read["source_width_mm"] == pytest.approx(80.0, abs=0.1)
    build_cutter(read["trace"], str(second), read["source_width_mm"], settings)
    again = _loops(second, 14.99)
    assert len(again) == len(openings)
    assert [p.area for p in again] == pytest.approx([p.area for p in openings], rel=0.02)


def test_an_open_box_is_not_taken_for_a_cutter(tmp_path):
    """It has a wall and one wide end too, but there is a floor in it."""
    outside = trimesh.creation.box([60, 60, 20])
    lip = trimesh.creation.box([66, 66, 3], transform=trimesh.transformations.translation_matrix([0, 0, -8.5]))
    inside = trimesh.creation.box([54, 54, 20], transform=trimesh.transformations.translation_matrix([0, 0, 4]))
    trimesh.boolean.difference([trimesh.boolean.union([outside, lip]), inside]).export(tmp_path / "b.stl")
    read = trace_model(str(tmp_path / "b.stl"), str(tmp_path / "b.svg"), {"topology": "single"})
    assert read["source_width_mm"] == pytest.approx(66.0, abs=0.1)
