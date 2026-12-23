"""Curves in the picture have to be curves in the print.

A traced line follows the edges of pixels, so it starts out as stairs. Those
used to reach the file as facets, and the parts of the cutter did not line up,
which left slivers between the wall and the rim.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box

from cutter_pipeline.stl_cutter import polygon_to_cookie_cutter_stl
from cutter_pipeline.stl_dispatch import generate_stl_from_trace
from cutter_pipeline.tapered_solid import _cap, tapered_solid
from cutter_pipeline.trace_outline import trace_png_to_polygon

ROOT = Path(__file__).resolve().parent.parent
UI = dict(
    target_width_mm=95.0, wall_mm=1.4, total_h_mm=15.0, flange_h_mm=3.5, flange_out_mm=2.5,
    flange_corner_radius_mm=1.5, bottom_wall_mm=0.45, cutting_wall_h_mm=4.0,
)


def _bends(ring) -> np.ndarray:
    """How sharply the line turns at each point, in degrees."""
    points = np.asarray(ring)
    step = np.diff(points, axis=0)
    step = step[np.linalg.norm(step, axis=1) > 1e-3]
    heading = np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    return (np.roll(heading, -1) - heading + 180) % 360 - 180


def _zigzags(ring) -> float:
    """The share of points where the line turns one way and straight back."""
    bend = _bends(ring)
    after = np.roll(bend, -1)
    return float(((bend * after < 0) & (np.minimum(abs(bend), abs(after)) > 3)).mean())


def _trace(tmp_path: Path, draw) -> Polygon:
    img = Image.new("L", (1000, 1000), 255)
    draw(ImageDraw.Draw(img))
    img.save(tmp_path / "in.png")
    return trace_png_to_polygon(str(tmp_path / "in.png"), str(tmp_path / "out.svg"), smooth_radius=1.0).polygon


def test_a_circle_is_traced_round(tmp_path):
    outline = _trace(tmp_path, lambda d: d.ellipse((100, 100, 900, 900), fill=0))
    centre = outline.centroid
    radius = [Point(p).distance(centre) for p in outline.exterior.coords]
    assert max(radius) - min(radius) < 0.0008   # under a pixel, all the way round
    assert max(abs(_bends(np.array(outline.exterior.coords) * 95))) < 8


def test_a_slanted_edge_is_traced_straight(tmp_path):
    corners = [(500 + 450 * math.cos(a), 500 + 450 * math.sin(a)) for a in np.radians([7, 97, 187, 277])]
    outline = _trace(tmp_path, lambda d: d.polygon(corners, fill=0))
    assert _zigzags(np.array(outline.exterior.coords) * 95) < 0.05
    # The corners stay where they are, within about a pixel.
    square = Polygon([(1 - x / 1000, 1 - y / 1000) for x, y in corners])
    assert outline.hausdorff_distance(square) < 0.002


def test_smoothing_keeps_points_and_small_teeth(tmp_path):
    """Taking the stairs out must not blunt the picture's own detail."""
    corners = [
        (500 + r * math.cos(i * math.pi / 16), 500 + r * math.sin(i * math.pi / 16))
        for i, r in enumerate([450, 330] * 16)
    ]
    big = Image.new("L", (4000, 4000), 255)
    ImageDraw.Draw(big).polygon([(4 * x, 4 * y) for x, y in corners], fill=0)
    big.resize((1000, 1000), Image.LANCZOS).save(tmp_path / "star.png")
    outline = trace_png_to_polygon(str(tmp_path / "star.png"), str(tmp_path / "s.svg"), smooth_radius=0.0).polygon
    missed = [outline.exterior.distance(Point(1 - x / 1000, 1 - y / 1000)) for x, y in corners]
    assert max(missed) < 0.0022   # about two pixels, at the tip of a point


def test_the_example_cutter_is_smooth_and_clean(tmp_path):
    traced = trace_png_to_polygon(str(ROOT / "app/static/dino.png"), str(tmp_path / "d.svg"), smooth_radius=1.0)
    generate_stl_from_trace(traced, str(tmp_path / "d.stl"), **UI)
    mesh = trimesh.load(tmp_path / "d.stl")
    assert mesh.is_watertight and mesh.body_count == 1
    rings = {}
    for z in (1.0, 3.7, 9.0, 13.0, 14.99):   # rim, brace, wall, slope, edge
        found = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).discrete
        assert len(found) == 2, z   # the outside and the inside, and no slivers
        rings[z] = sorted((np.asarray(ring)[:, :2] for ring in found), key=lambda r: -Polygon(r).area)
    for z in (1.0, 9.0, 14.99):
        for ring in rings[z]:
            assert _zigzags(ring) < 0.02, z
    # The brace and the cutting edge slope evenly out from the wall and into it.
    wall = Polygon(rings[9.0][0])
    for z, offset in ((3.7, 0.3), (13.0, -0.475)):
        want = wall.buffer(offset, join_style=1).exterior
        off = [want.distance(Point(p)) for p in rings[z][0]]
        assert np.quantile(off, 0.95) < 0.03 and max(off) < 0.2, z   # mm


@pytest.mark.parametrize("neck_mm", [6.0, 2.0, 1.2])
def test_a_narrow_neck_can_be_built(tmp_path, neck_mm):
    """The wall used to stand inside the shape, and a neck left no room for it."""
    shape = Point(-30, 0).buffer(17).union(Point(30, 0).buffer(17)).union(box(-30, -neck_mm / 2, 30, neck_mm / 2))
    polygon_to_cookie_cutter_stl(shape, str(tmp_path / "n.stl"), **UI)
    mesh = trimesh.load(tmp_path / "n.stl")
    assert mesh.is_watertight and mesh.body_count == 1
    assert mesh.extents[2] == pytest.approx(15.0)


def test_a_thin_tail_reaches_the_cutting_edge(tmp_path):
    """The cutting edge used to be left off where the shape was thin, so the
    cookie lost its tail."""
    shape = Point(0, 0).buffer(30).union(box(0, -0.8, 60, 0.8))
    polygon_to_cookie_cutter_stl(shape, str(tmp_path / "t.stl"), **{**UI, "target_width_mm": 90.0})
    mesh = trimesh.load(tmp_path / "t.stl")
    assert mesh.is_watertight
    at_edge = mesh.section(plane_origin=[0, 0, 14.99], plane_normal=[0, 0, 1]).discrete
    assert min(np.ptp(ring[:, 0]) for ring in at_edge) == pytest.approx(90.0, abs=0.05)


@pytest.mark.parametrize("offset", [-0.95, 0.95])
@pytest.mark.parametrize("shape", [
    box(0, 0, 30, 20),
    Point(0, 0).buffer(25, 64),
    Polygon([(0, 0), (40, 0), (40, 10), (10, 10), (10, 30), (0, 30)]),
    Polygon([(r * math.cos(i * math.pi / 6), r * math.sin(i * math.pi / 6)) for i, r in enumerate([45, 20] * 6)]),
], ids=["box", "disc", "L", "star"])
def test_tapered_solid_slopes_evenly(shape, offset):
    solid = tapered_solid(shape, shape.buffer(offset, join_style=1), 0.0, 13.0, 15.0)
    assert solid.is_volume
    halfway = solid.section(plane_origin=[0, 0, 14], plane_normal=[0, 0, 1]).discrete
    assert len(halfway) == 1
    want = shape.buffer(offset / 2, join_style=1)
    assert Polygon(halfway[0][:, :2]).symmetric_difference(want).area < 0.004 * want.area


def test_large_cutters_stay_quick_to_download(tmp_path):
    shape = Point(0, 0).buffer(1, 256)
    polygon_to_cookie_cutter_stl(shape, str(tmp_path / "big.stl"), **{**UI, "target_width_mm": 600.0})
    assert (tmp_path / "big.stl").stat().st_size < 2_500_000


def test_page_and_server_simplify_the_same(tmp_path):
    from cutter_pipeline import SIMPLIFY

    page = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
    slider = page.split('<input id="simp"')[1].split(">")[0]
    value = float(slider.split('value="')[1].split('"')[0])
    assert "$('simp').value / 10000" in page
    assert value / 10000 == pytest.approx(SIMPLIFY)


def test_a_flat_face_has_no_triangle_turned_over():
    # Three of these points are so nearly in line that the triangle between them
    # seems to turn the other way. Trusting that left the solid open.
    ring = np.array([
        [66.8341299034078, -2.9825208867544895],
        [70.54133539945988, -0.4807600888251],
        [70.68596811256755, -0.3095784252295631],
        [71.27747408821504, -0.712194174208686],
        [71.57322707603879, -0.9135020486982475],
        [98.98937494177284, 19.943435776772606],
    ])
    sides = [(a, b) for t in _cap(ring).tolist() for a, b in zip(t, t[1:] + t[:1])]
    assert len(sides) == len(set(sides))
    outside = {(i, (i + 1) % len(ring)) for i in range(len(ring))}
    assert {(a, b) for a, b in sides if (b, a) not in set(sides)} == outside
