"""The stamp: which lines it finds in a drawing, and whether it fits the cutter."""
from __future__ import annotations

import json
import re
import tempfile
from functools import reduce
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon

from cutter_pipeline import jobs
from cutter_pipeline.stamp import MIN_LINE_MM, PLATE_MM
from cutter_pipeline.stl_dispatch import generate_stamp_from_trace, generate_stl_from_trace
from cutter_pipeline.trace_meta import MAX_TRACE_RINGS, MAX_TRACE_VERTICES, trace_result_from_payload
from cutter_pipeline.trace_outline import trace_png

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"


def _trace(path, **settings):
    with tempfile.TemporaryDirectory() as folder:
        return trace_png(str(path), f"{folder}/a.svg", smooth_radius=1.0, topology="single", **settings)


def _draw(folder, paint, background="white"):
    img = Image.new("RGB", (800, 800), background)
    paint(ImageDraw.Draw(img))
    img.save(folder / "drawing.png")
    return folder / "drawing.png"


def _face(line="black", skin=None, width=16):
    def paint(d):
        d.ellipse((100, 100, 700, 700), outline=line, fill=skin, width=width)
        d.ellipse((270, 270, 330, 350), fill=line)
        d.ellipse((470, 270, 530, 350), fill=line)
        d.arc((260, 300, 540, 560), 20, 160, fill=line, width=12)
    return paint


def _inside(lines, x, y):
    """Is this spot of an 800 pixel picture on a line? Traces are mirrored."""
    return any(g.contains(Point((800 - x) / 800, (800 - y) / 800)) for g in lines)


# ── Finding the lines ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("colours", [
    {"line": "black"}, {"line": "black", "skin": "#fbd060"}, {"line": "#402010", "skin": "#f7c9a0"},
])
def test_a_face_has_eyes_and_a_mouth(tmp_path, colours):
    lines = _trace(_draw(tmp_path, _face(**colours))).lines
    assert len(lines) == 3
    assert _inside(lines, 300, 310) and _inside(lines, 500, 310) and _inside(lines, 400, 554)
    assert not _inside(lines, 108, 400), "the cutter cuts there already"


def test_white_lines_on_a_dark_background(tmp_path):
    lines = _trace(_draw(tmp_path, _face(line="white"), background="#102040")).lines
    assert len(lines) == 3 and _inside(lines, 300, 310)


def test_white_eyes_on_a_black_shape(tmp_path):
    def paint(d):
        d.ellipse((100, 100, 700, 700), fill="black")
        d.ellipse((250, 270, 350, 350), fill="white")
        d.ellipse((450, 270, 550, 350), fill="white")
    lines = _trace(_draw(tmp_path, paint)).lines
    assert len(lines) == 2 and _inside(lines, 300, 310) and not _inside(lines, 400, 500)


def test_thin_lines_are_not_lost(tmp_path):
    def paint(d):
        d.ellipse((100, 100, 700, 700), outline="black", width=14)
        d.line((250, 400, 550, 400), fill="black", width=4)
    assert _inside(_trace(_draw(tmp_path, paint)).lines, 400, 401)


@pytest.mark.parametrize("name", ["heart", "cactus"])
def test_a_plain_outline_has_none(name):
    assert _trace(ROOT / "tests" / "assets" / f"{name}.png").lines == []


def test_a_plain_silhouette_has_none(tmp_path):
    assert _trace(_draw(tmp_path, lambda d: d.rounded_rectangle((100, 100, 700, 700), 90, fill="#c02030"))).lines == []


def test_a_border_leaves_the_whole_drawing_to_stamp(tmp_path):
    path = _draw(tmp_path, _face())
    lines = _trace(path, border=5).lines
    assert len(lines) == 4 and _inside(lines, 108, 400)


def test_a_busy_drawing_still_fits_in_a_trace(tmp_path):
    rng = np.random.default_rng(1)

    def paint(d):
        d.ellipse((10, 10, 790, 790), outline="black", width=8)
        for x, y in rng.integers(170, 610, (900, 2)).tolist():
            d.ellipse((x, y, x + 18, y + 18), outline="black", width=2)
    answer = jobs.trace_image(str(_draw(tmp_path, paint)), str(tmp_path / "a.svg"), dict(
        threshold=200, simplify_epsilon=0.0002, smooth_radius=1.0, extraction_mode="auto", delta_e_threshold=28.0,
        topology="single", border=None,
    ))
    rings = [ring for line in answer["trace"]["lines"] for ring in line]
    assert 20 < len(rings) < MAX_TRACE_RINGS and sum(map(len, rings)) < MAX_TRACE_VERTICES
    assert trace_result_from_payload(json.loads(json.dumps(answer["trace"]))).lines


# ── Building it ───────────────────────────────────────────────────────────────

def _slice(mesh, z) -> Polygon:
    cut = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    return reduce(lambda a, b: a.symmetric_difference(b), [Polygon(p[:, :2]).buffer(0) for p in cut.discrete])


@pytest.fixture(scope="module")
def dino():
    return _trace(STATIC / "dino.png")


@pytest.mark.parametrize("settings", [
    {}, {"mirror": True}, {"target_width_mm": 40}, {"target_width_mm": 200, "tip_smooth_mm": 2.0}, {"drop_holes": False},
])
def test_it_drops_into_its_cutter(dino, tmp_path, settings):
    both = {"target_width_mm": 90, "cleanup_mm": 0, **settings}
    generate_stl_from_trace(dino, str(tmp_path / "c.stl"), **{**both, "drop_holes": True})
    generate_stamp_from_trace(dino, str(tmp_path / "s.stl"), **both)
    cutter, stamp = trimesh.load(tmp_path / "c.stl"), trimesh.load(tmp_path / "s.stl")
    assert stamp.is_watertight and stamp.is_winding_consistent and stamp.body_count == 1
    plate = _slice(stamp, 1.5)
    for z in (0.2, 5, 10, 14.8):
        assert _slice(cutter, z).distance(plate) == pytest.approx(0.5, abs=0.02), z
    lines = _slice(stamp, PLATE_MM + 0.5)
    assert 0 < lines.area < 0.2 * plate.area and plate.contains(lines)


def test_it_prints_on_its_back_without_supports(dino, tmp_path):
    generate_stamp_from_trace(dino, str(tmp_path / "s.stl"), target_width_mm=90, depth_mm=3)
    mesh = trimesh.load(tmp_path / "s.stl")
    assert mesh.bounds[:, 2].tolist() == [0, PLATE_MM + 3]
    facing_down = mesh.face_normals[:, 2] < -0.01
    assert (mesh.triangles[facing_down][:, :, 2] == 0).all()


def test_lines_are_thick_enough_to_print(tmp_path):
    def paint(d):
        d.ellipse((100, 100, 700, 700), outline="black", width=14)
        d.line((250, 400, 550, 400), fill="black", width=4)
    generate_stamp_from_trace(_trace(_draw(tmp_path, paint)), str(tmp_path / "s.stl"), target_width_mm=60)
    line = _slice(trimesh.load(tmp_path / "s.stl"), PLATE_MM + 1)
    assert min(line.bounds[2] - line.bounds[0], line.bounds[3] - line.bounds[1]) == pytest.approx(MIN_LINE_MM, abs=0.1)


def test_a_hole_the_cutter_cuts_is_not_stamped(tmp_path):
    def paint(d):
        d.ellipse((100, 100, 700, 700), fill="black")
        d.ellipse((300, 300, 500, 500), fill="white")
    traced = _trace(_draw(tmp_path, paint))
    generate_stamp_from_trace(traced, str(tmp_path / "s.stl"), target_width_mm=90)
    with pytest.raises(ValueError, match="no lines"):
        generate_stamp_from_trace(traced, str(tmp_path / "s.stl"), target_width_mm=90, drop_holes=False)


def test_no_lines_no_stamp(tmp_path):
    with pytest.raises(ValueError, match="no lines"):
        generate_stamp_from_trace(_trace(ROOT / "tests" / "assets" / "heart.png"), str(tmp_path / "s.stl"))


def test_everyone_makes_the_plate_as_thick():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    engine = (STATIC / "engine" / "stamp.js").read_text(encoding="utf-8")
    assert float(re.search(r"const STAMP_PLATE_MM = ([\d.]+);", page).group(1)) == PLATE_MM
    assert float(re.search(r"const PLATE = ([\d.]+);", engine).group(1)) == PLATE_MM
