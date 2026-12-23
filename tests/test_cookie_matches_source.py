"""The cookie has to come out the way the source looks, and say so when it can't.

A cutter prints standing on its rim and is turned over to cut, which flips it
left to right. Every way in has to allow for that, or the cookie is reversed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely import affinity
from shapely.geometry import Point, Polygon

from cutter_pipeline.jobs import build_cutter, trace_image, trace_model
from cutter_pipeline.stl_cutter import MIN_BEVEL_TOP_WALL_MM
from cutter_pipeline.stl_dispatch import generate_stl_from_trace
from cutter_pipeline.stl_extractor import extract_outline_from_stl
from cutter_pipeline.trace_outline import trace_png_to_polygon

ROOT = Path(__file__).resolve().parent.parent
UI_DEFAULTS = dict(
    wall_mm=1.4, total_h_mm=15.0, flange_h_mm=3.5, flange_out_mm=2.5, flange_corner_radius_mm=1.5,
    bottom_wall_mm=0.45, cutting_wall_h_mm=2.0,
)
# An L: its upright is on the left.
L_SHAPE = [(0, 0), (40, 0), (40, 10), (10, 10), (10, 30), (0, 30)]


def _picture(path: Path, draw, size=(600, 600)) -> str:
    img = Image.new("L", size, 255)
    draw(ImageDraw.Draw(img))
    img.save(path)
    return str(path)


def _circle(d: ImageDraw.ImageDraw, x, y, r, fill=0) -> None:
    d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def _section(stl: Path, z: float) -> list[Polygon]:
    flat, to_3d = trimesh.load(stl).section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).to_2D()
    matrix = [*to_3d[0, :2], *to_3d[1, :2], *to_3d[:2, 3]]
    return [affinity.affine_transform(p, matrix) for p in flat.polygons_closed]


def _upright_is_on_the_left(stl: Path) -> bool:
    """Whether the cookie is an L the right way round."""
    inside = min(_section(stl, 9.0), key=lambda p: p.area)
    cookie = affinity.scale(inside, xfact=-1)   # turn the cutter over
    x0, _, _, y1 = cookie.bounds
    return cookie.contains(Point(x0 + 4, y1 - 4))


@pytest.fixture
def l_picture(tmp_path):
    points = [(50 + 10 * x, 350 - 10 * y) for x, y in L_SHAPE]
    return _picture(tmp_path / "l.png", lambda d: d.polygon(points, fill=0), (500, 400))


@pytest.mark.parametrize("mirror", [False, True])
def test_cookie_matches_the_picture_unless_mirrored(l_picture, tmp_path, mirror):
    out = tmp_path / "out.stl"
    generate_stl_from_trace(
        trace_png_to_polygon(l_picture, str(tmp_path / "l.svg")), str(out), mirror=mirror, **UI_DEFAULTS
    )
    assert _upright_is_on_the_left(out) is not mirror


def test_cookie_matches_a_solid_model(tmp_path):
    trimesh.creation.extrude_polygon(Polygon(L_SHAPE), 10).export(tmp_path / "l.stl")
    out = tmp_path / "out.stl"
    generate_stl_from_trace(
        extract_outline_from_stl(str(tmp_path / "l.stl"), str(tmp_path / "l.svg")), str(out), **UI_DEFAULTS
    )
    assert _upright_is_on_the_left(out)


@pytest.mark.parametrize("edge_up", [True, False], ids=["on its rim", "on its cutting edge"])
def test_a_cutter_uploaded_again_cuts_the_same_cookie(l_picture, tmp_path, edge_up):
    first, second = tmp_path / "first.stl", tmp_path / "second.stl"
    generate_stl_from_trace(trace_png_to_polygon(l_picture, str(tmp_path / "l.svg")), str(first), **UI_DEFAULTS)
    if not edge_up:
        mesh = trimesh.load(first)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
        mesh.export(first)
    generate_stl_from_trace(
        extract_outline_from_stl(str(first), str(tmp_path / "m.svg")), str(second), **UI_DEFAULTS
    )
    assert _upright_is_on_the_left(second)


def test_outline_drawing_is_the_way_round_the_picture_is(l_picture, tmp_path):
    svg = trace_image(l_picture, str(tmp_path / "l.svg"), {})["svg"]
    width, height = map(float, re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
    assert (width, height) == pytest.approx((1.0, 0.8))   # framed like the picture
    assert f"translate({width:.6f},{height:.6f}) scale(-1,-1)" in svg
    points = [tuple(map(float, p.split(","))) for p in re.findall(r"[ML] (\S+)", svg)]
    drawn = Polygon([(width - x, height - y) for x, y in points])
    assert drawn.contains(Point(0.15, 0.15)) and not drawn.contains(Point(0.8, 0.15))


def test_mirroring_a_grid_reverses_its_columns(tmp_path):
    def uneven_grid(d):
        for x in (50, 150, 350, 550):
            d.line((x, 50, x, 450), fill=0, width=8)
        for y in (50, 250, 450):
            d.line((50, y, 550, y), fill=0, width=8)

    path = _picture(tmp_path / "g.png", uneven_grid, (600, 500))
    traced = trace_png_to_polygon(path, str(tmp_path / "g.svg"), topology="lattice")
    first_column = []
    for mirror in (False, True):
        generate_stl_from_trace(traced, str(tmp_path / "g.stl"), mirror=mirror, **UI_DEFAULTS)
        openings = [p for p in _section(tmp_path / "g.stl", 9.0) if p.area < 3000]
        first_column.append(np.ptp(min(openings, key=lambda p: p.centroid.x).bounds[::2]))
    assert first_column[0] < 0.6 * first_column[1]   # the narrow column is first, then last


# ── More than one shape ───────────────────────────────────────────────────────

def _warning(path: str, tmp_path: Path) -> str:
    return trace_image(path, str(tmp_path / "w.svg"), {}).get("warning", "")


def test_leaving_shapes_out_is_said(tmp_path):
    path = _picture(tmp_path / "three.png", lambda d: [_circle(d, x, 300, r) for x, r in ((100, 60), (300, 90), (500, 60))])
    result = trace_image(path, str(tmp_path / "w.svg"), {"border": 0.0})
    assert "biggest of 3 shapes" in result["warning"]
    x0, _, x1, _ = Polygon(result["trace"]["polygon"]["coordinates"][0]).bounds
    assert x1 - x0 == pytest.approx(180 / 600, rel=0.05)   # the biggest one


def test_one_shape_with_details_or_dust_is_not_several(tmp_path):
    def face(d):
        _circle(d, 300, 300, 250)
        _circle(d, 300, 300, 230, 255)     # a drawn line, not a filled disc
        for x in (220, 380):
            _circle(d, x, 240, 40)         # eyes
        _circle(d, 20, 20, 5)              # dust

    assert _warning(_picture(tmp_path / "face.png", face), tmp_path) == ""


def test_leaving_parts_of_a_model_out_is_said(tmp_path):
    parts = [trimesh.creation.box((10, 10, 5)), trimesh.creation.box((12, 12, 5))]
    parts[1].apply_translation([30, 0, 0])
    trimesh.util.concatenate(parts).export(tmp_path / "two.stl")
    result = trace_model(str(tmp_path / "two.stl"), str(tmp_path / "w.svg"), {})
    assert "biggest of 2 shapes" in result["warning"]


# ── The grid hint ─────────────────────────────────────────────────────────────

def _hint(path: str, tmp_path: Path):
    return trace_image(path, str(tmp_path / "h.svg"), {"smooth_radius": 0.0}).get("grid_hint")


def test_drawings_with_inner_lines_are_not_called_grids(tmp_path):
    def house(d):
        d.rectangle((100, 200, 500, 550), outline=0, width=10)
        d.polygon([(100, 205), (300, 50), (500, 205)], outline=0, width=10)
        d.rectangle((250, 400, 350, 550), outline=0, width=10)

    def button(d):
        _circle(d, 300, 300, 250)
        for x in (220, 380):
            for y in (220, 380):
                _circle(d, x, y, 40, 255)

    for name, draw in (("house", house), ("button", button)):
        assert _hint(_picture(tmp_path / f"{name}.png", draw), tmp_path) is None, name


def test_a_grid_too_crooked_to_read_is_still_suggested(tmp_path):
    def grid(d):
        for i in range(4):
            d.line((50 + 160 * i, 50, 50 + 160 * i, 530), fill=0, width=8)
            d.line((50, 50 + 160 * i, 530, 50 + 160 * i), fill=0, width=8)

    path = _picture(tmp_path / "grid.png", grid)
    Image.open(path).rotate(8, fillcolor=255, expand=True).save(path)
    assert "Shape type" in _hint(path, tmp_path)


# ── Keep holes ────────────────────────────────────────────────────────────────

def _ring(d):
    _circle(d, 300, 300, 260)
    _circle(d, 300, 300, 100, 255)


def _cut(path: str, tmp_path: Path, **overrides) -> tuple[Path, dict]:
    out = tmp_path / "out.stl"
    trace = trace_image(path, str(tmp_path / "t.svg"), {})["trace"]
    return out, build_cutter(json.loads(json.dumps(trace)), str(out), 95.0, {**UI_DEFAULTS, **overrides})


def test_keep_holes_cuts_the_middle_out_of_a_ring(tmp_path):
    out, info = _cut(_picture(tmp_path / "ring.png", _ring), tmp_path, drop_holes=False)
    assert (info["holes_kept"], info["holes_left_out"]) == (1, 0)

    widths = sorted(np.ptp(p.bounds[::2]) for p in _section(out, 14.9))
    assert len(widths) == 4   # both sides of the outer wall, both sides of the hole's
    assert widths[1] == pytest.approx(95 * 200 / 520, abs=0.5)

    mesh = trimesh.load(out)
    assert mesh.is_watertight and mesh.body_count == 1   # the hole's wall is not a loose ring
    # The bars that hold it stay out of the half that goes into the dough.
    assert len(_section(out, 15.0 / 2 + 0.2)) == 4


def test_holes_are_filled_unless_asked_for(tmp_path):
    out, info = _cut(_picture(tmp_path / "ring.png", _ring), tmp_path)
    assert "holes_kept" not in info
    assert len(_section(out, 14.0)) == 2


def test_holes_that_cannot_be_cut_are_counted(tmp_path):
    def draw(d):
        _circle(d, 300, 300, 260)
        _circle(d, 300, 300, 8, 255)    # too small
        _circle(d, 80, 300, 30, 255)    # too close to the edge

    out, info = _cut(_picture(tmp_path / "holes.png", draw), tmp_path, drop_holes=False)
    assert (info["holes_kept"], info["holes_left_out"]) == (0, 2)
    assert len(_section(out, 14.0)) == 2


# ── The page ──────────────────────────────────────────────────────────────────

def test_edge_slider_only_offers_what_gets_built():
    page = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
    slider = re.search(r'<input id="bottomWall"[^>]*>', page).group(0)
    assert float(re.search(r'min="([\d.]+)"', slider).group(1)) == MIN_BEVEL_TOP_WALL_MM


def test_the_3d_viewer_leaves_the_arrow_keys_to_the_sliders():
    """It used to catch them for the whole page, which stopped the sliders
    moving and blanked the preview."""
    assert "keydown" not in (ROOT / "app/static/OrbitControls.js").read_text(encoding="utf-8")
