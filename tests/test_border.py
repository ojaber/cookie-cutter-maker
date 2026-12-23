"""A border turns a drawing in several pieces, like a word, into one cookie."""
from __future__ import annotations

import io
import time

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Point, Polygon, box

from app.main import app
from cutter_pipeline.border import MAX_BORDER, add_border, joining_border
from cutter_pipeline.stl_dispatch import generate_stl_from_trace
from cutter_pipeline.trace_outline import trace_png


def _picture(tmp_path, draw, size=(1000, 600)):
    image = Image.new("RGB", size, "white")
    draw(ImageDraw.Draw(image))
    image.save(tmp_path / "p.png")
    return str(tmp_path / "p.png")


def _word(text, size=200):
    return lambda d: d.text((60, 60), text, font=ImageFont.load_default(size), fill="black")


def _discs(*discs):
    return lambda d: [d.ellipse((x - r, y - r, x + r, y + r), fill="black") for x, y, r in discs]


def _trace(tmp_path, picture, **settings):
    return trace_png(picture, str(tmp_path / "o.svg"), smooth_radius=1.0, **settings)


def _dark_pixels_inside(picture, outline):
    """The share of the drawing that is on the cookie. Traces are held mirrored."""
    gray = np.asarray(Image.open(picture).convert("L"))
    h, w = gray.shape
    rows, cols = np.nonzero(gray < 100)
    pick = np.random.default_rng(0).choice(len(rows), min(1500, len(rows)), replace=False)
    points = np.column_stack([w - cols[pick] - 0.5, h - rows[pick] - 0.5]) / max(w, h)
    return np.mean([outline.contains(Point(p)) for p in points])


@pytest.mark.parametrize("text", ["COOKIE", "Happy\nBirthday", "i"])
def test_a_word_becomes_one_cookie(tmp_path, text):
    picture = _picture(tmp_path, _word(text))
    traced = _trace(tmp_path, picture)
    assert traced.border >= 3.0
    assert traced.extraction_warning == ""
    assert _dark_pixels_inside(picture, Polygon(traced.polygon.exterior)) == 1.0

    generate_stl_from_trace(traced, str(tmp_path / "c.stl"), target_width_mm=95.0, wall_mm=1.4, total_h_mm=15.0)
    mesh = trimesh.load(tmp_path / "c.stl")
    assert mesh.is_watertight and mesh.body_count == 1


def test_a_single_shape_gets_no_border_unless_asked(tmp_path):
    picture = _picture(tmp_path, _discs((500, 300, 200)))
    plain = _trace(tmp_path, picture)
    assert plain.border == 0.0 and plain.drawing == ""
    assert plain.polygon.equals(_trace(tmp_path, picture, border=0.0).polygon)
    assert _trace(tmp_path, picture, border=5.0).polygon.area > 1.1 * plain.polygon.area


def test_a_stray_speck_does_not_bring_a_border(tmp_path):
    assert _trace(tmp_path, _picture(tmp_path, _discs((500, 300, 200), (60, 60, 12)))).border == 0.0


def test_the_dot_of_an_i_is_not_lost(tmp_path):
    """It is about 1% of a long joined-up word, and used to go without a word."""
    def draw(d):
        d.line([(100, 400), (900, 400)], fill="black", width=60)
        d.ellipse((480, 290, 510, 320), fill="black")

    picture = _picture(tmp_path, draw)
    traced = _trace(tmp_path, picture)
    assert traced.border > 0
    assert _dark_pixels_inside(picture, traced.polygon) == 1.0


@pytest.mark.parametrize("percent", [1.0, 5.0, MAX_BORDER])
def test_border_is_a_share_of_the_longer_side(tmp_path, percent):
    picture = _picture(tmp_path, _discs((500, 300, 150)))
    plain, wide = (np.ptp(_trace(tmp_path, picture, border=b).polygon.bounds[::2]) for b in (0.0, percent))
    assert (wide - plain) / 2 == pytest.approx(percent / 100 * wide, abs=0.0005)


def test_pieces_far_apart_are_not_joined_unasked(tmp_path):
    picture = _picture(tmp_path, _discs((130, 130, 100), (870, 870, 90)), size=(1000, 1000))
    traced = _trace(tmp_path, picture)
    assert traced.border == 0.0
    assert traced.extraction_warning == "Only the biggest of 2 shapes is used."
    assert np.ptp(traced.polygon.bounds[::2]) == pytest.approx(0.2, abs=0.01)


def test_too_small_a_border_says_what_to_do(tmp_path):
    picture = _picture(tmp_path, _discs((200, 300, 100), (430, 300, 100), (800, 300, 100)))
    none = _trace(tmp_path, picture, border=0.0)
    assert none.extraction_warning == "Only the biggest of 3 shapes is used. Raise Border to join them."
    some = _trace(tmp_path, picture, border=4.0)
    assert some.extraction_warning == "Some shapes are left out. Raise Border to join them."
    assert _trace(tmp_path, picture).extraction_warning == ""


def test_rings_count_as_whole_shapes(tmp_path):
    """Their thin lines hold little ink, but they are in the cookie like the rest."""
    def draw(d):
        d.ellipse((50, 150, 350, 450), fill="black")
        for x in (420, 500, 580):
            d.ellipse((x, 270, x + 60, 330), outline="black", width=3)

    traced = _trace(tmp_path, _picture(tmp_path, draw))
    assert traced.border > 0 and traced.extraction_warning == ""


def test_thousands_of_dots_do_not_take_long(tmp_path):
    def draw(d):
        for x in range(10, 1390, 12):
            for y in range(10, 1390, 12):
                d.ellipse((x, y, x + 6, y + 6), fill="black")

    picture = _picture(tmp_path, draw, size=(1400, 1400))
    start = time.process_time()
    _trace(tmp_path, picture, extraction_mode="binary")
    assert time.process_time() - start < 15


def test_scattered_dots_are_still_refused(tmp_path):
    """A few specks spread over the page are not a word."""
    dots = [(x, y, 6) for x in (40, 500, 960) for y in (40, 500, 960)]
    with pytest.raises(ValueError, match="many separate pieces"):
        _trace(tmp_path, _picture(tmp_path, _discs(*dots), size=(1000, 1000)))


def test_a_dashed_outline_is_still_filled_in(tmp_path):
    def draw(d):
        for start in range(0, 360, 12):
            d.arc((150, 150, 850, 850), start, start + 6, fill="black", width=14)

    traced = _trace(tmp_path, _picture(tmp_path, draw, size=(1000, 1000)))
    assert traced.extraction_mode == "dashed" and traced.border == 0.0


def test_the_bridge_between_two_pieces_holds():
    """It is at least 7% of the cookie, so 6 to 7 mm on a 95 mm one."""
    pair = [Point(0, 0).buffer(1), Point(2.4, 0).buffer(1)]
    outline, inside = add_border(pair, joining_border(pair, 2))
    assert len(inside) == 2
    x0, _, x1, _ = outline.bounds
    middle = outline.intersection(box(1.19, -5, 1.21, 5))
    assert np.ptp(middle.bounds[1::2]) >= 0.068 * (x1 - x0)


def test_the_drawing_shows_all_of_the_outline(tmp_path):
    """A border can reach past the edge of the picture."""
    traced = _trace(tmp_path, _picture(tmp_path, _discs((110, 300, 100), (330, 300, 100))), border=15.0)
    svg = (tmp_path / "o.svg").read_text()
    left, top, width, height = map(float, svg.split('viewBox="')[1].split('"')[0].split())
    x0, y0, x1, y1 = traced.polygon.bounds
    # The drawing is turned round inside a space of 1 by 0.6.
    assert left < 1 - x1 + 1e-5 and 1 - x0 < left + width + 1e-5
    assert top < 0.6 - y1 + 1e-5 and 0.6 - y0 < top + height + 1e-5


def _post(url, picture, **fields):
    with open(picture, "rb") as f:
        return TestClient(app).post(url, files={"file": ("p.png", io.BytesIO(f.read()), "image/png")}, data=fields)


def test_api_reports_and_takes_a_border(tmp_path):
    picture = _picture(tmp_path, _word("COOKIE"))
    auto = _post("/trace/from-png", picture).json()
    assert auto["border"] >= 3.0
    assert auto["drawing"].startswith("M")
    assert "drawing" not in auto["trace"]

    off = _post("/trace/from-png", picture, border="0").json()
    assert off["border"] == 0 and "drawing" not in off
    assert "Raise Border" in off["warning"]

    refused = _post("/trace/from-png", picture, border="40")
    assert refused.status_code == 400 and "0 to 15" in refused.json()["detail"]
    assert _post("/pipeline/from-png", picture, border="6").status_code == 200
