"""The sliders of the "Make it 3D" step.

The page, the server and both engines each have their own idea of what a
setting starts at or may be. Check that they agree, and that the numbers make a
cutter that cuts.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

from app.main import CutterSettings, stl_stamp
from cutter_pipeline.stl_cutter import MIN_EDGE_MM, MIN_WALL_MM

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
PAGE = (STATIC / "index.html").read_text(encoding="utf-8")
STEP_3 = PAGE[PAGE.index("<h2>Make it 3D</h2>"):PAGE.index('id="btnRun"')]
SERVER_NAMES = {
    "width": "width_mm", "height": "total_h_mm", "wall": "wall_mm", "bottomWall": "bottom_wall_mm",
    "cuttingWallH": "cutting_wall_h_mm", "flangeH": "flange_h_mm", "flangeOut": "flange_out_mm",
    "flangeChamfer": "flange_chamfer_mm", "flangeCornerRadius": "flange_corner_radius_mm", "tipSmooth": "tip_smooth_mm",
    "stampDepth": "stamp_h_mm",
}


def _sliders() -> dict[str, dict[str, float]]:
    found = {}
    for tag in re.findall(r'<input id="\w+" type="range"[^>]*>', STEP_3):
        name = re.search(r'id="(\w+)"', tag).group(1)
        found[name] = {k: float(v) for k, v in re.findall(r'(min|max|value|step)="([\d.]+)"', tag)}
    return found


def test_the_page_starts_where_the_server_does():
    server = {**inspect.signature(CutterSettings).parameters, **inspect.signature(stl_stamp).parameters}
    assert set(_sliders()) == set(SERVER_NAMES)
    for name, slider in _sliders().items():
        assert slider["value"] == server[SERVER_NAMES[name]].default.default, name


def test_every_start_is_a_place_the_slider_can_stop():
    for name, s in _sliders().items():
        steps = (s["value"] - s["min"]) / s["step"]
        assert s["min"] <= s["value"] <= s["max"] and abs(steps - round(steps)) < 1e-6, name


def test_every_slider_has_a_box_to_type_in():
    boxes = set(re.findall(r'<input class="val" id="(\w+)Val" type="text" inputmode="decimal"', STEP_3))
    assert boxes == set(_sliders())


def test_only_what_gets_built_is_offered():
    assert _sliders()["bottomWall"]["min"] == MIN_EDGE_MM
    assert _sliders()["wall"]["min"] >= MIN_WALL_MM
    engine = (STATIC / "engine" / "cutter.js").read_text(encoding="utf-8")
    assert float(re.search(r"const MIN_EDGE = ([\d.]+);", engine).group(1)) == MIN_EDGE_MM
    assert float(re.search(r"const MIN_WALL = ([\d.]+);", engine).group(1)) == MIN_WALL_MM


def test_the_rim_leaves_room_to_cut():
    """A rim as high as the cutter made a flat plate that cuts nothing."""
    most, spare = re.search(r"limit\('flangeH', Math\.min\(([\d.]+), \$\('height'\)\.value - \$\('flangeChamfer'\)\.value - ([\d.]+)\)\)", PAGE).groups()
    assert float(spare) >= 6   # mm, the thickest cookie dough
    s = _sliders()
    assert s["flangeH"]["max"] == float(most)
    assert s["flangeH"]["value"] <= s["height"]["min"] - s["flangeChamfer"]["value"] - float(spare)
