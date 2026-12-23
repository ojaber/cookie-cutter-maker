"""The browser's engine has to make the same cutters as the server.

There are two versions of every step, and a change to one has to reach the
other. These tests give both the same pixels and compare what comes out."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import shape

from cutter_pipeline import jobs
from cutter_pipeline.trace_outline import _load_for_tracing

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "tests" / "engine_runner.mjs"
CUTTER = dict(
    wall_mm=1.4, total_h_mm=15, flange_h_mm=3.5, flange_out_mm=2.5, flange_chamfer_mm=0.5, flange_all_lines=False,
    flange_corner_radius_mm=1.5, bottom_wall_mm=0.45, cutting_wall_h_mm=4, cleanup_mm=0, tip_smooth_mm=0.6, mirror=False,
)
TRACE = dict(
    threshold=200, simplify_epsilon=0.0002, smooth_radius=1.0, extraction_mode="auto", delta_e_threshold=28.0,
    topology="auto", border=None,
)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _draw(name, folder):
    img = Image.new("RGB", (700, 500), "white")
    d = ImageDraw.Draw(img)
    if name == "word":
        for x in (60, 260, 460):
            d.ellipse((x, 150, x + 180, 330), fill="black")
    elif name == "donut":
        d.ellipse((150, 50, 550, 450), fill="black")
        d.ellipse((280, 180, 420, 320), fill="white")
    elif name == "colour":
        img.paste((250, 240, 200), (0, 0, 700, 500))
        d.polygon([(100, 400), (350, 60), (600, 400)], fill=(240, 180, 60))
    elif name == "grid":
        for i in range(5):
            d.line((100 + 120 * i, 60, 100 + 120 * i, 420), fill="black", width=6)
        for i in range(4):
            d.line((100, 60 + 120 * i, 580, 60 + 120 * i), fill="black", width=6)
    elif name == "blank":
        pass
    path = folder / f"{name}.png"
    img.save(path)
    return path


def _model(folder):
    path = folder / "ring.stl"
    trimesh.creation.annulus(10, 20, 5).export(path)
    return path


PICTURES = ["dino", "word", "donut", "colour", "grid", "blank"]


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    """What the server and the browser make of each picture, by name."""
    folder = tmp_path_factory.mktemp("engine")
    keep = {**CUTTER, "drop_holes": False}
    server, asked = {}, []

    def add(name, trace, job, **settings):
        stl = folder / f"{name}-server.stl"
        try:
            answer = trace(str(folder / f"{name}.svg"))
            info = jobs.build_cutter_from_upload(json.dumps(answer["trace"]).encode(), str(stl), 95, {**keep, **settings})
            server[name] = {"answer": answer, "info": info, "stl": stl}
        except ValueError as e:
            server[name] = {"error": str(e)}
        asked.append({**job, "cutter": {**CUTTER, **settings, "width_mm": 95, "keep_holes": True}, "stl": str(folder / f"{name}-browser.stl")})

    for name in PICTURES:
        path = ROOT / "app" / "static" / "dino.png" if name == "dino" else _draw(name, folder)
        img, scale = _load_for_tracing(str(path))
        np.asarray(img.convert("RGBA")).tofile(folder / f"{name}.rgba")
        picture = {"w": img.width, "h": img.height, "scale": scale}
        add(name, lambda svg, path=path: jobs.trace_image(str(path), svg, dict(TRACE)),
            {"kind": "picture", "input": {"picture": picture, "settings": {"smooth_radius": 1}}, "pixels": str(folder / f"{name}.rgba")})
    model = _model(folder)
    add("ring", lambda svg: jobs.trace_model(str(model), svg, {"simplify_epsilon": 0.0002, "topology": "auto"}),
        {"kind": "model", "input": {"settings": {}}, "model": str(model)})
    add("numbers", lambda svg: jobs.trace_grid(3, 4, 30, 25, svg),
        {"kind": "grid", "input": {"cols": 3, "rows": 4, "cell_w_mm": 30, "cell_h_mm": 25}})
    # A word that once came out open: one triangle of its rim was turned over.
    word = json.loads((ROOT / "tests" / "assets" / "word_trace.json").read_text())
    add("lettering", lambda svg: {"trace": word}, {"kind": "traced", "input": {"trace": word}})

    # The finest edge there is, as thin as the engines go.
    fine = {"bottom_wall_mm": 0.1, "cutting_wall_h_mm": 8}
    add("fine word", lambda svg: {"trace": word}, {"kind": "traced", "input": {"trace": word}}, **fine)
    add("fine grid", lambda svg: jobs.trace_grid(3, 4, 30, 25, svg),
        {"kind": "grid", "input": {"cols": 3, "rows": 4, "cell_w_mm": 30, "cell_h_mm": 25}}, **fine)

    (folder / "jobs.json").write_text(json.dumps(asked))
    subprocess.run(["node", str(RUNNER), str(folder / "jobs.json"), str(folder / "answers.json")], check=True, timeout=120)
    browser = dict(zip(server, json.loads((folder / "answers.json").read_text())))
    for name, job in zip(server, asked):
        browser[name]["stl"] = job["stl"]
    return server, browser


SHAPES = [p for p in PICTURES if p != "blank"] + ["ring", "numbers", "lettering", "fine word", "fine grid"]


@pytest.mark.parametrize("name", SHAPES)
def test_same_answer(both, name):
    server, browser = (side[name] for side in both)
    a, b = server["answer"], browser["answer"]
    assert set(a) == set(b)
    assert set(a["trace"]) == set(b["trace"])
    for key in ("extraction_mode", "border", "topology", "topology_detected", "cols", "rows", "warning", "grid_hint"):
        assert a.get(key) == b.get(key), key
    if "polygon" in a["trace"]:
        ours, theirs = shape(b["trace"]["polygon"]), shape(a["trace"]["polygon"])
        width = theirs.bounds[2] - theirs.bounds[0]
        assert len(ours.interiors) == len(theirs.interiors)
        assert 95 / width * ours.exterior.hausdorff_distance(theirs.exterior) < 0.1  # mm


@pytest.mark.parametrize("name", SHAPES)
def test_same_cutter(both, name):
    server, browser = (side[name] for side in both)
    ours, theirs = trimesh.load(browser["stl"]), trimesh.load(server["stl"])
    assert ours.is_watertight and ours.is_winding_consistent
    assert ours.body_count == theirs.body_count
    assert np.allclose(ours.extents, theirs.extents, atol=0.02)
    assert ours.volume == pytest.approx(theirs.volume, rel=1e-3)
    assert set(browser["info"]) == set(server["info"])


def test_same_refusal(both):
    server, browser = (side["blank"] for side in both)
    assert browser["error"] == server["error"]
    assert browser["kind"] == "PictureError"
