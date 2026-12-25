"""The 3MF has to be the same cutter as the STL, and open in a slicer.

A slicer that finds a gap or a missing file in one refuses it or quietly
"repairs" it, so check the package and the meshes the way one would."""

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from cutter_pipeline import jobs

DOWNLOADS = Path(__file__).resolve().parent.parent / "app" / "static" / "downloads.js"
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
RUN = """
import { readFileSync, writeFileSync } from 'node:fs';
const [source, out, parts] = process.argv.slice(-3);
const { make3mf } = await import('data:text/javascript;base64,' + readFileSync(source).toString('base64'));
const made = await make3mf(JSON.parse(parts).map(({ name, path }) => ({ name, blob: new Blob([readFileSync(path)]) })));
writeFileSync(out, new Uint8Array(await made.arrayBuffer()));
"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _pack(out: Path, stls: list[Path]) -> Path:
    parts = json.dumps([{"name": p.stem, "path": str(p)} for p in stls])
    subprocess.run(["node", "--input-type=module", "-e", RUN, "--", str(DOWNLOADS), str(out), parts], check=True)
    return out


def _read(path: Path) -> list[tuple[str, trimesh.Trimesh]]:
    """Each part of a 3MF, where it stands on the bed."""
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert {"[Content_Types].xml", "_rels/.rels"} <= set(z.namelist())
        target = ET.fromstring(z.read("_rels/.rels"))[0].get("Target")
        model = ET.fromstring(z.read(target.lstrip("/")))
    assert model.tag == f"{CORE}model" and model.get("unit") == "millimeter"
    objects = {o.get("id"): o for o in model.iter(f"{CORE}object")}
    parts = []
    for item in model.iter(f"{CORE}item"):
        found = objects[item.get("objectid")]
        vertices = [[float(v.get(a)) for a in "xyz"] for v in found.iter(f"{CORE}vertex")]
        faces = [[int(t.get(a)) for a in ("v1", "v2", "v3")] for t in found.iter(f"{CORE}triangle")]
        assert all(len(set(f)) == 3 for f in faces)
        turn, move = np.split(np.array(item.get("transform").split(), float).reshape(4, 3), [3])
        # Not processed, so nothing is merged or repaired on the way in.
        parts.append((found.get("name"), trimesh.Trimesh(np.array(vertices) @ turn + move, faces, process=False)))
    return parts


@pytest.fixture(scope="module")
def stls(tmp_path_factory):
    """A tall face, which has a cutter and a stamp, and a wide grid."""
    folder = tmp_path_factory.mktemp("stl")
    img = Image.new("RGB", (700, 500), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((190, 30, 510, 470), outline="black", width=14)
    d.ellipse((260, 170, 310, 240), fill="black")
    d.arc((250, 200, 450, 380), 20, 160, fill="black", width=8)
    img.save(folder / "face.png")
    face = jobs.trace_image(str(folder / "face.png"), str(folder / "face.svg"), {})["trace"]
    grid = jobs.trace_grid(4, 2, 30, 25, str(folder / "grid.svg"))["trace"]
    jobs.build_cutter(face, str(folder / "face.stl"), 90, {})
    jobs.build_stamp(face, str(folder / "face-stamp.stl"), 90, {})
    jobs.build_cutter(grid, str(folder / "grid.stl"), 120, {})
    return {p.stem: p for p in folder.glob("*.stl")}


@pytest.mark.parametrize("names", [["face"], ["face", "face-stamp"], ["grid"], ["grid", "face"]], ids="+".join)
def test_it_holds_the_same_parts_as_the_stls(names, stls, tmp_path):
    parts = _read(_pack(tmp_path / "made.3mf", [stls[n] for n in names]))
    assert [name for name, _ in parts] == names
    for name, mesh in parts:
        stl = trimesh.load(str(stls[name]))
        assert mesh.is_volume, f"{name} is not closed"
        assert mesh.volume == pytest.approx(stl.volume, rel=1e-4)
        assert mesh.extents == pytest.approx(stl.extents, abs=1e-3)


def test_the_parts_stand_next_to_each_other_on_the_bed(stls, tmp_path):
    for first, along in (("face", 0), ("grid", 1)):   # a wide one has the next part behind it
        (_, a), (_, b) = _read(_pack(tmp_path / "made.3mf", [stls[first], stls["face-stamp"]]))
        for mesh in (a, b):
            assert mesh.bounds[0].min() == pytest.approx(0, abs=1e-3)
        assert b.bounds[0][along] - a.bounds[1][along] == pytest.approx(5, abs=1e-3)
