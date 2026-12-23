"""vercel.json publishes the page as plain files, with Render behind it."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "vercel.json").read_text())


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("vercel")
    shutil.copytree(ROOT / "app" / "static", folder / "app" / "static")
    subprocess.run(CONFIG["buildCommand"], shell=True, check=True, cwd=folder)
    return folder / CONFIG["outputDirectory"]


def test_site_uses_the_browser_and_render_the_server(site):
    assert json.loads((site / "features").read_text())["engine"] == "browser"
    assert "engine" not in TestClient(app).get("/features").json()


def test_site_has_every_file_the_page_asks_for(site):
    page = (site / "index.html").read_text()
    files = set(re.findall(r"""['"]/(static/[\w./-]+)['"]""", page))
    assert "static/engine/client.js" in files
    assert [f for f in files if not (site / f).is_file()] == []


def test_a_shared_link_has_a_picture(site):
    page = (site / "index.html").read_text()
    found = dict(re.findall(r'<meta property="(og:[\w:]+)" content="([^"]*)"', page))
    assert found["og:url"].startswith("https://") and found["og:image"].startswith(found["og:url"])
    with Image.open(site / found["og:image"].removeprefix(found["og:url"])) as picture:
        assert [str(n) for n in picture.size] == [found["og:image:width"], found["og:image:height"]]


def test_the_server_is_behind_what_the_browser_may_hand_over():
    engine = (ROOT / "app" / "static" / "engine" / "client.js").read_text()
    paths = re.findall(r"'(/(?:trace|stl)/[\w-]+)'(?:\(|:)", engine)
    assert len(paths) == 5
    sources = [re.sub(r":\w+", "[^/]+", r["source"]) for r in CONFIG["rewrites"]]
    for path in [*paths, "/healthz"]:
        assert any(re.fullmatch(s, path) for s in sources), path


def test_same_security_headers_as_the_server():
    ours = {h["key"]: h["value"] for h in CONFIG["headers"][0]["headers"]}
    theirs = TestClient(app).get("/").headers
    assert "Content-Security-Policy" in ours
    for key, value in ours.items():
        assert theirs[key] == value
