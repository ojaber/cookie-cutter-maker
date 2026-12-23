"""Uploads that used to fail or take the server down.

The first case is the one that did it: a phone screenshot of a picture, black
bars and all, was mistaken for a dashed outline. Bridging "dashes" that size
needed about 500 MB and 40 s, and the host killed the instance.
"""
from __future__ import annotations

import io
import json

import pytest
from PIL import Image, ImageDraw
from shapely.geometry import shape

from cutter_pipeline.trace_outline import trace_png_to_polygon, trim_dark_bars
from tests.test_api import client  # noqa: F401  (fixture)


def _house(size: int = 921) -> Image.Image:
    """Line art on white: walls, a roof and a door."""
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    s = size / 100
    d.line([(20 * s, 85 * s), (20 * s, 45 * s), (50 * s, 15 * s), (80 * s, 45 * s), (80 * s, 85 * s), (20 * s, 85 * s)],
           fill="black", width=int(2 * s), joint="curve")
    d.rectangle([42 * s, 60 * s, 58 * s, 85 * s], outline="black", width=int(2 * s))
    return img


def _screenshot(picture: Image.Image, height: int = 2000) -> Image.Image:
    """``picture`` as a phone's photo viewer shows it: black above and below,
    with a clock, a close button and a pill-shaped button on the black."""
    w, h = picture.size
    img = Image.new("RGB", (w, height), "black")
    img.paste(picture, (0, (height - h) // 2))
    d = ImageDraw.Draw(img)
    for x in range(120, 260, 25):
        d.rectangle([x, 40, x + 14, 66], fill="white")
    for x in range(630, 820, 30):
        d.rectangle([x, 55, x + 18, 84], fill="white")
    d.line([(835, 165), (865, 195)], fill="white", width=6)
    d.line([(865, 165), (835, 195)], fill="white", width=6)
    d.rounded_rectangle([314, 1794, 606, 1872], 38, fill="white")
    for x in range(340, 580, 30):
        d.rectangle([x, 1815, x + 16, 1848], fill="black")
    return img


def _bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _post(client, content: bytes, filename: str = "a.png"):  # noqa: F811
    return client.post("/trace/from-png", files={"file": (filename, content, "image/png")})


# ── Screenshots ───────────────────────────────────────────────────────────────

def test_a_phone_screenshot_traces_the_picture_in_it(client):  # noqa: F811
    direct, shot = _post(client, _bytes(_house())), _post(client, _bytes(_screenshot(_house())))
    assert direct.status_code == 200, direct.text
    assert shot.status_code == 200, shot.text
    assert "dark bars" in shot.json()["warning"].lower()
    a, b = shape(direct.json()["trace"]["polygon"]), shape(shot.json()["trace"]["polygon"])
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a.bounds, b.bounds
    assert bx1 - bx0 == pytest.approx(ax1 - ax0, rel=0.02)
    assert by1 - by0 == pytest.approx(ay1 - ay0, rel=0.02)
    assert b.area == pytest.approx(a.area, rel=0.03)


def test_bars_at_the_sides_are_trimmed_too():
    shot = _screenshot(_house()).rotate(90, expand=True)
    trimmed = trim_dark_bars(shot)
    assert trimmed is not None
    assert trimmed.height == 921
    assert 890 <= trimmed.width <= 921


def test_a_design_with_its_own_bars_is_left_alone():
    # A letter "I" that fills the page has dark bands top and bottom as well,
    # and cropping them off would leave a plain stick.
    letter = Image.new("RGB", (400, 600), "white")
    d = ImageDraw.Draw(letter)
    d.rectangle([0, 0, 400, 100], fill="black")
    d.rectangle([0, 500, 400, 600], fill="black")
    d.rectangle([150, 100, 250, 500], fill="black")
    assert trim_dark_bars(letter) is None
    # Neither does a picture with nothing around it have anything to trim.
    assert trim_dark_bars(_house()) is None


# ── Formats ───────────────────────────────────────────────────────────────────

def test_a_logo_on_a_transparent_background_is_traced(tmp_path):
    clear = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    ImageDraw.Draw(clear).ellipse([100, 100, 300, 300], fill=(20, 20, 20, 255))
    path = tmp_path / "logo.png"
    clear.save(path)
    traced = trace_png_to_polygon(str(path), str(tmp_path / "logo.svg"))
    min_x, _, max_x, _ = traced.polygon.bounds
    assert max_x - min_x == pytest.approx(0.5, abs=0.01)


def test_webp_is_accepted(client):  # noqa: F811
    assert _post(client, _bytes(_house(400), "WEBP"), "photo.webp").status_code == 200


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_a_cut_off_file_is_refused_politely(client, fmt):  # noqa: F811
    noisy = Image.effect_noise((600, 600), 90)
    data = _bytes(noisy, fmt)
    r = _post(client, data[: len(data) // 2])
    assert r.status_code == 400
    assert "image" in r.json()["detail"].lower()


def test_an_empty_file_is_refused(client):  # noqa: F811
    assert _post(client, b"").status_code == 400


# ── Size ──────────────────────────────────────────────────────────────────────

def test_the_largest_picture_allowed_fits_in_the_job_memory(client):  # noqa: F811
    # 49 MP with an alpha channel: 200 MB decoded, and Pillow's own resize
    # needs a second copy. The test server caps jobs at 360 MB.
    big = Image.new("RGBA", (7000, 7000), "white")
    ImageDraw.Draw(big).ellipse([1000, 1000, 6000, 6000], fill="black")
    r = _post(client, _bytes(big))
    assert r.status_code == 200, r.text
    min_x, _, max_x, _ = shape(r.json()["trace"]["polygon"]).bounds
    assert max_x - min_x == pytest.approx(5 / 7, abs=0.005)


def test_a_job_over_the_limit_fails_alone(tmp_path, monkeypatch):
    """The person gets an answer they can act on, and the site carries on."""
    from fastapi.testclient import TestClient

    from tests.test_api import _load_app

    mod = _load_app(tmp_path, monkeypatch, JOB_MEMORY_MB="20")
    with TestClient(mod.app, raise_server_exceptions=False) as c:
        r = _post(c, _bytes(_house(1400)))
        # 4xx, not 5xx: the web app re-sends after a 5xx.
        assert r.status_code == 422, r.text
        assert "too large or detailed" in r.json()["detail"]
        assert c.get("/healthz").status_code == 200
        assert _post(c, _bytes(_house(200))).status_code == 200
        assert not list((tmp_path / "scratch").iterdir())


def test_a_deeply_nested_trace_is_refused(client):  # noqa: F811
    r = client.post("/stl/generate", files={"trace": ("t.json", "[" * 200_000, "application/json")})
    assert r.status_code == 400
    assert json.loads(r.text)["detail"].startswith("Invalid trace")
