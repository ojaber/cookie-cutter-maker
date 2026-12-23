"""The outline preview needs a size of its own, or Safari does not show it.

An outline is one unit across. Safari rounds the size of a picture down to
whole pixels, so one that is 1 by 0.8 units has no height and shows as a broken
image. Only square pictures worked. Chrome does not do this, so nothing but a
look at the page's source would notice the size going missing here.
"""
from __future__ import annotations

import re
from pathlib import Path

SOURCE = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(rf"\nfunction {name}\(.*?\n\}}\n", SOURCE, re.S)
    assert match, f"{name}() not found in index.html"
    return match.group(0)


def test_the_preview_picture_has_a_size():
    body = _function("outlineSvg")
    for side in ("width", "height"):
        assert f"setAttribute('{side}', 1000 * {side})" in body


def test_the_preview_is_never_the_bare_outline():
    assert "&& !preview) return entry.svg" in _function("outlineSvg").replace("))", ")")
    assert "outlineSvg(current, true)" in _function("showOutlinePreview")
