"""Every text style on the page needs its font, and its font a licence.

A missing file would not fail loudly: the browser would quietly write the words
in an ordinary font instead of the calligraphy that was picked.
"""
from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
FONTS = STATIC / "fonts"
SOURCE = (STATIC / "lettering.js").read_text(encoding="utf-8")


def _styles(name: str) -> list[str]:
    match = re.search(rf"const {name} = \[(.*?)\];", SOURCE, re.S)
    assert match, f"{name} not found in lettering.js"
    return re.findall(r"style\('([\w-]+)'", match.group(1))


def _files() -> set[str]:
    arabic = _styles("ARABIC")
    return {f"{s}.woff2" for s in _styles("LATIN") + arabic} | {f"{s}-arabic.woff2" for s in arabic}


def test_both_alphabets_have_styles():
    assert len(_styles("LATIN")) >= 4 and len(_styles("ARABIC")) >= 4


def test_every_style_has_its_font_and_no_font_is_left_over():
    assert {f.name for f in FONTS.glob("*.woff2")} == _files()
    assert all((FONTS / f).read_bytes()[:4] == b"wOF2" for f in _files())


def test_every_font_is_listed_with_its_licence():
    listed, licence = (FONTS / "README.md").read_text(), (FONTS / "OFL.txt").read_text()
    assert all(f"`{f}`" in listed for f in _files())
    assert all(re.search(rf"^{s}\nCopyright", licence, re.M) for s in _styles("LATIN") + _styles("ARABIC"))
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence
