"""Every control on the page must come back with the work.

Phones drop a background page and load it fresh later, so the page keeps the
last shape and its settings in the browser and puts them back. A control left
out of the kept list would quietly go back to its default: the person returns
to a cutter that is not the one they set up. Adding a control is when that is
easy to forget, so check the page's own controls against the list.
"""
from __future__ import annotations

import re
from pathlib import Path

INDEX_HTML = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
SOURCE = INDEX_HTML.read_text(encoding="utf-8")


def _ids_in(name: str) -> set[str]:
    match = re.search(rf"const {name} = \[(.*?)\];", SOURCE, re.S)
    assert match, f"{name} array not found in index.html"
    listed = set(re.findall(r"'([^']+)'", match.group(1)))
    for other in re.findall(r"\.\.\.(\w+)", match.group(1)):
        listed |= _ids_in(other)
    return listed


def _controls() -> set[str]:
    """Every input, select and textarea, apart from two kinds. A browser does not
    let a page fill in a file picker, so the file is kept itself. The number
    beside a slider comes back with the slider."""
    tags = re.findall(r"<(?:input|select|textarea)\b[^>]*>", SOURCE)
    return {re.search(r'id="(\w+)"', tag).group(1) for tag in tags if not re.search(r'type="file"|class="val"', tag)}


def test_every_control_is_kept():
    assert _controls() - _ids_in("KEPT_IDS") == set()


def test_only_real_controls_are_kept():
    assert _ids_in("KEPT_IDS") - _controls() == set()


def test_old_work_ages_out():
    match = re.search(r"const KEEP_MS = (\d+) \* 24 \* 60 \* 60 \* 1000;", SOURCE)
    assert match and 1 <= int(match.group(1)) <= 30
