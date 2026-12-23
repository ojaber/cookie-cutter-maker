"""The pipeline as a handful of self-contained jobs.

The web server runs these in a separate process (see ``app/worker.py``), so
they take and return only plain values: file paths, numbers and dicts. That
keeps numpy, scikit-image and shapely out of the server process entirely.

Bad input raises ValueError, which the server reports as a 400.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import trimesh
from PIL import Image

from cutter_pipeline.grid_spec import build_grid_trace, grid_size_mm
from cutter_pipeline.stl_dispatch import generate_stamp_from_trace, generate_stl_from_trace
from cutter_pipeline.stl_extractor import extract_outline_from_stl
from cutter_pipeline.trace_meta import (
    trace_result_from_dict,
    trace_result_from_payload,
    trace_result_to_dict,
)
from cutter_pipeline.trace_outline import TraceResult, trace_png_to_polygon

logger = logging.getLogger(__name__)

# Pillow refuses images over twice this. The default allows ~180 MP, which
# decodes to 700 MB; 50 MP still covers a full-resolution phone photo.
Image.MAX_IMAGE_PIXELS = 25_000_000


def _topology_fields(traced: TraceResult) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "topology": traced.topology,
        "topology_requested": traced.topology_requested,
        "topology_detected": traced.topology_detected,
        "contour_count": traced.contour_count,
        "cols": traced.cols,
        "rows": traced.rows,
    }
    if traced.grid_hint:
        fields["grid_hint"] = traced.grid_hint
    if traced.grid_spec:
        grid_w, grid_h = grid_size_mm(traced.grid_spec)
        fields["grid_spec"] = traced.grid_spec
        fields["grid_width_mm"] = grid_w
        fields["grid_height_mm"] = grid_h
    return fields


def _trace_response(traced: TraceResult, svg_path: str) -> dict[str, Any]:
    """What a trace endpoint returns: the outline itself (posted back to
    /stl/generate), its SVG preview inline, and the topology summary."""
    svg = Path(svg_path)
    result: dict[str, Any] = {
        "trace": trace_result_to_dict(traced),
        "svg": svg.read_text(encoding="utf-8") if svg.is_file() else "",
        "extraction_mode": traced.extraction_mode,
        "border": traced.border,
        **_topology_fields(traced),
    }
    if traced.drawing:
        result["drawing"] = traced.drawing
    if traced.extraction_warning:
        result["warning"] = traced.extraction_warning
    return result


def _check_image(path: str) -> None:
    """Confirm the upload is a picture of a sane size before decoding it."""
    try:
        with Image.open(path) as img:
            w, h = img.size
            fmt = img.format
            img.verify()
    except Image.DecompressionBombError:
        limit_mp = Image.MAX_IMAGE_PIXELS * 2 // 1_000_000
        raise ValueError(
            f"That image has too many pixels (over {limit_mp} megapixels). "
            "Try a smaller one."
        ) from None
    except MemoryError:
        raise
    except Exception:
        raise ValueError("That file is not a valid image.") from None
    logger.info("Image upload — %s %dx%d, %.1fKB", fmt, w, h, os.path.getsize(path) / 1024)


def trace_image(image_path: str, svg_path: str, settings: dict[str, Any]) -> dict[str, Any]:
    _check_image(image_path)
    return _trace_response(trace_png_to_polygon(image_path, svg_path, **settings), svg_path)


def _stl_size_mm(stl_path: str) -> tuple[float, float]:
    mesh = trimesh.load(stl_path, force="mesh")
    return tuple((mesh.vertices[:, :2].max(axis=0) - mesh.vertices[:, :2].min(axis=0)).tolist())


def trace_model(stl_path: str, svg_path: str, settings: dict[str, Any]) -> dict[str, Any]:
    logger.info("STL upload — %.1fKB", os.path.getsize(stl_path) / 1024)
    try:
        width, height = _stl_size_mm(stl_path)
    except MemoryError:
        raise
    except Exception:
        raise ValueError("That file is not a valid STL.") from None
    traced = extract_outline_from_stl(stl_path, svg_path, **settings)
    if traced.polygon is not None:
        # The traced part can be smaller than the model, like the cookie inside
        # a cutter. A trace is held with the model's longer side as 1.
        longest = max(width, height)
        x0, y0, x1, y1 = traced.polygon.bounds
        width, height = (x1 - x0) * longest, (y1 - y0) * longest
    return {**_trace_response(traced, svg_path), "source_width_mm": width, "source_height_mm": height}


def trace_grid(cols: int, rows: int, cell_w_mm: float, cell_h_mm: float, svg_path: str) -> dict[str, Any]:
    logger.info("Grid Builder — %dx%d cells of %.1fx%.1f mm", cols, rows, cell_w_mm, cell_h_mm or cell_w_mm)
    traced = build_grid_trace(cols, rows, cell_w_mm, cell_h_mm if cell_h_mm > 0 else None, svg_path)
    return _trace_response(traced, svg_path)


def _build(traced: TraceResult, stl_path: str, width_mm: float, settings: dict[str, Any]) -> dict[str, Any]:
    # Grid Builder traces carry exact millimetre geometry — ignore the generic
    # width so the requested cell sizes are honoured precisely.
    if traced.grid_spec:
        width_mm = grid_size_mm(traced.grid_spec)[0]
    meta = generate_stl_from_trace(traced, stl_path, target_width_mm=width_mm, **settings)
    info: dict[str, Any] = {"extraction_mode": traced.extraction_mode, **_topology_fields(traced)}
    for key in ("height_mm", "footprint_w_mm", "footprint_h_mm", "holes_kept", "holes_left_out"):
        if meta.get(key) is not None:
            info[key] = meta[key]
    if traced.extraction_warning:
        info["warning"] = traced.extraction_warning
    return info


def build_cutter(trace: dict[str, Any], stl_path: str, width_mm: float, settings: dict[str, Any]) -> dict[str, Any]:
    """Write the STL for a trace this server just made; returns its summary."""
    return _build(trace_result_from_dict(trace), stl_path, width_mm, settings)


def build_stamp(trace: dict[str, Any], stl_path: str, width_mm: float, settings: dict[str, Any]) -> dict[str, Any]:
    """The same for the stamp that goes with the cutter."""
    return generate_stamp_from_trace(trace_result_from_dict(trace), stl_path, target_width_mm=width_mm, **settings)


def _posted_trace(raw: bytes) -> TraceResult:
    """A trace that came from a client, which is checked before use."""
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Invalid trace: not JSON.") from None
    return trace_result_from_payload(payload)


def build_cutter_from_upload(raw: bytes, stl_path: str, width_mm: float, settings: dict[str, Any]) -> dict[str, Any]:
    return _build(_posted_trace(raw), stl_path, width_mm, settings)


def build_stamp_from_upload(raw: bytes, stl_path: str, width_mm: float, settings: dict[str, Any]) -> dict[str, Any]:
    return generate_stamp_from_trace(_posted_trace(raw), stl_path, target_width_mm=width_mm, **settings)
