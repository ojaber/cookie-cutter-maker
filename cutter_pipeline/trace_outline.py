from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter
from shapely.geometry import LineString, Polygon
from skimage import measure

logger = logging.getLogger(__name__)

from cutter_pipeline.image_extractor import ImageMode, extract_foreground_mask
from cutter_pipeline.lattice_extractor import LatticeDetectionError, extract_lattice_from_mask
from cutter_pipeline.topology import Topology, TopologyMode, classify_topology, grid_hint, resolve_topology

TopologyParam = Literal["auto", "single", "lattice"]

# ImageMode covers image-derived extraction; traces can also come from an STL
# projection ("stl") or a manually specified grid ("grid").
ExtractionMode = ImageMode | Literal["stl", "grid"]


@dataclass
class TraceResult:
    polygon: Polygon | None
    lattice: "LatticeGeometry | None"
    topology: Topology
    topology_requested: TopologyParam
    topology_detected: Topology | None
    contour_count: int
    cols: int | None
    rows: int | None
    grid_hint: str | None
    svg_path: str
    svg_file: str
    extraction_mode: ExtractionMode = "binary"
    extraction_warning: str = ""
    # Set for Grid Builder jobs: {"cols", "rows", "cell_w_mm", "cell_h_mm"}.
    # When present the lattice line positions are exact millimetres and the
    # cutter must not be rescaled by target_width_mm.
    grid_spec: dict | None = None


def _svg_from_coords(coords: list[tuple[float, float]]) -> str:
    d = f"M {coords[0][0]:.6f},{coords[0][1]:.6f} "
    for x, y in coords[1:]:
        d += f"L {x:.6f},{y:.6f} "
    d += "Z"
    return d


def _contour_to_polygon(
    contour: np.ndarray,
    w: int,
    h: int,
    simplify_epsilon: float,
) -> Polygon:
    pts = np.array(contour)
    y = h - pts[:, 0]
    x = w - pts[:, 1]
    norm = float(max(w, h))
    pts_xy = np.column_stack([x / norm, y / norm])
    line = LineString(pts_xy)
    simple = line.simplify(simplify_epsilon, preserve_topology=True)
    coords = list(simple.coords)
    poly = Polygon(coords).buffer(0)
    if poly.is_empty or not poly.is_valid:
        raise ValueError("Tracing produced invalid polygon.")
    return poly


def _write_single_svg(coords: list[tuple[float, float]], svg_out_path: Path) -> str:
    svg_path_d = _svg_from_coords(coords)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1">
  <g transform="translate(0,1) scale(1,-1)">
    <path d="{svg_path_d}" fill="black"/>
  </g>
</svg>
'''
    svg_out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_out_path.write_text(svg, encoding="utf-8")
    return svg_path_d


def _write_lattice_svg(lattice, w: float, h: float, svg_out_path: Path) -> str:
    norm = float(max(w, h))

    def norm_pt(col: float, row: float) -> tuple[float, float]:
        # Match single-shape mirror/orientation conventions (col = image x, row = image y).
        nx = (w - col) / norm
        ny = (h - row) / norm
        return nx, ny

    min_x, min_y, max_x, max_y = lattice.bounds
    x0, y0 = norm_pt(min_x, min_y)
    x1, y1 = norm_pt(max_x, min_y)
    x2, y2 = norm_pt(max_x, max_y)
    x3, y3 = norm_pt(min_x, max_y)

    lines: list[str] = []
    for col in lattice.x_lines:
        ax, ay = norm_pt(col, lattice.y_lines[0])
        bx, by = norm_pt(col, lattice.y_lines[-1])
        lines.append(
            f'<line x1="{ax:.6f}" y1="{ay:.6f}" x2="{bx:.6f}" y2="{by:.6f}" '
            f'stroke="#1f6feb" stroke-width="0.004"/>'
        )
    for row in lattice.y_lines:
        ax, ay = norm_pt(lattice.x_lines[0], row)
        bx, by = norm_pt(lattice.x_lines[-1], row)
        lines.append(
            f'<line x1="{ax:.6f}" y1="{ay:.6f}" x2="{bx:.6f}" y2="{by:.6f}" '
            f'stroke="#7ee787" stroke-width="0.004"/>'
        )

    frame = (
        f'<polygon points="{x0:.6f},{y0:.6f} {x1:.6f},{y1:.6f} {x2:.6f},{y2:.6f} {x3:.6f},{y3:.6f}" '
        f'fill="none" stroke="#e6edf3" stroke-width="0.005"/>'
    )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1">
  <rect width="1" height="1" fill="white"/>
  <g transform="translate(0,1) scale(1,-1)">
    {frame}
    {chr(10).join(lines)}
  </g>
</svg>
'''
    svg_out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_out_path.write_text(svg, encoding="utf-8")
    return f"lattice:{lattice.cols}x{lattice.rows}"


def _trace_single(
    binary: np.ndarray,
    w: int,
    h: int,
    simplify_epsilon: float,
    svg_out_path: Path,
) -> tuple[Polygon, str]:
    contours = measure.find_contours(binary.astype(float), 0.5)
    if not contours:
        raise ValueError("No contours found. Try adjusting threshold or extraction mode.")
    contour = max(contours, key=lambda c: c.shape[0])
    poly = _contour_to_polygon(contour, w, h, simplify_epsilon)
    coords = list(poly.exterior.coords)
    svg_path_d = _write_single_svg(coords, svg_out_path)
    return poly, svg_path_d


# Tracing normalises coordinates to 0..1 and simplifies in that space, so
# resolution beyond a couple of megapixels does not change the traced outline —
# but it multiplies peak memory. The extractor converts to LAB float64 at
# 24 bytes per pixel, so a 12 MP phone photo peaks near 1 GB and OOM-kills a
# small instance. Cap the working size instead. Set MAX_TRACE_PIXELS=0 to
# disable (e.g. offline runs on a big machine).
MAX_TRACE_PIXELS = int(os.environ.get("MAX_TRACE_PIXELS", "").strip() or 2_000_000)


def _flatten_and_reduce(img: Image.Image, factor: int = 1) -> Image.Image:
    """Put ``img`` on a white background and box-shrink it by ``factor``.

    Works in horizontal strips. Pillow's own resize first copies the whole
    bitmap whenever there is an alpha channel, so a 49 MP RGBA picture needed
    another 200 MB on top of the 200 MB it already occupied.
    """
    w, h = img.size
    out = Image.new("RGB", (-(-w // factor), -(-h // factor)), "white")
    step = factor * max(1, 256 // factor)
    has_alpha = img.has_transparency_data
    for top in range(0, h, step):
        strip = img.crop((0, top, w, min(h, top + step)))
        if has_alpha:
            strip = strip.convert("RGBA")
            backdrop = Image.new("RGBA", strip.size, "white")
            backdrop.alpha_composite(strip)
            strip = backdrop
        strip = strip.convert("RGB")
        if factor > 1:
            strip = strip.reduce(factor)
        out.paste(strip, (0, top // factor))
    return out


def fit_for_tracing(img: Image.Image) -> tuple[Image.Image, float]:
    """Downscale an image to at most MAX_TRACE_PIXELS, on a white background.

    Returns the image to trace and the linear scale factor applied (1.0 when
    not resized) so pixel-denominated settings can be adjusted to match.

    Transparency is flattened because dropping it (what a plain RGB convert
    does) reveals whatever colour the hidden pixels hold. That is usually
    black, which turned a black logo on a clear background into a solid block.
    """
    w, h = img.size
    pixels = w * h
    if MAX_TRACE_PIXELS <= 0 or pixels <= MAX_TRACE_PIXELS:
        return (_flatten_and_reduce(img) if img.has_transparency_data else img), 1.0
    scale = (MAX_TRACE_PIXELS / pixels) ** 0.5
    # Floor rather than round: rounding up can land just over the cap, and the
    # promise here is "at most MAX_TRACE_PIXELS".
    target = (max(1, int(w * scale)), max(1, int(h * scale)))
    # JPEGs can be decoded straight to a smaller size, so the full-resolution
    # bitmap never needs to exist in the first place.
    try:
        img.draft("RGB", target)
    except Exception:
        pass
    # Shrink by a whole factor first, then resample the small remainder.
    factor = max(1, min(img.width // target[0], img.height // target[1]))
    resized = _flatten_and_reduce(img, factor).resize(target, Image.LANCZOS)
    logger.info(
        "Tracing at %dx%d instead of %dx%d (%.1f MP -> %.1f MP) to bound memory.",
        target[0], target[1], w, h, pixels / 1e6, (target[0] * target[1]) / 1e6,
    )
    return resized, scale


def _load_for_tracing(png_path: str) -> tuple[Image.Image, float]:
    """Open and size an upload, turning decode failures into a ValueError."""
    try:
        with Image.open(png_path) as src:
            img, scale = fit_for_tracing(src)
            img.load()
    except (OSError, SyntaxError, EOFError) as exc:
        raise ValueError(
            "That image could not be read. It may be damaged or only partly "
            "downloaded. Try saving it again, or take a screenshot of it."
        ) from exc
    return img, scale


# Luminance limits for telling the dark bars around a picture from its paper.
_BAR_MAX, _PAPER_MIN = 70, 185


def _panel_rows(gray: np.ndarray) -> tuple[int, int] | None:
    """Rows of the light panel between two dark bars, or None.

    Deliberately strict, because a design can have dark bands of its own: both
    bars must reach both sides, the panel must fill the space between them, and
    the rows next to each bar must be blank paper. A letter "I" that fills the
    page has the first two but not the last, since its stem meets both bars.
    """
    h, w = gray.shape
    edge = max(2, w // 100)
    sides = np.hstack([gray[:, :edge], gray[:, -edge:]])
    dark, light = sides.max(axis=1) < _BAR_MAX, sides.min(axis=1) > _PAPER_MIN
    rows = np.flatnonzero(light)
    if rows.size < 0.2 * h:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    min_bar = 0.04 * h
    if top < min_bar or h - bottom < min_bar or not light[top:bottom].mean() > 0.98:
        return None
    if min(dark[:top].mean(), dark[bottom:].mean()) < 0.98:
        return None
    # Step inside the seam, which resampling can leave a few rows of grey on.
    inset = max(1, h // 200)
    top, bottom = top + inset, bottom - inset
    if bottom - top < 16:
        return None
    if min((gray[top] > _PAPER_MIN).mean(), (gray[bottom - 1] > _PAPER_MIN).mean()) < 0.99:
        return None
    if not (gray[top:bottom] < 128).any():
        return None
    return top, bottom


def trim_dark_bars(img: Image.Image) -> Image.Image | None:
    """Crop a screenshot of a picture down to the picture.

    A photo viewer shows a square picture between two black bars. Left in, the
    bars are the largest dark shapes in the image and get traced instead of the
    drawing. Returns None when there is nothing to trim.
    """
    trimmed = None
    for vertical in (True, False):
        gray = np.asarray((trimmed or img).convert("L"))
        span = _panel_rows(gray if vertical else gray.T)
        if span is not None:
            w, h = (trimmed or img).size
            box = (0, span[0], w, span[1]) if vertical else (span[0], 0, span[1], h)
            trimmed = (trimmed or img).crop(box)
    if trimmed is not None:
        logger.info("Trimmed dark bars: %dx%d -> %dx%d.", *img.size, *trimmed.size)
    return trimmed


def trace_png(
    png_path: str,
    svg_out_path: str,
    threshold: int = 200,
    simplify_epsilon: float = 0.0008,
    smooth_radius: float = 0.0,
    extraction_mode: Literal["auto", "binary", "dashed", "simple_bg", "complex"] = "auto",
    delta_e_threshold: float = 28.0,
    topology: TopologyParam = "auto",
) -> TraceResult:
    img, trace_scale = _load_for_tracing(png_path)
    trimmed = trim_dark_bars(img)
    if trimmed is not None:
        img = trimmed
    if smooth_radius > 0:
        # Radius is in pixels, so it has to shrink with the image to keep the
        # same visual effect.
        img = img.filter(ImageFilter.GaussianBlur(radius=smooth_radius * trace_scale))

    binary, detected_mode, warning = extract_foreground_mask(
        img,
        mode=extraction_mode,
        threshold=threshold,
        delta_e_threshold=delta_e_threshold,
    )
    if trimmed is not None:
        warning = f"Ignored the dark bars around your picture. {warning}".strip()

    w, h = img.size
    contours = measure.find_contours(binary.astype(float), 0.5)
    if not contours:
        raise ValueError("No contours found. Try adjusting threshold or extraction mode.")

    detected: Topology | None = classify_topology(binary) if topology == "auto" else None
    resolved = resolve_topology(topology, binary)
    hint = grid_hint(binary, resolved) if topology == "auto" else None
    svg_path = Path(svg_out_path)

    if resolved == "lattice":
        try:
            lattice = extract_lattice_from_mask(binary)
        except LatticeDetectionError as exc:
            if topology == "lattice":
                raise ValueError(str(exc)) from exc
            resolved = "single"
        else:
            svg_path_d = _write_lattice_svg(lattice, w, h, svg_path)
            return TraceResult(
                polygon=None,
                lattice=lattice,
                topology="lattice",
                topology_requested=topology,
                topology_detected=detected,
                contour_count=len(contours),
                cols=lattice.cols,
                rows=lattice.rows,
                grid_hint=hint,
                svg_path=svg_path_d,
                svg_file=str(svg_path),
                extraction_mode=detected_mode,
                extraction_warning=warning,
            )

    poly, svg_path_d = _trace_single(binary, w, h, simplify_epsilon, svg_path)
    return TraceResult(
        polygon=poly,
        lattice=None,
        topology="single",
        topology_requested=topology,
        topology_detected=detected,
        contour_count=len(contours),
        cols=None,
        rows=None,
        grid_hint=hint,
        svg_path=svg_path_d,
        svg_file=str(svg_path),
        extraction_mode=detected_mode,
        extraction_warning=warning,
    )


def trace_png_to_polygon(
    png_path: str,
    svg_out_path: str,
    threshold: int = 200,
    simplify_epsilon: float = 0.0008,
    smooth_radius: float = 0.0,
    extraction_mode: Literal["auto", "binary", "dashed", "simple_bg", "complex"] = "auto",
    delta_e_threshold: float = 28.0,
    topology: TopologyParam = "auto",
) -> TraceResult:
    """Backward-compatible entry point; returns full TraceResult."""
    return trace_png(
        png_path,
        svg_out_path,
        threshold=threshold,
        simplify_epsilon=simplify_epsilon,
        smooth_radius=smooth_radius,
        extraction_mode=extraction_mode,
        delta_e_threshold=delta_e_threshold,
        topology=topology,
    )
