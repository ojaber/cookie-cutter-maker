from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter
from shapely.geometry import LineString, MultiPolygon, Polygon
from scipy import ndimage
from skimage import measure

logger = logging.getLogger(__name__)

from cutter_pipeline import SIMPLIFY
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


# How far smoothing may move a line, in pixels. An edge traced from its grey
# pixels has hardly any stairs, so it needs less room than a black and white one.
_STAIRS = 0.7
_GREY_STAIRS = 0.3


def smooth_contour(contour: np.ndarray, limit: float = _STAIRS) -> np.ndarray:
    """Take the pixel stairs out of a traced contour.

    A contour runs along pixel edges, so a slanted line comes out as stairs,
    and those would show in the wall. Averaging along the line removes them,
    and the flatter the line, the longer the stretch that takes. A stretch is
    only used where it moves the line by less than ``limit``, which keeps
    points, corners and small curves where they are.
    """
    if len(contour) < 8 or not np.array_equal(contour[0], contour[-1]):
        return contour   # cut off by the edge of the picture

    def averaged(values: np.ndarray, reach: float) -> np.ndarray:
        return ndimage.gaussian_filter1d(values, reach, axis=0, mode="wrap")

    smooth = ring = contour[:-1]
    for reach in (1.5, 4.0, 10.0):
        flatter = averaged(ring, reach)
        moved = np.linalg.norm(flatter - smooth, axis=1)
        use = averaged(np.clip(2 * (1 - moved / limit), 0.0, 1.0), max(reach / 2, 0.8))
        smooth = smooth + (flatter - smooth) * use[:, None]
    return np.vstack([smooth, smooth[:1]])


def _contour_to_polygon(
    contour: np.ndarray,
    w: int,
    h: int,
    simplify_epsilon: float,
    stairs: float = _STAIRS,
) -> Polygon:
    pts = smooth_contour(np.array(contour), stairs)
    y = h - pts[:, 0]
    x = w - pts[:, 1]
    norm = float(max(w, h))
    pts_xy = np.column_stack([x / norm, y / norm])
    line = LineString(pts_xy)
    simple = line.simplify(simplify_epsilon, preserve_topology=True)
    coords = list(simple.coords)
    poly = Polygon(coords).buffer(0)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.is_empty or not poly.is_valid:
        raise ValueError("Tracing produced invalid polygon.")
    return poly


def write_outline_svg(outline: Polygon, width: float, height: float, svg_out_path: Path) -> str:
    """Draw the outline the way round the cookie will be.

    A cutter prints standing on its rim and is turned over to cut, so a trace
    is held mirrored. Showing it like that looks like a mistake, so the drawing
    turns it back. ``width`` and ``height`` are the space the trace sits in.
    """
    svg_path_d = _svg_from_coords(list(outline.exterior.coords))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.6f} {height:.6f}">
  <g transform="translate({width:.6f},{height:.6f}) scale(-1,-1)">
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
        # The way round the cookie will be, like write_outline_svg.
        nx = col / norm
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
    width, height = w / norm, h / norm
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {1 - height:.6f} {width:.6f} {height:.6f}">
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


# Smaller than this share of the main shape is a speck, not something the
# person drew and would miss.
_MIN_SEPARATE_SHAPE = 0.02
_MIN_HOLE = 0.0005
_MAX_HOLES = 100


def _doubled_signed_area(contour: np.ndarray) -> float:
    rows, cols = contour[:, 0], contour[:, 1]
    return float(np.dot(rows, np.roll(cols, -1)) - np.dot(cols, np.roll(rows, -1)))


def sort_contours(contours: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], int]:
    """Pick out the shape to cut: the biggest outline, the holes in it, and how
    many other shapes stand apart from it."""
    # find_contours runs one way round a shape and the other way round a hole.
    areas = [_doubled_signed_area(c) for c in contours]
    order = sorted(range(len(contours)), key=lambda i: -abs(areas[i]))
    main = order[0]
    holes: list[np.ndarray] = []
    others: list[np.ndarray] = []
    for i in order[1:]:
        share = abs(areas[i] / areas[main]) if areas[main] else 0.0
        is_hole = areas[i] * areas[main] < 0
        if share < _MIN_HOLE:
            break
        # Contours never cross, so one point tells which side all of it is on.
        point = contours[i][:1]
        inside = measure.points_in_poly(point, contours[main])[0]
        found = holes if inside else others
        if is_hole != inside or len(found) >= _MAX_HOLES or (not inside and share < _MIN_SEPARATE_SHAPE):
            continue
        # Something drawn inside a hole, or inside another shape, is part of it.
        if not any(measure.points_in_poly(point, c)[0] for c in found):
            found.append(contours[i])
    return contours[main], holes, len(others)


def separate_shapes_warning(others: int) -> str:
    if not others:
        return ""
    count = others + 1 if others < 10 else "Many"
    return f"{count} separate shapes found. Only the biggest is used."


def with_holes(outline: Polygon, holes: list[Polygon]) -> Polygon:
    """``outline`` with every hole that lies clear of its edge and of the others."""
    kept: list[Polygon] = []
    for hole in holes:
        if outline.contains_properly(hole) and all(hole.disjoint(k) for k in kept):
            kept.append(hole)
    return Polygon(outline.exterior, [k.exterior for k in kept])


def _trace_single(
    contours: list[np.ndarray],
    w: int,
    h: int,
    simplify_epsilon: float,
    svg_out_path: Path,
    stairs: float = _STAIRS,
) -> tuple[Polygon, str, int]:
    contour, hole_contours, others = sort_contours(contours)
    outline = _contour_to_polygon(contour, w, h, simplify_epsilon, stairs)
    holes = []
    for hole in hole_contours:
        try:
            holes.append(_contour_to_polygon(hole, w, h, simplify_epsilon, stairs))
        except ValueError:
            continue   # too small to survive simplifying
    norm = float(max(w, h))
    svg_path_d = write_outline_svg(outline, w / norm, h / norm, svg_out_path)
    return with_holes(outline, holes), svg_path_d, others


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
            "That image could not be read. Save it again, or take a screenshot of it."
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
    simplify_epsilon: float = SIMPLIFY,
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
        warning = f"Dark bars around the picture were left out. {warning}".strip()

    w, h = img.size
    if detected_mode == "binary":
        # The grey pixels along an edge tell where in the pixel it runs.
        contours = measure.find_contours(threshold - 0.5 - np.asarray(img.convert("L"), dtype=np.float32), 0.0)
        stairs = _GREY_STAIRS
    else:
        contours = measure.find_contours(binary.astype(float), 0.5)
        stairs = _STAIRS
    if not contours:
        raise ValueError("No shape found. Try a picture with more contrast.")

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

    poly, svg_path_d, others = _trace_single(contours, w, h, simplify_epsilon, svg_path, stairs)
    warning = f"{warning} {separate_shapes_warning(others)}".strip()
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
    simplify_epsilon: float = SIMPLIFY,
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
