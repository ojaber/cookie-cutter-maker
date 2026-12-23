from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import shapely
from PIL import Image, ImageFilter
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from scipy import ndimage
from skimage import measure

logger = logging.getLogger(__name__)

from cutter_pipeline import SIMPLIFY
from cutter_pipeline.border import MAX_BORDER, add_border, holds, joining_border
from cutter_pipeline.image_extractor import ImageMode, SeparatePieces, extract_foreground_mask
from cutter_pipeline.lattice_extractor import LatticeDetectionError, extract_lattice_from_mask
from cutter_pipeline.lines import doubled_area, lines_inside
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
    # The border round the drawing, as a percentage of the cookie's longer side,
    # and the drawing itself as an SVG path when there is one.
    border: float = 0.0
    drawing: str = ""
    # What is drawn inside the outline, for a stamp to press into the cookie.
    lines: list[Polygon] = field(default_factory=list)


@dataclass
class SingleTrace:
    outline: Polygon
    svg_path: str
    border: float
    drawing: str
    warning: str
    unjoined: bool   # in parts that no sensible border joins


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


def write_outline_svg(
    outline: Polygon, width: float, height: float, svg_out_path: Path, margin: float = 0.0
) -> str:
    """Draw the outline the way round the cookie will be.

    A cutter prints standing on its rim and is turned over to cut, so a trace
    is held mirrored. Showing it like that looks like a mistake, so the drawing
    turns it back. ``width`` and ``height`` are the space the trace sits in, and
    ``margin`` is how much to show around that.
    """
    svg_path_d = _svg_from_coords(list(outline.exterior.coords))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="{0 - margin:.6g} {0 - margin:.6g} {width + 2 * margin:.6f} {height + 2 * margin:.6f}">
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


# Smaller than this share of the biggest shape is a speck, not something the
# person drew and would miss. A border still takes in smaller ones close by,
# like the dot of an i.
_MIN_SEPARATE_SHAPE = 0.01
_MIN_PART = 0.003
_MIN_HOLE = 0.0005
_MAX_PARTS, _MAX_HOLES = 300, 100


@dataclass
class Part:
    """One connected shape in the picture. ``share`` is its size next to the biggest."""
    contour: np.ndarray
    share: float
    holes: list[np.ndarray] = field(default_factory=list)


def sort_contours(contours: list[np.ndarray]) -> list[Part]:
    """The separate shapes in a picture, biggest first, each with its holes."""
    # find_contours runs one way round a shape and the other way round a hole.
    areas = [doubled_area(c) for c in contours]
    order = sorted(range(len(contours)), key=lambda i: -abs(areas[i]))
    biggest = areas[order[0]]
    parts = [Part(contours[order[0]], 1.0)]
    # Most shapes are nowhere near each other, which their boxes tell quickly.
    # A halftone picture has thousands of them.
    low, high = np.full((_MAX_PARTS, 2), np.inf), np.full((_MAX_PARTS, 2), -np.inf)
    low[0], high[0] = parts[0].contour.min(axis=0), parts[0].contour.max(axis=0)
    holes = 0
    for i in order[1:]:
        share = abs(areas[i] / biggest) if biggest else 0.0
        if share < _MIN_HOLE:
            break
        is_hole = areas[i] * biggest < 0
        # Contours never cross, so one point tells which side all of it is on.
        point = contours[i][:1]
        near = np.flatnonzero(((low <= point) & (point <= high)).all(axis=1))
        around = next((parts[k] for k in near if measure.points_in_poly(point, parts[k].contour)[0]), None)
        if around is None:
            if not is_hole and share >= _MIN_PART and len(parts) < _MAX_PARTS:
                low[len(parts)], high[len(parts)] = contours[i].min(axis=0), contours[i].max(axis=0)
                parts.append(Part(contours[i], share))
        # Something drawn inside a hole is part of the shape around it.
        elif is_hole and holes < _MAX_HOLES and not any(
            measure.points_in_poly(point, h)[0] for h in around.holes
        ):
            around.holes.append(contours[i])
            holes += 1
    return parts


def count_separate(parts: list[Part]) -> int:
    """How many of them are more than a speck."""
    return sum(p.share >= _MIN_SEPARATE_SHAPE for p in parts)


def separate_shapes_warning(count: int) -> str:
    return f"Only the biggest of {count if count < 100 else 'many'} shapes is used." if count > 1 else ""


def with_holes(outline: Polygon, holes: list[Polygon]) -> Polygon:
    """``outline`` with every hole that lies clear of its edge and of the others."""
    kept: list[Polygon] = []
    for hole in holes:
        if outline.contains_properly(hole) and all(hole.disjoint(k) for k in kept):
            kept.append(hole)
    return Polygon(outline.exterior, [k.exterior for k in kept])


# The drawing is only there to look at.
_MAX_DRAWN = 300
_DRAWN_DETAIL = 0.0007


def _drawing_path(contours: list[np.ndarray], w: int, h: int, outline: Polygon) -> str:
    """The drawing itself as an SVG path, to show inside its border."""
    norm = float(max(w, h))
    sizes = [abs(doubled_area(c)) for c in contours]
    order = sorted(range(len(contours)), key=lambda i: -sizes[i])[:_MAX_DRAWN]
    cookie = Polygon(outline.exterior)
    shapely.prepare(cookie)
    path = []
    for i in order:
        if sizes[i] < _MIN_HOLE * sizes[order[0]]:
            break
        points = np.column_stack([w - contours[i][:, 1], h - contours[i][:, 0]]) / norm
        if cookie.contains(Point(points[0])):
            line = LineString(points).simplify(_DRAWN_DETAIL)
            path.append("M" + "L".join(f"{x:.4f},{y:.4f}" for x, y in line.coords) + "Z")
    return "".join(path)


def _trace_single(
    contours: list[np.ndarray],
    w: int,
    h: int,
    simplify_epsilon: float,
    svg_out_path: Path,
    stairs: float = _STAIRS,
    border: float | None = None,
) -> SingleTrace:
    """Trace the drawing, with ``border`` round it. None means whatever joins
    the parts of the drawing, which is nothing if it is in one part."""
    found = sort_contours(contours)
    separate = count_separate(found)
    if separate < 2 and not border:
        found = found[:1]

    def polygon(contour: np.ndarray) -> Polygon | None:
        try:
            return _contour_to_polygon(contour, w, h, simplify_epsilon, stairs)
        except ValueError:
            return None   # too small to survive simplifying

    parts = []
    for part in found:
        outer = polygon(part.contour)
        if outer is not None:
            parts.append(with_holes(outer, [p for p in map(polygon, part.holes) if p is not None]))
    if not parts:
        raise ValueError("No shape found. Try a picture with more contrast.")

    wanted = parts[:separate]
    if border is None:
        border = joining_border(parts, len(wanted)) if len(wanted) > 1 else 0.0
    unjoined = border is None
    norm = float(max(w, h))
    outline, drawing, inside = parts[0], "", parts[:1]
    if border:
        outline, inside = add_border(parts, border)
        outline = outline.simplify(simplify_epsilon, preserve_topology=True)
        outline = Polygon(outline.exterior, [r for r in outline.interiors if Polygon(r).area > _MIN_HOLE * outline.area])
        drawing = _drawing_path(contours, w, h, outline)

    # A border can reach past the edge of the picture, so show more round it.
    x0, y0, x1, y1 = outline.bounds
    width, height = w / norm, h / norm
    margin = max(0.0, -x0, -y0, x1 - width, y1 - height) if border else 0.0
    svg_path_d = write_outline_svg(outline, width, height, svg_out_path, margin)

    warning = ""
    if not holds(inside, wanted):
        warning = separate_shapes_warning(separate) if len(inside) < 2 else "Some shapes are left out."
        if holds(add_border(parts, MAX_BORDER)[1], wanted):
            warning += " Raise Border to join them."
    return SingleTrace(outline, svg_path_d, border or 0.0, drawing, warning, unjoined)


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
    border: float | None = None,
) -> TraceResult:
    if border is not None and not 0 <= border <= MAX_BORDER:
        raise ValueError(f"Border has to be from 0 to {MAX_BORDER:g}.")
    img, trace_scale = _load_for_tracing(png_path)
    trimmed = trim_dark_bars(img)
    if trimmed is not None:
        img = trimmed
    if smooth_radius > 0:
        # Radius is in pixels, so it has to shrink with the image to keep the
        # same visual effect.
        img = img.filter(ImageFilter.GaussianBlur(radius=smooth_radius * trace_scale))

    def foreground(mode):
        return extract_foreground_mask(img, mode=mode, threshold=threshold, delta_e_threshold=delta_e_threshold)

    not_dashes = None
    try:
        binary, detected_mode, warning = foreground(extraction_mode)
    except SeparatePieces as exc:
        if extraction_mode != "auto":
            raise
        not_dashes = exc   # it may be a word, which a border can join
        binary, detected_mode, warning = foreground("binary")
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

    # A photo falls into scraps rather than parts, so those are never joined unasked.
    if border is None and detected_mode == "complex":
        border = 0.0
    single = _trace_single(contours, w, h, simplify_epsilon, svg_path, stairs, border)
    if single.unjoined and not_dashes:
        raise not_dashes
    warning = f"{warning} {single.warning}".strip()

    def polygon(contour: np.ndarray) -> Polygon | None:
        try:
            return _contour_to_polygon(contour, w, h, simplify_epsilon, _GREY_STAIRS)
        except ValueError:
            return None

    # A photo has shading everywhere, and none of it is a line.
    lines = [] if detected_mode == "complex" else lines_inside(np.asarray(img.convert("L")), single.outline, polygon)
    return TraceResult(
        polygon=single.outline,
        lattice=None,
        topology="single",
        topology_requested=topology,
        topology_detected=detected,
        contour_count=len(contours),
        cols=None,
        rows=None,
        grid_hint=hint,
        svg_path=single.svg_path,
        svg_file=str(svg_path),
        extraction_mode=detected_mode,
        extraction_warning=warning,
        border=single.border,
        drawing=single.drawing,
        lines=lines,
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
    border: float | None = None,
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
        border=border,
    )
