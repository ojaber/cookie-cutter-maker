"""Finds the lines inside a drawing, like an eye or a door.

The outline of a cookie leaves them out, so a stamp presses them in.
"""

from __future__ import annotations

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from skimage import measure

from cutter_pipeline.tapered_solid import polygons

# Lengths here are shares of the picture's longer side, as in the trace.

# Two tones closer than this are one tone with some shading.
_MIN_CONTRAST = 60
_MAX_LINES = 400
# Smaller than this is a speck: about a millimetre across on a cookie.
_SPECK = 0.01
_DETAIL = 0.0004
# Less than a trace may carry (see trace_meta.py). The biggest lines are kept.
_MAX_POINTS, _MAX_RINGS = 45_000, 450


def _split_tones(values: np.ndarray) -> float | None:
    """The brightness that best parts dark from light (Otsu's method), or None
    if there is only one tone."""
    counts = np.bincount(values, minlength=256).astype(float)
    levels = np.arange(256)
    dark = np.cumsum(counts)[:-1]
    light = counts.sum() - dark
    use = (dark > 0) & (light > 0)
    if not use.any():
        return None
    total = np.cumsum(counts * levels)
    dark_mean = total[:-1][use] / dark[use]
    light_mean = (total[-1] - total[:-1][use]) / light[use]
    best = int(np.argmax(dark[use] * light[use] * (light_mean - dark_mean) ** 2))
    if light_mean[best] - dark_mean[best] < _MIN_CONTRAST:
        return None
    # In a clean drawing every level between the two tones parts them as well.
    # Halfway is where the edge of a line runs.
    return float(dark_mean[best] + light_mean[best]) / 2


def _dark_shapes(gray: np.ndarray, inside: np.ndarray, level: float, to_polygon) -> list[Polygon]:
    """Everything darker than ``level`` inside the cookie, with its holes."""
    field = np.where(inside, level - gray, -1.0).astype(np.float32)
    contours = [c - 1 for c in measure.find_contours(np.pad(field, 1, constant_values=-1.0), 0.0)]
    least = (_SPECK * max(gray.shape)) ** 2 / 2
    areas = [doubled_area(c) for c in contours]
    order = sorted((i for i in range(len(contours)) if abs(areas[i]) >= least), key=lambda i: -abs(areas[i]))
    # The outermost line is always round something dark, which tells which way
    # round those run. A hole belongs to the smallest shape around it.
    shells: list[tuple[np.ndarray, list]] = []
    for i in order[:_MAX_LINES]:
        if areas[i] * areas[order[0]] > 0:
            shells.append((contours[i], []))
            continue
        around = next((s for s in reversed(shells) if measure.points_in_poly(contours[i][:1], s[0])[0]), None)
        if around is not None:
            around[1].append(contours[i])
    shapes = []
    for shell, holes in shells:
        outer = to_polygon(shell)
        if outer is not None:
            cuts = [h for h in map(to_polygon, holes) if h is not None]
            shapes += polygons(outer.difference(shapely.union_all(cuts)) if cuts else outer)
    return shapes


def doubled_area(contour: np.ndarray) -> float:
    """Twice the area inside a line in a picture. Its sign tells a shape from a hole."""
    rows, cols = contour[:, 0], contour[:, 1]
    return float(np.dot(rows, np.roll(cols, -1)) - np.dot(cols, np.roll(rows, -1)))


def lines_inside(gray: np.ndarray, outline: Polygon, to_polygon) -> list[Polygon]:
    """The parts of a picture to press into the cookie, in the trace's own
    coordinates. ``to_polygon`` turns a line in the picture into those."""
    h, w = gray.shape
    norm = float(max(w, h))
    frame = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(frame) < 128:
        gray = 255 - gray   # light on dark
    cookie = Polygon(outline.exterior)
    shape = Image.new("1", (w, h))
    x, y = np.array(cookie.exterior.coords).T
    ImageDraw.Draw(shape).polygon(list(zip(w - x * norm, h - y * norm)), fill=1)
    inside = np.asarray(shape)
    if not inside.any():
        return []
    level = _split_tones(gray[inside])
    if level is None:
        return []
    dark = shapely.union_all(_dark_shapes(gray, inside, level, to_polygon)).intersection(cookie)
    # The cookie ends where the drawing fades out, a hair outside the dark part.
    # That hair is not a light part.
    light = cookie.difference(dark).buffer(-1.5 / norm).buffer(1.5 / norm)
    if dark.is_empty or light.is_empty:
        return []

    # The drawing's own outline is where the cutter cuts, so it is not stamped.
    # It is as thick as the way in from the edge to the first light part.
    edge = [cookie.exterior.interpolate(i / 200, normalized=True) for i in range(200)]
    stroke = float(np.median(shapely.distance(edge, light)))
    least = _SPECK**2 / 2
    if stroke < 1.5 / norm:
        found = polygons(dark)
    elif light.area < 0.5 * cookie.area:
        # A dark shape with light lines on it. What reaches the edge is a nick
        # in the shape and no line.
        found = [g for g in polygons(light) if g.distance(cookie.exterior) > 3 / norm]
    else:
        # A little more than the outline goes, as it is not equally thick all
        # over. In a sharp corner that still leaves a crumb.
        middle = cookie.buffer(-1.3 * stroke)
        rest = dark.intersection(middle).buffer(-0.12 * stroke).buffer(0.12 * stroke)
        found = [
            g for g in polygons(rest)
            if g.area > 2 * stroke**2 or g.distance(middle.boundary) > 0.3 * stroke
        ]
    found = [g.simplify(_DETAIL) for g in found if g.area >= least]
    found.sort(key=lambda g: -g.area)
    points = np.cumsum([shapely.get_num_coordinates(g) for g in found])
    rings = np.cumsum([1 + len(g.interiors) for g in found])
    return found[:int(np.sum((points <= _MAX_POINTS) & (rings <= _MAX_RINGS)))]
