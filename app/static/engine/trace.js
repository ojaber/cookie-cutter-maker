// From a picture to the outline of a cookie. The same steps as
// cutter_pipeline/trace_outline.py.

import { addBorder, holds, joiningBorder, MAX_BORDER } from './border.js';
import { extent, findContours, GREY_STAIRS, pointInside, smoothContour, STAIRS } from './contours.js';
import { PictureError } from './errors.js';
import { doubledArea, largest, line, polygon } from './geometry.js';
import { gridHint, latticeSvg, similarLoops, tryLattice, findLattice } from './grid.js';
import { linesInside } from './lines.js';
import { blurPicture, foreground, label, SeparatePieces, splitChannels, toGray, trimDarkBars } from './pixels.js';

// How far a simplified outline may stray, as a share of the picture.
export const SIMPLIFY = 0.0002;

const NO_SHAPE = 'No shape found. Try a picture with more contrast.';

/** A line in a picture as a polygon. Pictures count rows down from the top and
 * a trace is held mirrored, the way a cutter prints, with its longer side 1. */
function toPolygon(contour, w, h, simplify, stairs) {
  const p = smoothContour(contour, stairs), norm = Math.max(w, h);
  const xy = new Float64Array(p.length);
  for (let i = 0; i < p.length; i += 2) { xy[i] = (w - p[i + 1]) / norm; xy[i + 1] = (h - p[i]) / norm; }
  const simple = line(xy).simplify(simplify).xy;
  if (simple.length < 8) return null;
  return largest(polygon(simple).buffer(0).polygons);
}

// Smaller than this share of the biggest shape is a speck. A border still
// takes in smaller ones close by, like the dot of an i.
const MIN_SEPARATE = 0.01, MIN_PART = 0.003, MIN_HOLE = 0.0005;
const MAX_PARTS = 300, MAX_HOLES = 100;

/** The separate shapes in a picture, biggest first, each with its holes. */
export function sortContours(contours) {
  const areas = contours.map(doubledArea);
  const order = contours.map((_, i) => i).sort((a, b) => Math.abs(areas[b]) - Math.abs(areas[a]));
  const biggest = areas[order[0]];
  const part = (i, share) => ({ contour: contours[i], share, holes: [], box: extent(contours[i]) });
  const parts = [part(order[0], 1)];
  let holes = 0;
  for (const i of order.slice(1)) {
    const share = biggest ? Math.abs(areas[i] / biggest) : 0;
    if (share < MIN_HOLE) break;
    const isHole = areas[i] * biggest < 0;
    // Contours never cross, so one point tells which side all of it is on.
    const [r, c] = contours[i];
    const around = parts.find(({ box, contour }) => r >= box[0] && c >= box[1] && r <= box[2] && c <= box[3] && pointInside(r, c, contour));
    if (!around) {
      if (!isHole && share >= MIN_PART && parts.length < MAX_PARTS) parts.push(part(i, share));
    } else if (isHole && holes < MAX_HOLES && !around.holes.some((hole) => pointInside(r, c, hole))) {
      around.holes.push(contours[i]);
      holes++;
    }
  }
  return parts;
}

export const countSeparate = (parts) => parts.filter((p) => p.share >= MIN_SEPARATE).length;
export const separateWarning = (n) => (n > 1 ? `Only the biggest of ${n < 100 ? n : 'many'} shapes is used.` : '');

/** `outline` with every hole that lies clear of its edge and of the others. */
export function withHoles(outline, holes) {
  const kept = [];
  for (const hole of holes) if (outline.containsProperly(hole) && kept.every((k) => hole.disjoint(k))) kept.push(hole);
  return polygon(outline.exterior.xy, kept.map((k) => k.exterior.xy));
}

export function outlineSvg(outline, width, height, margin = 0) {
  const p = outline.exterior.xy, f = (v) => v.toFixed(6), g = (v) => String(Number(v.toPrecision(6)));
  let d = `M ${f(p[0])},${f(p[1])} `;
  for (let i = 2; i < p.length; i += 2) d += `L ${f(p[i])},${f(p[i + 1])} `;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${g(0 - margin)} ${g(0 - margin)} ${f(width + 2 * margin)} ${f(height + 2 * margin)}">
  <g transform="translate(${f(width)},${f(height)}) scale(-1,-1)">
    <path d="${d}Z" fill="black"/>
  </g>
</svg>
`;
}

// The drawing is only there to look at.
const MAX_DRAWN = 300, DRAWN_DETAIL = 0.0007;

function drawingPath(contours, w, h, outline) {
  const norm = Math.max(w, h), cookie = outline.filled;
  const sizes = contours.map((c) => Math.abs(doubledArea(c)));
  const order = contours.map((_, i) => i).sort((a, b) => sizes[b] - sizes[a]).slice(0, MAX_DRAWN);
  let path = '';
  for (const i of order) {
    if (sizes[i] < MIN_HOLE * sizes[order[0]]) break;
    const c = contours[i], xy = new Float64Array(c.length);
    for (let k = 0; k < c.length; k += 2) { xy[k] = (w - c[k + 1]) / norm; xy[k + 1] = (h - c[k]) / norm; }
    if (!cookie.containsXY(xy[0], xy[1])) continue;
    const p = line(xy).simplify(DRAWN_DETAIL).xy, points = [];
    for (let k = 0; k < p.length; k += 2) points.push(`${p[k].toFixed(4)},${p[k + 1].toFixed(4)}`);
    path += `M${points.join('L')}Z`;
  }
  return path;
}

function traceSingle(contours, w, h, simplify, stairs, border) {
  let found = sortContours(contours);
  const separate = countSeparate(found);
  if (separate < 2 && !border) found = found.slice(0, 1);

  const parts = [];
  for (const { contour, holes } of found) {
    const outer = toPolygon(contour, w, h, simplify, stairs);
    if (outer) parts.push(withHoles(outer, holes.map((c) => toPolygon(c, w, h, simplify, stairs)).filter(Boolean)));
  }
  if (!parts.length) throw new PictureError(NO_SHAPE);

  const wanted = parts.slice(0, separate);
  if (border == null) border = wanted.length > 1 ? joiningBorder(parts, wanted.length) : 0;
  const unjoined = border === null;
  let outline = parts[0], inside = [parts[0]], drawing = '';
  if (border) {
    ({ outline, inside } = addBorder(parts, border));
    outline = outline.simplify(simplify);
    const holes = outline.interiors.map((r) => r.xy).filter((xy) => polygon(xy).area > MIN_HOLE * outline.area);
    outline = polygon(outline.exterior.xy, holes);
    drawing = drawingPath(contours, w, h, outline);
  }

  // A border can reach past the edge of the picture, so show more round it.
  const [x0, y0, x1, y1] = outline.bounds, norm = Math.max(w, h);
  const margin = border ? Math.max(0, -x0, -y0, x1 - w / norm, y1 - h / norm) : 0;

  let warning = '';
  if (!holds(inside, wanted)) {
    warning = inside.length < 2 ? separateWarning(separate) : 'Some shapes are left out.';
    if (holds(addBorder(parts, MAX_BORDER).inside, wanted)) warning += ' Raise Border to join them.';
  }
  return { outline, svg: outlineSvg(outline, w / norm, h / norm, margin), border: border || 0, drawing, warning, unjoined };
}

/** Trace a picture. `scale` is how much it was shrunk to get here. */
export function tracePicture({ rgba, w: width, h: height, scale = 1 }, settings) {
  const { threshold = 200, simplify = SIMPLIFY, smooth_radius = 0, extraction_mode = 'auto', topology = 'auto', border = null } = settings;
  if (border != null && !(border >= 0 && border <= MAX_BORDER)) throw new PictureError(`Border has to be from 0 to ${MAX_BORDER}.`);
  let pic = splitChannels(rgba, width, height);
  const trimmed = trimDarkBars(pic);
  if (trimmed) pic = trimmed;
  if (smooth_radius > 0) pic = blurPicture(pic, smooth_radius * scale);
  const { w, h } = pic, gray = toGray(pic);

  let found, notDashes = null;
  try {
    found = foreground(pic, gray, extraction_mode, threshold);
  } catch (e) {
    if (!(e instanceof SeparatePieces) || extraction_mode !== 'auto') throw e;
    notDashes = e;   // it may be a word, which a border can join
    found = foreground(pic, gray, 'binary', threshold);
  }
  const { mask, mode, soft } = found, warnings = trimmed ? ['Dark bars around the picture were left out.'] : [];

  // The grey pixels along an edge tell where in the pixel it runs.
  const contours = mode === 'binary'
    ? findContours(Float32Array.from(gray, (v) => threshold - 0.5 - v), w, h, 0)
    : findContours(soft || mask, w, h, 0.5);
  if (!contours.length) throw new PictureError(NO_SHAPE);

  // A grid is one connected drawing, so most pictures need no closer look.
  let lattice = null, resolved = topology, hint = null;
  if (topology === 'auto') {
    const joined = label(soft ? soft.map((v) => (v ? 1 : 0)) : mask, w, h).n === 1;
    const loops = joined ? (mode === 'binary' ? findContours(mask, w, h, 0.5) : contours) : [];
    if (joined && similarLoops(loops)) lattice = tryLattice(mask, w, h, soft);
    resolved = lattice ? 'lattice' : 'single';
    if (joined && !lattice && loops.length) hint = gridHint(loops);
  } else if (topology === 'lattice') {
    lattice = findLattice(mask, w, h, soft);
  }
  const traced = {
    topology: resolved, topology_requested: topology, topology_detected: topology === 'auto' ? resolved : null,
    contour_count: contours.length, cols: null, rows: null, grid_hint: hint, extraction_mode: mode,
  };
  if (lattice) {
    traced.lattice = lattice;
    traced.cols = lattice.x_lines.length - 1;
    traced.rows = lattice.y_lines.length - 1;
    traced.extraction_warning = warnings.join(' ');
    return { traced, svg: latticeSvg(lattice, w, h), border: 0, drawing: '' };
  }

  const single = traceSingle(contours, w, h, simplify, mode === 'binary' ? GREY_STAIRS : STAIRS, border);
  if (single.unjoined && notDashes) throw notDashes;
  if (single.warning) warnings.push(single.warning);
  traced.outline = single.outline;
  // A photo has shading everywhere, and none of it is a line.
  if (mode !== 'complex') traced.lines = linesInside(gray, w, h, single.outline, (c) => toPolygon(c, w, h, simplify, GREY_STAIRS));
  traced.extraction_warning = warnings.join(' ');
  return { traced, svg: single.svg, border: single.border, drawing: single.drawing };
}
