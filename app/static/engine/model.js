// The outline of an uploaded 3D model. The same steps as
// cutter_pipeline/stl_extractor.py.

import { findContours, smoothContour } from './contours.js';
import { PictureError } from './errors.js';
import { doubledArea, largest, line, polygon, union } from './geometry.js';
import { gridHint, latticeSvg, findLattice, tryLattice } from './grid.js';
import { label } from './pixels.js';
import { countSeparate, outlineSvg, separateWarning, SIMPLIFY, sortContours, withHoles } from './trace.js';

const NO_OUTLINE = 'Could not extract a valid outline from the STL.';

/** Corner positions, nine numbers per triangle. */
function readStl(buffer) {
  const view = new DataView(buffer), size = buffer.byteLength;
  const n = size >= 84 ? view.getUint32(80, true) : 0;
  let corners;
  if (n && size === 84 + 50 * n) {
    corners = new Float64Array(9 * n);
    for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) corners[9 * t + k] = view.getFloat32(96 + 50 * t + 4 * k, true);
  } else {
    const found = [...new TextDecoder().decode(buffer).matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)];
    corners = Float64Array.from(found.flatMap((m) => [+m[1], +m[2], +m[3]]));
  }
  if (!corners.length || corners.length % 9 || !corners.every(Number.isFinite)) throw new PictureError('That file is not a valid STL.');
  return corners;
}

function limits(corners) {
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < corners.length; i++) {
    const d = i % 3;
    if (corners[i] < low[d]) low[d] = corners[i];
    if (corners[i] > high[d]) high[d] = corners[i];
  }
  return { low, high };
}

function drawLine(mask, w, x0, y0, x1, y1) {
  const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  for (let e = dx + dy; ;) {
    mask[y0 * w + x0] = 1;
    if (x0 === x1 && y0 === y1) return;
    const twice = 2 * e;
    if (twice >= dy) { e += dy; x0 += sx; }
    if (twice <= dx) { e += dx; y0 += sy; }
  }
}

function drawTriangle(mask, w, p) {
  for (let i = 0; i < 6; i += 2) { const j = (i + 2) % 6; drawLine(mask, w, p[i], p[i + 1], p[j], p[j + 1]); }
  const top = Math.min(p[1], p[3], p[5]), bottom = Math.max(p[1], p[3], p[5]);
  for (let y = top; y <= bottom; y++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < 6; i += 2) {
      const j = (i + 2) % 6, y0 = p[i + 1], y1 = p[j + 1];
      if (y0 === y1 || y < Math.min(y0, y1) || y > Math.max(y0, y1)) continue;
      const x = p[i] + ((y - y0) / (y1 - y0)) * (p[j] - p[i]);
      lo = Math.min(lo, x);
      hi = Math.max(hi, x);
    }
    if (lo <= hi) mask.fill(1, y * w + Math.ceil(lo), y * w + Math.floor(hi) + 1);
  }
}

/** Spread a mask one step up, down, left and right, or draw it back. */
function step(mask, w, h, grow) {
  const result = mask.slice();
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    const left = x ? mask[i - 1] : 0, right = x < w - 1 ? mask[i + 1] : 0, up = y ? mask[i - w] : 0, down = y < h - 1 ? mask[i + w] : 0;
    result[i] = grow ? mask[i] | left | right | up | down : mask[i] & left & right & up & down;
  }
  return result;
}

function fillHoles(mask, w, h) {
  const { labels } = label(mask.map((v) => 1 - v), w, h), open = new Set();
  for (let x = 0; x < w; x++) { open.add(labels[x]); open.add(labels[(h - 1) * w + x]); }
  for (let y = 0; y < h; y++) { open.add(labels[y * w]); open.add(labels[y * w + w - 1]); }
  return mask.map((v, i) => (v || !open.has(labels[i]) ? 1 : 0));
}

const RASTER = 1024;

/** The model from above: a picture of its faces, and the same filled in. */
function project(corners, { low, high }) {
  const span = [high[0] - low[0], high[1] - low[1]], norm = Math.max(...span);
  if (!(norm > 0)) throw new PictureError('STL has no width or height in XY plane.');
  const [w, h] = span.map((s) => Math.max(8, Math.ceil((s / norm) * (RASTER - 3)) + 3));
  const mask = new Uint8Array(w * h), p = new Int32Array(6);
  for (let t = 0; t < corners.length; t += 9) {
    for (let k = 0; k < 3; k++) {
      p[2 * k] = ((corners[t + 3 * k] - low[0]) / (span[0] || 1)) * (w - 3) + 1;
      p[2 * k + 1] = (1 - (corners[t + 3 * k + 1] - low[1]) / (span[1] || 1)) * (h - 3) + 1;
    }
    drawTriangle(mask, w, p);
  }
  // Thicken first, so a wall drawn as a thin diagonal cannot leak the fill.
  const filled = step(fillHoles(step(mask, w, h, true), w, h), w, h, false).map((v, i) => v | mask[i]);
  return { mask, filled, w, h, span: span.map((s) => s / norm), norm };
}

/** The faces' own footprint, exact where the picture is only close. */
function footprint(corners, { low }, norm) {
  const triangles = [];
  for (let t = 0; t < corners.length; t += 9) {
    const p = [0, 1, 3, 4, 6, 7].map((k) => (corners[t + k] - low[k % 3]) / norm);
    if ((p[2] - p[0]) * (p[5] - p[1]) !== (p[4] - p[0]) * (p[3] - p[1])) triangles.push(polygon(p));
  }
  if (!triangles.length) return null;
  const all = union(triangles).buffer(0);
  return all.isEmpty ? null : all;
}

function silhouette({ filled, w, h, span }, simplify) {
  const contour = largest(findContours(filled, w, h, 0.5), (c) => Math.abs(doubledArea(c)));
  if (!contour) throw new PictureError(NO_OUTLINE);
  const p = smoothContour(contour), xy = new Float64Array(p.length);
  for (let i = 0; i < p.length; i += 2) { xy[i] = ((p[i + 1] - 1) / (w - 3)) * span[0]; xy[i + 1] = (1 - (p[i] - 1) / (h - 3)) * span[1]; }
  const shape = largest(polygon(line(xy).simplify(simplify).xy).buffer(0).polygons);
  if (!shape) throw new PictureError(NO_OUTLINE);
  return shape;
}

/** Closed loops where the model crosses the height `z`. */
function sectionLoops(corners, z) {
  const ids = new Map(), next = new Map(), at = new Map();
  const id = (i) => { const key = `${corners[i]},${corners[i + 1]},${corners[i + 2]}`; if (!ids.has(key)) ids.set(key, ids.size); return ids.get(key); };
  const link = (a, b) => { if (!next.has(a)) next.set(a, []); next.get(a).push(b); };
  for (let t = 0; t < corners.length; t += 9) {
    const crossed = [];
    for (let k = 0; k < 3; k++) {
      const i = t + 3 * k, j = t + 3 * ((k + 1) % 3), a = corners[i + 2], b = corners[j + 2];
      if (a > z === b > z) continue;
      const [u, v] = [id(i), id(j)].sort((p, q) => p - q), key = `${u}-${v}`, share = (z - a) / (b - a);
      crossed.push(key);
      at.set(key, [corners[i] + share * (corners[j] - corners[i]), corners[i + 1] + share * (corners[j + 1] - corners[i + 1])]);
    }
    if (crossed.length === 2) { link(crossed[0], crossed[1]); link(crossed[1], crossed[0]); }
  }
  const loops = [], seen = new Set();
  for (const first of next.keys()) {
    if (seen.has(first)) continue;
    const loop = [];
    let now = first, came = null, closed = false;
    while (now !== undefined && !seen.has(now)) {
      seen.add(now);
      loop.push(...at.get(now));
      const on = next.get(now).find((k) => k !== came && !seen.has(k));
      closed = on === undefined && next.get(now).includes(first);
      came = now;
      now = on;
    }
    if (closed && loop.length >= 6) loops.push(loop);
  }
  return loops;
}

/** The cookie a cutter makes: the space inside its wall just short of the
 * cutting edge. Null if the wall is not closed there. */
function cutShape(corners, { low, high }, norm, end) {
  const z = low[2] + (high[2] - low[2]) * (end === 'top' ? 0.98 : 0.02);
  const loops = sectionLoops(corners, z)
    .map((xy) => polygon(xy.map((v, i) => (v - low[i % 2]) / norm)).buffer(0))
    .filter((g) => g.isPolygon && g.area > 0).sort((a, b) => b.area - a.area);
  if (loops.length < 2 || loops[1].area < 0.4 * loops[0].area || !loops[0].contains(loops[1])) return null;
  return withHoles(loops[1].filled, loops.slice(2).map((g) => g.filled));
}

/** "top" for a cutter standing the way it prints, rim down, "bottom" for one
 * lying the way it cuts, null for a model of anything else. */
function cuttingEnd(corners, box, view) {
  const count = (m) => m.reduce((a, b) => a + b, 0), solid = count(view.mask) / count(view.filled);
  if (solid > 0.95) return null;
  const margin = 0.02 * (box.high[2] - box.low[2]);
  const sizeWhere = (test) => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < corners.length; i += 3) if (test(corners[i + 2])) {
      x0 = Math.min(x0, corners[i]); x1 = Math.max(x1, corners[i]);
      y0 = Math.min(y0, corners[i + 1]); y1 = Math.max(y1, corners[i + 1]);
    }
    return [x1 - x0, y1 - y0];
  };
  const bottom = sizeWhere((z) => z <= box.low[2] + margin), top = sizeWhere((z) => z >= box.high[2] - margin);
  const wider = (a, b) => a.every((v, i) => v > 1.01 * b[i]);
  const end = wider(bottom, top) ? 'top' : wider(top, bottom) ? 'bottom' : null;
  // Bars across the rim can hide most of the opening of a thin shape.
  return end && (solid <= 0.6 || cutShape(corners, box, view.norm, end)) ? end : null;
}

/** The detector only sees totals, so check each line is really drawn. */
function latticeIsDrawn({ x_lines, y_lines, bounds: [x0, y0, x1, y1] }, mask, w, h) {
  const thick = step(step(mask, w, h, true), w, h, true);
  const clamp = (v, n) => Math.min(Math.max(Math.round(v), 0), n - 1);
  const covered = (at) => { let s = 0; for (let i = 0; i < 200; i++) s += thick[at(i / 199)]; return s >= 0.8 * 200; };
  return x_lines.every((x) => covered((t) => clamp(y0 + t * (y1 - y0), h) * w + clamp(x, w)))
    && y_lines.every((y) => covered((t) => clamp(y, h) * w + clamp(x0 + t * (x1 - x0), w)));
}

export function traceModel(buffer, { simplify = SIMPLIFY, topology = 'auto' }) {
  const corners = readStl(buffer), box = limits(corners), view = project(corners, box);
  const { w, h, span, norm } = view, end = cuttingEnd(corners, box, view);
  // A cutter on its rim is turned over to cut, so from above it is mirrored.
  const mask = end === 'top' ? view.mask.map((_, i) => view.mask[i - (i % w) + w - 1 - (i % w)]) : view.mask;
  const contours = findContours(mask, w, h, 0.5);
  if (!contours.length) throw new PictureError(NO_OUTLINE);

  let lattice = topology === 'lattice' ? findLattice(mask, w, h) : topology === 'auto' ? tryLattice(mask, w, h) : null;
  if (lattice && topology === 'auto' && !latticeIsDrawn(lattice, mask, w, h)) lattice = null;
  const resolved = lattice ? 'lattice' : 'single';
  const traced = {
    topology: resolved, topology_requested: topology, topology_detected: topology === 'auto' ? resolved : null,
    contour_count: contours.length, cols: null, rows: null, extraction_mode: 'stl', extraction_warning: '',
    grid_hint: topology === 'auto' && !lattice && label(mask, w, h).n === 1 ? gridHint(contours) : null,
  };
  const size = [box.high[0] - box.low[0], box.high[1] - box.low[1]];
  if (lattice) {
    traced.lattice = lattice;
    traced.cols = lattice.x_lines.length - 1;
    traced.rows = lattice.y_lines.length - 1;
    return { traced, svg: latticeSvg(lattice, w, h), size };
  }

  // A cutter's outside is its wall and rim. The cookie is what is inside. For
  // anything else take the faces' footprint, or the filled picture when they
  // barely cover it, as in a model made of side walls only.
  const rough = silhouette(view, simplify);
  let shape = end && cutShape(corners, box, norm, end);
  if (!shape) {
    const faces = footprint(corners, box, norm);
    shape = faces && largest(faces.polygons);
    if (shape && shape.filled.area < 0.5 * rough.area) shape = null;
  }
  shape = shape ? largest(shape.simplify(simplify).buffer(0).polygons) : rough;
  if (end !== 'top') {
    // Traces are held the way the cutter prints, which is mirrored.
    const flip = (ring) => ring.xy.map((v, i) => (i % 2 ? v : span[0] - v));
    shape = polygon(flip(shape.exterior), shape.interiors.map(flip));
  }
  traced.outline = shape;
  traced.extraction_warning = separateWarning(countSeparate(sortContours(findContours(view.filled, w, h, 0.5))));
  const [x0, y0, x1, y1] = shape.bounds;
  return { traced, svg: outlineSvg(shape, span[0], span[1]), size: [(x1 - x0) * norm, (y1 - y0) * norm] };
}
