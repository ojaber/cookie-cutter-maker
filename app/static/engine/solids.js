// Solid shapes, as { points: [x, y, z, …], faces: [a, b, c, …] }.

import initManifold from './vendor/manifold.js';
import earcut from './vendor/earcut.js';
import { PictureError } from './errors.js';

let Manifold = null, Mesh = null;

export async function loadManifold(options) {
  if (Manifold) return;
  const lib = await initManifold(options);
  lib.setup();
  ({ Manifold, Mesh } = lib);
}

/** Merge closed solids into one and take the cuts out of it. */
export function combine(solids, cuts = []) {
  const made = [];
  const keep = (m) => { made.push(m); return m; };
  try {
    const load = ({ points, faces }) => keep(new Manifold(new Mesh({
      numProp: 3, vertProperties: Float32Array.from(points), triVerts: Uint32Array.from(faces),
    })));
    let body = solids.length > 1 ? keep(Manifold.union(solids.map(load))) : load(solids[0]);
    if (cuts.length) {
      const tools = cuts.map(load);
      body = keep(Manifold.difference(body, tools.length > 1 ? keep(Manifold.union(tools)) : tools[0]));
    }
    if (body.status() !== 'NoError') throw new Error(body.status());
    const mesh = body.getMesh();
    return { points: mesh.vertProperties, faces: mesh.triVerts };
  } catch (e) {
    throw new PictureError('Could not build this shape. Try a wider cutter or a thinner wall.');
  } finally {
    for (const m of made) m.delete();
  }
}

// Far below what a printer can show. It clears the crumbs offsetting leaves.
const TIDY = 0.003, SPACING = 0.5;
// A very long outline gets wider spacing instead of a huge file.
const MAX_POINTS = 3000;
const spacing = (length) => Math.max(SPACING, length / MAX_POINTS);
const mod = (a, n) => ((a % n) + n) % n;

/** A closed solid shaped like `base` from z0 to z1, then sloping to `tip` at
 * z2. Without a tip the sides are straight up to z1. The tip has to follow the
 * same outline, a constant distance in or out. */
export function taperedSolid(base, tip, z0, z1, z2) {
  let low = ringOf(base), high = null;
  if (tip) [low, high] = matched(low, ringOf(tip));
  const rings = z1 > z0 ? [[low, z0], [low, z1]] : [[low, z0]];
  if (high) rings.push([high, z2]);

  const points = [], faces = [];
  let below = null, count = 0, top = null;
  const add = (a, b, c) => { if (a !== b && b !== c && c !== a) faces.push(a, b, c); };
  for (const [ring, z] of rings) {
    // Where one outline turns a corner the other rounds, several points of
    // one meet a single point of the other. Number those once.
    const n = ring.length / 2, index = new Int32Array(n), flat = [];
    for (let i = 0, last = -1; i < n; i++) {
      const j = (i + n - 1) % n;
      if (ring[2 * i] !== ring[2 * j] || ring[2 * i + 1] !== ring[2 * j + 1]) { last++; flat.push(ring[2 * i], ring[2 * i + 1]); points.push(ring[2 * i], ring[2 * i + 1], z); }
      index[i] = last;
    }
    const size = flat.length / 2;
    for (let i = 0; i < n; i++) index[i] = count + (index[i] < 0 ? size - 1 : index[i]);
    top = { cap: flat, from: count };
    if (!below) capOf(flat).forEach(([a, b, c]) => add(c + count, b + count, a + count));
    else for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      add(below[i], below[j], index[j]);
      add(below[i], index[j], index[i]);
    }
    below = index;
    count += size;
  }
  capOf(top.cap).forEach(([a, b, c]) => add(a + top.from, b + top.from, c + top.from));
  return { points, faces };
}

/** The outline counter-clockwise, with points close together. */
function ringOf(shape) {
  const outline = shape.filled, tidy = outline.simplify(TIDY);
  const ring = (tidy.isEmpty ? outline : tidy).exterior;
  const xy = ring.segmentize(spacing(ring.length)).xy.slice(0, -2);
  let area = 0;
  for (let i = 0, j = xy.length - 2; i < xy.length; j = i, i += 2) area += xy[j] * xy[i + 1] - xy[i] * xy[j + 1];
  if (area > 0) return xy;
  const turned = new Float64Array(xy.length), n = xy.length / 2;
  for (let i = 0; i < n; i++) { const k = (n - i) % n; turned[2 * i] = xy[2 * k]; turned[2 * i + 1] = xy[2 * k + 1]; }
  return turned;
}

/** How far along the outline each point is, and then the full length. */
function along(ring) {
  const n = ring.length / 2, at = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    at[i + 1] = at[i] + Math.hypot(ring[2 * j] - ring[2 * i], ring[2 * j + 1] - ring[2 * i + 1]);
  }
  return at;
}

/** Where along `ring` the nearest place to each point is, and how far away. */
function nearest(points, ring, ringAt) {
  const n = points.length / 2, m = ring.length / 2;
  const place = new Float64Array(n), away = new Float64Array(n);
  let start = 0;   // the next point's nearest side is close to the last one's
  for (let p = 0; p < n; p++) {
    const x = points[2 * p], y = points[2 * p + 1];
    let best = Infinity, side = 0, share = 0;
    for (let k = 0; k < m;) {
      // Try the likely sides first, then skip those that are out of reach.
      const s = (start + k) % m, e = (s + 1) % m;
      const ax = ring[2 * s], ay = ring[2 * s + 1], dx = ring[2 * e] - ax, dy = ring[2 * e + 1] - ay;
      const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
      const d = Math.hypot(ax + t * dx - x, ay + t * dy - y);
      if (d < best) { best = d; side = s; share = t; }
      // No side nearer along the outline than this can beat the best so far.
      let slack = d - best;
      k++;
      while (k < m && slack > 0) {
        const q = (start + k) % m;
        slack -= ringAt[q + 1] - ringAt[q];
        if (slack <= 0) break;
        k++;
      }
    }
    place[p] = ringAt[side] + share * (ringAt[side + 1] - ringAt[side]);
    away[p] = best;
    start = side;
  }
  return [place, away];
}

const rolled = (v, start, width) => { const r = v.slice(); r.set(v.subarray(start * width)); r.set(v.subarray(0, start * width), v.length - start * width); return r; };

/** Pair every point of `low` with the nearest point along `high`, and add
 * pairs where that would skip a corner of `high`. */
function matched(low, high) {
  const highAt = along(high), length = highAt[highAt.length - 1];
  let [near, away] = nearest(low, high, highAt);
  // Start where the two run closest, which is never on a part that one of
  // them leaves out.
  const start = away.reduce((b, v, i) => (v < away[b] ? i : b), 0), n = near.length;
  low = rolled(low, start, 2);
  near = rolled(near, start, 1);
  const lowAt = along(low), origin = near[0], place = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    place[i] = i < n ? mod(near[i] - origin, length) : length;
    // Close to the start, "just before" and "just after" are a full lap apart.
    const lead = place[i] / length - lowAt[i] / lowAt[n];
    if (lead > 0.5) place[i] = 0;
    else if (lead < -0.5) place[i] = length;
    if (i && place[i] < place[i - 1]) place[i] = place[i - 1];
  }

  const pairs = [];
  for (let i = 0; i < n; i++) pairs.push([lowAt[i], place[i]]);
  const corners = Array.from(highAt.subarray(0, -1), (a) => mod(a - origin, length)).sort((a, b) => a - b);
  let gap = 0;
  for (const c of corners) {
    while (gap < n - 1 && place[gap + 1] <= c) gap++;
    const width = place[gap + 1] - place[gap];
    if (width > 1.5 * spacing(length)) pairs.push([lowAt[gap] + ((c - place[gap]) / width) * (lowAt[gap + 1] - lowAt[gap]), c]);
  }
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return [
    pointsAt(low, lowAt, pairs.map((p) => p[0])),
    pointsAt(high, highAt, pairs.map((p) => mod(p[1] + origin, length))),
  ];
}

function pointsAt(ring, at, places) {
  const m = ring.length / 2, result = new Float64Array(2 * places.length);
  places.forEach((place, i) => {
    let lo = 0, hi = m;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (at[mid] <= place) lo = mid; else hi = mid; }
    const e = hi % m, side = at[hi] - at[lo], t = side > 0 ? Math.min(1, (place - at[lo]) / side) : 0;
    for (let d = 0; d < 2; d++) result[2 * i + d] = Math.round((ring[2 * lo + d] + t * (ring[2 * e + d] - ring[2 * lo + d])) * 1e4) / 1e4;
  });
  return result;
}

/** Triangles filling a flat counter-clockwise outline. */
function capOf(xy) {
  const t = earcut(xy);
  // They all turn the same way. Look at the whole, because a single one can be
  // too thin to tell, and one the wrong way round leaves the solid open.
  let turn = 0;
  for (let i = 0; i < t.length; i += 3) {
    const [a, b, c] = [2 * t[i], 2 * t[i + 1], 2 * t[i + 2]];
    turn += (xy[b] - xy[a]) * (xy[c + 1] - xy[a + 1]) - (xy[b + 1] - xy[a + 1]) * (xy[c] - xy[a]);
  }
  const triangles = [];
  for (let i = 0; i < t.length; i += 3) triangles.push(turn < 0 ? [t[i + 2], t[i + 1], t[i]] : [t[i], t[i + 1], t[i + 2]]);
  return triangles;
}

/** Binary STL, and how wide and deep the part is. */
export function toStl({ points, faces }) {
  const n = faces.length / 3, buffer = new ArrayBuffer(84 + 50 * n), view = new DataView(buffer);
  view.setUint32(80, n, true);
  const p = Float32Array.from(points);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0, at = 84; i < n; i++, at += 50) {
    const [a, b, c] = [3 * faces[3 * i], 3 * faces[3 * i + 1], 3 * faces[3 * i + 2]];
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1;
    [nx / l, ny / l, nz / l].forEach((v, k) => view.setFloat32(at + 4 * k, v, true));
    [a, b, c].forEach((q, k) => {
      for (let d = 0; d < 3; d++) view.setFloat32(at + 12 + 12 * k + 4 * d, p[q + d], true);
      if (p[q] < x0) x0 = p[q];
      if (p[q] > x1) x1 = p[q];
      if (p[q + 1] < y0) y0 = p[q + 1];
      if (p[q + 1] > y1) y1 = p[q + 1];
    });
  }
  return { stl: buffer, footprint_w_mm: x1 - x0, footprint_h_mm: y1 - y0 };
}
