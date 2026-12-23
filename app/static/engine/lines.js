// The lines inside a drawing, like an eye or a door, for a stamp to press into
// the cookie. The same steps as cutter_pipeline/lines.py.

import { findContours, pointInside } from './contours.js';
import { doubledArea, point, union } from './geometry.js';

// Lengths here are shares of the picture's longer side, as in the trace.

// Two tones closer than this are one tone with some shading.
const MIN_CONTRAST = 60, MAX_LINES = 400;
// Smaller than this is a speck: about a millimetre across on a cookie.
const SPECK = 0.01, DETAIL = 0.0004;
// Less than a trace may carry (see trace_meta.py). The biggest lines are kept.
const MAX_POINTS = 45000, MAX_RINGS = 450;

/** Which pixels lie inside a ring of flat [column, row, …]. */
function fill(ring, w, h) {
  const rows = Array.from({ length: h }, () => []), inside = new Uint8Array(w * h);
  for (let i = 0; i + 3 < ring.length; i += 2) {
    const [x0, y0, x1, y1] = ring.subarray(i, i + 4);
    const last = Math.min(h - 1, Math.ceil(Math.max(y0, y1)) - 1);
    for (let r = Math.max(0, Math.ceil(Math.min(y0, y1))); r <= last; r++) rows[r].push(x0 + ((r - y0) * (x1 - x0)) / (y1 - y0));
  }
  rows.forEach((at, r) => {
    at.sort((a, b) => a - b);
    for (let k = 0; k + 1 < at.length; k += 2) {
      const from = Math.max(0, Math.ceil(at[k])), to = Math.min(w - 1, Math.floor(at[k + 1]));
      if (to >= from) inside.fill(1, r * w + from, r * w + to + 1);
    }
  });
  return inside;
}

/** The brightness that best parts dark from light (Otsu's method), or null if
 * there is only one tone. */
function splitTones(gray, inside) {
  const counts = new Float64Array(256);
  let n = 0, total = 0;
  for (let i = 0; i < gray.length; i++) if (inside[i]) { counts[gray[i]]++; n++; total += gray[i]; }
  let most = -1, means = null;
  for (let v = 0, dark = 0, sum = 0; v < 255; v++) {
    dark += counts[v];
    sum += v * counts[v];
    if (!dark || dark === n) continue;
    const darkMean = sum / dark, lightMean = (total - sum) / (n - dark);
    const apart = dark * (n - dark) * (lightMean - darkMean) ** 2;
    if (apart > most) { most = apart; means = [darkMean, lightMean]; }
  }
  // In a clean drawing every level between the two tones parts them as well.
  // Halfway is where the edge of a line runs.
  return means && means[1] - means[0] >= MIN_CONTRAST ? (means[0] + means[1]) / 2 : null;
}

/** Everything darker than `level` inside the cookie, with its holes. */
function darkShapes(gray, inside, w, h, level, toPolygon) {
  const W = w + 2, field = new Float32Array(W * (h + 2)).fill(-1);
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) if (inside[r * w + c]) field[(r + 1) * W + c + 1] = level - gray[r * w + c];
  const least = (SPECK * Math.max(w, h)) ** 2 / 2;
  const found = findContours(field, W, h + 2, 0).map((line) => { const at = line.map((v) => v - 1); return { at, area: doubledArea(at) }; })
    .filter(({ area }) => Math.abs(area) >= least).sort((a, b) => Math.abs(b.area) - Math.abs(a.area)).slice(0, MAX_LINES);
  // The outermost line is always round something dark, which tells which way
  // round those run. A hole belongs to the smallest shape around it.
  const shells = [];
  for (const { at, area } of found) {
    if (area * found[0].area > 0) { shells.push({ at, holes: [] }); continue; }
    const around = [...shells].reverse().find((s) => pointInside(at[0], at[1], s.at));
    if (around) around.holes.push(at);
  }
  return shells.flatMap(({ at, holes }) => {
    const outer = toPolygon(at), cuts = holes.map(toPolygon).filter(Boolean);
    return outer ? (cuts.length ? outer.difference(union(cuts)) : outer).polygons : [];
  });
}

/** Points spread evenly along a ring. */
function along(ring, n) {
  const xy = ring.xy, step = ring.length / n, points = [];
  for (let i = 0, gone = 0; i + 3 < xy.length && points.length < n; i += 2) {
    const dx = xy[i + 2] - xy[i], dy = xy[i + 3] - xy[i + 1], long = Math.hypot(dx, dy);
    for (; points.length < n && points.length * step <= gone + long; ) {
      const t = long ? (points.length * step - gone) / long : 0;
      points.push(point(xy[i] + t * dx, xy[i + 1] + t * dy));
    }
    gone += long;
  }
  return points;
}

function median(values) {
  const v = values.sort((a, b) => a - b), m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

/** The parts of a picture to press into the cookie, as polygons in the trace's
 * own coordinates. `toPolygon` turns a line in the picture into those. */
export function linesInside(gray, w, h, outline, toPolygon) {
  const norm = Math.max(w, h), frame = [];
  for (let c = 0; c < w; c++) frame.push(gray[c], gray[(h - 1) * w + c]);
  for (let r = 0; r < h; r++) frame.push(gray[r * w], gray[r * w + w - 1]);
  if (median(frame) < 128) gray = gray.map((v) => 255 - v);   // light on dark

  const cookie = outline.filled, edge = cookie.exterior;
  const inside = fill(edge.xy.map((v, i) => (i % 2 ? h : w) - v * norm), w, h);
  const level = splitTones(gray, inside);
  if (level === null) return [];
  const shapes = darkShapes(gray, inside, w, h, level, toPolygon);
  if (!shapes.length) return [];
  const dark = union(shapes).intersection(cookie);
  // The cookie ends where the drawing fades out, a hair outside the dark part.
  // That hair is not a light part.
  const light = cookie.difference(dark).buffer(-1.5 / norm).buffer(1.5 / norm);
  if (dark.isEmpty || light.isEmpty) return [];

  // The drawing's own outline is where the cutter cuts, so it is not stamped.
  // It is as thick as the way in from the edge to the first light part.
  const stroke = median(along(edge, 200).map((p) => p.distance(light)));
  let found;
  if (stroke < 1.5 / norm) {
    found = dark.polygons;
  } else if (light.area < 0.5 * cookie.area) {
    // A dark shape with light lines on it. What reaches the edge is a nick in
    // the shape and no line.
    found = light.polygons.filter((g) => g.distance(edge) > 3 / norm);
  } else {
    // A little more than the outline goes, as it is not equally thick all
    // over. In a sharp corner that still leaves a crumb.
    const middle = cookie.buffer(-1.3 * stroke), rim = middle.boundary();
    found = dark.intersection(middle).buffer(-0.12 * stroke).buffer(0.12 * stroke).polygons
      .filter((g) => g.area > 2 * stroke ** 2 || g.distance(rim) > 0.3 * stroke);
  }
  let points = 0, rings = 0;
  return found.filter((g) => g.area >= SPECK ** 2 / 2).map((g) => g.simplify(DETAIL)).sort((a, b) => b.area - a.area)
    .filter((g) => {
      for (const ring of [g.exterior, ...g.interiors]) { rings++; points += ring.xy.length / 2; }
      return points <= MAX_POINTS && rings <= MAX_RINGS;
    });
}
