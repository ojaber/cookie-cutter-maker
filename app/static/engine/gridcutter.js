// A cutter for a grid: flat shapes stacked in layers. The same shape as
// cutter_pipeline/lattice_cutter.py and layered_solid.py make.

import { MIN_EDGE, MIN_WALL, roundCorners } from './cutter.js';
import { PictureError } from './errors.js';
import { box, line, MITRE, polygonize, union } from './geometry.js';

const MAX_TAPER_STEPS = 40;
// Points are rounded to this, far below what a printer can show.
const SNAP = 1e-4;

export function gridCutter(lattice, s) {
  const wall = Math.max(s.wall_mm, MIN_WALL), totalH = s.total_h_mm, rimH = Math.max(0, Math.min(s.flange_h_mm, totalH));
  const [minX, minY, maxX, maxY] = lattice.bounds;
  if (!(maxX > minX && maxY > minY)) throw new PictureError('Invalid lattice bounds.');
  const scale = s.width_mm / (maxX - minX);
  const xs = lattice.x_lines.map((x) => (x - minX) * scale), ys = lattice.y_lines.map((y) => (y - minY) * scale);
  const X = xs[xs.length - 1], Y = ys[ys.length - 1];
  const segments = [...xs.map((x) => line([x, ys[0], x, Y])), ...ys.map((y) => line([xs[0], y, X, y]))];
  const web = (half) => union(segments.map((l) => l.buffer(half, { join: MITRE, flat: true })));

  const slabs = [];
  const add = (shape, z0, z1) => slabs.push({ shape, z0, z1 });
  if (s.bottom_wall_mm < wall) {
    const taperH = Math.max(0, Math.min(s.cutting_wall_h_mm, totalH)), edge = Math.max(s.bottom_wall_mm, MIN_EDGE);
    const full = totalH - taperH, steps = Math.min(Math.max(2, Math.ceil(taperH / 0.5)), MAX_TAPER_STEPS);
    add(web(wall / 2), 0, full);
    for (let i = 0; i < steps; i++) {
      add(web((wall + ((edge - wall) * (2 * i + 1)) / (2 * steps)) / 2), full + (taperH * i) / steps, full + (taperH * (i + 1)) / steps);
    }
  } else add(web(wall / 2), 0, totalH);

  const outer = box(xs[0], ys[0], X, Y), out = s.flange_out_mm;
  let face, rim;
  if (s.flange_all_lines) {
    face = web(wall / 2);
    const half = wall / 2 + out;
    // Square caps leave the four outer corners open, so fill those.
    rim = union([web(half), box(xs[0] - half, ys[0] - half, xs[0], ys[0]), box(X, ys[0] - half, X + half, ys[0]),
      box(xs[0] - half, Y, xs[0], Y + half), box(X, Y, X + half, Y + half)]);
    if (s.flange_corner_radius_mm > 0) rim = rim.intersection(roundCorners(outer.buffer(half, { join: MITRE }), s.flange_corner_radius_mm));
  } else {
    face = outer.buffer(wall / 2, { join: MITRE });
    rim = roundCorners(outer.buffer(out, { join: MITRE }), s.flange_corner_radius_mm).difference(face);
  }
  if (!rim.isEmpty) {
    add(rim, 0, rimH);
    // A brace where the wall meets the rim, so it is not a sharp corner.
    const braceOut = Math.min(s.flange_chamfer_mm, out), braceH = Math.min(s.flange_chamfer_mm, Math.max(0, totalH - rimH));
    const steps = Math.max(2, Math.ceil(braceH / 0.3));
    if (braceH > 0 && braceOut > 0) for (let i = 0; i < steps; i++) {
      const width = braceOut * (1 - (i + 0.5) / steps);
      if (width > 1e-6) add(face.buffer(width, { join: MITRE }).difference(face), rimH + (braceH * i) / steps, rimH + (braceH * (i + 1)) / steps);
    }
  }
  return { mesh: stack(slabs), height_mm: Y - ys[0] };
}

/** One closed mesh around everything the slabs cover. All of them share one
 * set of flat triangles, and each layer says which of those are solid. */
export function stack(slabs) {
  const round = (z) => Math.round(z * 1e4) / 1e4;
  slabs = slabs.map((s) => ({ shape: s.shape, z0: round(s.z0), z1: round(s.z1) })).filter((s) => s.z1 > s.z0 && s.shape.area > 0);
  const heights = [...new Set(slabs.flatMap((s) => [s.z0, s.z1]))].sort((a, b) => a - b);
  const sections = heights.slice(1).map((high, i) => union(slabs.filter((s) => s.z0 <= heights[i] && s.z1 >= high).map((s) => s.shape)));
  const regions = polygonize(union(sections.map((s) => s.boundary()), SNAP).parts);

  const points = [], byPlace = new Map(), faces = [], region = [];
  const pointAt = (x, y) => {
    const gx = Math.round(x / SNAP), gy = Math.round(y / SNAP), key = gx * 2 ** 26 + gy;
    let i = byPlace.get(key);
    if (i === undefined) { i = points.length / 2; byPlace.set(key, i); points.push(gx * SNAP, gy * SNAP); }
    return i;
  };
  // A region is inside or outside a section as a whole, so its largest
  // triangle speaks for it.
  const solid = regions.map((r, k) => {
    let most = 0, at = null;
    for (const t of r.triangles()) {
      const c = t.exterior.xy;
      const [a, b, d] = [pointAt(c[0], c[1]), pointAt(c[2], c[3]), pointAt(c[4], c[5])];
      const area = (points[2 * b] - points[2 * a]) * (points[2 * d + 1] - points[2 * a + 1]) - (points[2 * b + 1] - points[2 * a + 1]) * (points[2 * d] - points[2 * a]);
      faces.push(area < 0 ? [d, b, a] : [a, b, d]);
      region.push(k);
      if (Math.abs(area) > most) { most = Math.abs(area); at = [(c[0] + c[2] + c[4]) / 3, (c[1] + c[3] + c[5]) / 3]; }
    }
    return sections.map((s) => at !== null && s.containsXY(at[0], at[1]));
  });

  const n = points.length / 2, owner = new Map();
  faces.forEach(([a, b, c], f) => { owner.set(a * n + b, f); owner.set(b * n + c, f); owner.set(c * n + a, f); });
  const mesh = { points: [], faces: [] }, used = new Map();
  const vertex = (i, k) => {
    const key = k * n + i;
    let v = used.get(key);
    if (v === undefined) { v = mesh.points.length / 3; used.set(key, v); mesh.points.push(points[2 * i], points[2 * i + 1], heights[k]); }
    return v;
  };
  for (let k = 0; k < heights.length; k++) {
    faces.forEach((t, f) => {
      const above = k < sections.length && solid[region[f]][k], below = k > 0 && solid[region[f]][k - 1];
      const [a, b, c] = t;
      if (below && !above) mesh.faces.push(vertex(a, k), vertex(b, k), vertex(c, k));
      if (above && !below) mesh.faces.push(vertex(c, k), vertex(b, k), vertex(a, k));
      if (!above) return;
      // A wall stands wherever a solid triangle has no solid neighbour.
      for (const [p, q] of [[a, b], [b, c], [c, a]]) {
        const other = owner.get(q * n + p);
        if (other !== undefined && solid[region[other]][k]) continue;
        mesh.faces.push(vertex(p, k), vertex(q, k), vertex(q, k + 1), vertex(p, k), vertex(q, k + 1), vertex(p, k + 1));
      }
    });
  }
  return mesh;
}
