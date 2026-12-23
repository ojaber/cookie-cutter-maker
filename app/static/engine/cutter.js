// A cutter around one outline. The same shape as cutter_pipeline/stl_cutter.py
// and cutouts.py make.

import { PictureError } from './errors.js';
import { box, largest, MITRE, polygon, union } from './geometry.js';
import { combine, taperedSolid } from './solids.js';

export const MIN_WALL = 0.45;
// One line of a 0.25 mm nozzle. A 0.4 mm one prints it as about 0.4.
export const MIN_EDGE = 0.25;
// How far the brace on the rim runs on into the wall, so the two become one.
const OVERLAP = 0.2;
// The narrowest space outside the cookie worth keeping open.
const MIN_POCKET = 2;

export function roundCorners(shape, r) {
  if (r <= 0) return shape;
  const opened = shape.buffer(-r).buffer(r);
  return opened.isEmpty || opened.area < 0.6 * shape.area ? shape : opened;
}

const hasHole = (shape) => shape.polygons.some((g) => g.interiors.length);

/** Round the inner corners of `shape`. The wall has to reach into them, and it
 * would end in a sliver. */
function fillTightCorners(shape, r) {
  if (r <= 0) return shape;
  const filled = shape.buffer(r).buffer(-r);
  if (!hasHole(filled)) return filled;
  // That also shut a gap leading to a space, like the mouth of a C, and the
  // space would be lost. Leave those gaps as they are.
  const closed = largest(filled.polygons), outer = closed.exterior, inner = closed.interiors;
  const shut = filled.difference(shape).polygons
    .filter((g) => g.distance(outer) < 1e-6 && inner.some((ring) => g.distance(ring) < 1e-6));
  const opened = filled.difference(union(shut)).buffer(0);
  return hasHole(opened) ? shape : opened;
}

/** The slope that joins the wall to the rim. */
function brace(wall, z, height, out, thickness) {
  if (height <= 0 || out <= 0) return null;
  // In a narrow gap the two sides would meet and put a floor across the space
  // behind it. Make the brace smaller instead.
  while (hasHole(wall.buffer(1.1 * out))) {
    out /= 2;
    height /= 2;
    if (out < OVERLAP / 4) return null;
  }
  const inside = Math.min(OVERLAP, thickness / 3);
  const tip = largest(wall.buffer(-inside).polygons);
  return tip && taperedSolid(wall.buffer(out), tip, z, z, z + height * (1 + inside / out));
}

/** What to take out where the wall runs all the way round a space outside the
 * cookie, like the middle of a C with a narrow mouth. */
function pocketCuts(wall, rim, slope, rimH, straightH, totalH) {
  const cuts = [];
  for (const ring of wall.interiors) for (const space of polygon(ring.xy).buffer(0).polygons) {
    if (space.buffer(-MIN_POCKET / 2).isEmpty) continue;
    const past = 0.1 * (totalH - straightH);   // runs on for a clean cut
    const wider = slope > 0 && past > 0 ? space.buffer(1.1 * slope) : null;
    const top = totalH + (wider ? past : 1);
    cuts.push(taperedSolid(space, wider, rimH, wider ? straightH : top, top));
  }
  if (rimH > 0) for (const ring of rim.interiors) for (const g of polygon(ring.xy).buffer(0).polygons) {
    cuts.push(taperedSolid(g, null, -1, rimH + OVERLAP, rimH));
  }
  return cuts;
}

/* Holes in the cookie, each with its own wall, and bars that hold the walls */

const MIN_DOUGH = 2, MIN_OPENING = 1, BAR = 3;

function usableHoles(holes, cookie, wall) {
  const room = cookie.buffer(-MIN_DOUGH), usable = [];
  for (const hole of [...holes].sort((a, b) => b.area - a.area)) {
    if (hole.buffer(-(wall + MIN_OPENING / 2)).isEmpty || !room.contains(hole)) continue;
    if (usable.every((other) => hole.distance(other) >= MIN_DOUGH)) usable.push(hole);
  }
  return usable;
}

function bars(hole, reach) {
  const centre = hole.centroid(), middle = hole.contains(centre) ? centre : hole.pointInside();
  const [x, y] = middle.xy, [x0, y0, x1, y1] = reach.bounds, half = BAR / 2;
  // A strip can leave a curved shape and come back in. Only the stretch
  // through the hole is needed.
  return [box(x0, y - half, x1, y + half), box(x - half, y0, x + half, y1)]
    .flatMap((strip) => strip.intersection(reach).polygons)
    .filter((p) => p.distance(middle) === 0);
}

function holeSolids(holes, reach, { wall, tip, totalH, taperH, barH }) {
  const walls = holes.map((h) => taperedSolid(h, null, 0, totalH, totalH));
  const hollows = holes.flatMap((h) => h.buffer(-wall).polygons).map((middle) => (taperH > 0 && tip < wall
    ? taperedSolid(middle, middle.buffer(1.1 * (wall - tip)), -1, totalH - taperH, totalH + 0.1 * taperH)
    : taperedSolid(middle, null, -1, totalH + 1, totalH + 1)));
  // Never more than half the height, or the bars would press into the dough.
  const high = Math.min(Math.max(barH, 2), totalH / 2);
  return { walls, hollows, bars: holes.flatMap((h) => bars(h, reach)).map((b) => taperedSolid(b, null, 0, high, high)) };
}

const ringToMm = (ring, scale, smooth) => fillTightCorners(polygon(ring.xy.map((v) => v * scale)).buffer(0), smooth);

/** The cookie itself in millimetres, and how much bigger that is. */
export function cookieShape(outline, width, smooth) {
  const [x0, , x1] = outline.bounds, scale = width / (x1 - x0);
  const cookie = largest(ringToMm(outline.exterior, scale, smooth).polygons)?.filled;
  if (!cookie) throw new PictureError('Invalid polygon bounds');
  return { cookie, scale };
}

/** The cookie is `outline`, `width_mm` wide, and the wall stands around it. */
export function outlineCutter(outline, s) {
  const shape = outline.buffer(0), totalH = s.total_h_mm;
  if (shape.isEmpty) throw new PictureError('Empty polygon');
  const wallMm = Math.max(s.wall_mm, MIN_WALL), rimH = Math.max(0, Math.min(s.flange_h_mm, totalH));
  const whole = shape.isPolygon ? shape : largest(shape.polygons), smooth = Math.max(s.cleanup_mm, s.tip_smooth_mm);
  const { cookie, scale } = cookieShape(whole, s.width_mm, smooth);
  const wall = cookie.buffer(wallMm);

  // Sharp outer corners by default, rounded only by their own slider.
  const rim = wall.buffer(s.flange_out_mm, { join: MITRE, mitre: 2 }).buffer(0);
  const outerRim = roundCorners(rim.filled, s.flange_corner_radius_mm);

  const taperH = Math.max(0, Math.min(s.cutting_wall_h_mm, totalH));
  const edgeMm = Math.min(Math.max(s.bottom_wall_mm, MIN_EDGE), wallMm);
  // The side facing the cookie is one straight cut from top to bottom. All
  // the shaping happens on the outside.
  const slope = taperH > 0 ? wallMm - edgeMm : 0, straightH = slope > 0 ? totalH - taperH : totalH;
  const outside = wall.filled;
  const solids = [taperedSolid(outside, slope > 0 ? outside.buffer(-slope) : null, 0, straightH, totalH)];
  const hasRim = s.flange_out_mm > 0 && rimH > 0;
  if (hasRim) {
    solids.push(taperedSolid(outerRim, null, 0, rimH, rimH));
    const joint = brace(outside, rimH, Math.min(s.flange_chamfer_mm, totalH - rimH), Math.min(s.flange_chamfer_mm, s.flange_out_mm), wallMm);
    if (joint) solids.push(joint);
  }
  const cuts = pocketCuts(wall, rim, slope, hasRim ? rimH : -1, straightH, totalH);
  cuts.push(taperedSolid(cookie, null, -1, totalH + 1, totalH + 1));
  let mesh = combine(solids, cuts);

  const inner = whole.interiors;
  if (!s.keep_holes) return { mesh };
  const holes = usableHoles(inner.map((ring) => ringToMm(ring, scale, smooth)).filter((h) => h.isPolygon), cookie, wallMm);
  if (holes.length) {
    const extra = holeSolids(holes, cookie.buffer(wallMm / 2), { wall: wallMm, tip: edgeMm, totalH, taperH, barH: rimH });
    mesh = combine([combine([mesh, ...extra.walls], extra.hollows), ...extra.bars]);
  }
  return { mesh, holes_kept: holes.length, holes_left_out: inner.length - holes.length };
}
