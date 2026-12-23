// A stamp for the lines inside a drawing: a plate that drops into the cutter,
// with the lines raised on it. The same shape as cutter_pipeline/stamp.py makes.

import { cookieShape } from './cutter.js';
import { PictureError } from './errors.js';
import { largest, union } from './geometry.js';
import { stack } from './gridcutter.js';

const PLATE = 3;
// Between the stamp and the cutter, all the way round.
const GAP = 0.5;
// Thinner lines than this break off, and dough gets stuck in smaller gaps.
const MIN_LINE = 1, MIN_GAP = 0.6;
const MARGIN = 0.4;

/** The stamp that goes with a cutter made from the same settings. It lies on
 * its back, so it prints without supports. */
export function stamp(outline, lines, s) {
  const { cookie, scale } = cookieShape(outline, s.width_mm, Math.max(s.cleanup_mm, s.tip_smooth_mm));
  const plate = largest(cookie.buffer(-GAP).polygons), nothing = 'There are no lines inside this shape.';
  if (!plate || !lines.length) throw new PictureError(nothing);

  let raised = union(lines.map((line) => {
    const g = line.scaled(scale), width = (2 * g.area) / g.length;   // of a long thin shape
    return width < MIN_LINE ? g.buffer((MIN_LINE - width) / 2) : g;
  }));
  raised = raised.buffer(MIN_GAP / 2).buffer(-MIN_GAP / 2).intersection(plate.buffer(-MARGIN));
  if (s.keep_holes) for (const hole of outline.interiors) raised = raised.difference(hole.asPolygon.scaled(scale).buffer(MIN_LINE));
  const kept = raised.polygons.filter((g) => g.area >= MIN_LINE ** 2 / 2);
  if (!kept.length) throw new PictureError(nothing);

  const top = PLATE + Math.max(0.5, s.stamp_h_mm);
  return { mesh: stack([{ shape: plate, z0: 0, z1: PLATE }, { shape: union(kept), z0: 0, z1: top }]) };
}
