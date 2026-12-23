// A border round the drawing, which joins separate pieces into one cookie.
// The same rules as cutter_pipeline/border.py.

import { largest, totalBounds, union } from './geometry.js';

export const MAX_BORDER = 15;
const LEAST = 3, MOST = 8, STEP = 0.5;
// The narrowest bridge between two parts that will hold in dough.
const BRIDGE = 7;

const longest = (parts) => {
  const [x0, y0, x1, y1] = totalBounds(parts);
  return Math.max(x1 - x0, y1 - y0);
};

/** The outline `percent` round `parts`, and the parts it holds. */
export function addBorder(parts, percent, segments = 16) {
  const share = percent / 100;
  for (;;) {
    const width = (share * longest(parts)) / (1 - 2 * share);
    // Going out further and coming back fills the nooks between letters.
    const nook = 1.2 * width;
    const grown = union(parts.map((p) => p.simplify(0.02 * width).buffer(width + nook, { segments })))
      .buffer(-nook, { segments });
    const groups = grown.polygons.map((outline) => ({ outline, inside: parts.filter((p) => outline.intersects(p)) }));
    const best = largest(groups, (g) => g.inside.reduce((sum, p) => sum + p.filled.area, 0));
    if (best.inside.length === parts.length) return best;
    parts = best.inside;
  }
}

export const holds = (inside, parts) => parts.every((p) => inside.includes(p));

/** The smallest border that makes one sound cookie of the first `main` parts
 * and any smaller ones near them, or null. */
export function joiningBorder(parts, main) {
  const rough = parts.map((p) => p.simplify(0.002));
  const joins = (percent) => {
    const { outline, inside } = addBorder(rough, percent, 4);
    if (!holds(inside, rough.slice(0, main))) return false;
    const sound = outline.buffer((-BRIDGE / 200) * longest([outline]), { segments: 4 });
    return sound.polygons.some((g) => inside.every((p) => g.intersects(p)));
  };
  let low = Math.ceil(LEAST / STEP), high = Math.floor(MOST / STEP);
  if (!joins(high * STEP)) return null;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (joins(middle * STEP)) high = middle;
    else low = middle + 1;
  }
  return high * STEP;
}
