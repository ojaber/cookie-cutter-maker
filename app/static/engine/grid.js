// Grids: finding one in a picture, making one from numbers, drawing it.

import { extent } from './contours.js';
import { PictureError } from './errors.js';

const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const spread = (v) => { const m = mean(v); return Math.sqrt(mean(v.map((x) => (x - m) ** 2))); };

function peaks(totals) {
  const limit = 0.2 * totals.reduce((a, b) => Math.max(a, b), 0);
  if (!(limit > 0)) return [];
  const groups = [];
  totals.forEach((t, i) => {
    if (t < limit) return;
    const last = groups[groups.length - 1];
    if (last && i - last[last.length - 1] <= 3) last.push(i);
    else groups.push([i]);
  });
  return groups.map(mean);
}

function regular(lines) {
  const gaps = lines.slice(1).map((x, i) => x - lines[i]);
  return gaps.length > 0 && gaps.every((g) => g > 0) && spread(gaps) / mean(gaps) <= 0.3;
}

const latticeOf = (x_lines, y_lines) => ({
  x_lines, y_lines, bounds: [x_lines[0], y_lines[0], x_lines[x_lines.length - 1], y_lines[y_lines.length - 1]],
});

/** The lines of an evenly spaced grid drawn in `mask`. `values` replaces the
 * mask's ones when it has softened edges. */
export function findLattice(mask, w, h, values = mask) {
  const cols = new Float64Array(w), rows = new Float64Array(h);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) { cols[x] += values[i]; rows[y] += values[i]; }
  const x = peaks(cols), y = peaks(rows);
  if (x.length < 2 || y.length < 2) {
    throw new PictureError('Could not detect a regular grid. Try Single shape mode or thicken grid lines.');
  }
  if (!regular(x) || !regular(y)) {
    throw new PictureError('Grid line spacing is irregular. Try Single shape mode or use an evenly spaced grid.');
  }
  return latticeOf(x, y);
}

export function tryLattice(...args) {
  try { return findLattice(...args); } catch (e) { if (e instanceof PictureError) return null; throw e; }
}

const boxAreas = (contours) => contours.map((c) => { const [r0, c0, r1, c1] = extent(c); return (r1 - r0) * (c1 - c0); });

/** Loops of one size, which is what a grid's cells are. */
export function similarLoops(contours) {
  const areas = boxAreas(contours);
  return areas.length >= 4 && mean(areas) > 0 && spread(areas) / mean(areas) < 0.3;
}

export function gridHint(contours) {
  const boxes = boxAreas(contours).sort((a, b) => a - b);
  const outline = boxes.pop();
  if (!(outline > 0)) return null;
  const cells = boxes.filter((b) => b > 0.005 * outline);
  if (cells.length < 3 || spread(cells) > 0.3 * mean(cells) || cells.reduce((a, b) => a + b, 0) < 0.6 * outline) return null;
  return 'Is this a grid? Set Shape type to Grid.';
}

export function latticeSvg(lattice, w, h) {
  const norm = Math.max(w, h), f = (v) => v.toFixed(6);
  const at = (col, row) => [col / norm, (h - row) / norm].map(f);
  const [x0, y0, x1, y1] = lattice.bounds;
  const { x_lines: xs, y_lines: ys } = lattice;
  const line = ([ax, ay], [bx, by], colour) => `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="${colour}" stroke-width="0.004"/>`;
  const lines = [
    ...xs.map((x) => line(at(x, ys[0]), at(x, ys[ys.length - 1]), '#1f6feb')),
    ...ys.map((y) => line(at(xs[0], y), at(xs[xs.length - 1], y), '#7ee787')),
  ];
  const frame = [at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)].map((p) => p.join(',')).join(' ');
  const width = w / norm, height = h / norm;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 ${f(1 - height)} ${f(width)} ${f(height)}">
  <rect width="1" height="1" fill="white"/>
  <g transform="translate(0,1) scale(1,-1)">
    <polygon points="${frame}" fill="none" stroke="#e6edf3" stroke-width="0.005"/>
    ${lines.join('\n')}
  </g>
</svg>
`;
}

const MAX_CELLS = 40, MIN_CELL = 5, MAX_CELL = 300, MAX_GRID = 600;

/** A grid from numbers, with lines in exact millimetres. */
export function latticeFromSpec({ cols, rows, cell_w_mm: cw, cell_h_mm: ch }, margin = 0) {
  if (!(cols >= 1 && cols <= MAX_CELLS && rows >= 1 && rows <= MAX_CELLS)) {
    throw new PictureError(`Grid must be between 1×1 and ${MAX_CELLS}×${MAX_CELLS} cells.`);
  }
  for (const [side, v] of [['width', cw], ['height', ch]]) {
    if (!(v >= MIN_CELL && v <= MAX_CELL)) throw new PictureError(`Cell ${side} must be between ${MIN_CELL} and ${MAX_CELL} mm.`);
  }
  if (cols * cw > MAX_GRID || rows * ch > MAX_GRID) {
    throw new PictureError(`Grid footprint ${cols * cw}×${rows * ch} mm exceeds the ${MAX_GRID} mm maximum. Use fewer or smaller cells.`);
  }
  const lines = (n, size) => Array.from({ length: n + 1 }, (_, i) => margin + i * size);
  return latticeOf(lines(cols, cw), lines(rows, ch));
}
