// Lines around the shapes in a picture. Points are flat [row, column, …].

/** Where the values cross `level`, as scikit-image's find_contours gives it:
 * one way round a shape, the other way round a hole, in reading order. */
export function findContours(v, w, h, level) {
  // A crossing lies on the side between two pixels, which numbers it: twice
  // the pixel, plus one if the other pixel is below and not to the right.
  let from = new Int32Array(4096), to = new Int32Array(4096), n = 0;
  const add = (a, b) => {
    if (n === from.length) {
      const f = new Int32Array(2 * n), t = new Int32Array(2 * n);
      f.set(from); t.set(to);
      from = f; to = t;
    }
    from[n] = a;
    to[n++] = b;
  };
  for (let r = 0; r < h - 1; r++) {
    let i = r * w;
    let left = (v[i] > level) | ((v[i + w] > level) << 2);
    for (let c = 0; c < w - 1; c++, i++) {
      const right = (v[i + 1] > level) | ((v[i + w + 1] > level) << 2);
      const kind = left | (right << 1);
      left = right;
      if (kind === 0 || kind === 15) continue;
      const T = 2 * i, B = 2 * (i + w), L = 2 * i + 1, R = 2 * (i + 1) + 1;
      switch (kind) {
        case 1: add(T, L); break;
        case 2: add(R, T); break;
        case 3: add(R, L); break;
        case 4: add(L, B); break;
        case 5: add(T, B); break;
        case 6: add(R, T); add(L, B); break;
        case 7: add(R, B); break;
        case 8: add(B, R); break;
        case 9: add(T, L); add(B, R); break;
        case 10: add(B, T); break;
        case 11: add(B, L); break;
        case 12: add(L, R); break;
        case 13: add(T, R); break;
        case 14: add(L, T); break;
      }
    }
  }

  const next = new Int32Array(2 * w * h), entered = new Uint8Array(2 * w * h);
  for (let s = 0; s < n; s++) { next[from[s]] = s + 1; entered[to[s]] = 1; }
  const used = new Uint8Array(n), found = [];
  const follow = (first) => {
    const points = [from[first]];
    let lowest = first, highest = first;
    for (let s = first; s >= 0 && !used[s]; s = next[to[s]] - 1) {
      used[s] = 1;
      points.push(to[s]);
      if (s < lowest) lowest = s;
      if (s > highest) highest = s;
    }
    return { points, lowest, highest };
  };
  for (let s = 0; s < n; s++) if (!entered[from[s]]) found.push(follow(s));   // cut off by the edge
  for (let s = 0; s < n; s++) {
    if (used[s]) continue;
    const loop = follow(s);
    // A loop starts where its last line, in reading order, ends.
    const ring = loop.points.slice(1), start = ring.indexOf(to[loop.highest]);
    loop.points = [...ring.slice(start), ...ring.slice(0, start + 1)];
    found.push(loop);
  }
  found.sort((a, b) => a.lowest - b.lowest);

  return found.map(({ points }) => {
    const line = new Float64Array(2 * points.length);
    points.forEach((p, k) => {
      const i = p >> 1, down = p & 1, a = v[i], b = v[down ? i + w : i + 1];
      const share = a === b ? 0 : (level - a) / (b - a), r = Math.floor(i / w);
      line[2 * k] = down ? r + share : r;
      line[2 * k + 1] = down ? i - r * w : i - r * w + share;
    });
    return line;
  });
}

export const isClosed = (c) => c[0] === c[c.length - 2] && c[1] === c[c.length - 1];

function averaged(values, width, sigma) {
  const n = values.length / width, reach = Math.floor(4 * sigma + 0.5);
  const weights = [];
  for (let i = -reach; i <= reach; i++) weights.push(Math.exp(-0.5 * (i / sigma) ** 2));
  const total = weights.reduce((a, b) => a + b);
  const result = new Float64Array(values.length);
  for (let i = 0; i < n; i++) for (let d = 0; d < width; d++) {
    let sum = 0;
    for (let k = -reach; k <= reach; k++) sum += weights[k + reach] * values[((((i + k) % n) + n) % n) * width + d];
    result[i * width + d] = sum / total;
  }
  return result;
}

// How far smoothing may move a line, in pixels. An edge traced from its grey
// pixels has hardly any stairs, so it needs less room than a black and white one.
export const STAIRS = 0.7, GREY_STAIRS = 0.3;

/** Take the pixel stairs out of a contour. Averaging along the line removes
 * them, but only where that moves it less than `limit`, which keeps points,
 * corners and small curves where they are. */
export function smoothContour(contour, limit = STAIRS) {
  if (contour.length < 16 || !isClosed(contour)) return contour;
  const ring = contour.subarray(0, contour.length - 2), n = ring.length / 2;
  let smooth = ring;
  for (const reach of [1.5, 4, 10]) {
    const flatter = averaged(ring, 2, reach);
    const near = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const moved = Math.hypot(flatter[2 * i] - smooth[2 * i], flatter[2 * i + 1] - smooth[2 * i + 1]);
      near[i] = Math.min(1, Math.max(0, 2 * (1 - moved / limit)));
    }
    const use = averaged(near, 1, Math.max(reach / 2, 0.8));
    smooth = smooth.map((v, k) => v + (flatter[k] - v) * use[k >> 1]);
  }
  const closed = new Float64Array(contour.length);
  closed.set(smooth);
  closed.set(smooth.subarray(0, 2), contour.length - 2);
  return closed;
}

export function pointInside(row, col, contour) {
  let inside = false;
  for (let i = 0, j = contour.length - 2; i < contour.length; j = i, i += 2) {
    const r = contour[i], c = contour[i + 1], r2 = contour[j], c2 = contour[j + 1];
    if ((c > col) !== (c2 > col) && row < ((r2 - r) * (col - c)) / (c2 - c) + r) inside = !inside;
  }
  return inside;
}

export function extent(contour) {
  let r0 = Infinity, c0 = Infinity, r1 = -Infinity, c1 = -Infinity;
  for (let i = 0; i < contour.length; i += 2) {
    if (contour[i] < r0) r0 = contour[i];
    if (contour[i] > r1) r1 = contour[i];
    if (contour[i + 1] < c0) c0 = contour[i + 1];
    if (contour[i + 1] > c1) c1 = contour[i + 1];
  }
  return [r0, c0, r1, c1];
}
