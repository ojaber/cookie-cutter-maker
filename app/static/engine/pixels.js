// Pictures: from colours to the black and white mask that gets traced.
// A mask is a Uint8Array, 1 where the shape is.

import { PictureError } from './errors.js';

/** Blur like Pillow's GaussianBlur, which runs three box blurs each way. */
export function blur(channel, w, h, radius) {
  const f = Math.fround, passes = 3;
  const s2 = f(f(radius * radius) / passes);
  const l = Math.floor((f(Math.sqrt(12 * s2 + 1)) - 1) / 2);
  const size = f(l + f(f((2 * l + 1) * f(l * (l + 1) - f(3 * s2))) / f(6 * f(s2 - (l + 1) * (l + 1)))));
  const across = blurRows(channel, w, h, size, passes);
  return transpose(blurRows(transpose(across, w, h), h, w, size, passes), h, w);
}

function blurRows(src, w, h, size, passes) {
  const r = Math.floor(size);
  const whole = Math.floor(2 ** 24 / (size * 2 + 1));
  const part = Math.floor((2 ** 24 - (r * 2 + 1) * whole) / 2);
  const result = new Uint8Array(src.length), last = w - 1;
  // The line sits between copies of its end pixels, so nothing needs clamping.
  let from = new Uint8Array(w + 2 * r + 2), to = new Uint8Array(w + 2 * r + 2);
  for (let y = 0; y < h; y++) {
    from.set(src.subarray(y * w, y * w + w), r + 1);
    for (let p = 0; p < passes; p++) {
      from.fill(from[r + 1], 0, r + 1);
      from.fill(from[r + 1 + last], r + 1 + w);
      let sum = 0;
      for (let i = 0; i < 2 * r + 1; i++) sum += from[i];
      for (let x = 0; x < w; x++) {
        sum += from[x + 2 * r + 1] - from[x];
        to[x + r + 1] = (sum * whole + (from[x] + from[x + 2 * r + 2]) * part + 8388608) / 16777216;
      }
      [from, to] = [to, from];
    }
    result.set(from.subarray(r + 1, r + 1 + w), y * w);
  }
  return result;
}

function transpose(src, w, h) {
  const result = new Uint8Array(src.length);
  for (let y = 0; y < h; y++) for (let x = 0, i = y * w; x < w; x++) result[x * h + y] = src[i + x];
  return result;
}

const luma = (r, g, b) => (r * 19595 + g * 38470 + b * 7471 + 32768) >> 16;

/** A picture as separate red, green and blue, or one channel for a grey one. */
export function splitChannels(rgba, w, h) {
  const n = w * h;
  const r = new Uint8Array(n), g = new Uint8Array(n), b = new Uint8Array(n);
  let coloured = 0;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    r[i] = rgba[j]; g[i] = rgba[j + 1]; b[i] = rgba[j + 2];
    coloured |= (r[i] ^ g[i]) | (g[i] ^ b[i]);
  }
  return { w, h, channels: coloured ? [r, g, b] : [r] };
}

export function toGray({ channels: [r, g, b] }) {
  if (!g) return r;
  const gray = new Uint8Array(r.length);
  for (let i = 0; i < gray.length; i++) gray[i] = luma(r[i], g[i], b[i]);
  return gray;
}

export function blurPicture(pic, radius) {
  return { ...pic, channels: pic.channels.map((c) => blur(c, pic.w, pic.h, radius)) };
}

/* Dark bars around a screenshot */

const BAR_MAX = 70, PAPER_MIN = 185;

/** Rows of the light panel between two dark bars, or null. Strict, because a
 * design can have dark bands of its own. */
function panelRows(gray, w, h) {
  const edge = Math.max(2, Math.floor(w / 100));
  const dark = new Uint8Array(h), light = new Uint8Array(h);
  let top = -1, bottom = 0, count = 0;
  for (let y = 0; y < h; y++) {
    let lo = 255, hi = 0;
    for (let x = 0; x < edge; x++) {
      const a = gray[y * w + x], b = gray[y * w + w - 1 - x];
      lo = Math.min(lo, a, b);
      hi = Math.max(hi, a, b);
    }
    dark[y] = hi < BAR_MAX;
    light[y] = lo > PAPER_MIN;
    if (light[y]) { if (top < 0) top = y; bottom = y + 1; count++; }
  }
  if (count < 0.2 * h) return null;
  const share = (rows, a, b) => { let s = 0; for (let y = a; y < b; y++) s += rows[y]; return s / (b - a); };
  const minBar = 0.04 * h;
  if (top < minBar || h - bottom < minBar || !(share(light, top, bottom) > 0.98)) return null;
  if (Math.min(share(dark, 0, top), share(dark, bottom, h)) < 0.98) return null;
  // Step inside the seam, which resampling can leave a few rows of grey on.
  const inset = Math.max(1, Math.floor(h / 200));
  top += inset;
  bottom -= inset;
  if (bottom - top < 16) return null;
  const paper = (y) => { let s = 0; for (let x = 0; x < w; x++) s += gray[y * w + x] > PAPER_MIN; return s / w; };
  if (Math.min(paper(top), paper(bottom - 1)) < 0.99) return null;
  for (let i = top * w; i < bottom * w; i++) if (gray[i] < 128) return [top, bottom];
  return null;
}

function crop(pic, x0, y0, x1, y1) {
  const w = x1 - x0, h = y1 - y0;
  const channels = pic.channels.map((c) => {
    const part = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) part.set(c.subarray((y + y0) * pic.w + x0, (y + y0) * pic.w + x1), y * w);
    return part;
  });
  return { w, h, channels };
}

/** The picture without the bars a photo viewer puts around it, or null. */
export function trimDarkBars(pic) {
  let now = pic;
  const rows = panelRows(toGray(now), now.w, now.h);
  if (rows) now = crop(now, 0, rows[0], now.w, rows[1]);
  const cols = panelRows(transpose(toGray(now), now.w, now.h), now.h, now.w);
  if (cols) now = crop(now, cols[0], 0, cols[1], now.h);
  return now === pic ? null : now;
}

/* Connected areas and distances */

/** Number the connected areas of a mask from 1. `sizes[0]` is the rest. */
export function label(mask, w, h, diagonal = false) {
  const labels = new Int32Array(w * h), parent = [0];
  const root = (a) => { while (parent[a] !== a) a = parent[a] = parent[parent[a]]; return a; };
  const join = (a, b) => { a = root(a); b = root(b); if (a < b) parent[b] = a; else parent[a] = b; return Math.min(a, b); };
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      if (!mask[i]) continue;
      let l = x ? labels[i - 1] : 0;
      if (y) {
        const up = labels[i - w];
        if (up) l = l && l !== up ? join(l, up) : up;
        else if (diagonal) {
          const a = x ? labels[i - w - 1] : 0, b = x < w - 1 ? labels[i - w + 1] : 0;
          if (a) l = l && l !== a ? join(l, a) : a;
          if (b) l = l && l !== b ? join(l, b) : b;
        }
      }
      if (!l) { l = parent.length; parent.push(l); }
      labels[i] = l;
    }
  }
  const final = new Int32Array(parent.length);
  let n = 0;
  for (let a = 1; a < parent.length; a++) final[a] = parent[a] === a ? ++n : final[root(a)];
  const sizes = new Int32Array(n + 1);
  for (let i = 0; i < labels.length; i++) sizes[(labels[i] = final[labels[i]])]++;
  return { labels, n, sizes };
}

/** Squared distance from every pixel to the nearest one where `mask` is `to`. */
export function distances(mask, w, h, to) {
  const far = w + h, col = new Int32Array(w * h), result = new Float64Array(w * h);
  for (let x = 0; x < w; x++) {
    let d = far;
    for (let y = 0, i = x; y < h; y++, i += w) col[i] = d = mask[i] === to ? 0 : Math.min(far, d + 1);
    d = far;
    for (let y = h - 1, i = x + (h - 1) * w; y >= 0; y--, i -= w) { d = Math.min(d + 1, col[i]); col[i] = d; }
  }
  const s = new Int32Array(w), t = new Int32Array(w);
  for (let y = 0; y < h; y++) {
    const at = y * w;
    const f = (x, i) => (x - i) * (x - i) + col[at + i] * col[at + i];
    let q = 0;
    s[0] = t[0] = 0;
    for (let u = 1; u < w; u++) {
      while (q >= 0 && f(t[q], s[q]) > f(t[q], u)) q--;
      if (q < 0) { q = 0; s[0] = u; continue; }
      const i = s[q];
      const from = 1 + Math.floor((u * u - i * i + col[at + u] ** 2 - col[at + i] ** 2) / (2 * (u - i)));
      if (from < w) { q++; s[q] = u; t[q] = from; }
    }
    for (let u = w - 1; u >= 0; u--) {
      result[at + u] = f(u, s[q]);
      if (u === t[q]) q--;
    }
  }
  return result;
}

const grow = (mask, w, h, r) => distances(mask, w, h, 1).reduce((m, d, i) => { m[i] = d <= r * r; return m; }, new Uint8Array(w * h));
const shrink = (mask, w, h, r) => distances(mask, w, h, 0).reduce((m, d, i) => { m[i] = d > r * r; return m; }, new Uint8Array(w * h));

function removeSmall(mask, w, h, most, value) {
  const target = value ? mask : mask.map((v) => 1 - v);
  const { labels, sizes } = label(target, w, h);
  const result = mask.slice();
  for (let i = 0; i < result.length; i++) if (labels[i] && sizes[labels[i]] <= most) result[i] = 1 - value;
  return result;
}

/* What kind of picture is it? */

// The largest share of the picture one dash may cover.
const MAX_DASH = 0.02;

function looksDashed(gray, w, h) {
  const { n, sizes } = label(below(gray, 200), w, h, true);
  if (n < 8) return false;
  let most = 0, total = 0;
  for (let i = 1; i <= n; i++) { most = Math.max(most, sizes[i]); total += sizes[i]; }
  return most / total < 0.5 && most < MAX_DASH * gray.length;
}

/** Positions of the pixels in the four corners. */
function* corners(w, h) {
  const m = Math.max(10, Math.floor(Math.min(w, h) * 0.05));
  const xs = Math.min(m, w), ys = Math.min(m, h);
  for (const y0 of [0, h - ys]) for (const x0 of [0, w - xs]) {
    for (let y = y0; y < y0 + ys; y++) for (let x = x0; x < x0 + xs; x++) yield y * w + x;
  }
}

function classify(gray, w, h) {
  let ends = 0;
  for (let i = 0; i < gray.length; i++) ends += gray[i] < 50 || gray[i] >= 210;
  if (1 - ends / gray.length < 0.12) return looksDashed(gray, w, h) ? 'dashed' : 'binary';
  let n = 0, sum = 0, squares = 0;
  for (const i of corners(w, h)) { n++; sum += gray[i]; squares += gray[i] * gray[i]; }
  return Math.sqrt(Math.max(0, squares / n - (sum / n) ** 2)) < 28 ? 'simple_bg' : 'complex';
}

/* Masks */

const below = (gray, threshold) => {
  const mask = new Uint8Array(gray.length);
  for (let i = 0; i < mask.length; i++) mask[i] = gray[i] < threshold;
  return mask;
};

/** An outline drawn in dashes: thicken them until they close, fill, thin back. */
function dashedMask(gray, w, h, threshold) {
  const raw = below(gray, threshold);
  if (!raw.includes(1)) return null;
  const away = distances(raw, w, h, 1), space = new Uint8Array(w * h);
  const maxR = Math.max(12, Math.round(Math.min(w, h) * 0.05));
  for (let r = 2; r <= maxR; r++) {
    for (let i = 0; i < space.length; i++) space[i] = away[i] > r * r;
    const { labels, n, sizes } = label(space, w, h);
    const outside = new Uint8Array(n + 1);
    for (let x = 0; x < w; x++) outside[labels[x]] = outside[labels[x + (h - 1) * w]] = 1;
    for (let y = 0; y < h; y++) outside[labels[y * w]] = outside[labels[y * w + w - 1]] = 1;
    outside[0] = 0;
    let enclosed = 0;
    for (let i = 1; i <= n; i++) if (!outside[i]) enclosed += sizes[i];
    if (enclosed <= 0.5 * sizes[0]) continue;
    // A margin, so the edge of the picture counts as outside.
    const W = w + 2, padded = new Uint8Array(W * (h + 2));
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) padded[(y + 1) * W + x + 1] = outside[labels[y * w + x]] ? 0 : 1;
    const inner = distances(padded, W, h + 2, 0);
    let mask = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mask[y * w + x] = inner[(y + 1) * W + x + 1] > r * r;
    const small = Math.max(200, Math.floor((h * w) / 200));
    mask = removeSmall(removeSmall(mask, w, h, small, 1), w, h, 4 * small, 0);
    return mask.includes(1) ? mask : null;
  }
  return null;
}

function toLab(r, g, b) {
  const lin = (v) => ((v /= 255) > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92);
  const f = (v) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116);
  r = lin(r); g = lin(g); b = lin(b);
  const x = f((0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.95047);
  const y = f(0.212671 * r + 0.71516 * g + 0.072169 * b);
  const z = f((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

/** Whatever differs in colour from the corners. */
function plainBackgroundMask({ channels, w, h }, limit = 28) {
  const [r, g = channels[0], b = channels[0]] = channels;
  const at = [...corners(w, h)];
  const median = (c) => {
    const v = Uint8Array.from(at, (i) => c[i]).sort(), n = v.length;
    return (v[(n - 1) >> 1] + v[n >> 1]) / 2;
  };
  const back = toLab(median(r), median(g), median(b));
  let mask = new Uint8Array(w * h);
  let key = -1, same = 0;   // neighbours are often the same colour
  for (let i = 0; i < mask.length; i++) {
    const k = (r[i] << 16) | (g[i] << 8) | b[i];
    if (k !== key) {
      const c = toLab(r[i], g[i], b[i]);
      same = Math.hypot(c[0] - back[0], c[1] - back[1], c[2] - back[2]) > limit ? 1 : 0;
      key = k;
    }
    mask[i] = same;
  }
  mask = shrink(grow(mask, w, h, 5), w, h, 5);
  mask = grow(shrink(mask, w, h, 2), w, h, 2);
  return removeSmall(removeSmall(mask, w, h, 300, 1), w, h, 2000, 0);
}

/** Gaussian blur of a mask, mirrored at the edges. */
function soften(mask, w, h, sigma) {
  const reach = Math.floor(4 * sigma + 0.5), weights = [];
  for (let i = -reach; i <= reach; i++) weights.push(Math.exp(-0.5 * (i / sigma) ** 2));
  const total = weights.reduce((a, b) => a + b);
  const pass = (src, n, count, step, across) => {
    const dst = new Float32Array(src.length);
    const place = (x) => { while (x < 0 || x >= n) x = x < 0 ? -1 - x : 2 * n - 1 - x; return x; };
    for (let c = 0; c < count; c++) for (let x = 0; x < n; x++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * src[c * across + place(x + k - reach) * step];
      dst[c * across + x * step] = sum / total;
    }
    return dst;
  };
  return pass(pass(mask, h, w, w, 1), w, h, 1, w);
}

/** The dashes of what looked like a dashed outline do not close up. */
export class SeparatePieces extends PictureError {
  constructor() { super('This picture is in many separate pieces. Try one joined-up shape.'); }
}

/** Returns the mask, the kind of picture, and for a softened mask its values. */
export function foreground(pic, gray, mode, threshold) {
  const { w, h } = pic;
  if (mode === 'auto') mode = classify(gray, w, h);
  if (mode === 'binary') return { mode, mask: below(gray, threshold) };
  if (mode === 'dashed') {
    const mask = dashedMask(gray, w, h, threshold);
    if (!mask) throw new SeparatePieces();
    return { mode, mask, soft: soften(mask, w, h, 1.5) };
  }
  if (mode === 'simple_bg') return { mode, mask: plainBackgroundMask(pic) };
  throw new PictureError('This background is too busy. Try a picture on a plain background.');
}
