// Draws words as a picture, which is then traced like any other.

const style = (id, name, weight = 400) => ({ id, name, weight });

// From plain to calligraphy.
const LATIN = [
  style('fredoka', 'Fredoka', 700),
  style('playfair-display', 'Playfair Display', 800),
  style('berkshire-swash', 'Berkshire Swash'),
  style('lobster', 'Lobster'),
  style('pacifico', 'Pacifico'),
  style('dancing-script', 'Dancing Script', 700),
  style('great-vibes', 'Great Vibes'),
  style('unifrakturcook', 'Unifraktur', 700),
];
const ARABIC = [
  style('amiri', 'Naskh (Amiri)', 700),
  style('katibeh', 'Katibeh'),
  style('aref-ruqaa', 'Ruqaa (Aref Ruqaa)', 700),
  style('noto-nastaliq-urdu', 'Nastaliq (Noto Nastaliq)', 700),
  style('reem-kufi', 'Kufi (Reem Kufi)', 700),
  style('rakkas', 'Rakkas'),
  style('lalezar', 'Lalezar'),
  style('marhey', 'Marhey', 700),
];
const ARABIC_RANGE = 'U+0600-06FF, U+0750-077F, U+0870-088E, U+0890-0891, U+0897-08E1, U+08E3-08FF, U+200C-200E, U+2010-2011, U+204F, U+2E41, U+FB50-FDFF, U+FE70-FE74, U+FE76-FEFC';
const IS_ARABIC = /[\u0600-\u06FF\u0750-\u077F\u0870-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]/;
const RIGHT_TO_LEFT = /^[^\p{L}]*[\p{Script=Arabic}\p{Script=Hebrew}]/u;

/** The styles that can write `text`. The Arabic ones know English letters too. */
export const stylesFor = (text) => (IS_ARABIC.test(text) ? ARABIC : LATIN);

export const linesOf = (text) => text.split('\n').map((line) => line.trim()).filter(Boolean);

const family = ({ id }) => `cutter-${id}`;
const fontAt = (s, px) => `${s.weight} ${px}px "${family(s)}"`;

const added = new Map();
/** Fetch what `text` needs of a style. Only the first time takes any time. */
export async function load(s, text) {
  if (!added.has(s.id)) {
    const face = (file, range) => new FontFace(family(s), `url(/static/fonts/${file}.woff2)`, { weight: String(s.weight), ...range });
    const faces = [face(s.id)];
    if (ARABIC.includes(s)) faces.push(face(`${s.id}-arabic`, { unicodeRange: ARABIC_RANGE }));
    faces.forEach((f) => document.fonts.add(f));
    added.set(s.id, faces);
  }
  const faces = added.get(s.id);
  try {
    await document.fonts.load(fontAt(s, 48), text);
  } catch (e) {
    // A font that failed stays failed, so the next try needs a new one.
    if (added.get(s.id) === faces) added.delete(s.id);
    faces.forEach((f) => document.fonts.delete(f));
    throw e;
  }
}

function write(ctx, s, px, line, x, y) {
  ctx.font = fontAt(s, px);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  ctx.direction = RIGHT_TO_LEFT.test(line) ? 'rtl' : 'ltr';
  ctx.fillText(line, x, y);
}

// Where the ink of a line really is, in letter sizes from its middle. The
// sizes a font gives for itself cut the swashes off calligraphy.
const PROBE = 48;
const measured = new Map();
function inkOf(s, line) {
  const key = `${s.id} ${line}`;
  if (measured.has(key)) return measured.get(key);
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.font = fontAt(s, PROBE);
  canvas.width = Math.ceil(ctx.measureText(line).width) + 6 * PROBE;
  canvas.height = 7 * PROBE;
  const w = canvas.width, h = canvas.height, x0 = Math.round(w / 2), y0 = 4 * PROBE;
  write(ctx, s, PROBE, line, x0, y0);
  const pixels = new Uint32Array(ctx.getImageData(0, 0, w, h).data.buffer);
  let left = w, right = -1, top = h, bottom = -1;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      if (!pixels[i]) continue;
      if (x < left) left = x;
      if (x > right) right = x;
      if (y < top) top = y;
      bottom = y;
    }
  }
  const ink = right < 0 ? null
    : { left: (left - x0) / PROBE, right: (right + 1 - x0) / PROBE, top: (top - y0) / PROBE, bottom: (bottom + 1 - y0) / PROBE };
  if (measured.size > 500) measured.clear();
  measured.set(key, ink);
  return ink;
}

const LINE_GAP = 0.15;

/** `text` in black, as big as fits in `width` by `height` pixels, or null if
 * there is nothing to see. `margin` is the share of white kept round it. The
 * style has to be loaded for this text first. */
export function draw(s, text, width, height, { margin = 0, background = '' } = {}) {
  const rows = linesOf(text).map((line) => ({ line, ink: inkOf(s, line) })).filter((r) => r.ink);
  if (!rows.length) return null;
  const across = Math.max(...rows.map(({ ink }) => ink.right - ink.left));
  const down = rows.reduce((sum, { ink }) => sum + ink.bottom - ink.top, LINE_GAP * (rows.length - 1));
  const edge = margin * Math.max(across, down);
  const px = Math.min(width / (across + 2 * edge), height / (down + 2 * edge));
  const canvas = document.createElement('canvas');
  canvas.width = Math.ceil(px * (across + 2 * edge));
  canvas.height = Math.ceil(px * (down + 2 * edge));
  const ctx = canvas.getContext('2d');
  if (background) {
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.fillStyle = '#000';
  let y = edge;
  for (const { line, ink } of rows) {
    write(ctx, s, px, line, canvas.width / 2 - (px * (ink.left + ink.right)) / 2, px * (y - ink.top));
    y += ink.bottom - ink.top + LINE_GAP;
  }
  return canvas;
}
