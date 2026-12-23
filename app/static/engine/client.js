// The page's side of the engine. `post` takes what the page would send to the
// server and gives back what the server would answer.

let worker = null, last = 0;
// Outlines need one library ("flat"), and cutters a second one ("solid").
let loaded = {}, parts = 0;
const jobs = new Map();

function start() {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  const tell = {};
  parts = 0;
  for (const part of ['flat', 'solid']) loaded[part] = new Promise((resolve) => { tell[part] = resolve; });
  worker.onmessage = ({ data }) => {
    if (data.part) { parts++; tell[data.part](data.ok); return; }
    const job = jobs.get(data.id);
    if (!job) return;
    jobs.delete(data.id);
    if (data.error) { console.warn(data.detail); job.reject(new Error(data.error)); } else job.resolve(data.result);
  };
  worker.onerror = () => {
    tell.flat(false);
    tell.solid(false);
    stop('Something went wrong. Please try again.');
  };
}

function stop(message) {
  if (worker) worker.terminate();
  worker = null;
  for (const job of jobs.values()) job.reject(new Error(message));
  jobs.clear();
}

const TOO_LONG = 120000;

async function ask(kind, input, transfer = []) {
  if (!worker) start();
  const id = ++last;
  const timer = setTimeout(() => jobs.has(id) && stop('This took too long. Please try again.'), TOO_LONG);
  try {
    return await new Promise((resolve, reject) => {
      jobs.set(id, { resolve, reject });
      worker.postMessage({ id, kind, input }, transfer);
    });
  } finally {
    clearTimeout(timer);
  }
}

const MAX_PIXELS = 50e6;
// More than this adds time and no detail.
const TRACE_PIXELS = 2e6;

async function readPicture(file) {
  let image;
  try {
    image = await createImageBitmap(file, { colorSpaceConversion: 'none' });
  } catch (e) {
    throw new Error('That file is not a valid image.');
  }
  const pixels = image.width * image.height;
  if (pixels > MAX_PIXELS) throw new Error(`That image has too many pixels (over ${MAX_PIXELS / 1e6} megapixels). Try a smaller one.`);
  const scale = Math.min(1, Math.sqrt(TRACE_PIXELS / pixels));
  const w = Math.max(1, Math.floor(image.width * scale)), h = Math.max(1, Math.floor(image.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff';   // transparent areas are background, not black
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, 0, 0, w, h);
  image.close();
  return { rgba: ctx.getImageData(0, 0, w, h).data, w, h, scale };
}

const TEXT = new Set(['name', 'topology', 'extraction_mode']);

/** The form's fields, with numbers and yes/no answers as such. */
function fields(form) {
  const values = {};
  for (const [key, value] of form) {
    if (typeof value !== 'string') continue;
    values[key] = TEXT.has(key) ? value : value === 'true' || value === 'false' ? value === 'true' : Number(value);
  }
  return values;
}

const answers = {
  async '/trace/from-png'(form) {
    const picture = await readPicture(form.get('file'));
    return ask('picture', { picture, settings: fields(form) }, [picture.rgba.buffer]);
  },
  async '/trace/from-stl'(form) {
    const stl = await form.get('file').arrayBuffer();
    return ask('model', { stl, settings: fields(form) }, [stl]);
  },
  '/trace/from-grid': (form) => ask('grid', fields(form)),
  '/stl/generate': (form) => build('cutter', form),
  '/stl/stamp': (form) => build('stamp', form),
};

async function build(kind, form) {
  const trace = JSON.parse(await form.get('trace').text());
  const { stl, info } = await ask(kind, { trace, settings: fields(form) });
  return { blob: new Blob([stl], { type: 'model/stl' }), info };
}

/** Whether this browser can do the job itself. */
export async function handles(url) {
  if (!answers[url]) return false;
  if (!worker) start();
  return await loaded.flat && (url !== '/stl/generate' || loaded.solid);
}

export const post = (url, form) => answers[url](form);

// A phone short of memory drops the biggest background pages first, so hand
// back the engine's while nobody is looking.
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) { if (!worker) start(); return; }
  if (!worker || parts < 2 || jobs.size) return;
  worker.terminate();
  worker = null;
});

start();
