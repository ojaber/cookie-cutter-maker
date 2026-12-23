// Runs the jobs away from the page, so it stays responsive.

import { PictureError } from './errors.js';
import { loadGeos } from './geometry.js';
import { run } from './jobs.js';
import { loadManifold } from './solids.js';

const flat = loadGeos(), solid = loadManifold();
const report = (part, loaded) => loaded.then(() => postMessage({ part, ok: true }), () => postMessage({ part, ok: false }));
report('flat', flat);
report('solid', solid);

onmessage = async ({ data: { id, kind, input } }) => {
  try {
    await flat;
    if (kind === 'cutter') await solid;
    const result = run(kind, input);
    postMessage({ id, result }, result.stl ? [result.stl] : []);
  } catch (e) {
    postMessage({ id, error: e instanceof PictureError ? e.message : 'Something went wrong. Please try again.', detail: String(e && e.stack) });
  }
};
