// Runs the browser's engine on the jobs in a JSON file, for test_browser_engine.py.
import { readFileSync, writeFileSync } from 'node:fs';

const engine = new URL('../app/static/engine/', import.meta.url);
const load = (name) => import(new URL(name, engine));
const wasm = (name) => ({ wasmBinary: readFileSync(new URL(`vendor/${name}.wasm`, engine)) });
await (await load('geometry.js')).loadGeos(wasm('geos'));
await (await load('solids.js')).loadManifold(wasm('manifold'));
const { run } = await load('jobs.js');

const [, , jobs, answers] = process.argv;
const results = JSON.parse(readFileSync(jobs)).map(({ kind, input, pixels, model, cutter, stamp, stl }) => {
  try {
    if (pixels) input.picture.rgba = new Uint8ClampedArray(readFileSync(pixels));
    if (model) input.stl = Uint8Array.from(readFileSync(model)).buffer;
    const answer = kind === 'traced' ? input : run(kind, input);
    const made = run('cutter', { trace: answer.trace, settings: cutter });
    writeFileSync(stl, new Uint8Array(made.stl));
    const lines = answer.trace.lines ? run('stamp', { trace: answer.trace, settings: { ...cutter, ...stamp } }) : null;
    if (lines) writeFileSync(stl.replace(/\.stl$/, '-stamp.stl'), new Uint8Array(lines.stl));
    return { answer, info: made.info, stamp: lines && lines.info };
  } catch (e) {
    return { error: e.message, kind: e.constructor.name };
  }
});
writeFileSync(answers, JSON.stringify(results));
