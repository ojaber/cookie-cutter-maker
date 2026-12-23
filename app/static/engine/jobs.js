// The things the page asks for. Each answers with what the server's
// endpoint of the same kind sends back, so the page cannot tell them apart.

import { outlineCutter } from './cutter.js';
import { freeShapes, polygon } from './geometry.js';
import { latticeFromSpec, latticeSvg } from './grid.js';
import { gridCutter } from './gridcutter.js';
import { traceModel } from './model.js';
import { toStl } from './solids.js';
import { stamp } from './stamp.js';
import { tracePicture } from './trace.js';

const pairs = (ring) => { const xy = ring.xy; return Array.from({ length: xy.length / 2 }, (_, i) => [xy[2 * i], xy[2 * i + 1]]); };

function gridFields(spec) {
  return { grid_spec: spec, grid_width_mm: spec.cols * spec.cell_w_mm, grid_height_mm: spec.rows * spec.cell_h_mm };
}

function summary(t) {
  const { topology, topology_requested, topology_detected, contour_count, cols, rows } = t;
  return {
    topology, topology_requested, topology_detected, contour_count, cols, rows,
    ...(t.grid_hint && { grid_hint: t.grid_hint }), ...(t.grid_spec && gridFields(t.grid_spec)),
  };
}

function answer({ traced: { outline, lines, ...traced }, svg, border = 0, drawing }) {
  const rings = (g) => [g.exterior, ...g.interiors].map(pairs);
  if (outline) traced.polygon = { type: 'Polygon', coordinates: rings(outline) };
  // A tenth of a pixel is plenty, and it keeps the trace small.
  if (lines?.length) traced.lines = lines.map((g) => rings(g).map((ring) => ring.map((p) => p.map((v) => Math.round(v * 1e5) / 1e5))));
  return {
    trace: traced, svg, extraction_mode: traced.extraction_mode, border, ...summary(traced),
    ...(drawing && { drawing }), ...(traced.extraction_warning && { warning: traced.extraction_warning }),
  };
}

/** Turns the rings of a trace into polygons, flipped left to right if asked. */
function reader(trace, mirror) {
  const xs = trace.polygon.coordinates[0].map((p) => p[0]);
  const across = xs.reduce((a, b) => Math.max(a, b)) + xs.reduce((a, b) => Math.min(a, b));
  return (rings) => {
    const [shell, ...holes] = rings.map((ring) => ring.flatMap(([x, y]) => [mirror ? across - x : x, y]));
    return polygon(shell, holes);
  };
}

const jobs = {
  picture: ({ picture, settings }) => answer(tracePicture(picture, settings)),

  model({ stl, settings }) {
    const result = traceModel(stl, settings);
    return { ...answer(result), source_width_mm: result.size[0], source_height_mm: result.size[1] };
  },

  grid({ cols, rows, cell_w_mm, cell_h_mm }) {
    const spec = { cols, rows, cell_w_mm, cell_h_mm: cell_h_mm > 0 ? cell_h_mm : cell_w_mm };
    // A little room, so the preview's frame does not touch the edge.
    const w = cols * spec.cell_w_mm, h = rows * spec.cell_h_mm, pad = 0.04 * Math.max(w, h, 1);
    const lattice = latticeFromSpec(spec, pad);
    const traced = {
      topology: 'lattice', topology_requested: 'lattice', topology_detected: 'lattice', contour_count: 0, cols, rows,
      grid_hint: null, extraction_mode: 'grid', extraction_warning: '', grid_spec: spec, lattice,
    };
    return answer({ traced, svg: latticeSvg(lattice, w + 2 * pad, h + 2 * pad) });
  },

  cutter({ trace, settings }) {
    const spec = trace.grid_spec, lattice = trace.lattice;
    let built;
    if (lattice) {
      let { x_lines, y_lines, bounds: [x0, y0, x1, y1] } = lattice;
      if (settings.mirror) x_lines = x_lines.map((x) => x0 + x1 - x).reverse();
      built = gridCutter({ x_lines, y_lines, bounds: [x0, y0, x1, y1] }, spec ? { ...settings, width_mm: gridFields(spec).grid_width_mm } : settings);
    } else {
      built = outlineCutter(reader(trace, settings.mirror)(trace.polygon.coordinates), settings);
    }
    const { mesh, ...info } = built, { stl, ...footprint } = toStl(mesh);
    return {
      stl,
      info: { extraction_mode: trace.extraction_mode, ...summary(trace), ...info, ...footprint, ...(trace.extraction_warning && { warning: trace.extraction_warning }) },
    };
  },

  stamp({ trace, settings }) {
    const read = reader(trace, settings.mirror);
    const { stl, ...info } = toStl(stamp(read(trace.polygon.coordinates), (trace.lines || []).flatMap((rings) => read(rings).buffer(0).polygons), settings).mesh);
    return { stl, info };
  },
};

export function run(kind, input) {
  try {
    return jobs[kind](input);
  } finally {
    freeShapes();
  }
}
