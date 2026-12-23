// Flat shapes. A thin layer over GEOS, the library the server uses by way of
// shapely, so both cut the same outline.
//
// Everything made during a job stays in GEOS's memory until `freeShapes`.

import initGeos from './vendor/geos.js';

let geos = null, M = null, out = 0;
let made = [];
const bufferParams = new Map(), prepared = new Map();

export async function loadGeos(options) {
  if (geos) return;
  geos = await initGeos(options);
  M = geos.Module;
  out = M._malloc(8);
}

export function freeShapes() {
  for (const p of prepared.values()) geos.GEOSPreparedGeom_destroy(p);
  prepared.clear();
  for (const p of made) geos.GEOSGeom_destroy(p);
  made = [];
}

export const ROUND = 1, MITRE = 2;
const ROUND_CAP = 1, FLAT_CAP = 2;
const POLYGON = 3, COLLECTION = 7;

function own(ptr) {
  if (!ptr) throw new Error('Geometry failed.');
  made.push(ptr);
  return new Shape(ptr);
}

function number(fn, ...args) {
  if (!fn(...args, out)) throw new Error('Geometry failed.');
  return M.HEAPF64[out >> 3];
}

function yes(answer) {
  if (answer > 1) throw new Error('Geometry failed.');
  return answer === 1;
}

function sequence(xy) {
  const p = M._malloc(xy.length * 8);
  M.HEAPF64.set(xy, p >> 3);
  const seq = geos.GEOSCoordSeq_copyFromBuffer(p, xy.length / 2, 0, 0);
  M._free(p);
  return seq;
}

function pointers(list) {
  const p = M._malloc(Math.max(4, list.length * 4));
  M.HEAPU32.set(list, p >> 2);
  return p;
}

/** Points are flat [x0, y0, x1, y1, …], and a ring repeats its first point. */
function closed(xy) {
  const n = xy.length;
  if (xy[0] === xy[n - 2] && xy[1] === xy[n - 1]) return xy;
  const ring = new Float64Array(n + 2);
  ring.set(xy);
  ring[n] = xy[0];
  ring[n + 1] = xy[1];
  return ring;
}

export function polygon(shell, holes = []) {
  const rings = holes.map((h) => geos.GEOSGeom_createLinearRing(sequence(closed(h))));
  const list = pointers(rings);
  const ptr = geos.GEOSGeom_createPolygon(geos.GEOSGeom_createLinearRing(sequence(closed(shell))), list, rings.length);
  M._free(list);
  return own(ptr);
}

export const line = (xy) => own(geos.GEOSGeom_createLineString(sequence(xy)));
export const point = (x, y) => own(geos.GEOSGeom_createPointFromXY(x, y));
export const box = (x0, y0, x1, y1) => polygon([x1, y0, x1, y1, x0, y1, x0, y0]);

function collection(shapes) {
  const list = pointers(shapes.map((s) => geos.GEOSGeom_clone(s.ptr)));
  const ptr = geos.GEOSGeom_createCollection(COLLECTION, list, shapes.length);
  M._free(list);
  return own(ptr);
}

export function union(shapes, grid = 0) {
  const all = collection(shapes);
  return own(grid ? geos.GEOSUnaryUnionPrec(all.ptr, grid) : geos.GEOSUnaryUnion(all.ptr));
}

/** The areas a set of lines fences in. */
export function polygonize(lines) {
  const list = pointers(lines.map((l) => l.ptr));
  const ptr = geos.GEOSPolygonize(list, lines.length);
  M._free(list);
  return own(ptr).parts;
}

export function totalBounds(shapes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of shapes) {
    const b = s.bounds;
    x0 = Math.min(x0, b[0]); y0 = Math.min(y0, b[1]); x1 = Math.max(x1, b[2]); y1 = Math.max(y1, b[3]);
  }
  return [x0, y0, x1, y1];
}

/** The shape with the largest `size`, the first one if several share it. */
export function largest(list, size = (s) => s.area) {
  let best = null, most = -Infinity;
  for (const item of list) {
    const v = size(item);
    if (v > most) { best = item; most = v; }
  }
  return best;
}

export class Shape {
  constructor(ptr) { this.ptr = ptr; }

  get type() { return geos.GEOSGeomTypeId(this.ptr); }
  get isPolygon() { return this.type === POLYGON; }
  get isEmpty() { return yes(geos.GEOSisEmpty(this.ptr)); }
  get isValid() { return yes(geos.GEOSisValid(this.ptr)); }
  get area() { return (this._area ??= number(geos.GEOSArea, this.ptr)); }
  get length() { return number(geos.GEOSLength, this.ptr); }

  get bounds() {
    if (!this._bounds) {
      const p = M._malloc(32);
      geos.GEOSGeom_getExtent(this.ptr, p, p + 8, p + 16, p + 24);
      this._bounds = Array.from(M.HEAPF64.subarray(p >> 3, (p >> 3) + 4));
      M._free(p);
    }
    return this._bounds;
  }

  /** The points of a line, ring or point. */
  get xy() {
    const seq = geos.GEOSGeom_getCoordSeq(this.ptr);
    const n = geos.GEOSGetNumCoordinates(this.ptr);
    const p = M._malloc(Math.max(16, n * 16));
    geos.GEOSCoordSeq_copyToBuffer(seq, p, 0, 0);
    const xy = M.HEAPF64.slice(p >> 3, (p >> 3) + 2 * n);
    M._free(p);
    return xy;
  }

  get exterior() { return new Shape(geos.GEOSGetExteriorRing(this.ptr)); }
  get interiors() {
    const n = this.isPolygon ? geos.GEOSGetNumInteriorRings(this.ptr) : 0;
    return Array.from({ length: n }, (_, i) => new Shape(geos.GEOSGetInteriorRingN(this.ptr, i)));
  }
  /** The polygon without its holes. */
  get filled() { return polygon(this.exterior.xy); }
  /** The area inside a ring. */
  get asPolygon() { return polygon(this.xy); }
  /** A polygon grown by `k` from the origin. */
  scaled(k) {
    const grow = (ring) => ring.xy.map((v) => v * k);
    return polygon(grow(this.exterior), this.interiors.map(grow));
  }

  get parts() {
    if (this.type < 4) return [this];
    return Array.from({ length: geos.GEOSGetNumGeometries(this.ptr) }, (_, i) => new Shape(geos.GEOSGetGeometryN(this.ptr, i)));
  }
  /** The polygons in this shape, however many there are. */
  get polygons() { return this.parts.filter((g) => g.isPolygon && g.area > 0); }

  buffer(distance, { join = ROUND, segments = 16, mitre = 5, flat = false } = {}) {
    const key = `${join} ${segments} ${mitre} ${flat}`;
    if (!bufferParams.has(key)) {
      const p = geos.GEOSBufferParams_create();
      geos.GEOSBufferParams_setEndCapStyle(p, flat ? FLAT_CAP : ROUND_CAP);
      geos.GEOSBufferParams_setJoinStyle(p, join);
      geos.GEOSBufferParams_setMitreLimit(p, mitre);
      geos.GEOSBufferParams_setQuadrantSegments(p, segments);
      bufferParams.set(key, p);
    }
    return own(geos.GEOSBufferWithParams(this.ptr, bufferParams.get(key), distance));
  }

  simplify(tolerance) { return own(geos.GEOSTopologyPreserveSimplify(this.ptr, tolerance)); }
  segmentize(length) { return own(geos.GEOSDensify(this.ptr, length)); }
  difference(o) { return own(geos.GEOSDifference(this.ptr, o.ptr)); }
  intersection(o) { return own(geos.GEOSIntersection(this.ptr, o.ptr)); }
  boundary() { return own(geos.GEOSBoundary(this.ptr)); }
  triangles() { return own(geos.GEOSConstrainedDelaunayTriangulation(this.ptr)).parts; }

  centroid() { return own(geos.GEOSGetCentroid(this.ptr)); }
  pointInside() { return own(geos.GEOSPointOnSurface(this.ptr)); }

  distance(o) { return number(geos.GEOSDistance, this.ptr, o.ptr); }
  intersects(o) { return yes(geos.GEOSPreparedIntersects(this._prepared, o.ptr)); }
  contains(o) { return yes(geos.GEOSPreparedContains(this._prepared, o.ptr)); }
  containsProperly(o) { return yes(geos.GEOSPreparedContainsProperly(this._prepared, o.ptr)); }
  containsXY(x, y) { return yes(geos.GEOSPreparedContainsXY(this._prepared, x, y)); }
  disjoint(o) { return !this.intersects(o); }

  get _prepared() {
    if (!prepared.has(this.ptr)) prepared.set(this.ptr, geos.GEOSPrepare(this.ptr));
    return prepared.get(this.ptr);
  }
}

/** Twice the signed area of a ring, positive if it runs counter-clockwise. */
export function doubledArea(xy) {
  let sum = 0;
  for (let i = 0, j = xy.length - 2; i < xy.length; j = i, i += 2) sum += xy[j] * xy[i + 1] - xy[i] * xy[j + 1];
  return sum;
}
