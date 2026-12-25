// The files the page offers besides the plain STLs. A 3MF is a ZIP with a
// model inside, so both come from here.

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

/** The bytes made smaller, or null where that does not help or the browser is
 * too old to do it. */
async function deflate(blob) {
  try {
    const packed = await new Response(blob.stream().pipeThrough(new CompressionStream('deflate-raw'))).arrayBuffer();
    return packed.byteLength < blob.size ? new Uint8Array(packed) : null;
  } catch (e) {
    return null;
  }
}

export async function makeZip(entries, type = 'application/zip') {
  const enc = new TextEncoder();
  const now = new Date();
  const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const dosDate = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  const parts = [], central = [];
  let offset = 0;
  for (const { name, blob } of entries) {
    const data = new Uint8Array(await blob.arrayBuffer());
    const packed = await deflate(blob), body = packed || data, method = packed ? 8 : 0;
    const nameBytes = enc.encode(name);
    const crc = crc32(data);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0x0800, true);          // names are UTF-8
    local.setUint16(8, method, true);
    local.setUint16(10, dosTime, true);
    local.setUint16(12, dosDate, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, body.length, true);
    local.setUint32(22, data.length, true);
    local.setUint16(26, nameBytes.length, true);
    parts.push(local, nameBytes, body);
    const cen = new DataView(new ArrayBuffer(46));
    cen.setUint32(0, 0x02014b50, true);
    cen.setUint16(4, 20, true);
    cen.setUint16(6, 20, true);
    cen.setUint16(8, 0x0800, true);
    cen.setUint16(10, method, true);
    cen.setUint16(12, dosTime, true);
    cen.setUint16(14, dosDate, true);
    cen.setUint32(16, crc, true);
    cen.setUint32(20, body.length, true);
    cen.setUint32(24, data.length, true);
    cen.setUint16(28, nameBytes.length, true);
    cen.setUint32(42, offset, true);
    central.push(cen, nameBytes);
    offset += 30 + nameBytes.length + body.length;
  }
  const centralSize = central.reduce((n, p) => n + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, entries.length, true);
  end.setUint16(10, entries.length, true);
  end.setUint32(12, centralSize, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type });
}

/** A binary STL as a 3MF mesh. An STL repeats a corner for every triangle that
 * touches it, and a 3MF lists it once. */
function readMesh(buffer) {
  const view = new DataView(buffer), n = view.getUint32(80, true);
  const ids = new Map(), low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  const vertices = [], triangles = [];
  for (let t = 0; t < n; t++) {
    const corners = [0, 1, 2].map((k) => {
      const p = [0, 1, 2].map((d) => view.getFloat32(96 + 50 * t + 12 * k + 4 * d, true)), key = p.join();
      let id = ids.get(key);
      if (id === undefined) {
        id = ids.size;
        ids.set(key, id);
        p.forEach((v, d) => { low[d] = Math.min(low[d], v); high[d] = Math.max(high[d], v); });
        // Nine digits are enough to get the same number back.
        const [x, y, z] = p.map((v) => +v.toPrecision(9));
        vertices.push(`<vertex x="${x}" y="${y}" z="${z}"/>`);
      }
      return id;
    });
    // Too thin for an STL to tell its corners apart. Its neighbours close the gap.
    if (new Set(corners).size === 3) triangles.push(`<triangle v1="${corners[0]}" v2="${corners[1]}" v3="${corners[2]}"/>`);
  }
  return { low, high, xml: `<mesh><vertices>${vertices.join('')}</vertices><triangles>${triangles.join('')}</triangles></mesh>` };
}

const SPACE = 5;   // mm between two parts on the bed
const XML = '<?xml version="1.0" encoding="UTF-8"?>\n';

/** One 3MF with every part in it, ready to print next to each other. A part is
 * a binary STL and a name of plain letters and digits, as safeName() makes. */
export async function make3mf(parts) {
  const meshes = await Promise.all(parts.map(async ({ name, blob }) => ({ name, ...readMesh(await blob.arrayBuffer()) })));
  // Next to the shorter side of the first, to stay clear of the bed's edges.
  const [w, h] = [0, 1].map((d) => meshes[0].high[d] - meshes[0].low[d]), along = w > h ? 1 : 0;
  let at = 0;
  const objects = [], items = [];
  meshes.forEach(({ name, low, high, xml }, i) => {
    const move = low.map((v, d) => +((d === along ? at : 0) - v).toFixed(4));
    at += high[along] - low[along] + SPACE;
    objects.push(`<object id="${i + 1}" type="model" name="${name}">${xml}</object>`);
    items.push(`<item objectid="${i + 1}" transform="1 0 0 0 1 0 0 0 1 ${move.join(' ')}"/>`);
  });
  const file = (name, text) => ({ name, blob: new Blob([XML, text]) });
  return makeZip([
    file('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      + '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      + '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'),
    file('_rels/.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
      + '<Relationship Id="rel0" Target="/3D/3dmodel.model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'),
    file('3D/3dmodel.model', '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
      + `<resources>${objects.join('')}</resources><build>${items.join('')}</build></model>`),
  ], 'model/3mf');
}
