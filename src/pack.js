// Packs data so that it downloads faster: lay each column of numbers together, write only the difference from the previous number, then gzip.
// Unpacked, the terrain is identical byte for byte; the 3D models are off by less than a tenth of a millimetre. Packing is done by tools/pack.mjs.
const MAGIC = 'XTG1';
class Writer {
  constructor() { this.L = []; }
  u8(a, st = 1) { const n = a.length, o = new Uint8Array(n); for (let i = 0; i < n; i++) o[i] = a[i] - (i >= st ? a[i - st] : 0); this.L.push(o); }
  u16(a, st = 1) { const n = a.length, lo = new Uint8Array(n), hi = new Uint8Array(n); for (let i = 0; i < n; i++) { let d = ((a[i] - (i >= st ? a[i - st] : 0)) << 16) >> 16; d = ((d << 1) ^ (d >> 15)) & 0xffff; lo[i] = d; hi[i] = d >> 8; } this.L.push(lo, hi); }
  raw(b) { this.L.push(b); }
}
class Reader {
  constructor(b, o) { this.b = b; this.o = o; }
  u8(n, st = 1) { const s = this.b, o = this.o, a = new Uint8Array(n); for (let i = 0; i < n; i++) a[i] = s[o + i] + (i >= st ? a[i - st] : 0); this.o += n; return a; }
  u16(n, st = 1) { const s = this.b, o = this.o, a = new Uint16Array(n); for (let i = 0; i < n; i++) { const z = s[o + i] | (s[o + n + i] << 8), d = (z >>> 1) ^ -(z & 1); a[i] = d + (i >= st ? a[i - st] : 0); } this.o += n * 2; return a; }
  raw(n) { const a = this.b.slice(this.o, this.o + n); this.o += n; return a; }
}
const join = (head, W) => { const j = new TextEncoder().encode(JSON.stringify(head)); let n = 8 + j.length; for (const x of W.L) n += x.length; const o = new Uint8Array(n); for (let i = 0; i < 4; i++) o[i] = MAGIC.charCodeAt(i); new DataView(o.buffer).setUint32(4, j.length, true); o.set(j, 8); n = 8 + j.length; for (const x of W.L) { o.set(x, n); n += x.length; } return o; };
const col = (n, f, T = Uint8Array) => { const a = new T(n); for (let i = 0; i < n; i++) a[i] = f(i); return a; };

// ---------- terrain
export function packWorld(src) {
  const b = new Uint8Array(src.buffer, src.byteOffset, src.byteLength), dv = new DataView(b.buffer, b.byteOffset, b.byteLength), hl = dv.getUint32(0, true), txt = new TextDecoder().decode(b.subarray(4, 4 + hl)), m = JSON.parse(txt), base = 4 + hl, W = new Writer(); let nv = 0, ni = 0; for (const c of m.chunks) { nv += c.nv; ni += c.ni; }
  const at = new Uint32Array(nv); let k = 0; for (const c of m.chunks) for (let i = 0; i < c.nv; i++) at[k++] = base + c.vo + i * 16;
  for (const d of [0, 2, 4]) W.u16(col(nv, (i) => dv.getUint16(at[i] + d, true), Uint16Array)); for (const d of [8, 9, 10, 12, 13, 14]) W.u8(col(nv, (i) => b[at[i] + d]));
  const I = new Uint16Array(ni); k = 0; for (const c of m.chunks) for (let i = 0; i < c.ni; i++) I[k++] = dv.getUint16(base + c.io + i * 2, true); W.u16(I);
  const [x, y, z] = m.vol.n, N = x * y * z; for (let c = 0; c < 2; c++) W.u8(col(N, (i) => b[base + m.vol.at + i * 2 + c])); return join({ k: 'world', txt, nv, ni, len: b.length }, W);
}
function openWorld(h, R) {
  const m = JSON.parse(h.txt), j = new TextEncoder().encode(h.txt), out = new Uint8Array(h.len), dv = new DataView(out.buffer), base = 4 + j.length; dv.setUint32(0, j.length, true); out.set(j, 4);
  const p = [R.u16(h.nv), R.u16(h.nv), R.u16(h.nv)], q = [8, 9, 10, 12, 13, 14].map((d) => [d, R.u8(h.nv)]), I = R.u16(h.ni); let k = 0, w = 0;
  for (const c of m.chunks) { const v16 = (base + c.vo) % 2 === 0 ? new Uint16Array(out.buffer, base + c.vo, c.nv * 8) : null; for (let i = 0; i < c.nv; i++, k++) { const o = base + c.vo + i * 16; if (v16) { v16[i * 8] = p[0][k]; v16[i * 8 + 1] = p[1][k]; v16[i * 8 + 2] = p[2][k]; } else for (let d = 0; d < 3; d++) dv.setUint16(o + d * 2, p[d][k], true); for (let d = 0; d < 6; d++) out[o + q[d][0]] = q[d][1][k]; } for (let i = 0; i < c.ni; i++) dv.setUint16(base + c.io + i * 2, I[w++], true); }
  const [x, y, z] = m.vol.n, N = x * y * z; for (let c = 0; c < 2; c++) { const a = R.u8(N), o = base + m.vol.at + c; for (let i = 0; i < N; i++) out[o + i * 2] = a[i]; } return out.buffer;
}

// ---------- where corals grow: species index, position (off by a few millimetres), size, rotation
export function packReef(src) {
  const b = new Uint8Array(src.buffer, src.byteOffset, src.byteLength), dv = new DataView(b.buffer, b.byteOffset, b.byteLength), n = dv.getUint32(0, true), ns = dv.getUint32(4, true), W = new Writer(), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], at = (i) => 8 + i * 28; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) { const v = dv.getFloat32(at(i) + 4 + d * 4, true); lo[d] = Math.min(lo[d], v); hi[d] = Math.max(hi[d], v); }
  const ex = lo.map((v, d) => hi[d] - v), cell = (i) => { let c = 0; for (let d = 2; d >= 0; d--) c = c * 64 + Math.floor(((dv.getFloat32(at(i) + 4 + d * 4, true) - lo[d]) / ex[d]) * 63.9); return c; }, ord = Array.from({ length: n }, (_, i) => [b[at(i)] * 256 + b[at(i) + 1], cell(i), i]).sort((p, q) => p[0] - q[0] || p[1] - q[1]).map((q) => q[2]);
  for (const d of [0, 1, 2, 3]) W.u8(col(n, (i) => b[at(ord[i]) + d])); for (let d = 0; d < 3; d++) W.u16(col(n, (i) => Math.round(((dv.getFloat32(at(ord[i]) + 4 + d * 4, true) - lo[d]) / ex[d]) * 65535), Uint16Array)); W.u16(col(n, (i) => Math.round((dv.getFloat32(at(ord[i]) + 16, true) / 8) * 65535), Uint16Array)); for (let d = 0; d < 4; d++) W.u16(col(n, (i) => dv.getUint16(at(ord[i]) + 20 + d * 2, true), Uint16Array)); W.raw(b.slice(at(n), at(n) + ns * 16)); return join({ k: 'reef', n, ns, lo, ex }, W);
}
function openReef(h, R) {
  const { n, ns, lo, ex } = h, out = new Uint8Array(8 + n * 28 + ns * 16), dv = new DataView(out.buffer); dv.setUint32(0, n, true); dv.setUint32(4, ns, true); for (let d = 0; d < 4; d++) { const a = R.u8(n); for (let i = 0; i < n; i++) out[8 + i * 28 + d] = a[i]; } for (let d = 0; d < 3; d++) { const a = R.u16(n); for (let i = 0; i < n; i++) dv.setFloat32(12 + i * 28 + d * 4, lo[d] + (a[i] / 65535) * ex[d], true); }
  { const a = R.u16(n); for (let i = 0; i < n; i++) dv.setFloat32(24 + i * 28, (a[i] / 65535) * 8, true); } for (let d = 0; d < 4; d++) { const a = R.u16(n); for (let i = 0; i < n; i++) dv.setUint16(28 + i * 28 + d * 2, a[i], true); } out.set(R.raw(ns * 16), 8 + n * 28); return out.buffer;
}

// ---------- 3D models (glb): 16-bit positions within the bounding box; normals, colours and masks cut down to 1 or 2 bytes
const CT = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, NC = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
/** fine: keep 2 bytes for colours, normals and masks (large animals and the diver: smooth shiny skin seen up close) */
export function packGlb(src, fine) {
  const b = new Uint8Array(src.buffer, src.byteOffset, src.byteLength), dv = new DataView(b.buffer, b.byteOffset, b.byteLength), jl = dv.getUint32(12, true), g = JSON.parse(new TextDecoder().decode(b.subarray(20, 20 + jl))), bin = 28 + jl, W = new Writer(), use = {};
  for (const m of g.meshes) for (const p of m.primitives) { for (const k in p.attributes) use[p.attributes[k]] = k; if (p.indices !== undefined) use[p.indices] = 'IDX'; }
  const read = (a) => { const v = g.bufferViews[a.bufferView], T = CT[a.componentType], c = NC[a.type], sz = T.BYTES_PER_ELEMENT, st = v.byteStride || sz * c, o = bin + (v.byteOffset || 0) + (a.byteOffset || 0), out = new Float64Array(a.count * c), get = { 5120: 'getInt8', 5121: 'getUint8', 5122: 'getInt16', 5123: 'getUint16', 5125: 'getUint32', 5126: 'getFloat32' }[a.componentType]; for (let i = 0; i < a.count; i++) for (let k = 0; k < c; k++) out[i * c + k] = dv[get](o + i * st + k * sz, true); return out; };
  const plan = [], views = []; g.accessors.forEach((a, ix) => {
    const k = use[ix], c = NC[a.type], v = read(a), n = a.count, cols = (f, nc = c) => { for (let d = 0; d < nc; d++) f(d); }, norm = a.normalized ? { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 }[a.componentType] : 1; let q;
    if (k === 'IDX') { if (a.componentType === 5125) { W.raw(new Uint8Array(Uint32Array.from(v).buffer)); q = { r: 1 }; } else { W.u16(Uint16Array.from(v)); q = { t: 'i' }; } }
    else if (k === 'POSITION' || k === 'TEXCOORD_0') { const lo = [], ex = []; cols((d) => { let p = 1e9, r = -1e9; for (let i = 0; i < n; i++) { p = Math.min(p, v[i * c + d]); r = Math.max(r, v[i * c + d]); } lo.push(p); ex.push(r - p || 1e-9); }); cols((d) => W.u16(col(n, (i) => Math.round(((v[i * c + d] - lo[d]) / ex[d]) * 65535), Uint16Array))); q = { t: 'q', lo, ex }; }
    else if (k === 'NORMAL') { if (fine) { cols((d) => W.u16(col(n, (i) => Math.round(v[i * 3 + d] * 4095) * 8, Uint16Array))); Object.assign(a, { componentType: 5122 }); } else { cols((d) => W.u8(col(n, (i) => Math.round(v[i * 3 + d] * 127)))); Object.assign(a, { componentType: 5120 }); } q = { t: 'n', s: fine ? 2 : 1 }; a.normalized = true; a.type = 'VEC4'; delete a.min; delete a.max; }
    else if (k === 'COLOR_0') { if (fine) { cols((d) => W.u16(col(n, (i) => Math.min(65535, Math.round((v[i * c + d] / norm) * 4095) * 16.0039), Uint16Array))); a.componentType = 5123; } else { cols((d) => W.u8(col(n, (i) => Math.round((v[i * c + d] / norm) * 255)))); a.componentType = 5121; } q = { t: 'c', s: fine ? 2 : 1 }; a.normalized = true; delete a.min; delete a.max; }
    else if (k === '_MAT') { let neg = false; for (const x of v) if (x < -1e-4) neg = true; if (fine) { cols((d) => W.u16(col(n, (i) => Math.round(Math.max(-1, Math.min(1, v[i * c + d])) * 4095) * 8, Uint16Array))); a.componentType = 5122; } else { cols((d) => W.u8(col(n, (i) => Math.round(Math.max(-1, Math.min(1, v[i * c + d])) * (neg ? 127 : 255))))); a.componentType = neg ? 5120 : 5121; } q = { t: 'c', s: fine ? 2 : 1 }; a.normalized = true; delete a.min; delete a.max; }
    else if (k === 'WEIGHTS_0') { cols((d) => W.u16(col(n, (i) => Math.round(v[i * c + d] * 65535), Uint16Array))); a.componentType = 5123; a.normalized = true; delete a.min; delete a.max; q = { t: 'c', s: 2 }; }
    else { const T = CT[a.componentType]; W.raw(new Uint8Array(T.from(v).buffer)); q = { r: 1 }; }
    a.bufferView = ix; delete a.byteOffset; plan.push(q); });
  g.bufferViews = g.accessors.map(() => ({ buffer: 0 })); return join({ k: 'glb', g, plan }, W);
}
function openGlb(h, R) {
  const { g, plan } = h, parts = []; let at = 0; g.accessors.forEach((a, ix) => { const q = plan[ix], n = a.count, c = NC[a.type], T = CT[a.componentType]; let out;
    if (q.r) out = R.raw(n * c * T.BYTES_PER_ELEMENT); else if (q.t === 'i') { const x = R.u16(n); out = new Uint8Array(x.buffer); }
    else if (q.t === 'q') { const f = new Float32Array(n * c); for (let d = 0; d < c; d++) { const x = R.u16(n), s = q.ex[d] / 65535, l = q.lo[d]; for (let i = 0; i < n; i++) f[i * c + d] = l + x[i] * s; } out = new Uint8Array(f.buffer); }
    else { const f = new T(n * 4), nc = q.t === 'n' ? 3 : c; for (let d = 0; d < nc; d++) { const x = q.s === 2 ? R.u16(n) : R.u8(n); for (let i = 0; i < n; i++) f[i * 4 + d] = x[i]; } out = new Uint8Array(f.buffer); }
    const v = g.bufferViews[ix]; v.byteOffset = at; v.byteLength = out.length; parts.push([at, out]); at += (out.length + 3) & ~3; });
  g.buffers = [{ byteLength: at }]; let j = new TextEncoder().encode(JSON.stringify(g)); if (j.length % 4) { const p = new Uint8Array((j.length + 3) & ~3).fill(32); p.set(j); j = p; }
  const all = new Uint8Array(28 + j.length + at), dv = new DataView(all.buffer); [0x46546c67, 2, all.length, j.length, 0x4e4f534a].forEach((x, i) => dv.setUint32(i * 4, x, true)); all.set(j, 20); dv.setUint32(20 + j.length, at, true); dv.setUint32(24 + j.length, 0x004e4942, true); for (const [o, x] of parts) all.set(x, 28 + j.length + o); return all.buffer;
}

/** Turns a packed file (a Uint8Array, already gunzipped) back into its original form; an ordinary file comes back unchanged */
export function unpack(b) { if (b.length < 8 || String.fromCharCode(b[0], b[1], b[2], b[3]) !== MAGIC) return b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? b.buffer : b.slice().buffer; const jl = new DataView(b.buffer, b.byteOffset).getUint32(4, true), h = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + jl))), R = new Reader(b, 8 + jl); return { world: openWorld, reef: openReef, glb: openGlb }[h.k](h, R); }
export async function gunzip(b) { if (b[0] !== 0x1f || b[1] !== 0x8b) return b; if (typeof DecompressionStream !== 'undefined') return new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); const { gunzipSync } = await import('three/examples/jsm/libs/fflate.module.js'); return gunzipSync(b); }
