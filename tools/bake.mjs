// Bakes the terrain from the formula in src/terrain.js into meshes, a "sees the sky" volume, and the points where coral grows. Run: node tools/bake.mjs
import { buildTour } from './tour.mjs';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url'; import os from 'node:os';
import { sdf, grad, n3, BOX, ss, clamp, zEdge, CAVE, TUBES, channelX, caveDist } from '../src/terrain.js';
const HERE = fileURLToPath(import.meta.url), OUT = path.join(path.dirname(HERE), '../raw/world');
const H = 0.5, N = 40, CH = H * N, Q = 1024, VS = 2; // cells 0.5 m; pieces 20 m; volume 2 m
const VD = [0, 1, 2].map((i) => Math.round((BOX.max[i] - BOX.min[i]) / VS) + 1);
const O = { sand: 0 };

/** One piece of mesh. h = cell size, n = number of cells in three directions; hole = the inner frame that already has a finer mesh (its edge is sunk so that no gap shows) */
function chunk(ox, oy, oz, vol, H = 0.5, [NX, NY, NZ] = [N, N, N], hole = null) {
  const hx = NX * H / 2, hy = NY * H / 2, hz = NZ * H / 2, R = Math.hypot(hx, hy, hz); if (Math.abs(sdf(ox + hx, oy + hy, oz + hz)) > R * 1.5 + 5) return null;
  const S = NX + 2, T = NY + 2, D = new Float32Array(S * T * (NZ + 2)), at = (i, j, k) => ((k + 1) * T + (j + 1)) * S + i + 1; let neg = 0, pos = 0;
  for (let k = -1; k <= NZ; k += 1) for (let j = -1; j <= NY; j++) for (let i = -1; i <= NX; i++) { const d = sdf(ox + i * H, oy + j * H, oz + k * H); D[at(i, j, k)] = d; d < 0 ? neg++ : pos++; }
  if (!neg || !pos) return null;
  const id = new Int32Array(D.length).fill(-1), V = [], I = [], g = [0, 0, 0];
  for (let k = -1; k < NZ; k++) for (let j = -1; j < NY; j++) for (let i = -1; i < NX; i++) {
    const v = [D[at(i, j, k)], D[at(i + 1, j, k)], D[at(i, j + 1, k)], D[at(i + 1, j + 1, k)], D[at(i, j, k + 1)], D[at(i + 1, j, k + 1)], D[at(i, j + 1, k + 1)], D[at(i + 1, j + 1, k + 1)]];
    let m = 0; for (let q = 0; q < 8; q++) if (v[q] < 0) m |= 1 << q; if (m === 0 || m === 255) continue;
    const c = [0, 0, 0]; let e = 0; for (let a = 0; a < 8; a++) for (let b = 0; b < 3; b++) { const q = a | (1 << b); if (q === a || v[a] < 0 === v[q] < 0) continue; const t = v[a] / (v[a] - v[q]); for (let d = 0; d < 3; d++) c[d] += ((a >> d) & 1) + (d === b ? t : 0); e++; }
    let x = ox + (i + c[0] / e) * H, y = oy + (j + c[1] / e) * H, z = oz + (k + c[2] / e) * H;
    for (let s = 0; s < 2; s++) { const d = sdf(x, y, z); grad(x, y, z, g, 0.15); const w = clamp(d, -0.4 * H, 0.4 * H) * 0.8; x -= g[0] * w; y -= g[1] * w; z -= g[2] * w; }
    grad(x, y, z, g, 0.16); sdf(x, y, z, O); const sand = O.sand; let oc = 0;
    for (const [h, w] of [[0.25, 0.3], [0.7, 0.3], [1.6, 0.25], [3.4, 0.2]]) oc += w * clamp((h - sdf(x + g[0] * h, y + g[1] * h, z + g[2] * h)) / h, 0, 1.4);
    const vis = sampleVis(vol, x + g[0] * 1.3, y + g[1] * 1.3, z + g[2] * 1.3);
    if (hole) { const q = Math.min(x - hole[0], hole[1] - x, z - hole[2], hole[3] - z); if (q > -1.5 * H) { const w = 0.05 * H + clamp((q + 1.5 * H) * 0.06, 0, 0.25); x -= g[0] * w; y -= g[1] * w; z -= g[2] * w; } }
    id[at(i, j, k)] = V.length; V.push([x, y, z, g[0], g[1], g[2], clamp(1 - oc * 1.05, 0.04, 1), sand, vis]);
  }
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const s = D[at(i, j, k)] < 0, quad = (a, b, c, d, f) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; const p = V[a], q = V[c], r = V[b], t = V[d], d1 = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]), d2 = Math.hypot(r[0] - t[0], r[1] - t[1], r[2] - t[2]); if (d1 <= d2) f ? I.push(a, b, c, a, c, d) : I.push(a, c, b, a, d, c); else f ? I.push(a, b, d, b, c, d) : I.push(a, d, b, b, d, c); };
    if (s !== D[at(i + 1, j, k)] < 0) quad(id[at(i, j - 1, k - 1)], id[at(i, j, k - 1)], id[at(i, j, k)], id[at(i, j - 1, k)], s);
    if (s !== D[at(i, j + 1, k)] < 0) quad(id[at(i - 1, j, k - 1)], id[at(i - 1, j, k)], id[at(i, j, k)], id[at(i, j, k - 1)], s);
    if (s !== D[at(i, j, k + 1)] < 0) quad(id[at(i - 1, j - 1, k)], id[at(i, j - 1, k)], id[at(i, j, k)], id[at(i - 1, j, k)], s);
  }
  if (!I.length) return null;
  const nv = V.length, vb = Buffer.alloc(nv * 16), ib = Buffer.alloc(I.length * 2); const org = [ox - 1, oy - 1, oz - 1];
  V.forEach((v, i) => { const o = i * 16; for (let d = 0; d < 3; d++) { vb.writeUInt16LE(clamp(Math.round((v[d] - org[d]) * Q), 0, 65535), o + d * 2); vb.writeInt8(Math.round(clamp(v[3 + d], -1, 1) * 127), o + 8 + d); vb.writeUInt8(Math.round(clamp(v[6 + d], 0, 1) * 255), o + 12 + d); } });
  I.forEach((v, i) => ib.writeUInt16LE(v, i * 2));
  // growing points: scattered by area
  return { org, nv, ni: I.length, vb, ib, far: hole ? 1 : 0, pts: H > 1.5 ? [] : scatterPts(V, I, ox + oy * 3 + oz * 7) };
}
function sampleVis(vol, x, y, z) { if (!vol) return 1; const f = [(x - BOX.min[0]) / VS, (y - BOX.min[1]) / VS, (z - BOX.min[2]) / VS].map((v, i) => clamp(v, 0, VD[i] - 1.001)), i = f.map(Math.floor), t = f.map((v, k) => v - i[k]); let s = 0; for (let q = 0; q < 8; q++) { const a = q & 1, b = (q >> 1) & 1, c = q >> 2; s += (a ? t[0] : 1 - t[0]) * (b ? t[1] : 1 - t[1]) * (c ? t[2] : 1 - t[2]) * vol[(((i[2] + c) * VD[1] + i[1] + b) * VD[0] + i[0] + a) * 2]; } return s / 255; }
function mul(a) { return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function scatterPts(V, I, seed) { const r = mul(Math.round(seed * 13.7) + 99), P = []; for (let i = 0; i < I.length; i += 3) { const a = V[I[i]], b = V[I[i + 1]], c = V[I[i + 2]]; const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2]; const A = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx); let n = A * 12; n = Math.floor(n) + (r() < n % 1 ? 1 : 0); while (n--) { let p = r(), q = r(); if (p + q > 1) { p = 1 - p; q = 1 - q; } P.push(a.map((v, k) => v + (b[k] - v) * p + (c[k] - v) * q)); } } return P; }

if (!isMainThread) {
  const { job, list, dist, vol } = workerData;
  if (job === 'dist') { const out = new Float32Array(dist); for (const k of list) for (let j = 0; j < VD[1]; j++) for (let i = 0; i < VD[0]; i++) out[(k * VD[1] + j) * VD[0] + i] = sdf(BOX.min[0] + i * VS, BOX.min[1] + j * VS, BOX.min[2] + k * VS); parentPort.postMessage('ok'); }
  if (job === 'vis') { const D = new Float32Array(dist), out = new Uint8Array(vol); const S = (x, y, z) => { x = clamp(x, 0, VD[0] - 1.001); y = clamp(y, 0, VD[1] - 1.001); z = clamp(z, 0, VD[2] - 1.001); const i = x | 0, j = y | 0, k = z | 0, a = x - i, b = y - j, c = z - k, g = (p, q, r) => D[((k + r) * VD[1] + j + q) * VD[0] + i + p]; const l = (p, q, t) => p + (q - p) * t; return l(l(l(g(0, 0, 0), g(1, 0, 0), a), l(g(0, 1, 0), g(1, 1, 0), a), b), l(l(g(0, 0, 1), g(1, 0, 1), a), l(g(0, 1, 1), g(1, 1, 1), a), b), c); };
    const dirs = []; for (let i = 0; i < 40; i++) { const y = 0.12 + 0.88 * ((i + 0.5) / 40), a = i * 2.39996, r = Math.sqrt(1 - y * y); dirs.push([Math.cos(a) * r, y, Math.sin(a) * r, y]); } const W = dirs.reduce((s, d) => s + d[3], 0);
    for (const k of list) for (let j = 0; j < VD[1]; j++) for (let i = 0; i < VD[0]; i++) { const o = ((k * VD[1] + j) * VD[0] + i), d0 = D[o]; let s = 0; let x0 = i, y0 = j, z0 = k; if (d0 < 0.7) { const gx = S(i + 0.5, j, k) - S(i - 0.5, j, k), gy = S(i, j + 0.5, k) - S(i, j - 0.5, k), gz = S(i, j, k + 0.5) - S(i, j, k - 0.5), l = Math.hypot(gx, gy, gz) || 1, m = (0.9 - d0) / VS; x0 += (gx / l) * m; y0 += (gy / l) * m; z0 += (gz / l) * m; }
      if (d0 > -5) for (const [dx, dy, dz, w] of dirs) { let t = 0.35, v = 1; for (let q = 0; q < 34; q++) { const y = y0 + dy * t; if (y >= VD[1] - 1) break; const d = S(x0 + dx * t, y, z0 + dz * t) / VS; if (d < 0.02) { v = 0; break; } v = Math.min(v, (d * 7) / t); t += Math.max(d * 0.85, 0.22); if (t > 32) break; } s += v * w; }
      out[o * 2] = Math.round(255 * clamp(s / W, 0, 1)); out[o * 2 + 1] = Math.round(clamp(d0 * 12 + 100, 0, 255)); } parentPort.postMessage('ok'); }
  if (job === 'mesh') { const v = new Uint8Array(vol); for (const c of list) { const r = chunk(c[0], c[1], c[2], v, c[3], c[4], c[5]); if (r) parentPort.postMessage(r); } parentPort.postMessage('ok'); }
} else {
  const t0 = Date.now(), T = Math.max(2, os.cpus().length - 3); fs.mkdirSync(OUT, { recursive: true });
  const run = (job, items, data, onMsg) => Promise.all(Array.from({ length: T }, (_, i) => new Promise((ok, no) => { const w = new Worker(HERE, { workerData: { job, list: items.filter((_, k) => k % T === i), ...data } }); w.on('message', (m) => (m === 'ok' ? ok() : onMsg(m))); w.on('error', no); })));
  const NV = VD[0] * VD[1] * VD[2], dist = new SharedArrayBuffer(NV * 4), vol = new SharedArrayBuffer(NV * 2), ks = Array.from({ length: VD[2] }, (_, k) => k);
  await run('dist', ks, { dist }); await run('vis', ks, { dist, vol }); console.log('volume', VD.join('x'), ((Date.now() - t0) / 1000).toFixed(1), 's');
  const list = []; for (let x = BOX.min[0]; x < BOX.max[0]; x += CH) for (let y = -84; y < -1; y += CH) for (let z = BOX.min[2]; z < BOX.max[2]; z += CH) list.push([x, y, z, H, [N, N, N], null]);
  // the outer ring: the sea floor runs on and sinks into the colour of the water, nobody sees an edge
  const ring = (a, b, h, hole) => { const cut = (p, q) => { const L = [], m = Math.ceil((q - p) / (h * 40)); let at = p; for (let i = 0; i < m; i++) { const n = Math.round((q - at) / h / (m - i)); L.push([at, n]); at += n * h; } return L; }; for (const [x0, x1, z0, z1] of [[a[0], a[1], a[2], b[2]], [a[0], a[1], b[3], a[3]], [a[0], b[0], b[2], b[3]], [b[1], a[1], b[2], b[3]]]) for (const [x, nx] of cut(x0, x1)) for (const [z, nz] of cut(z0, z1)) for (let y = -84; y < -4; y += h * 40) list.push([x, y, z, h, [nx, 40, nz], hole]); };
  const B = [BOX.min[0], BOX.max[0], BOX.min[2], BOX.max[2]], gr = (r, m) => [r[0] - m, r[1] + m, r[2] - m, r[3] + m]; ring(gr(B, 38), gr(B, -2), 1, B); ring(gr(B, 82), gr(B, 34), 2, gr(B, 38));
  const C = []; await run('mesh', list, { vol }, (m) => C.push(m)); C.sort((a, b) => a.org[2] - b.org[2] || a.org[0] - b.org[0] || a.org[1] - b.org[1]);
  let o = 0; const meta = { q: Q, vol: { n: VD, min: BOX.min, s: VS }, chunks: [] }, bufs = [];
  for (const c of C) { const vo = o; bufs.push(Buffer.from(c.vb)); o += c.vb.length; const io = o; bufs.push(Buffer.from(c.ib)); o += c.ib.length; const pad = (4 - (o % 4)) % 4; bufs.push(Buffer.alloc(pad)); o += pad; meta.chunks.push({ o: c.org, nv: c.nv, ni: c.ni, vo, io, ...(c.far ? { far: 1 } : {}) }); }
  // overhangs outside are never pitch black: the sand and the opposite wall bounce light back up. Inside the cave it stays as it is
  { const v = new Uint8Array(vol); for (let k = 0, i = 0; k < VD[2]; k++) for (let j = 0; j < VD[1]; j++) for (let a = 0; a < VD[0]; a++, i += 2) { const f = 80 * ss(0.5, 4.5, caveDist(BOX.min[0] + a * VS, BOX.min[1] + j * VS, BOX.min[2] + k * VS)); if (v[i] < f) v[i] = f; } }
  meta.vol.at = o; bufs.push(Buffer.from(vol)); o += vol.byteLength;
  const js = Buffer.from(JSON.stringify(meta)), p = (4 - ((4 + js.length) % 4)) % 4, head = Buffer.alloc(4); head.writeUInt32LE(js.length + p); fs.writeFileSync(path.join(OUT, 'world.bin'), Buffer.concat([head, js, Buffer.alloc(p, 32), ...bufs]));
  console.log('mesh:', C.length, 'pieces,', C.reduce((s, c) => s + c.nv, 0), 'vertices,', C.reduce((s, c) => s + c.ni / 3, 0), 'triangles,', (o / 1e6).toFixed(1), 'MB,', ((Date.now() - t0) / 1000).toFixed(1), 's');
  const { scatter } = await import('./scatter.mjs').catch(() => ({})); if (scatter) scatter(C.flatMap((c) => c.pts), path.join(OUT, 'reef.bin'));
}
buildTour(); // when it is done, run: node tools/pack.mjs
