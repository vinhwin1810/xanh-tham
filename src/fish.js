// More than fourteen thousand fish of twenty species. Each steers itself: it follows its school, keeps its distance from the next fish, and avoids rock, coral and the diver.
// Swim fast and they scatter, swim slowly and they come closer.
import * as THREE from 'three';
import { lit } from './water.js';
import { CAST } from './shadows.js';
import { rng } from './noise.js';
import { channelX, zEdge, clamp, ss, sdf, ARCH } from './terrain.js';

export const SPECIES = { // len: length (m); v: normal speed, top speed; shy: how far they keep away when the diver swims fast / slowly; beat: tail beat; soft: how far the body bends
  anthias: { len: 0.17, v: [0.35, 2.6], shy: [2.6, 0.75], beat: 15 }, fusilier: { len: 0.3, v: [1.5, 4.4], shy: [3.6, 1.1], beat: 13 }, clown: { len: 0.13, v: [0.25, 1.6], shy: [1.0, 0.35], beat: 13 },
  jack: { len: 0.82, v: [1.5, 4.5], shy: [3.8, 1.5], beat: 7 }, bluetang: { len: 0.27, v: [0.5, 2.6], shy: [3, 1], beat: 10 }, butterfly: { len: 0.2, v: [0.32, 2], shy: [2.4, 0.8], beat: 9 }, idol: { len: 0.25, v: [0.36, 2], shy: [2.6, 0.9], beat: 9 },
  parrot: { len: 0.55, v: [0.5, 2.6], shy: [3.2, 1.2], beat: 6 }, banner: { len: 0.24, v: [0.34, 2], shy: [2.5, 0.85], beat: 9 }, sardine: { len: 0.21, v: [1.3, 4.6], shy: [4.2, 1.6], beat: 16 },
  chromis: { len: 0.115, v: [0.3, 2.3], shy: [2.3, 0.6], beat: 15 }, sergeant: { len: 0.18, v: [0.4, 2.4], shy: [2.1, 0.55], beat: 12 }, snapper: { len: 0.28, v: [0.3, 2.8], shy: [2.8, 0.85], beat: 9 }, barracuda: { len: 1.08, v: [0.7, 4.2], shy: [3.6, 1.5], beat: 4.6, soft: 0.8 },
  batfish: { len: 0.44, v: [0.45, 2.2], shy: [1.7, 0.65], beat: 5, soft: 0.55 }, lionfish: { len: 0.32, v: [0.12, 0.9], shy: [0.9, 0.35], beat: 3, soft: 0.4 }, napoleon: { len: 1.3, v: [0.45, 2.4], shy: [2.8, 1.1], beat: 3.2, soft: 0.7 }, angel: { len: 0.34, v: [0.35, 2], shy: [2.3, 0.75], beat: 7, soft: 0.7 },
  trigger: { len: 0.37, v: [0.4, 2.2], shy: [2.3, 0.8], beat: 6, soft: 0.4 }, boxfish: { len: 0.16, v: [0.18, 1.2], shy: [1.5, 0.45], beat: 14, soft: 0.25 }, glass: { len: 0.075, v: [0.3, 2.6], shy: [1.9, 0.8], beat: 17, model: 'sardine' },
};
const PATHS = { // the rounds that the fusiliers and the barracudas swim
  a: [[-8, -5.2, 44], [6, -4.6, 26], [15, -4.4, 6], [6, -4.6, -14], [-8, -5.4, -30], [-2, -6.5, -48], [16, -7, -50], [26, -5.2, -28], [24, -5, 0], [20, -4.8, 28], [8, -4.6, 48]],
  b: [[-20, -14, -70], [4, -16, -66], [30, -14, -64], [56, -12, -66], [52, -20, -78], [26, -26, -84], [-4, -24, -84], [-26, -20, -80]],
  c: [[-34, -30, -84], [-8, -33, -80], [20, -35, -82], [44, -31, -80], [54, -27, -92], [30, -29, -100], [0, -30, -102], [-28, -29, -98]],
  d: [[-8, -11.5, -72], [8, -10.5, -84], [30, -11.5, -96], [50, -13, -90], [58, -14, -76], [40, -12, -70], [18, -11, -68]],
};
export const BALL = { x: 34, y: -21, z: -94 }, TORNADO = { x: 8, y: -21, z: -80, r: 4.6, h: 9.5 };

const hyp = (x, y, z) => Math.sqrt(x * x + y * y + z * z); // Math.hypot is more than ten times slower
// Never write for…of in a function that runs every frame: Safari's engine throws away its fast compiled version and the function runs six times slower (measured on 24 December 2026)
export function makeFish(scene, gltf, world, reef, scale = 1) {
  const R = rng(5), rnd = (a, b) => a + (b - a) * R(), T = [], groups = [], V = (x, y, z) => new THREE.Vector3(x, y, z);
  const add = (sp, mode, g, x, y, z, o = {}) => T.push({ sp, mode, g, x, y, z, ...o }), num = (n) => Math.max(1, Math.round(n * scale)), group = (o) => groups.push({ r: 5, ...o }) - 1;
  const ball = () => { let a, b, c; do { a = rnd(-1, 1); b = rnd(-1, 1); c = rnd(-1, 1); } while (a * a + b * b + c * c > 1); return [a, b, c]; };
  // ---- clouds hovering over each coral mound near the swimming route: anthias, blue-green chromis and sergeant majors mixed together
  const host = reef.items.filter((i) => (i.name === 'staghorn' || i.name === 'table') && i.pal < 4 && i.p[1] > -12.5 && Math.abs(i.p[0] - channelX(i.p[2])) < 26 && i.p[2] > -56), clouds = [];
  for (const it of host) { if (clouds.length >= 30) break; if (clouds.every((c) => Math.hypot(c[0] - it.p[0], c[2] - it.p[2]) > 8.2)) clouds.push(it.p); }
  const MIX = ['anthias', 'chromis', 'anthias', 'sergeant', 'chromis', 'anthias', 'anthias', 'chromis'], CN = { anthias: [225, 2.6, 0.24], chromis: [250, 1.7, 0.17], sergeant: [54, 2.9, 0.42] };
  clouds.forEach((c, k) => { const sp = MIX[k % MIX.length], [n, hi, gap] = CN[sp], near = host.filter((i) => Math.hypot(i.p[0] - c[0], i.p[2] - c[2]) < 5.5), g = group({ sp, c: V(c[0], c[1] + 1.4, c[2]), r: 6 }), L = []; for (let i = 0; i < num(n); i++) { let q = null; for (let j = 0; j < 9; j++) { const h = near[Math.floor(R() * near.length)].p, up = 0.35 + Math.pow(R(), 1.6) * hi, x = h[0] + rnd(-0.75, 0.75), y = h[1] + 0.5, z = h[2] + rnd(-0.75, 0.75); q = [x, y, z, up]; if (!L.some((m) => (m[0] - x) ** 2 + (m[1] + m[3] - y - up) ** 2 + (m[2] - z) ** 2 < gap * gap)) break; } L.push(q); add(sp, 0, g, q[0], q[1], q[2], { up: q[3] }); } });
  // ---- the stream of fusiliers, the school of barracudas
  for (const [k, sp, n, v, w] of [['a', 'fusilier', 540, 1.7, 1], ['b', 'fusilier', 560, 1.7, 1], ['c', 'fusilier', 380, 1.5, 1.1], ['d', 'barracuda', 46, 0.75, 1.5]]) { const curve = new THREE.CatmullRomCurve3(PATHS[k].map((p) => V(...p)), true), g = group({ sp, c: V(0, 0, 0), r: 9, curve, len: curve.getLength(), u: R(), v, w }); for (let i = 0; i < num(n); i++) { const p = curve.getPointAt(groups[g].u); add(sp, 1, g, p.x + rnd(-2, 2) * w, p.y + rnd(-1, 1) * w, p.z + rnd(-2, 2) * w, { off: ball() }); } }
  // ---- the ball of sardines, the column of jacks, the glassfish under the arch and at the cave mouth
  const swirl = (sp, n, x, y, z, k, v, r) => { const g = group({ sp, c: V(x, y, z), r, k, v }); for (let i = 0; i < num(n); i++) { const a = R() * 6.283, q = (2 + R() * 3.4) * k; add(sp, 2, g, x + Math.cos(a) * q, y + rnd(-3, 3) * k, z + Math.sin(a) * q, { off: [R(), R(), R()] }); } };
  swirl('sardine', 3500, BALL.x, BALL.y, BALL.z, 1, 1.9, 8); swirl('sardine', 430, -63.4, -18.6, -37.4, 0.62, 1.15, 5); swirl('glass', 400, ARCH.x - 3.4, ARCH.y + 1.7, ARCH.z + 1.4, 0.36, 0.3, 3); swirl('glass', 380, -30.5, -11.6, -11, 0.36, 0.28, 3); swirl('glass', 360, -45, -15.6, -22.5, 0.32, 0.26, 3);
  { const g = group({ sp: 'jack', c: V(TORNADO.x, TORNADO.y, TORNADO.z), r: 13 }); for (let i = 0; i < num(640); i++) { const a = R() * 6.283, h = R() * 2 - 1; add('jack', 3, g, TORNADO.x + Math.cos(a) * TORNADO.r, TORNADO.y + h * TORNADO.h, TORNADO.z + Math.sin(a) * TORNADO.r, { off: [h, 0.72 + R() * 0.62, R()] }); } }
  // ---- bluestripe snappers: gathered in a crowd, all facing into the current
  const spots = reef.items.filter((i) => i.pal < 4 && (i.name === 'brain' || i.name === 'table' || i.name === 'finger') && i.p[1] > -14 && Math.abs(i.p[0] - channelX(i.p[2])) < 20), wall = reef.items.filter((i) => i.pal < 4 && (i.name === 'fan' || i.name === 'plate' || i.name === 'barrel') && i.p[1] < -12 && i.p[1] > -34 && i.p[2] < zEdge(i.p[0]) + 2 && Math.abs(i.p[0] - 12) < 50);
  { const used = []; for (let k = 0; k < 400 && used.length < 7; k++) { const s = spots[Math.floor(R() * spots.length)].p; if (Math.abs(s[0] - channelX(s[2])) > 12 || used.some((u) => Math.hypot(u[0] - s[0], u[2] - s[2]) < 14) || sdf(s[0], s[1] + 1.4, s[2]) < 0.8) continue; used.push(s); const g = group({ sp: 'snapper', c: V(s[0], s[1] + 1.25, s[2]), home: V(s[0], s[1] + 1.25, s[2]), r: 4 }); for (let i = 0; i < num(58); i++) { const q = ball(); add('snapper', 6, g, s[0] + q[0] * 1.7, s[1] + 1.25 + q[1] * 0.62, s[2] + q[2] * 1.3, { off: [q[0] * 1.7, q[1] * 0.62, q[2] * 1.3] }); } } }
  // ---- small groups and a few loners wandering around the reef: [species, groups, fish in each, radius, group speed, height above the coral, curiosity (how close they come to the diver)]
  for (const [sp, k, n, sz, v, up, cu, wl] of [['bluetang', 8, 11, 1.9, 0.75, 1, 9], ['butterfly', 17, 2, 0.6, 0.6, 0.8, 9], ['idol', 9, 4, 1, 0.6, 0.9, 9], ['parrot', 7, 5, 1.9, 0.75, 1.1, 8], ['banner', 8, 8, 1.4, 0.6, 1.5, 9], ['batfish', 3, 7, 1.7, 0.6, 2.2, 17], ['angel', 8, 2, 0.8, 0.5, 0.8, 8], ['trigger', 7, 1, 0.3, 0.5, 0.9, 7], ['boxfish', 10, 1, 0.2, 0.22, 0.5, 6], ['lionfish', 9, 1, 0.2, 0.09, 0.45, 0], ['napoleon', 4, 1, 0.3, 0.55, 2.2, 14], ['butterfly', 6, 2, 0.6, 0.5, 0.8, 8, 1], ['angel', 4, 2, 0.8, 0.45, 0.8, 8, 1], ['banner', 5, 9, 1.5, 0.5, 1.2, 9, 1]])
    for (let i = 0; i < Math.ceil(k * Math.min(1, scale * 1.3)); i++) { const from = wl && wall.length ? wall : spots, s = from[Math.floor(R() * from.length)].p, out = wl ? -1.4 : 0, g = group({ sp, c: V(s[0], s[1] + up, s[2] + out), r: sz + 2, goal: V(s[0], s[1] + up, s[2] + out), wait: R() * 9, near: from, v, up, cu, out }); for (let j = 0; j < n; j++) { const q = ball(); add(sp, 4, g, s[0] + q[0] * sz, s[1] + up + q[1] * sz * 0.4, s[2] + out + q[2] * sz, { off: [q[0] * sz, q[1] * sz * 0.5, q[2] * sz] }); } }
  // ---- clownfish in the anemones
  reef.items.filter((i) => i.name === 'anemone' && i.pal < 4).sort((a, b) => Math.abs(a.p[0] - channelX(a.p[2])) - Math.abs(b.p[0] - channelX(b.p[2]))).slice(0, 90).forEach((it) => { const h = it.p, u = V(0, 1, 0).applyQuaternion(new THREE.Quaternion(...it.q)), g = group({ sp: 'clown', c: V(h[0], h[1], h[2]).addScaledVector(u, 0.35 * h[3]), r: 0.8 }); for (let j = 0; j < 3; j++) add('clown', 5, g, groups[g].c.x, groups[g].c.y, groups[g].c.z, { off: [(j + R() * 0.6) * 2.09, 0.14 + j * 0.10 + R() * 0.05, R()], up: h[3] }); });

  const N = T.length, F = (k = 1) => new Float32Array(N * k), P = F(3), Vl = F(3), H = F(3), O = F(3), AV = F(3), Fw = F(3), ph = F(), bend = F(), roll = F(), scare = F(), seed = F(), len = F(), up = F(), tl = F(), mode = new Uint8Array(N), grp = new Uint16Array(N), big = new Uint8Array(N), spd = [], order = Object.keys(SPECIES), sid = new Uint8Array(N);
  T.sort((a, b) => order.indexOf(a.sp) - order.indexOf(b.sp)); T.forEach((f, i) => { P.set([f.x, f.y, f.z], i * 3); H.set([f.x, f.y, f.z], i * 3); O.set(f.off || [R(), R(), R()], i * 3); const a = R() * 6.283; Vl.set([Math.cos(a) * 0.3, 0, Math.sin(a) * 0.3], i * 3); Fw.set([Math.cos(a), 0, Math.sin(a)], i * 3); mode[i] = f.mode; grp[i] = f.g; seed[i] = R(); len[i] = SPECIES[f.sp].len * (0.8 + 0.42 * R()); big[i] = SPECIES[f.sp].len > 0.4 ? 1 : 0; up[i] = f.up || 0; ph[i] = R() * 6.283; sid[i] = order.indexOf(f.sp); spd.push(SPECIES[f.sp]); });
  // two grids to find neighbours: small cells for small fish, large cells for large ones. The spacing radius is always under half a cell, so only eight cells need checking
  const HS = 32768, heads = [new Int32Array(HS), new Int32Array(HS)], next = new Int32Array(N), CS = [0.85, 3.2], hash = (a, b, c) => ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) & (HS - 1);
  let frame = 0; const v = V(), v2 = V();
  // One small function per job: when a function is too big, meeting an unusual branch makes Safari's engine compile the whole thing again, and the game stalls for seconds
  function lead(dt, t, S, preds) { // where the whole school is going
    const calm = S.calm;
    for (let gi = 0; gi < groups.length; gi++) { const g = groups[gi];
      if (g.curve) { g.u = (g.u + (dt * g.v) / g.len) % 1; g.curve.getPointAt(g.u, g.c); g.tan = g.curve.getTangentAt(g.u, g.tan || V()); const d = g.c.distanceTo(S.pos); if (calm > 0.8 && d < 20) { v.copy(S.pos).addScaledVector(S.fwd, 2.5); v.y += 1.1; g.c.lerp(v, (g.sp === 'barracuda' ? 0.3 : 0.6) * (1 - d / 20)); } }
      if (g.goal) { g.wait -= dt; const d = g.c.distanceTo(S.pos), cur = calm > 0.85 && d < g.cu && S.speed < 2.2 && !S.surf; g.cur = (g.cur || 0) + ((cur ? 1 : 0) - (g.cur || 0)) * Math.min(1, dt * 0.5); if (g.wait < 0) { let b = null, bd = 1e9; for (let i = 0; i < 6; i++) { const s = g.near[Math.floor(Math.random() * g.near.length)].p, q = hyp(s[0] - g.c.x, s[1] - g.c.y, s[2] - g.c.z); if (q > 2.5 && q < bd) { bd = q; b = s; } } if (b) g.goal.set(b[0], b[1] + g.up * (0.8 + Math.random() * 0.7), b[2] + g.out); g.wait = (5 + Math.random() * 10) * (g.v < 0.3 ? 3 : 1); }
        v.copy(g.goal); if (g.cur > 0.05) { v2.copy(S.fwd).multiplyScalar(2.1).add(S.pos); v2.x += Math.sin(t * 0.3 + g.r * 9 + g.u0) * 1.6; v2.z += Math.cos(t * 0.23 + g.u0) * 1.1; v2.y += 0.3; v.lerp(v2, g.cur * 0.8); } v.sub(g.c); const l = v.length(); if (l > 0.3) g.c.addScaledVector(v, Math.min(1, (dt * g.v) / l)); const q = world.dist(g.c.x, g.c.y, g.c.z), lim = 0.5 + g.up * 0.35; if (q < lim) g.c.y += (lim - q) * dt * 1.5; if (g.c.y > -1.8) g.c.y -= dt; }
      if (g.home) { g.c.set(g.home.x + Math.sin(t * 0.07 + g.u0) * 0.9, g.home.y + Math.sin(t * 0.11 + g.u0 * 2) * 0.22, g.home.z + Math.cos(t * 0.053 + g.u0) * 0.8); }
      g.pr = null; for (let k = 0; k < preds.length; k++) { const p = preds[k]; if (hyp(g.c.x - p.x, g.c.y - p.y, g.c.z - p.z) < p.w + g.r + 5) (g.pr ??= []).push(p); }
    }
  }
  function bins() {
    heads[0].fill(-1); heads[1].fill(-1); for (let i = 0; i < N; i++) { const c = CS[big[i]], hd = heads[big[i]], h = hash(Math.floor(P[i * 3] / c), Math.floor(P[i * 3 + 1] / c), Math.floor(P[i * 3 + 2] / c)); next[i] = hd[h]; hd[h] = i; }
  }
  const Q = new Float64Array(7); // desired direction (0 to 2), urgency (3), current position (4 to 6)
  function aim(i, o, m, g, s, t, sc, x, y, z) {
    const sd = seed[i]; let tx = 0, ty = 0, tz = 0, kk = 2.2;
      if (m === 0) { const w = up[i] * (1 - 0.8 * Math.min(1, sc * 2)), hx = H[o] + Math.sin(t * 0.33 + sd * 40) * 0.33 * up[i], hz = H[o + 2] + Math.cos(t * 0.27 + sd * 70) * 0.33 * up[i], hy = H[o + 1] + w + Math.sin(t * 0.6 + sd * 90) * 0.13; const dart = Math.sin(t * (0.7 + sd) + sd * 300) > 0.93 ? 2.2 : 1; kk = 2.6; tx = (hx - x) * 0.9 * dart + 0.16; ty = (hy - y) * 1.2; tz = (hz - z) * 0.9 * dart + 0.12; }
      else if (m === 1) { const r = (1.35 + 0.35 * Math.sin(t * 0.4 + g.r)) * g.w, gv = g.v, ox = O[o] * r * 2.6, oy = O[o + 1] * r, oz = O[o + 2] * r * 2.6, lag = O[o] * 3.2 * g.w; const px = g.c.x - g.tan.x * lag + ox * 0.5 + Math.sin(t * 0.7 + sd * 20) * 0.4, py = g.c.y - g.tan.y * lag + oy + Math.sin(t * 0.9 + lag) * 0.3, pz = g.c.z - g.tan.z * lag + oz * 0.5, q = 0.41 * gv; tx = g.tan.x * gv + (px - x) * q; ty = g.tan.y * gv + (py - y) * q; tz = g.tan.z * gv + (pz - z) * q; }
      else if (m === 2) { const a = Math.atan2(z - g.c.z, x - g.c.x), q = hyp(x - g.c.x, z - g.c.z, 0), wob = 1 + 0.28 * Math.sin(a * 2 + t * 0.35) + 0.16 * Math.sin(a * 3 - t * 0.5), kg = g.k, Rr = (1.5 + O[o] * 2.9) * wob * kg, hy = g.c.y + (O[o + 1] * 2 - 1) * (3.3 - O[o] * 1.5) * (kg < 0.5 ? kg * 1.4 : 1) * (1 + 0.25 * Math.sin(t * 0.3 + a)), sp = g.v, e = kg < 0.5 ? 1.6 : 0.9; tx = -Math.sin(a) * sp + Math.cos(a) * (Rr - q) * e; tz = Math.cos(a) * sp + Math.sin(a) * (Rr - q) * e; ty = (hy - y) * 0.7; }
      else if (m === 3) { const a = Math.atan2(z - g.c.z, x - g.c.x), q = hyp(x - g.c.x, z - g.c.z, 0), f = O[o], Rr = TORNADO.r * O[o + 1] * (1 + 0.38 * f * f + 0.12 * Math.sin(t * 0.25 + f * 4)) , hy = g.c.y + f * TORNADO.h + Math.sin(t * 0.21 + sd * 6 + a) * 1.2, cxx = Math.sin(t * 0.13 + f * 1.6) * 1.8, czz = Math.cos(t * 0.11 + f * 1.4) * 1.8; const sp = 1.75; tx = -Math.sin(a) * sp + Math.cos(a) * (Rr - q) * 0.6 + cxx * 0.12; tz = Math.cos(a) * sp + Math.sin(a) * (Rr - q) * 0.6 + czz * 0.12; ty = (hy - y) * 0.45; kk = 1.6; }
      else if (m === 4) { const px = g.c.x + O[o] + Math.sin(t * 0.4 + sd * 30) * 0.4 * Math.min(1, g.v * 2), py = g.c.y + O[o + 1] + Math.sin(t * 0.5 + sd * 50) * 0.16, pz = g.c.z + O[o + 2] + Math.cos(t * 0.36 + sd * 20) * 0.4 * Math.min(1, g.v * 2); tx = (px - x) * 0.75; ty = (py - y) * 0.8; tz = (pz - z) * 0.75; const l = hyp(tx, ty, tz), q = s.v[0] * 1.5; if (l > q && sc < 0.1) { tx *= q / l; ty *= q / l; tz *= q / l; } }
      else if (m === 6) { const w = 0.10, px = g.c.x + O[o] + Math.sin(t * 0.23 + sd * 40) * w, py = g.c.y + O[o + 1] + Math.sin(t * 0.31 + sd * 50) * w, pz = g.c.z + O[o + 2] + Math.cos(t * 0.27 + sd * 30) * w; tx = (px - x) * 0.6; ty = (py - y) * 0.7; tz = (pz - z) * 0.6; }
      else { const a = O[o] + t * 0.62 * (0.8 + 0.4 * Math.sin(t * 0.21 + g.r + grp[i])), r = O[o + 1] * up[i] * (1 - 0.6 * Math.min(1, sc * 2)), px = g.c.x + Math.cos(a) * r + Math.sin(t * 1.9 + sd * 9) * 0.05, py = g.c.y + 0.02 + 0.13 * Math.sin(t * 0.9 + sd * 60) * up[i] - sc * 0.12, pz = g.c.z + Math.sin(a) * r; tx = (px - x) * 2.4; ty = (py - y) * 2.4; tz = (pz - z) * 2.4; kk = 4; }
    Q[0] = tx; Q[1] = ty; Q[2] = tz; Q[3] = kk;
  }
  function flee(pr, x, y, z) {
    for (let k = 0; k < pr.length; k++) { const p = pr[k], ex = x - p.x, ey = y - p.y, ez = z - p.z, e2 = ex * ex + ey * ey + ez * ez; if (e2 < p.w * p.w) { const e = Math.sqrt(e2) + 1e-3, f = ((1 - e / p.w) * 4.5) / e; Q[0] += ex * f; Q[1] += ey * f; Q[2] += ez * f; Q[3] = 4; } }
  }
  /** Keep a distance from the next fish. A fish is long and narrow, so its own space is long and narrow too: it only moves sideways and never piles up like train cars */
  function apart(i, o, m, h, L) {
    let x = Q[4], y = Q[5], z = Q[6], tx = Q[0], ty = Q[1], tz = Q[2];
        const b = big[i], c = CS[b], hd = heads[b], qx = x / c, qy = y / c, qz = z / c, a0 = Math.floor(qx), b0 = Math.floor(qy), c0 = Math.floor(qz), fx = qx - a0 > 0.5 ? 1 : -1, fy = qy - b0 > 0.5 ? 1 : -1, fz = qz - c0 > 0.5 ? 1 : -1, hx = Fw[o], hy = Fw[o + 1], hz = Fw[o + 2]; let cnt = 0, look = 0, ox = 0, oy = 0, oz = 0, avx = 0, avy = 0, avz = 0;
        for (let q = 0; q < 8 && look < 56; q++) for (let j = hd[hash(a0 + (q & 1 ? fx : 0), b0 + (q & 2 ? fy : 0), c0 + (q & 4 ? fz : 0))]; j >= 0 && look < 56; j = next[j]) {
          if (j === i) continue; look++; const p = j * 3, ex = x - P[p], ey = y - P[p + 1], ez = z - P[p + 2], RR = (L + len[j]) * 0.5, e2 = ex * ex + ey * ey + ez * ez; if (e2 > RR * RR * 1.7) continue; avx += Vl[p]; avy += Vl[p + 1]; avz += Vl[p + 2]; cnt++;
          const al = ex * hx + ey * hy + ez * hz; let lx = ex - al * hx, ly = ey - al * hy, lz = ez - al * hz; const l2 = lx * lx + ly * ly + lz * lz, mm = (al * al) / (RR * RR * 1.2) + l2 / (RR * RR * 0.2); if (mm >= 1) continue;
          const l = Math.sqrt(l2), pw = 1 - Math.sqrt(mm); if (l > 1e-3) { lx /= l; ly /= l; lz /= l; } else { const q2 = i < j ? 1 : -1; lx = hz * q2; ly = 0.3 * q2; lz = -hx * q2; } const f = pw * 2.4, w = pw * (RR * 2.1 + 0.28); tx += lx * f; ty += ly * f; tz += lz * f; ox += lx * w; oy += ly * w; oz += lz * w; }
        if (cnt) { const l = hyp(ox, oy, oz) * h, f = h * (l > L * 0.25 ? (L * 0.25) / l : 1); x += ox * f; y += oy * f; z += oz * f; if (m === 1 || m === 2 || m === 3 || m === 6) { const q = 0.7 / cnt; tx += avx * q - Vl[o] * 0.7; ty += avy * q - Vl[o + 1] * 0.7; tz += avz * q - Vl[o + 2] * 0.7; } }
    Q[0] = tx; Q[1] = ty; Q[2] = tz; Q[4] = x; Q[5] = y; Q[6] = z;
  }
  function rocks(i, o, m, s, L, dd, sc) {
    const x = Q[4], y = Q[5], z = Q[6];
        AV[o] = AV[o + 1] = AV[o + 2] = 0; const d = world.dist(x, y, z), lim = (m === 0 ? 0.3 : 0.55) + L * 0.8; if (d < lim) { const e = 0.9, gx = world.dist(x + e, y, z) - world.dist(x - e, y, z), gy = world.dist(x, y + e, z) - world.dist(x, y - e, z), gz = world.dist(x, y, z + e) - world.dist(x, y, z - e), l = hyp(gx, gy, gz) || 1, f = ((lim - d) * 3.2) / l; AV[o] = gx * f; AV[o + 1] = gy * f; AV[o + 2] = gz * f; }
        if (dd < 15 && sc < 0.25 && s.shy[1] > 0.4) { const c = reef.touch(x + Fw[o] * L * 0.3, y, z + Fw[o + 2] * L * 0.3), lm = 0.08 + L * 0.35; if (c.d < lm) { const f = Math.min(1.6, (lm - c.d) * 7); AV[o] += c.x * f; AV[o + 1] += (c.y + 0.25) * f; AV[o + 2] += c.z * f; } }
  }
  function move(i, o, m, s, L, h, t, sc) {
    let tx = Q[0], ty = Q[1], tz = Q[2]; const kk = Q[3], x = Q[4], y = Q[5], z = Q[6], sd = seed[i];
      tx += AV[o]; ty += AV[o + 1]; tz += AV[o + 2]; if (y > -1.2) ty -= (y + 1.2) * 3;
      let vx = Vl[o], vy = Vl[o + 1], vz = Vl[o + 2]; const K = 1 - Math.exp(-h * kk); vx += (tx - vx) * K; vy += (ty - vy) * K; vz += (tz - vz) * K; const sp = Math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-5, mx = s.v[1]; if (sp > mx) { const f = mx / sp; vx *= f; vy *= f; vz *= f; }
      Vl[o] = vx; Vl[o + 1] = vy; Vl[o + 2] = vz; P[o] = x + vx * h; P[o + 1] = y + vy * h; P[o + 2] = z + vz * h;
      // heading: when it drifts slowly it turns to face the current
      let fx = vx, fy = vy * 0.75, fz = vz; if (sp < 0.45) { const w = 1 - sp / 0.45, k = m === 6 ? 0.3 : 1; fx = fx * (1 - w * 0.75) + (0.42 + 0.3 * k * Math.sin(sd * 50 + t * 0.2)) * w * 0.4; fz = fz * (1 - w * 0.75) + (0.3 + 0.35 * k * Math.cos(sd * 80 + t * 0.17)) * w * 0.4; fy *= 0.5; } let l = hyp(fx, fy, fz) || 1; fx /= l; fy /= l; fz /= l; const kt = 1 - Math.exp(-h * (sc > 0.15 ? 12 : 5) * (big[i] ? 0.6 : 1)), ax = Fw[o], ay = Fw[o + 1], az = Fw[o + 2], cr = az * fx - ax * fz; let nx = ax + (fx - ax) * kt, ny = ay + (fy - ay) * kt, nz = az + (fz - az) * kt; if (ax * fx + ay * fy + az * fz < -0.7) { nx += az * 0.3; nz -= ax * 0.3; } l = hyp(nx, ny, nz) || 1; Fw[o] = nx / l; Fw[o + 1] = ny / l; Fw[o + 2] = nz / l;
      bend[i] += (clamp(cr * 1.1, -0.9, 0.9) - bend[i]) * (1 - Math.exp(-h * 7)); roll[i] += (clamp(cr * -0.7, -0.6, 0.6) + (m === 2 || m === 3 ? Math.sin(t * 1.3 + sd * 50 + x * 0.6) * 0.22 : Math.sin(t * 0.8 + sd * 60) * 0.07) - roll[i]) * (1 - Math.exp(-h * 5)); ph[i] += h * (s.beat * (0.45 + 0.8 * Math.min(1.7, sp / (s.v[0] * 1.3))));
  }
  function one(i, o, h, t, calm, dd, ddx, ddy, ddz) {
    const x = P[o], y = P[o + 1], z = P[o + 2], m = mode[i], g = groups[grp[i]], s = spd[i], L = len[i];
    const shy = s.shy[0] + (s.shy[1] - s.shy[0]) * calm; let sc = scare[i]; const hit = dd < shy ? 1 - dd / shy : 0; sc += (hit * (1.4 - 0.7 * calm) - sc) * Math.min(1, h * (hit > sc ? 9 : 0.8)); scare[i] = sc;
    aim(i, o, m, g, s, t, sc, x, y, z);
    if (hit > 0) { const f = (hit * (2.6 + 5.5 * (1 - calm))) / dd; Q[0] += ddx * f; Q[1] += ddy * f * 0.6; Q[2] += ddz * f; Q[3] = 5; }
    if (g.pr) flee(g.pr, x, y, z);
    Q[4] = x; Q[5] = y; Q[6] = z; if (dd < 36) apart(i, o, m, h, L);
    if ((i + frame) % 5 === 0 && m !== 5) rocks(i, o, m, s, L, dd, sc);
    move(i, o, m, s, L, h, t, sc);
  }
  function step(dt, t, S, preds) {
    frame++; api.t = t; const dx0 = S.pos.x, dy0 = S.pos.y, dz0 = S.pos.z, calm = S.calm; lead(dt, t, S, preds); bins();
    for (let i = 0; i < N; i++) {
      const o = i * 3, ddx = P[o] - dx0, ddy = P[o + 1] - dy0, ddz = P[o + 2] - dz0, dd = Math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) + 1e-4;
      const lazy = dd < 17 ? 1 : dd < 32 ? 2 : dd < 60 ? 4 : 9; if (lazy > 1 && (i + frame) % lazy) continue; const h = clamp(t - tl[i], 0, 0.2); tl[i] = t; // far fish are computed only every few frames, and drawing fills in smoothly between
      one(i, o, h, t, calm, dd, ddx, ddy, ddz);
    }
  }
  groups.forEach((g, i) => { g.u0 = i * 2.399; });
  // ---- drawing
  const mk = (close) => lit({ side: THREE.FrontSide, defines: close ? { CLOSE: 1 } : {}, vpars: `in vec4 color, _mat, iP, iF, iB; out vec4 vC, vM; out float vS;`,
    vert: `float z = position.z, tl = smoothstep(.3, -.5, z), am = iB.z * (.012 + .115 * tl * tl), pz = iF.w + z * 5.2, sd = sin(pz) * am + iB.x * .55 * (z - .12) * (z - .12) * (z < .12 ? 1. : -.35), an = cos(pz) * am * 5.2 * .6 + iB.x * 1.1 * (z - .12) * (z < .12 ? 1. : -.35); float ca = cos(an), sa = sin(an);
      vec3 L = vec3(position.x * ca + sd, position.y, z - position.x * sa), n = vec3(normal.x * ca + normal.z * sa, normal.y, normal.z * ca - normal.x * sa); float fl = _mat.z; L.x += fl * .05 * sin(uTime * 7. + iB.w * 50.); L.y += abs(fl) * .06 * sin(uTime * 6.3 + iB.w * 40.);
      vec3 f = iF.xyz, r = normalize(cross(vec3(0., 1., 0.), f) + vec3(1e-5, 0., 0.)), u = cross(f, r); float cr = cos(iB.y), sr = sin(iB.y); vec3 r2 = r * cr + u * sr, u2 = u * cr - r * sr; P = iP.xyz + (r2 * L.x + u2 * L.y + f * L.z) * iP.w; N = r2 * n.x + u2 * n.y + f * n.z; vC = color; vM = _mat; vS = iB.w;`,
    pars: `in vec4 vC, vM; in float vS;`, frag: `
      #ifdef CLOSE
      { float dc = length(vP - cameraPosition); if (dc < .5 * uClear && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))) > smoothstep(.16, .5, dc / uClear)) discard; }
      #endif
      { float q = -dot(V, s.N); s.N = normalize(s.N - V * max(0., .3 - q)); } vec4 cC = clamp(vC, 0., 1.); s.alb = cC.rgb * (.88 + .24 * vS); s.ao = mix(1., cC.a, .8); float sv = clamp(vM.w, 0., 1.); s.metal = sv * .82; s.ro = mix(clamp(vM.x, .25, 1.), .3, sv); s.sss = clamp(vM.y, 0., 1.); s.spec = 1.3;` });
  const D = []; order.forEach((sp, k) => { const ids = []; for (let i = 0; i < N; i++) if (sid[i] === k) ids.push(i); const lods = [0, 1].map((l) => gltf.getObjectByName(`${SPECIES[sp].model || sp}_lod${l}`)); if (!lods[0] || !ids.length) return; const mats = [mk(true), mk(false)]; const q = lods.map((m, l) => { const s = (m || lods[0]).geometry, g = new THREE.InstancedBufferGeometry(), n = l ? ids.length : Math.min(ids.length, 280); g.index = s.index; for (const a of ['position', 'normal', 'color', '_mat']) g.setAttribute(a, s.attributes[a]); for (const a of ['iP', 'iF', 'iB']) { const b = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4); b.setUsage(THREE.DynamicDrawUsage); g.setAttribute(a, b); } g.instanceCount = 0; const mesh = new THREE.Mesh(g, mats[l]); mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; if (l) mesh.layers.enable(CAST); scene.add(mesh); return { mesh, g, n, c: 0, tri: s.index.count / 3 }; });
    { const s = (lods[1] || lods[0]).geometry, g = new THREE.InstancedBufferGeometry(); g.index = s.index; for (const a of ['position', 'normal', 'color', '_mat']) g.setAttribute(a, s.attributes[a]); for (const a of ['iP', 'iF', 'iB']) g.setAttribute(a, q[0].g.attributes[a]); g.instanceCount = 0; const m = new THREE.Mesh(g, mats[1]); m.frustumCulled = false; m.matrixAutoUpdate = false; m.layers.set(CAST); scene.add(m); q[0].sh = m; } // near fish cast shadows with the simpler model
    D.push({ sp, ids, q, L: SPECIES[sp].len, w: SPECIES[sp].soft ?? 1 }); });
  const M = new THREE.Matrix4(), pl = new Float32Array(20), ATT = ['iP', 'iF', 'iB'];
  function draw(cam) {
    M.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); const e = M.elements; for (let i = 0; i < 5; i++) { const r = i >> 1, k = i & 1 ? -1 : 1; let x = e[3] + k * e[r], y = e[7] + k * e[4 + r], z = e[11] + k * e[8 + r], w = e[15] + k * e[12 + r]; const l = 1 / Math.hypot(x, y, z); pl.set([x * l, y * l, z * l, w * l], i * 4); } const cx = cam.position.x, cy = cam.position.y, cz = cam.position.z; api.vis = 0; api.tris = 0;
    for (let di = 0; di < D.length; di++) { const d = D[di], ids = d.ids, m = d.q.length; for (let k = 0; k < m; k++) d.q[k].c = 0; const n0 = ((3.6 + d.L * 14) * api.near) ** 2, far = Math.min(75, 26 + d.L * 130) ** 2; for (let j = 0; j < ids.length; j++) { const i = ids[j], o = i * 3, e = Math.min(0.2, api.t - tl[i]), x = P[o] + Vl[o] * e, y = P[o + 1] + Vl[o + 1] * e, z = P[o + 2] + Vl[o + 2] * e, dx = x - cx, dy = y - cy, dz = z - cz, d2 = dx * dx + dy * dy + dz * dz; if (d2 > far) continue; let ok = true; for (let k = 0; k < 20; k += 4) if (pl[k] * x + pl[k + 1] * y + pl[k + 2] * z + pl[k + 3] < -1.2) { ok = false; break; } if (!ok) continue; const q = d2 < n0 && d.q[0].c < d.q[0].n ? d.q[0] : d.q[1], A = q.g.attributes, c = q.c++ * 4; if (q.c > q.n) { q.c--; continue; } const a = A.iP.array, b = A.iF.array, g = A.iB.array; a[c] = x; a[c + 1] = y; a[c + 2] = z; a[c + 3] = len[i]; b[c] = Fw[o]; b[c + 1] = Fw[o + 1]; b[c + 2] = Fw[o + 2]; b[c + 3] = ph[i]; g[c] = bend[i]; g[c + 1] = roll[i]; g[c + 2] = (0.75 + 0.7 * Math.min(1, scare[i] * 2)) * d.w; g[c + 3] = seed[i]; }
      for (let k = 0; k < m; k++) { const q = d.q[k]; q.g.instanceCount = q.c; q.mesh.visible = q.c > 0; if (q.sh) { q.sh.geometry.instanceCount = q.c; q.sh.visible = q.c > 0; } api.vis += q.c; api.tris += q.c * q.tri; if (q.c) for (let a = 0; a < 3; a++) { const t = q.g.attributes[ATT[a]]; t.clearUpdateRanges(); t.addUpdateRange(0, q.c * 4); t.needsUpdate = true; } } }
  }
  const api = { near: 1, N, P, Fw, Vl, groups, grp, sid, order, scare, step, draw, len, vis: 0, tris: 0, t: 0 }; return api;
}
