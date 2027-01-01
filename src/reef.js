// Draws more than a hundred thousand corals: each frame picks only those in view, detailed up close and simpler with distance (three levels)
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { lit, U } from './water.js';
import { CAST } from './shadows.js';
import { KINDS, NAMES, GLOW } from './kinds.js';
import { rng } from './noise.js';
import { addStal } from './stal.js';

/** Surface pattern: R polyps, G brain grooves, B pores, A stripes */
export function detailTexture(renderer, size = 512) {
  const R = rng(9), w = Array.from({ length: 40 }, () => { const a = R() * 6.283, k = 15 + R() * 3.4; return new THREE.Vector4(Math.round(Math.cos(a) * k), Math.round(Math.sin(a) * k), R() * 6.283, 0); });
  const t = rt(size, size, { type: THREE.UnsignedByteType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 });
  draw(renderer, pass(`precision highp float; in vec2 vUv; out vec4 o; uniform vec4 w[40]; vec2 h2(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
    float vor(vec2 p, float f, float j){ p *= f; vec2 i = floor(p), t = fract(p); float a = 8.; for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 g = vec2(x, y), r = g + .5 + (h2(mod(i + g, f) + 3.) - .5) * j - t; a = min(a, dot(r, r)); } return sqrt(a); }
    void main(){ float s = 0.; for (int i = 0; i < 40; i++) s += cos(6.28318 * dot(w[i].xy, vUv) + w[i].z); s /= 4.5; float d = vor(vUv, 22., .55), p = vor(vUv + .3, 9., .9), q = vor(vUv, 26., .8);
      o = vec4(smoothstep(.46, .12, d) - .55 * smoothstep(.2, .05, d), smoothstep(-.75, .75, s), 1. - max(smoothstep(.34, .16, p), .5 * smoothstep(.3, .12, q)), .5 + .5 * sin(vUv.y * 6.28318 * 18. + 1.5 * sin(vUv.x * 6.28318 * 2.))); }`, { w: { value: w } }), t); renderer.setRenderTarget(null); return t.texture;
}
const rotQ = (q, x, y, z) => { const [a, b, c, w] = q, tx = 2 * (b * z - c * y), ty = 2 * (c * x - a * z), tz = 2 * (a * y - b * x); return [x + w * tx + b * tz - c * ty, y + w * ty + c * tx - a * tz, z + w * tz + a * ty - b * tx]; };
const lin = (h) => { const c = new THREE.Color(h); return [c.r, c.g, c.b]; };

export async function loadReef(renderer, scene, gltf, buf) {
  addStal(gltf);
  const dv = new DataView(buf), N = dv.getUint32(0, true), NS = dv.getUint32(4, true);
  const TW = 1024, TH = Math.ceil((N * 4) / TW), D = new Float32Array(TW * TH * 4), pos = new Float32Array(N * 4), groups = new Map(), items = [];
  for (let i = 0; i < N; i++) { const o = 8 + i * 28, K = dv.getUint8(o), v = dv.getUint8(o + 1), pal = dv.getUint8(o + 2), sd = dv.getUint8(o + 3) / 255, name = NAMES[K], p = [0, 1, 2, 3].map((k) => dv.getFloat32(o + 4 + k * 4, true)), q = [0, 1, 2, 3].map((k) => dv.getInt16(o + 20 + k * 2, true) / 32767); const gl = pal > 3, c = gl ? GLOW[pal - 4] : KINDS[name].pal[pal], a = lin(c[0]), b = lin(c[1]), j = 0.82 + 0.36 * sd, h = ((sd * 7.13) % 1) * 0.16 - 0.08;
    D.set([...p, ...q, a[0] * j * (1 + h), a[1] * j, a[2] * j * (1 - h), gl ? 1 : 0, b[0] * j * (1 + h), b[1] * j, b[2] * j * (1 - h), sd], i * 16); pos.set(p, i * 4); const key = `${name}_${v}`; if (!groups.has(key)) groups.set(key, { name, ids: [] }); groups.get(key).ids.push(i); items.push({ name, pal, p, q }); }
  const tex = new THREE.DataTexture(D, TW, TH, THREE.RGBAFormat, THREE.FloatType); tex.needsUpdate = true;
  const uClose = { value: 0.9 }, det = detailTexture(renderer), uDiver = { value: new THREE.Vector3(0, 99, 0) }, uShy = { value: 0.6 };
  const mk = (kind, near, close) => { const K = KINDS[kind]; return lit({ uniforms: { tI: { value: tex }, tDet: { value: det }, uDiver, uShy, uDet: { value: new THREE.Vector4(...K.det) }, uAmp: { value: K.amp }, uK: { value: K.k }, uCull: { value: 60 }, uR: { value: 1 }, uClose }, defines: { ...(close ? { CLOSE: 1 } : {}) /* only corals right by the camera have 'discard': with it the GPU can no longer skip hidden parts */, ...(near && K.amp ? (kind === 'brain' ? { NEAR: 1, BRAIN: 1 } : kind === 'stal' ? { NEAR: 1, STAL: 1 } : { NEAR: 1 }) : {}), ...(K.dark ? {} : { FLUO: 1 }), ...(kind === 'xmas' ? { WORM: 1 } : {}) },
    vpars: `in vec4 color, _mat; in float iId; uniform sampler2D tI; uniform vec3 uDiver; uniform float uShy; out vec4 vC, vM; out vec3 vO, vOn, vB, vT; flat out vec2 vG; flat out vec4 vQ; uniform float uCull, uR; vec3 rot(vec4 q, vec3 v){ return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }`,
    vert: `int id = int(iId + .5) * 4; ivec2 b = ivec2(id % ${TW}, id / ${TW}); vec4 A = texelFetch(tI, b, 0), Q = texelFetch(tI, b + ivec2(1, 0), 0), B = texelFetch(tI, b + ivec2(2, 0), 0), T = texelFetch(tI, b + ivec2(3, 0), 0);
      A.w *= clamp((1. - length(A.xyz - cameraPosition) / min(uCull * uR * A.w, 76.)) * 7., 0., 1.); 
      #ifdef WORM
      A.w *= .06 + .94 * smoothstep(uShy, uShy + .28 + .3 * T.a, distance(A.xyz, uDiver)); // Christmas tree worms: they pull back into their tubes when the diver comes near
      #endif
      vQ = Q; vO = position * A.w; vOn = normal; P = rot(Q, position) * A.w + A.xyz; N = rot(Q, normal); float ph = dot(A.xyz, vec3(.32, .13, .27)), sw = _mat.z * A.w; vec2 cu = vec2(sin(uTime * .85 + ph) + .45 * sin(uTime * 1.9 + ph * 2.3 + position.y * 2.), .8 * cos(uTime * .67 + ph * 1.3) + .3 * sin(uTime * 2.3 + ph));
      P.xz += cu * sw * .15; P.y -= dot(cu, cu) * sw * .022; vec3 d = P - uDiver; float r = max(length(d), .01); P += d / r * sw * .3 * smoothstep(1.7, .3, r); vC = color; vM = _mat; vB = B.rgb; vT = T.rgb; vG = vec2(B.a, T.a);`,
    pars: `in vec4 vC, vM; in vec3 vO, vOn, vB, vT; flat in vec2 vG; flat in vec4 vQ; uniform sampler2D tDet; vec3 rot(vec4 q, vec3 v){ return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); } uniform vec4 uDet; uniform float uAmp, uK, uClose; uniform vec3 uDiver;
      #ifdef STAL
      float h13(vec3 p){ p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
      float vn(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(mix(h13(i), h13(i + vec3(1,0,0)), f.x), mix(h13(i + vec3(0,1,0)), h13(i + vec3(1,1,0)), f.x), f.y), mix(mix(h13(i + vec3(0,0,1)), h13(i + vec3(1,0,1)), f.x), mix(h13(i + vec3(0,1,1)), h13(i + 1.), f.x), f.y), f.z); }
      float drip(vec3 p){ return vn(p * vec3(10., 2.1, 10.)) * .6 + vn(p * vec3(27., 7., 27.)) * .28 + vn(p * vec3(70., 46., 70.)) * .12; } // flowstone: stripes running down with the dripping water
      #endif`,
    frag: `
      #ifdef CLOSE
      { float dc = length(vP - cameraPosition); if (dc < uClose && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))) > smoothstep(uClose * .35, uClose, dc)) discard; }
      #endif
      vec4 cC = clamp(vC, 0., 1.), cM = clamp(vM, 0., 1.); vec3 al = mix(vB, vT, cM.w); al *= cC.rgb * 1.12; s.ao = cC.a; s.ro = max(cM.x, .2); s.sss = cM.y; s.spec = .8;
      #ifdef NEAR
      float dist = length(vP - cameraPosition), fd = 1. - smoothstep(6., 17., dist); if (fd > .01) { 
        #ifdef BRAIN
        vec3 q = vO * 78. + vG.y * 50., gs = vec3(0.); float hs = 0.; for (int i = 0; i < 13; i++) { float y = 1. - (float(i) + .5) / 13., a = float(i) * 2.39996, r = sqrt(1. - y * y); vec3 k = vec3(cos(a) * r, y, sin(a) * r); float w = dot(k, q) + float(i * i) * 1.7; hs += cos(w); gs -= sin(w) * k; } float h0 = hs * .52, th = tanh(h0), h = .5 + .5 * th; vec3 g = rot(vQ, gs * .52 * (1. - th * th) * .5) * 78. * .0085 * fd; s.N = normalize(s.N - (g - s.N * dot(g, s.N)));
        #elif defined(STAL)
        vec3 q = vO + vG.y * 31.; const float e = .011; float h = drip(q); vec3 g = rot(vQ, vec3(drip(q + vec3(e, 0., 0.)), drip(q + vec3(0., e, 0.)), drip(q + vec3(0., 0., e))) - h) / e * .035 * fd; s.N = normalize(s.N - (g - s.N * dot(g, s.N))); al *= mix(vec3(1.), mix(vec3(.62, .5, .38), vec3(1.25, 1.22, 1.12), smoothstep(.25, .75, h)), fd);
        #else
        vec3 an = abs(vOn), q = vO * uK, U3, W3; vec2 uv; if (an.x > an.y && an.x > an.z) { uv = q.zy; U3 = vec3(0., 0., 1.); W3 = vec3(0., 1., 0.); } else if (an.y > an.z) { uv = q.xz; U3 = vec3(1., 0., 0.); W3 = vec3(0., 0., 1.); } else { uv = q.xy; U3 = vec3(1., 0., 0.); W3 = vec3(0., 1., 0.); }
        float lod = log2(max(max(length(dFdx(q)), length(dFdy(q))) * 512., 1.)); const float e = 1.6 / 512.; float h = dot(textureLod(tDet, uv, lod), uDet), hu = dot(textureLod(tDet, uv + vec2(e, 0.), lod), uDet), hv = dot(textureLod(tDet, uv + vec2(0., e), lod), uDet); vec3 g = rot(vQ, U3 * (hu - h) + W3 * (hv - h)) * (uAmp * uK / e) * fd; s.N = normalize(s.N - (g - s.N * dot(g, s.N))); 
        #endif
        al *= mix(1., .62 + .55 * h, fd * .8); s.ao *= mix(1., .7 + .3 * h, fd); }
      #endif
      s.alb = min(al, vec3(.95));
      #ifdef FLUO
      if (uNight > .01 && vG.x < .5 && fract(vG.y * 13.7) > .42) { float h = fract(vG.y * 5.31); vec3 fl = h < .45 ? vec3(.06, .95, .38) : h < .75 ? vec3(.04, .62, .95) : vec3(.95, .18, .55); s.emi = fl * cM.w * cM.w * uNight * .20 * (.65 + .35 * sin(uTime * .6 + vG.y * 40.)) * (.3 + .7 * cC.a); } // night: coral tips glow faintly
      #endif
      if (vG.x > .5) { float dd = length(vP - uDiver), wake = .55 + 1.5 * smoothstep(12., 2., dd), pu = .72 + .28 * sin(uTime * .8 + vG.y * 40. + vP.y * .8); s.emi = clamp(vT, 0., 1.) * (cM.w * cM.w * 3.4 + .12) * wake * pu * (.3 + .7 * cC.a); }` }); };
  const S = { near: 7, mid: 24, far: 78, size: 120, shadow: 26, sh1: 130, uCull: { value: 120 } }, L = [], all = new THREE.Group(), cellOf = (i) => `${Math.floor(pos[i * 4] / 12)},${Math.floor(pos[i * 4 + 1] / 16)},${Math.floor(pos[i * 4 + 2] / 12)}`; scene.add(all); const shadowOnly = 9;
  for (const [key, g] of groups) {
    const m0 = gltf.getObjectByName(`${key}_lod0`), m1 = gltf.getObjectByName(`${key}_lod1`), m2 = gltf.getObjectByName(`${key}_lod2`) ?? m1; if (!m0) { console.warn('missing model', key); continue; }
    const n = g.ids.length, mat0 = mk(g.name, true, true), mat1 = mk(g.name, ['brain', 'barrel', 'rock', 'stal'].includes(g.name)), geo = (src, cap) => { const q = new THREE.InstancedBufferGeometry(); q.index = src.geometry.index; for (const k of ['position', 'normal', 'color']) q.setAttribute(k, src.geometry.attributes[k]); q.setAttribute('_mat', src.geometry.attributes._mat ?? src.geometry.attributes._MAT); const a = new THREE.InstancedBufferAttribute(new Float32Array(cap), 1); a.setUsage(THREE.DynamicDrawUsage); q.setAttribute('iId', a); q.instanceCount = 0; q.userData.id = a; return q; };
    m0.geometry.computeBoundingBox(); const bb = m0.geometry.boundingBox, R = Math.max(bb.max.y, -bb.min.x, bb.max.x, bb.max.z) * 1.15, H = (m1 ?? m0), W = (m2 ?? H);
    const a = new THREE.Mesh(geo(m0, Math.min(n, 700)), mat0), b = new THREE.Mesh(geo(H, n), mat1), c = new THREE.Mesh(geo(H, Math.min(n, 500)), mat1), mat2 = mk(g.name, false), d = new THREE.Mesh(geo(W, n), mat2), e = new THREE.Mesh(geo(W, Math.min(n, 2400)), mat2); for (const m of [a, b, c, d, e]) { m.frustumCulled = false; m.matrixAutoUpdate = false; all.add(m); } for (const m of [c, e]) { m.layers.set(CAST); m.userData.coral = true; } for (const m of [mat0, mat1, mat2]) for (const x of [m, m.userData.depth]) { x.uniforms.uR = { value: R }; x.uniforms.uCull = S.uCull; } const by = new Map(); let mx = 0; for (const i of g.ids) { const k = cellOf(i); if (!by.has(k)) by.set(k, []); by.get(k).push(i); mx = Math.max(mx, pos[i * 4 + 3]); } const cells = [...by.values()].map((v) => { const c = [0, 1, 2].map((d) => { let lo = 1e9, hi = -1e9; for (const i of v) { lo = Math.min(lo, pos[i * 4 + d]); hi = Math.max(hi, pos[i * 4 + d]); } return [(lo + hi) / 2, (hi - lo) / 2]; }); return { v: Uint32Array.from(v), x: c[0][0], y: c[1][0], z: c[2][0], r: Math.hypot(c[0][1], c[1][1], c[2][1]) + mx * R, big: Math.max(...v.map((i) => pos[i * 4 + 3])) * R }; });
    L.push({ nr: KINDS[g.name].nr ?? 1, g, ids: g.ids, cells, a, b, c, d, e, R, tri0: m0.geometry.index.count / 3, tri1: H.geometry.index.count / 3, tri2: W.geometry.index.count / 3 });
  }
  // ---- the bodies of large hard corals: treated as ellipsoids, so that the diver and the camera slide around them instead of through them
  const CG = 4, grid = new Map(), HARD = new Set(['staghorn', 'table', 'brain', 'finger', 'plate', 'leather', 'barrel', 'rock', 'stal', 'cabbage', 'pillar', 'vase']), bod = [];
  for (const q of L) { if (!HARD.has(q.g.name)) continue; const bb = q.a.geometry.boundingBox ?? (q.a.geometry.computeBoundingBox(), q.a.geometry.boundingBox), h = [(bb.max.x - bb.min.x) / 2, (bb.max.y - Math.max(0, bb.min.y)) / 2, (bb.max.z - bb.min.z) / 2].map((x) => x * 0.94), m = [(bb.max.x + bb.min.x) / 2, (bb.max.y + Math.max(0, bb.min.y)) / 2, (bb.max.z + bb.min.z) / 2]; for (const i of q.ids) { const { p, q: r } = items[i], s = p[3], R = Math.max(...h) * s; if (R < 0.42) continue; const k = bod.push([p[0], p[1], p[2], s, r, h, m]) - 1, c = rotQ(r, m[0] * s, m[1] * s, m[2] * s), W = R + 0.9; for (let x = Math.floor((p[0] + c[0] - W) / CG); x <= Math.floor((p[0] + c[0] + W) / CG); x++) for (let y = Math.floor((p[1] + c[1] - W) / CG); y <= Math.floor((p[1] + c[1] + W) / CG); y++) for (let z = Math.floor((p[2] + c[2] - W) / CG); z <= Math.floor((p[2] + c[2] + W) / CG); z++) { const g = (x + 60) * 65536 + (y + 60) * 256 + z + 60; let v = grid.get(g); if (!v) grid.set(g, (v = [])); v.push(k); } } }
  const TO = { d: 9, x: 0, y: 1, z: 0 };
  const pl = new Float32Array(24), M = new THREE.Matrix4(), send = (m, n, t) => { m.geometry.instanceCount = n; m.visible = n > 0; if (n) { t.clearUpdateRanges(); t.addUpdateRange(0, n); t.needsUpdate = true; } };
  return {
    items, det, tex, bodies: bod.length,
    /** Distance to the nearest hard coral (only within 0.9 metres) and the direction that pushes away from it */
    touch(x, y, z) { const v = grid.get((Math.floor(x / CG) + 60) * 65536 + (Math.floor(y / CG) + 60) * 256 + Math.floor(z / CG) + 60); TO.d = 9; if (!v) return TO; for (let vi = 0; vi < v.length; vi++) { const B = bod[v[vi]], px = B[0], py = B[1], pz = B[2], s = B[3], q = B[4], h = B[5], m = B[6], l = rotQ([-q[0], -q[1], -q[2], q[3]], (x - px) / s, (y - py) / s, (z - pz) / s), a = (l[0] - m[0]) / h[0], b = (l[1] - m[1]) / h[1], c = (l[2] - m[2]) / h[2], k0 = Math.sqrt(a * a + b * b + c * c); if (k0 > 4) continue; const gx = a / h[0], gy = b / h[1], gz = c / h[2], k1 = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1e-6, d = (s * k0 * (k0 - 1)) / k1; if (d < TO.d) { TO.d = d; const n = rotQ(q, gx / k1, gy / k1, gz / k1); TO.x = n[0]; TO.y = n[1]; TO.z = n[2]; } } return TO; }, stars: new Float32Array(buf.slice(8 + N * 28, 8 + N * 28 + NS * 16)), S, uDiver, uShy, uClose, L,
    /** Clears the coral around a point to make room for a moray's hole */
    clear(x, y, z, r) { const near = (px, py, pz, R) => Math.hypot(px - x, py - y, pz - z) < r + Math.min(0.6, R * 0.5); for (const q of L) { const keep = (i) => !near(pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2], q.R * pos[i * 4 + 3]); q.ids = q.ids.filter(keep); for (const c of q.cells) if (Math.hypot(c.x - x, c.y - y, c.z - z) < c.r + r + 0.6) c.v = c.v.filter(keep); } for (const b of bod) if (near(b[0], b[1], b[2], Math.max(...b[5]) * b[3])) b[0] = 1e6; },
    /** Picks which corals to draw for this camera angle */
    cull(cam, sc) {
      M.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); const e = M.elements; for (let i = 0; i < 3; i++) for (let s = 0; s < 2; s++) { const o = (i * 2 + s) * 4, k = s ? -1 : 1; let x = e[3] + k * e[i], y = e[7] + k * e[4 + i], z = e[11] + k * e[8 + i], w = e[15] + k * e[12 + i]; const l = 1 / Math.hypot(x, y, z); pl[o] = x * l; pl[o + 1] = y * l; pl[o + 2] = z * l; pl[o + 3] = w * l; }
      const cx = cam.position.x, cy = cam.position.y, cz = cam.position.z; let tris = 0, vis = 0; const st = [0, 0, 0, 0];
      for (let li = 0; li < L.length; li++) { const q = L[li], cells = q.cells, A = q.a.geometry.userData.id, B = q.b.geometry.userData.id, C = q.c.geometry.userData.id, DD = q.d.geometry.userData.id, EE = q.e.geometry.userData.id; let a = 0, b = 0, c = 0, dn = 0, en = 0; const near2 = (S.near * q.nr) ** 2, far2 = S.far * S.far;
        for (let ci = 0; ci < cells.length; ci++) { const ce = cells[ci], ux = ce.x - cx, uy = ce.y - cy, uz = ce.z - cz, ud = Math.sqrt(ux * ux + uy * uy + uz * uz) - ce.r; if (ud > S.far || ud > S.size * ce.big) continue; let inside = true; for (let k = 0; k < 20; k += 4) if (pl[k] * ce.x + pl[k + 1] * ce.y + pl[k + 2] * ce.z + pl[k + 3] < -ce.r) { inside = false; break; } if (!inside && (ce.x - sc.x) ** 2 + (ce.y - sc.y) ** 2 + (ce.z - sc.z) ** 2 > (S.shadow + ce.r) ** 2) continue;
          for (let j = 0; j < ce.v.length; j++) { const i = ce.v[j], o = i * 4, x = pos[o], y = pos[o + 1], z = pos[o + 2], s = pos[o + 3], r = q.R * s, dx = x - cx, dy = y - cy, dz = z - cz, d2 = dx * dx + dy * dy + dz * dz; if (d2 > far2 || d2 > (S.size * r) ** 2) continue;
          { const ex = x - sc.x, ey = y - sc.y, ez = z - sc.z, e2 = ex * ex + ey * ey + ez * ez; if (e2 < S.shadow * S.shadow && e2 < (r * 90) ** 2) { if (r > 0.3 && e2 < S.sh1 && c < C.count) C.array[c++] = i; else if (en < EE.count) EE.array[en++] = i; } }
          let ok = true; for (let k = 0; k < 20; k += 4) if (pl[k] * x + pl[k + 1] * y + pl[k + 2] * z + pl[k + 3] < -r) { ok = false; break; } if (!ok) continue;
          if (d2 < near2 * Math.min(4, Math.max(0.5, s * s)) && a < A.count) A.array[a++] = i; else if (d2 < Math.max(56, (S.mid * r) ** 2)) B.array[b++] = i; else DD.array[dn++] = i; } }
        send(q.a, a, A); send(q.b, b, B); send(q.c, c, C); send(q.d, dn, DD); send(q.e, en, EE); tris += a * q.tri0 + b * q.tri1 + dn * q.tri2; vis += a + b + dn; st[0] += a; st[1] += b; st[2] += dn; st[3] += c * q.tri1 + en * q.tri2; }
      this.st = st;
      this.vis = vis; this.tris = tris; },
    /** Draws them all once into the shadow map of the whole world */
    everything() { S.uCull.value = 1e5; for (const q of L) { const C = q.d.geometry.userData.id; q.d.layers.enable(CAST); q.d.userData.w = true; C.array.set(q.ids); C.needsUpdate = true; q.d.geometry.instanceCount = q.ids.length; q.d.visible = true; } }, done() { S.uCull.value = S.size; for (const q of L) { q.d.layers.disable(CAST); } },
  };
}
