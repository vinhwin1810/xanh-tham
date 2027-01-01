// Stalactites: cones with grooves where the water runs, shaped by formula. The base is at y = 0, the tip at y = 1.
import * as THREE from 'three';
import { rng } from './noise.js';
function cone(v, seg, rows) {
  const R = rng(700 + v * 31), P = [], C = [], M = [], I = [], w = [0.5, 0.36, 0.62][v], sub = v === 1 ? [[0, 0, 1, 1], [0.13, 0.05, 0.62, 0.7], [-0.1, 0.1, 0.48, 0.62]] : v === 2 ? [[0, 0, 1, 1], [-0.12, 0.06, 0.44, 0.8]] : [[0, 0, 1, 1]];
  for (const [ox, oz, len, fat] of sub) { const f = [R() * 6.28, R() * 6.28, R() * 6.28, R() * 6.28], base = P.length / 3;
    for (let j = 0; j <= rows; j++) { const t = j / rows, y = t * len, taper = Math.pow(1 - t, 0.72) * (1 + 0.9 * Math.exp(-t * 11)), rip = 1 + 0.09 * Math.sin(t * 34 + f[0]) + 0.13 * Math.sin(t * 13 + f[1]), bx = 0.025 * Math.sin(t * 5 + f[2]) * t, bz = 0.025 * Math.cos(t * 4 + f[3]) * t;
      for (let i = 0; i <= seg; i++) { const a = (i / seg) * 6.28318, fl = 1 + 0.17 * Math.sin(a * 3 + f[0] + t * 1.5) * (1 - t * 0.5) + 0.11 * Math.sin(a * 7 + f[1] + t * 2.2) + 0.05 * Math.sin(a * 13 + f[2]), r = (0.115 * w * 1.9 * fat * taper * rip * fl + 0.004) * (j === rows ? 0 : 1); P.push(ox + bx + Math.cos(a) * r, y - 0.03, oz + bz + Math.sin(a) * r); const ao = Math.min(1, 0.35 + t * 2.4) * (0.72 + 0.28 * Math.min(1, Math.max(0, (fl - 0.72) * 2))); C.push(0.86, 0.86, 0.86, ao); M.push(0.42, 0.06, 0, Math.min(1, 0.25 + 0.75 * t + 0.25 * (rip - 1) * 4)); } }
    for (let j = 0; j < rows; j++) for (let i = 0; i < seg; i++) { const a = base + j * (seg + 1) + i, b = a + seg + 1; I.push(a, b, a + 1, a + 1, b, b + 1); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(C, 4)); g.setAttribute('_mat', new THREE.Float32BufferAttribute(M, 4)); g.setIndex(I); g.computeVertexNormals(); return g;
}
export function addStal(group) { for (let v = 0; v < 3; v++) for (const [l, s, r] of [[0, 26, 40], [1, 11, 12]]) { const m = new THREE.Mesh(cone(v, s, r)); m.name = `stal_${v}_lod${l}`; group.add(m); } return group; }
