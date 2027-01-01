// Nắn đường bơi: chia nhỏ các chặng, đẩy ra khỏi đá, vuốt cho mượt, rồi ghi vào src/tour.js
import fs from 'node:fs';
import { TOUR } from '../src/path.js';
import { sdf, grad } from '../src/terrain.js';
export function buildTour() {
  const P = [], O = [], STEP = 1.5; for (let i = 0; i < TOUR.length; i++) { const a = TOUR[i], b = TOUR[(i + 1) % TOUR.length], l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), n = Math.max(1, Math.round(l / STEP)); for (let k = 0; k < n; k++) { const p = [0, 1, 2].map((d) => a[d] + ((b[d] - a[d]) * k) / n); P.push(p); O.push([...p]); } }
  const n = P.length, g = [0, 0, 0], want = 2.3; for (let it = 0; it < 420; it++) { const sm = it < 300 ? 0.42 : 0.2; for (let i = 0; i < n; i++) { const p = P[i], a = P[(i + n - 1) % n], b = P[(i + 1) % n]; for (let d = 0; d < 3; d++) p[d] += ((a[d] + b[d]) / 2 - p[d]) * sm + (O[i][d] - p[d]) * 0.015; const q = sdf(...p); if (q < want) { grad(p[0], p[1], p[2], g, 0.5); for (let d = 0; d < 3; d++) p[d] += g[d] * Math.min(0.5, (want - q) * 0.5); } if (p[1] > -3.4) p[1] = -3.4; } }
  let m = 9, at = 0, L = 0; P.forEach((p, i) => { const b = P[(i + 1) % n]; L += Math.hypot(b[0] - p[0], b[1] - p[1], b[2] - p[2]); for (const t of [0, 0.5]) { const d = sdf(p[0] + (b[0] - p[0]) * t, p[1] + (b[1] - p[1]) * t, p[2] + (b[2] - p[2]) * t); if (d < m) { m = d; at = i; } } });
  fs.writeFileSync(new URL('../src/tour.js', import.meta.url), `// Tự sinh bởi tools/tour.mjs: đường bơi ngắm cảnh đã nắn cho khỏi đụng đá, mỗi điểm cách nhau chừng 1,5 m\nexport const PATH = [${P.map((p) => `[${p.map((v) => +v.toFixed(2)).join(',')}]`).join(',')}];\n`);
  console.log('đường bơi', n, 'điểm,', L.toFixed(0), 'm, chỗ hẹp nhất', m.toFixed(2), 'm tại', P[at].map((v) => v.toFixed(1)).join(','));
}
if (process.argv[1].endsWith('tour.mjs')) buildTour();
