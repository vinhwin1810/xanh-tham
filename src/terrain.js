// ONE formula for rock and sand, shared by the picture (tools/bake.mjs), collisions, the camera and the fish. It does not depend on Three.js.
// Coordinates: metres, y = 0 is the surface, going towards -z leads to the drop-off.

const PERM = new Uint8Array(512);
{ let a = 20261224; const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const p = Array.from({ length: 256 }, (_, i) => i); for (let i = 255; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } for (let i = 0; i < 512; i++) PERM[i] = p[i & 255]; }
const gr = (h, x, y, z) => { h &= 15; const u = h < 8 ? x : y, v = h < 4 ? y : h === 12 || h === 14 ? x : z; return ((h & 1) ? -u : u) + ((h & 2) ? -v : v); };
/** 3D Perlin noise, about -1..1 */
export function n3(x, y, z) {
  const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z); x -= X; y -= Y; z -= Z;
  const u = x * x * x * (x * (x * 6 - 15) + 10), v = y * y * y * (y * (y * 6 - 15) + 10), w = z * z * z * (z * (z * 6 - 15) + 10), i = X & 255, j = Y & 255, k = Z & 255;
  const A = PERM[i] + j, AA = PERM[A & 255] + k, AB = PERM[(A + 1) & 255] + k, B = PERM[(i + 1) & 255] + j, BA = PERM[B & 255] + k, BB = PERM[(B + 1) & 255] + k;
  const l = (a, b, t) => a + (b - a) * t;
  return l(l(l(gr(PERM[AA & 255], x, y, z), gr(PERM[BA & 255], x - 1, y, z), u), l(gr(PERM[AB & 255], x, y - 1, z), gr(PERM[BB & 255], x - 1, y - 1, z), u), v),
    l(l(gr(PERM[(AA + 1) & 255], x, y, z - 1), gr(PERM[(BA + 1) & 255], x - 1, y, z - 1), u), l(gr(PERM[(AB + 1) & 255], x, y - 1, z - 1), gr(PERM[(BB + 1) & 255], x - 1, y - 1, z - 1), u), v), w);
}
export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x), lerp = (a, b, t) => a + (b - a) * t;
export const ss = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const smin = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };
const smax = (a, b, k) => -smin(-a, -b, k);

// ---- The sun: direction to it in the air and under water (refracted, index 1.333)
export const AZ = [0.489, -0.872]; const EL = 41 * Math.PI / 180, sinW = Math.cos(EL) / 1.333;
export const SUN_AIR = [AZ[0] * Math.cos(EL), Math.sin(EL), AZ[1] * Math.cos(EL)];
export const SUN_W = [AZ[0] * sinW, Math.sqrt(1 - sinW * sinW), AZ[1] * sinW];

// ---- The frame of the world
export const BOX = { min: [-124, -84, -172], max: [108, 0, 84] };
export const zEdge = (x) => -58 + 9 * Math.sin(x * 0.028 + 1) + 9 * n3(x * 0.021, 3.3, 0.7);      // the edge of the drop-off
export const channelX = (z) => 9 * Math.sin(z * 0.046 + 0.4) + 1.5 * Math.sin(z * 0.13);           // the sand channel through the reef
const prof = (u) => -7.6 - 3.4 * ss(-85, 2, u) - 24 * ss(0, 11, u) - 26 * ss(19, 35, u) - 9.5 * ss(34, 76, u);

// ---- Rocks placed by hand and scattered at random: [x, y, z, rx, ry, rz]
const E = [];
{ let a = 77; const r = () => { a = (a * 16807) % 2147483647; return a / 2147483647; };
  for (let z = 74; z > -56; z -= 7.5) for (const s of [-1, 1]) { // two rows of reef along the sand channel
    const n = 2 + Math.floor(r() * 2); for (let i = 0; i < n; i++) { const off = 8.2 + i * (7 + r() * 5) + r() * 3.4, x = channelX(z) + s * off, R = 2.4 + r() * 2.8 + i * 1.1, h = 1.5 + r() * 2.7 + i * 0.7, zz = z + (r() - 0.5) * 7; if (x < -40 && zz < 0) continue; E.push([x, -9.8 - h * 0.1, zz, R * (0.8 + r() * 0.5), h, R * (0.8 + r() * 0.5)]); } }
  for (let i = 0; i < 150; i++) { const z = 74 - r() * 126, s = r() < 0.5 ? -1 : 1, x = channelX(z) + s * (3.4 + r() * 15), R = 0.55 + r() * r() * 1.5; if (x < -30 && z < 6) continue; E.push([x, -8.9 - 2 * ss(20, -45, z), z, R * (0.8 + r() * 0.6), R * (0.7 + r() * 0.8), R * (0.8 + r() * 0.6)]); } // small mounds on the sand
  for (let i = 0; i < 46; i++) { const x = -112 + r() * 210, z = -48 + r() * 124; if (Math.abs(x - channelX(z)) < 24 || (x < -30 && z < 8)) continue; const R = 3 + r() * 5; E.push([x, -9.6, z, R * (0.7 + r() * 0.7), 1.8 + r() * 4, R * (0.7 + r() * 0.7)]); }
  // rock pillars in the dark deep
  for (const [x, z, h, R] of [[6, -128, 17, 5], [-16, -139, 12, 4.4], [28, -141, 21, 5.6], [-38, -124, 14, 5], [48, -122, 13, 4.6], [-60, -143, 19, 6], [72, -138, 16, 6], [12, -156, 24, 7], [-32, -160, 18, 6], [-88, -128, 15, 6], [92, -118, 17, 6]]) E.push([x, -71, z, R, h, R * 0.9]); }
{ let a = 4242; const r = () => { a = (a * 16807) % 2147483647; return a / 2147483647; }; let n = 0; // mounds outside the play area: only there to be dim shapes in the distance
  for (let i = 0; i < 900 && n < 64; i++) { const x = -206 + r() * 396, z = -40 + r() * 206, R = 4 + r() * 7, m = Math.max(BOX.min[0] - x, x - BOX.max[0], z - BOX.max[2]); if (m < R * 1.4 + 5 || E.some((e) => Math.hypot(e[0] - x, e[2] - z) < (e[3] + R) * 0.75)) continue; E.push([x, -9.8, z, R * (0.8 + r() * 0.6), 1.6 + r() * 3.2, R * (0.8 + r() * 0.6)]); n++; }
  for (const [x, z, h, R] of [[-152, -120, 18, 7], [-176, -150, 24, 8], [134, -128, 20, 7], [160, -160, 26, 9], [-90, -198, 20, 7], [-30, -204, 27, 9], [40, -196, 18, 7], [96, -206, 25, 8]]) E.push([x, -71, z, R, h, R * 0.9]); }
E.push([-67, -21, -36, 40, 16.6, 34], [-40, -13, -4, 13, 6.2, 12], [-92, -15, -10, 20, 8, 18]);     // the western mound, which holds the cave
const CELL = 12, GR = new Map();
E.forEach((e, i) => { const m = 4; for (let a = Math.floor((e[0] - e[3] - m) / CELL); a <= Math.floor((e[0] + e[3] + m) / CELL); a++) for (let b = Math.floor((e[2] - e[5] - m) / CELL); b <= Math.floor((e[2] + e[5] + m) / CELL); b++) { const k = a * 1000 + b; if (!GR.has(k)) GR.set(k, []); GR.get(k).push(i); } });
export const BOMMIES = E;

// ---- The cave: a large chamber, the way in from the reef, the way out to the drop-off, and a skylight lined up with the sun's rays
export const CAVE = { c: [-64, -19.6, -37], r: [15.5, 8.6, 17], floor: -25.4 };
const up = (t, dx = 0, dz = 0) => [CAVE.c[0] + dx + SUN_W[0] * t, CAVE.c[1] + SUN_W[1] * t, CAVE.c[2] + dz + SUN_W[2] * t];
export const TUBES = [ // start, end, radius at the start, at the end
  [[-27, -10.2, -9], [-41, -14.5, -20], 4.6, 3.7], [[-41, -14.5, -20], [-54, -20.5, -30], 3.7, 4.6],
  [[-66, -21.5, -46], [-62, -25.5, -58], 5.4, 4.6], [[-62, -25.5, -58], [-58, -27, -76], 4.6, 7.0],
  [up(-2), up(23), 2.5, 2.9], [up(0, 8.5, 7), up(23, 8.5, 7), 0.75, 0.95], [up(0, -7.5, 5.5), up(23, -7.5, 5.5), 0.95, 1.1], [up(0, 3.5, -8), up(23, 3.5, -8), 0.6, 0.8],
];
export const COLS = [[-75, -37, 1.25], [-54.5, -44.5, 1.05], [-57, -23.5, 0.95], [-72.5, -25.5, 0.7]]; // the pillar joining the ceiling and the floor of the cave
const capsule = (x, y, z, [a, b, r0, r1]) => { const bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2], px = x - a[0], py = y - a[1], pz = z - a[2], h = clamp((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0, 1); return Math.hypot(px - bx * h, py - by * h, pz - bz * h) - (r0 + (r1 - r0) * h); };
const ell = (x, y, z, cx, cy, cz, rx, ry, rz) => { x -= cx; y -= cy; z -= cz; const k0 = Math.hypot(x / rx, y / ry, z / rz), k1 = Math.hypot(x / (rx * rx), y / (ry * ry), z / (rz * rz)); return k1 < 1e-6 ? -Math.min(rx, ry, rz) : (k0 * (k0 - 1)) / k1; };
export const ARCH = { x: channelX(-21), y: -10.6, z: -21, R: 6.6, r: 1.75 };

/** The boat moored near the start, bow to the wind. hull is switched on while playing, so that the diver, the fish and the camera do not pass through the boat. */
export const BOAT = { x: 21, z: 31, yaw: -2.47 }, live = { hull: false }; const bc = Math.cos(BOAT.yaw), bs = Math.sin(BOAT.yaw);
const hull = (x, y, z) => { const dx = x - BOAT.x, dz = z - BOAT.z; return ell(dx * bc - dz * bs, y > 0 ? Math.max(0, y - 3.6) : y, dx * bs + dz * bc, 0, 0.15, -0.2, 1.75, 1.3, 6.4); };
const O = { sand: 0 };
/** Signed distance to rock or sand (negative = inside rock). out.sand = 0 rock .. 1 sand. */
export function sdf(x, y, z, out = O) { const d = ground(x, y, z, out); return live.hull && y > -6 && Math.abs(x - BOAT.x) < 11 && Math.abs(z - BOAT.z) < 11 ? Math.min(d, hull(x, y, z)) : d; }
function ground(x, y, z, out) {
  const u = zEdge(x) - z, base = prof(u), sl = (prof(u + 0.6) - prof(u - 0.6)) / 1.2, c = 1 / Math.sqrt(1 + sl * sl);
  // sand: wherever it is flat
  const flat = 1 - ss(0.35, 0.9, Math.abs(sl)), sandH = base + 0.55 * n3(x * 0.045, 1.7, z * 0.045) + 0.16 * n3(x * 0.17, 5.1, z * 0.17) - (1 - flat) * 3.2;
  let sand = (y - sandH) * c, rock = 1e3;
  // the rock wall
  if (u > -16 && u < 74) { const w = ss(-13, 0, u) * (1 - ss(46, 72, u)); rock = (y - (base + 0.75 * w - 3.2 * (1 - w))) * c; }
  // coral blocks, mounds, pillars
  const cell = GR.get(Math.floor(x / CELL) * 1000 + Math.floor(z / CELL));
  if (cell) for (let k = 0; k < cell.length; k++) { const e = E[cell[k]], d = ell(x, y, z, e[0], e[1], e[2], e[3], e[4], e[5]); if (d < 9) rock = smin(rock, d, 2.2); }
  // the arch across the sand channel
  { const dx = x - ARCH.x, dy = (y - ARCH.y) / 0.92, dz = z - ARCH.z; if (Math.abs(dx) < 14 && Math.abs(dz) < 8) { const q = Math.hypot(dx, dy) - ARCH.R, fat = ARCH.r + 0.9 * ss(2, -4, y - ARCH.y); rock = smin(rock, (Math.hypot(q, dz * 0.8) - fat) * 0.9, 1.6); } }
  if (rock < 6) { // roughness: three layers
    const a = n3(x * 0.115, y * 0.14, z * 0.115), b = n3(x * 0.31 + 9, y * 0.34, z * 0.31), r = 1 - Math.abs(n3(x * 0.62, y * 0.7 + 4, z * 0.62)) * 2;
    rock -= a * 1.6 + b * 0.92 + r * 0.32 - 0.12;
    if (rock < 1.2) rock -= n3(x * 1.35, y * 1.35, z * 1.35 + 3) * 0.17;
  }
  let d = smin(rock, sand, 0.5), sw = ss(-0.12, 0.3, rock - sand);
  // carve out the cave
  if (x > -98 && x < -14 && z > -90 && z < 8) {
    let cv = ell(x, y, z, ...CAVE.c, ...CAVE.r); for (let k = 0; k < TUBES.length; k++) { const t = TUBES[k]; cv = smin(cv, capsule(x, y, z, t), t[2] < 1.2 ? 0.4 : 2); }
    if (cv < 8) { const cn = cv + n3(x * 0.19, y * 0.22, z * 0.19 + 8) * 1.15 * ss(-9, 0, cv) + n3(x * 0.52, y * 0.55, z * 0.52) * 0.42; const before = d; d = smax(d, -cn, 0.7); if (d > before + 0.05) sw *= ss(0.5, 0, d - before);
      const inC = ell(x, y, z, CAVE.c[0], CAVE.c[1], CAVE.c[2], CAVE.r[0] + 1.5, CAVE.r[1] + 1.5, CAVE.r[2] + 1.5), fl = Math.max(y - (CAVE.floor + 0.5 * n3(x * 0.12, 2, z * 0.12) + 0.13 * n3(x * 0.4, 2, z * 0.4)), inC * 0.8); if (fl < d + 0.4) { sw = Math.max(sw, ss(0.3, -0.12, fl - d)); d = smin(d, fl, 0.45); }
      if (y < -9 && y > -28 && x > -80 && x < -50) for (let i = 0; i < COLS.length; i++) { const cx = COLS[i][0], cz = COLS[i][1], cr = COLS[i][2], qx = x - cx + 0.25 * Math.sin(y * 0.7 + cx), qz = z - cz + 0.25 * Math.cos(y * 0.6 + cz), q = Math.hypot(qx, qz); if (q > 5) continue; const a = Math.atan2(qz, qx), hh = Math.min(y - CAVE.floor, Math.max(0, CAVE.c[1] + CAVE.r[1] * Math.sqrt(Math.max(0, 1 - ((cx - CAVE.c[0]) / CAVE.r[0]) ** 2 - ((cz - CAVE.c[2]) / CAVE.r[2]) ** 2)) - y)), rr = cr * (0.72 + 0.16 * Math.sin(a * 5 + y * 0.25) + 0.12 * Math.sin(y * 2.1 + cx) + 1.5 * Math.exp(-Math.max(hh, 0) * 0.85)), k = (q - rr) * 0.75; if (k < d + 0.5) { sw *= ss(-0.1, 0.35, k - d); d = smin(d, k, 0.5); } } }
  }
  out.sand = sw; return d;
}
const e0 = 0.12;
/** Normal (towards the water) */
export function grad(x, y, z, o = [0, 0, 0], e = e0) { const a = sdf(x + e, y, z) - sdf(x - e, y, z), b = sdf(x, y + e, z) - sdf(x, y - e, z), c = sdf(x, y, z + e) - sdf(x, y, z - e), l = Math.hypot(a, b, c) || 1; o[0] = a / l; o[1] = b / l; o[2] = c / l; return o; }
/** Height of the bottom straight below a point */
export function floorBelow(x, y, z, max = 90) { let t = 0; for (let i = 0; i < 60 && t < max; i++) { const d = sdf(x, y - t, z); if (d < 0.05) break; t += Math.max(d * 0.8, 0.08); } return y - t; }
/** Negative = inside the cave (the skylight does not count) */
export function caveDist(x, y, z) { let d = ell(x, y, z, ...CAVE.c, ...CAVE.r); for (let i = 0; i < 4; i++) d = Math.min(d, capsule(x, y, z, TUBES[i])); return d; }
