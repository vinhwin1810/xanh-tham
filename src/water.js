// Light under water. ONE wave surface makes the light pattern on the sand, the sun rays in the water, and the surface seen from below.
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { rng } from './noise.js';
import { SUN_AIR, SUN_W } from './terrain.js';

export const TILE = 18, NG = 8;
const NW = 52, CR = 768, V3 = (a) => new THREE.Vector3(...a);

/** Long swells: [wavelength, amplitude, direction]. One formula for the sea mesh, the floating diver and the boat. */
const WIND = 0.9, SW = [[36, 0.105, WIND + 0.12], [24, 0.066, WIND - 0.42], [15.5, 0.04, WIND + 0.6], [10.5, 0.026, WIND - 0.85]].map(([l, a, d], i) => { const k = (2 * Math.PI) / l; return { x: Math.cos(d) * k, z: Math.sin(d) * k, w: Math.sqrt(9.81 * k) * 0.82, a, p: i * 2.1 + 0.4 }; });
const HA = 1.25, HB = 0.2; // height of the two layers of short waves (one 1.9 times and one 0.7 times the base sheet)
/** Uniforms shared by every material: change them in one place and the whole sea changes. */
export const U = {
  uTime: { value: 0 }, uSunW: { value: V3(SUN_W) }, uSunA: { value: V3(SUN_AIR) }, uSunCol: { value: V3([8.4, 7.3, 5.8]) }, uAmb: { value: V3([1.12, 1.12, 1.12]) }, uWat: { value: V3([1, 1, 1]) }, uFwd: { value: 1 },
  // above the surface: direction and colour of the real sun or moon in the sky, skylight, shade
  uSunS: { value: V3(SUN_AIR) }, uSunAir: { value: V3([8, 7.2, 6]) }, uSkyUp: { value: V3([1.5, 2.1, 3]) }, uSkyLo: { value: V3([1, 1.1, 1.1]) }, uShA: { value: 1 }, uHz: { value: 5200 }, uNight: { value: 0 }, tEnv: { value: null },
  // the camera against the surface: -1 fully under, 1 fully above, 0 cutting across it; uLens: radius of the glass dome in front of the camera
  uMode: { value: -1 }, uLens: { value: 0.36 },
  // what comes too close to the lens is thinned out so that it never fills the screen; a portrait for the dive log is taken from close by, so there this shrinks that distance
  uClear: { value: 1 },
  tCaus: { value: null }, tWave: { value: null }, tS0: { value: null }, uS0: { value: new THREE.Matrix4() }, tS1: { value: null }, uS1: { value: new THREE.Matrix4() },
  tVol: { value: null }, uVolMin: { value: V3([0, 0, 0]) }, uVolInv: { value: V3([1, 1, 1]) },
  uTorch: { value: V3([0, -5, 0]) }, uTorchD: { value: V3([0, 0, -1]) }, uTorchI: { value: 0 },
  uGlow: { value: Array.from({ length: NG }, () => new THREE.Vector4()) }, uGlowC: { value: Array.from({ length: NG }, () => new THREE.Vector3()) }, uGlowN: { value: 0 },
  uRays: { value: 1 }, uHaze: { value: 1 },
};
const f4 = (x) => x.toFixed(5);
/** The sea surface, also usable in a vertex shader. seaH: height (metres) at the point q on the horizontal plane. */
export const SEA = /* glsl */ `
const float TILE = ${TILE.toFixed(1)}; const mat2 M1 = mat2(.96, .28, -.28, .96), M2 = mat2(.8, -.6, .6, .8), M3 = mat2(.6, .8, -.8, .6);
const vec4 SWK[4] = vec4[4](${SW.map((s) => `vec4(${f4(s.x)}, ${f4(s.z)}, ${f4(s.w)}, ${f4(s.p)})`).join(', ')}); const vec4 SWA = vec4(${SW.map((s) => f4(s.a)).join(', ')});
float seaL(vec2 q, float t){ float h = 0.; for (int i = 0; i < 4; i++) h += SWA[i] * sin(dot(SWK[i].xy, q) - SWK[i].z * t + SWK[i].w); return h; }
float seaH(vec2 q, sampler2D w, float t, float l){ return seaL(q, t) + ${f4(HA)} * textureLod(w, M1 * q / (TILE * 1.9), l).x + ${f4(HB)} * textureLod(w, M2 * q / (TILE * .7), l + 1.4).x; }
`;

export const WATER = /* glsl */ `
precision highp float; precision highp sampler3D; precision highp sampler2DShadow;
uniform float uTime, uTorchI, uHaze; uniform float uFwd; uniform vec3 uAmb, uWat; uniform vec3 uSunW, uSunA, uSunCol, uVolMin, uVolInv, uTorch, uTorchD; uniform sampler2D tCaus, tWave; uniform sampler2DShadow tS0, tS1; uniform mat4 uS0, uS1; uniform sampler3D tVol;
uniform vec4 uGlow[${NG}]; uniform vec3 uGlowC[${NG}]; uniform int uGlowN;
${SEA}
uniform float uMode, uLens, uShA, uNight, uHz, uClear; uniform vec3 uSunS, uSunAir, uSkyUp, uSkyLo; uniform sampler2D tEnv;
const vec3 KD = vec3(.056, .029, .0140);  // sunlight fades with depth (red goes first)
const vec3 KC = vec3(.062, .0365, .0275);  // the water hides things with viewing distance
const vec3 W0 = vec3(.012, .178, .480);   // the water's own colour near the surface
float sat(float x){ return clamp(x, 0., 1.); }
float deep(float y){ float q = max(-y - 33., 0.) / 19.; return 1. / (1. + q * q * q); } // below 40 m it goes fully dark
float vis(vec3 p){ return textureLod(tVol, (p - uVolMin) * uVolInv, 0.).r; }            // can this spot still see the sky (a cave is dark)
vec2 sunUv(vec3 p){ return p.xz + uSunW.xz / uSunW.y * max(-p.y, 0.); }                  // the point on the surface where the sunlight enters
float causAt(vec3 c, float d){ return d < 8. ? mix(c.r, c.g, smoothstep(1.5, 8., d)) : mix(c.g, c.b, smoothstep(8., 21., d)); }
float gobo(vec2 q){ // sets of waves make the light stronger here and weaker there, in patches a few metres wide
  float a = sin(dot(q, vec2(.53, .21)) + uTime * .13 + 1.9 * sin(dot(q, vec2(-.17, .36)) - uTime * .09)), b = sin(dot(q, vec2(-.71, .98)) - uTime * .17 + 2.1 * sin(dot(q, vec2(.44, .29)) + uTime * .11));
  return .5 + .27 * a + .23 * b; }
float tap(sampler2DShadow t, vec3 q){ return texture(t, q); }
float shadeS0(vec3 p){ vec3 q = (uS0 * vec4(p, 1.)).xyz; return texture(tS0, vec3(q.xy, q.z - .0009)); }
float shadow(vec3 p, vec3 n){
  vec3 q = (uS1 * vec4(p + n * .05, 1.)).xyz, a = abs(q - .5); float e = max(a.x, a.y), far = 1.;
  if (e > .44) far = shadeS0(p + n * .22);
  if (e >= .495) return far; q.z -= .0008; const float r = 1. / 2048.;
  float s = texture(tS1, q) * .28 + (texture(tS1, q + vec3(1.4, .5, 0.) * r) + texture(tS1, q + vec3(-.5, 1.4, 0.) * r) + texture(tS1, q + vec3(-1.4, -.5, 0.) * r) + texture(tS1, q + vec3(.5, -1.4, 0.) * r)) * .18;
  return mix(s, far, smoothstep(.44, .49, e)); }
/** Direct sunlight reaching a point, after the waves and the water. */
vec3 sunAt(float y){ return uSunCol * exp(KD * min(y, 0.) / uSunW.y) * deep(y); }
float sunPattern(vec3 p){ float d = max(-p.y, 0.); vec2 q = sunUv(p); float c = causAt(texture(tCaus, q / TILE).rgb, d); return mix(1., c, .10 + .42 * exp(-d * .036)) * mix(.80, 1.16, gobo(q)); }
/** Even ambient light around a point (from the sky, the water, and bounced off the sand). */
vec3 ambient(vec3 p, vec3 n, float v){ float y = min(p.y, 0.), k = n.y; vec3 dn = vec3(1.45, 2.45, 3.0) * exp(KD * .85 * y), sd = vec3(.30, 1.05, 1.62) * exp(KD * y), up = vec3(.66, .92, .80) * exp(KD * 1.2 * y);
  vec3 c = mix(mix(up, sd, smoothstep(-1., .1, k)), dn, smoothstep(-.1, 1., k)); return c * uAmb * deep(y) * (.075 + .925 * v); }
/** The colour of the water between the eye and a point s metres away. */
vec3 inscat(vec3 ro, vec3 rd, float s){
  vec3 k = KC - KD * rd.y * .93, L = W0 * uWat * KC * exp(KD * min(ro.y, 0.)) * (1. - exp(-k * s)) / k; float mu = max(dot(rd, uSunW), 0.);
  L *= 1. + uFwd * (.42 * mu * mu + .95 * pow(mu, 9.)); float m = min(s, 40.);
  float v = vis(ro + rd * m * .06) * .34 + vis(ro + rd * m * .24) * .28 + vis(ro + rd * m * .5) * .22 + vis(ro + rd * m * .86) * .16;
  return L * (.065 + .935 * v) * deep(ro.y + rd.y * min(s, 16.)) * uHaze; }
/** 1: this pixel looks through the part of the glass above the water, 0: through the submerged part. */
float airAt(vec3 o, vec3 d){ if (uMode > .5) return 1.; if (uMode < -.5) return 0.; vec3 L = o + d * uLens; return step(seaH(L.xz, tWave, uTime, 0.), L.y); }
float airLens(vec3 d){ return airAt(cameraPosition, d); }
vec3 envAt(vec3 d, float l){ return textureLod(tEnv, vec2(atan(d.z, d.x) * .15915494 + .5, asin(clamp(d.y, -1., 1.)) * .31830989 + .5), l).rgb; }
vec3 haze(vec3 c, vec3 d, float s){ return mix(c, envAt(normalize(vec3(d.x, .035, d.z)), 3.), 1. - exp(-s / uHz)); }
/** A line of sight from the air bends downwards as it enters the water. */
vec3 bent(vec3 d){ float y = -sqrt(1. - (1. - d.y * d.y) / 1.777); vec2 h = d.xz / max(length(d.xz), 1e-4); return vec3(h * sqrt(1. - y * y), y).xzy; }
vec3 water(vec3 col, vec3 p){ vec3 d = p - cameraPosition; float s = length(d); d /= s;
  if (uMode > -.5 && airLens(d) > .5) { if (p.y > -.7 && p.y > seaH(p.xz, tWave, uTime, 0.)) return haze(col, d, s); vec3 w = bent(d); float l = max(-p.y, .02) / -w.y; return col * exp(-KC * l) + inscat(vec3(p.xz - w.xz * l, 0.).xzy, w, l); }
  return col * exp(-KC * s) + inscat(cameraPosition, d, s); }
/** What colour is seen from a point under water looking along d (for fish scales and reflections in the mask). */
vec3 around(vec3 p, vec3 d, float v){ vec3 L = W0 * uWat * KC / (KC - KD * d.y * .93) * exp(KD * min(p.y, 0.)); float w = smoothstep(.60, .78, d.y); L += vec3(2.6, 3.5, 4.0) * uAmb * w * exp(KD * min(p.y, 0.)); return L * deep(p.y) * (.03 + .97 * v); }
float gVar = 0.; // roughness within a pixel, to calm the speckles at edges
struct Surf { vec3 alb, N, emi; float ro, ao, sss, spec, metal; };
/** Light for things that stand out of the water: the boat, the islands, the diver's head. */
vec3 shadeAir(Surf s, vec3 p, vec3 V){
  float ndl = dot(s.N, uSunS), sh = uShA > .01 ? mix(1., shadow(p, s.N), uShA) : 1., ao = clamp(s.ao, 0., 1.), dif = sat((ndl + s.sss * .45) / (1. + s.sss * .45)), tr = s.sss * sat(-ndl) * .45; vec3 aoc = pow(vec3(ao), 1. + .55 * (1. - s.alb)), sun = uSunAir * sh;
  vec3 c = s.alb * .3183 * (sun * (dif * mix(1., ao, .35) + tr) + mix(uSkyLo, uSkyUp, smoothstep(-.7, .9, s.N.y)) * aoc);
  vec3 R = reflect(V, s.N); R.y = abs(R.y); float nv = sat(-dot(V, s.N)), F = mix(.04, 1., pow(1. - nv, 5.) / (1. + 5. * gVar)) * s.spec; vec3 Fm = mix(vec3(F), max(s.alb, vec3(.5)), s.metal), h = normalize(uSunS - V); float a = max(s.ro * s.ro, .012), nh = sat(dot(s.N, h)), dd = nh * nh * (a * a - 1.) + 1.;
  c = c * (1. - s.metal * .75) + Fm * envAt(R, 1. + 6. * s.ro) * ao * (1. - s.ro * .75) + sun * sat(ndl) * min(a * a / (3.1416 * dd * dd), 40.) * .25 * mix(vec3(.04 * s.spec), vec3(.5), s.metal);
  for (int i = 0; i < uGlowN; i++) { vec3 L = uGlow[i].xyz - p; float r2 = dot(L, L), at = uGlow[i].w * uGlow[i].w / (r2 + uGlow[i].w * .35); if (at < .004) continue; c += s.alb * uGlowC[i] * at * (.3 + .7 * sat(dot(s.N, L) / sqrt(r2 + 1e-4) * .7 + .3)) * ao; }
  return c + s.emi; }
vec3 shade(Surf s, vec3 p, vec3 V){ // V: from the eye to the point
  if (p.y > -.7 && p.y > seaH(p.xz, tWave, uTime, 0.)) return shadeAir(s, p, V);
  float v = vis(p + s.N * .9), sh = shadow(p, s.N), ndl = dot(s.N, uSunW); vec3 sun = sunAt(p.y) * sh * sunPattern(p);
  float dif = sat((ndl + s.sss * .45) / (1. + s.sss * .45)), tr = s.sss * (sat(-ndl) * .65 + .35) * (.35 + .65 * pow(sat(dot(V, uSunW)), 3.));
  float ao = clamp(s.ao, 0., 1.); vec3 aoc = pow(vec3(ao), (1. + .55 * (1. - s.alb)) * mix(.45, 1., smoothstep(.1, .75, v))); // hidden corners tint their own light; under an overhang v is already dark, do not darken it twice
  vec3 E = sun * (dif * mix(1., ao, .35) + tr) + ambient(p, s.N, v) * aoc; vec3 c = s.alb * E * .3183;
  vec3 R = reflect(V, s.N); float nv = sat(-dot(V, s.N)), F = mix(.022, 1., pow(1. - nv, 5.) / (1. + 5. * gVar)) * s.spec; vec3 Fm = mix(vec3(F), max(s.alb, vec3(.5)), s.metal), env = around(p, normalize(mix(R, s.N, s.ro * .5)), v) * ao;
  vec3 h = normalize(uSunW - V); float a = max(s.ro * s.ro, .012), nh = sat(dot(s.N, h)), dd = nh * nh * (a * a - 1.) + 1.; float D = min(a * a / (3.1416 * dd * dd), 60.);
  c = c * (1. - s.metal * .75) + Fm * env * (1. - s.ro * .6) + sun * sat(ndl) * D * .25 * mix(vec3(.028 * s.spec), vec3(.5), s.metal);
  if (uTorchI > .001) { vec3 L = uTorch - p; float r = length(L); L /= r; float cs = dot(-L, uTorchD), sp = smoothstep(.80, .965, cs) * .92 + smoothstep(.52, .86, cs) * .08; vec3 T = vec3(10.5, 9.7, 8.4) * uTorchI * sp * exp(-KC * .75 * r) / (1. + r * r * .055); float nl = dot(s.N, L); vec3 H = normalize(L - V); float n2 = sat(dot(s.N, H)), d2 = n2 * n2 * (a * a - 1.) + 1.;
    c += T * (s.alb * .3183 * (sat((nl + s.sss * .5) / (1. + s.sss * .5)) + s.sss * .25) * mix(1., ao, .6) * (1. - s.metal * .7) + sat(nl) * min(a * a / (3.1416 * d2 * d2), 40.) * .25 * mix(vec3(.03 * s.spec), vec3(.55), s.metal)); }
  for (int i = 0; i < uGlowN; i++) { vec3 L = uGlow[i].xyz - p; float r2 = dot(L, L); float at = uGlow[i].w * uGlow[i].w / (r2 + uGlow[i].w * .35); if (at < .004) continue; float nl = dot(s.N, L) / sqrt(r2 + 1e-4); c += s.alb * uGlowC[i] * at * (.3 + .7 * sat(nl * .7 + .3)) * ao * exp(-KC * .6 * sqrt(r2)); }
  return c + s.emi; }
`;

/** The game's standard material. vert: changes P (world position) and N; frag: fills in Surf s. */
export function lit({ vpars = '', vert = 'P = (modelMatrix * vec4(position, 1.)).xyz; N = mat3(modelMatrix) * normal;', pars = '', frag = '', uniforms = {}, defines = {}, side = THREE.FrontSide, blur = 1, post = '' } = {}) {
  const vs = `precision highp float; uniform float uTime; out vec3 vP, vN;\n${vpars}\nvoid main(){ vec3 P = position, N = normal;\n${vert}\nvP = P; vN = N; gl_Position = projectionMatrix * viewMatrix * vec4(P, 1.); }`;
  const m = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side, defines, uniforms: { ...U, ...uniforms }, vertexShader: vs,
    fragmentShader: `${WATER}\nin vec3 vP, vN; out vec4 o;\n${pars}\nvoid main(){ vec3 V = normalize(vP - cameraPosition); Surf s; s.N = normalize(vN); if (!gl_FrontFacing) s.N = -s.N; s.alb = vec3(.5); s.emi = vec3(0.); s.ro = .7; s.ao = 1.; s.sss = 0.; s.spec = 1.; s.metal = 0.;\n${frag}\n{ vec3 dN = fwidth(s.N); gVar = dot(dN, dN); }\nvec3 c = water(shade(s, vP, V), vP);\n${post}\no = vec4(c, ${blur.toFixed(1)}); }` });
  m.userData.depth = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, defines: { ...defines, DEPTH: 1 }, uniforms: { ...U, ...uniforms }, vertexShader: vs, fragmentShader: 'void main(){}', colorWrite: false });
  return m;
}

export function makeWater(renderer) {
  const R = rng(41), W = [], q = (2 * Math.PI) / TILE, wind = 0.9;
  for (let i = 0; i < NW; i++) { const lam = 0.4 * Math.pow(9 / 0.4, Math.pow((i + R()) / NW, 1.25)), a = wind + (R() + R() + R() - 1.5) * 2.1, k = (2 * Math.PI) / lam; let kx = Math.round((Math.cos(a) * k) / q), kz = Math.round((Math.sin(a) * k) / q); if (!kx && !kz) kz = 1; const K = Math.hypot(kx, kz) * q; W.push({ v: new THREE.Vector4(kx * q, kz * q, ((0.128 * Math.SQRT2) / (K * Math.sqrt(NW))) * Math.min(1, Math.pow(lam, -0.42)) * (lam < 0.7 ? 0.8 : 1), R() * 6.283), w: Math.sqrt(9.81 * K) * 0.6 }); }
  const wave = rt(512, 512, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 8 });
  const caus = rt(CR, CR, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 8 });
  const wm = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform vec4 w[${NW}]; uniform float om[${NW}], t; void main(){ vec2 p = vUv * ${TILE.toFixed(1)}; vec3 s = vec3(0.); for (int i = 0; i < ${NW}; i++) { float a = dot(w[i].xy, p) - om[i] * t + w[i].w, c = cos(a) * w[i].z; s += vec3(sin(a) * w[i].z, c * w[i].xy); } o = vec4(s, dot(s.yz, s.yz)); }`, { w: { value: W.map((x) => x.v) }, om: { value: new Float32Array(W.map((x) => x.w)) }, t: { value: 0 } });
  // the light pattern: project each cell of the surface down to three depths; a cell that shrinks gets brighter
  const n = 288, g = new THREE.InstancedBufferGeometry(), P = new Float32Array((n + 1) * (n + 1) * 3), I = new Uint32Array(n * n * 6); let o = 0;
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { P[o++] = -0.1 + (1.2 * i) / n; P[o++] = -0.1 + (1.2 * j) / n; P[o++] = 0; } o = 0; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i; I[o++] = a; I[o++] = a + 1; I[o++] = a + n + 2; I[o++] = a; I[o++] = a + n + 2; I[o++] = a + n + 1; }
  g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setIndex(new THREE.BufferAttribute(I, 1)); g.instanceCount = 3;
  const raw = rt(CR, CR, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
  const cm = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, transparent: true, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, uniforms: { tWave: { value: wave.texture }, uSunA: U.uSunA },
    vertexShader: `uniform sampler2D tWave; uniform vec3 uSunA; out float vJ; flat out vec3 vM; vec2 r1; float D, k;
      vec2 land(vec2 uv){ vec3 w = textureLod(tWave, uv, 0.).xyz, n = normalize(vec3(-w.y * k, 1., -w.z * k)), r = refract(-uSunA, n, 1. / 1.333); return uv + (r.xz / -r.y * (D + w.x) - r1) / ${TILE.toFixed(1)}; }
      void main(){ int i = gl_InstanceID; D = i == 0 ? 2.6 : i == 1 ? 7.5 : 19.; k = i == 2 ? .62 : 1.; vM = vec3(i == 0, i == 1, i == 2); vec3 r0 = refract(-uSunA, vec3(0., 1., 0.), 1. / 1.333); r1 = r0.xz / -r0.y * D; vec2 uv = position.xy, p = land(uv); const float e = ${(0.6 / n).toFixed(6)};
        vec2 a = (land(uv + vec2(e, 0.)) - land(uv - vec2(e, 0.))) / (2. * e), b = (land(uv + vec2(0., e)) - land(uv - vec2(0., e))) / (2. * e); vJ = a.x * b.y - a.y * b.x; gl_Position = vec4(p * 2. - 1., 0., 1.); }`,
    fragmentShader: `precision highp float; in float vJ; flat in vec3 vM; out vec4 o; void main(){ o = vec4(vM * min(1. / max(abs(vJ), .07), 9.), 1.); }` });
  const soft = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D t; void main(){ vec3 c = vec3(0.); const float e = 1. / ${CR}.; for (int i = 0; i < 4; i++) { vec2 d = vec2(i & 1, i >> 1) * 2. - 1.; c.r += textureLod(t, vUv + d * e * .6, 0.).r * .25; } for (int i = 0; i < 6; i++) { float a = float(i) * 1.0472; vec2 d = vec2(cos(a), sin(a)); c.g += textureLod(t, vUv + d * e * 1.9, .7).g / 6.; c.b += textureLod(t, vUv + d.yx * e * 4.6, 2.).b / 6.; } o = vec4(c, 1.); }`, { t: { value: raw.texture } });
  const mesh = new THREE.Mesh(g, cm), scene = new THREE.Scene(), cam = new THREE.Camera(); mesh.frustumCulled = false; scene.add(mesh); U.tCaus.value = caus.texture; U.tWave.value = wave.texture;
  const cc = new THREE.Color(), wx = W.map((v) => v.v.x), wz = W.map((v) => v.v.y), wa = W.map((v) => v.v.z), wp = W.map((v) => v.v.w), ww = W.map((v) => v.w);
  /** Height of the sea surface, the same formula as seaH in the shader (without ripples smaller than 2 cm). */
  const height = (x, z, t = U.uTime.value) => { let h = 0; for (let i = 0; i < SW.length; i++) { const s = SW[i]; h += s.a * Math.sin(s.x * x + s.z * z - s.w * t + s.p); } const u = (0.96 * x - 0.28 * z) / 1.9, v = (0.28 * x + 0.96 * z) / 1.9; let g = 0; for (let i = 0; i < NW; i++) g += wa[i] * Math.sin(wx[i] * u + wz[i] * v - ww[i] * t + wp[i]); return h + HA * g; };
  const slope = (x, z, e, o, t = U.uTime.value) => { o.x = (height(x + e, z, t) - height(x - e, z, t)) / (2 * e); o.z = (height(x, z + e, t) - height(x, z - e, t)) / (2 * e); return o; };
  return { wave, caus, height, slope, update(t) { U.uTime.value = t; wm.uniforms.t.value = t; draw(renderer, wm, wave); const a = renderer.getClearAlpha(); renderer.getClearColor(cc); renderer.setRenderTarget(raw); renderer.setClearColor(0, 0); renderer.clear(); renderer.render(scene, cam); renderer.setClearColor(cc, a); draw(renderer, soft, caus); renderer.setRenderTarget(null); } };
}
