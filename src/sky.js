// The sky: volumetric clouds are baked ONCE, with the high sun, low sun and skylight kept apart, so changing the time (noon, sunset, moon) only mixes the colours again
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { cloudVolume } from './noise.js';
import { SUN_AIR, AZ } from './terrain.js';

export const SKYMAP = /* glsl */ `
const float SKY_LO = -0.02;
vec2 skyUv(vec3 d){ float e = asin(clamp(d.y, -1.0, 1.0)); return vec2(atan(d.z, d.x) * 0.15915494 + 0.5, pow(clamp((e - SKY_LO) / (1.5708 - SKY_LO), 0.0, 1.0), 0.6)); }
vec3 skyDir(vec2 uv){ float e = SKY_LO + (1.5708 - SKY_LO) * pow(uv.y, 1.0 / 0.6), a = (uv.x - 0.5) * 6.2831853; return vec3(cos(a) * cos(e), sin(e), sin(a) * cos(e)); }
`;
const ATMO = /* glsl */ `
const float Re = 6360e3, Ra = 6425e3; const vec3 bR = vec3(5.8e-6, 13.5e-6, 33.1e-6), bO = vec3(.65e-6, 1.88e-6, .085e-6); const float bM = 5.0e-6;
vec2 sph(vec3 o, vec3 d, float r){ float b = dot(o, d), c = dot(o, o) - r * r, h = b * b - c; if (h < 0.) return vec2(1e9, -1e9); h = sqrt(h); return vec2(-b - h, -b + h); }
float ozone(float h){ return max(0., 1. - abs(h - 25000.) / 15000.); }
vec3 sunT(vec3 p, vec3 s){ // sunlight left after crossing the atmosphere to the point p; it fades out where the ground blocks it
  float e = sph(p, s, Ra).y, r = 0., m = 0., z = 0., t0 = 0.; for (int j = 0; j < 10; j++) { float t1 = e * pow(float(j + 1) / 10., 1.6), ds = t1 - t0, h = max(length(p + s * (t0 + ds * .5)) - Re, 0.); t0 = t1; r += exp(-h / 8000.) * ds; m += exp(-h / 1200.) * ds; z += ozone(h) * ds; }
  float R = length(p), mu = dot(p, s) / R, hz = -sqrt(max(0., 1. - Re * Re / (R * R))); return exp(-(bR * r + bM * 1.1 * m + bO * z)) * smoothstep(hz - .012, hz + .006, mu); }
vec3 atmo(vec3 d, vec3 s, float ms){
  vec3 o = vec3(0., Re + 20., 0.); d.y = max(d.y, 0.002); d = normalize(d);
  float e = sph(o, d, Ra).y, mu = dot(d, s), r = 0., m = 0., z = 0.; vec3 R = vec3(0.), M = vec3(0.), Q = vec3(0.);
  float pr = 0.0597 * (1. + mu * mu), g = .76, pm = 0.1194 * (1. - g * g) * (1. + mu * mu) / ((2. + g * g) * pow(1. + g * g - 2. * g * mu, 1.5)), t0 = 0.;
  for (int i = 0; i < 30; i++) { float t1 = e * pow(float(i + 1) / 30., 2.2), ds = t1 - t0; vec3 p = o + d * (t0 + ds * .5); t0 = t1; float h = length(p) - Re, hr = exp(-h / 8000.) * ds, hm = exp(-h / 1200.) * ds;
    r += hr; m += hm; z += ozone(h) * ds; vec3 T = exp(-(bR * r + bM * 1.1 * m + bO * z)), S = T * sunT(p, s); R += S * hr; M += S * hm;
    Q += T * (hr + hm * .35) * sunT(p + normalize(p) * 9000., s); } // multiple scattering: sunlight still shining on the high air comes down
  return 22. * (R * bR * pr + M * bM * pm) + ms * Q * bR; }`;

/** big: the large size, for computers. */
export async function makeSky(renderer, progress, big = true) {
  const W = big ? 4096 : 2048, H = W / 4, vol = cloudVolume(), clouds = rt(W, H, { wrapS: THREE.RepeatWrapping, anisotropy: 4 });
  const low = (e) => { const r = (e * Math.PI) / 180; return new THREE.Vector3(AZ[0] * Math.cos(r), Math.sin(r), AZ[1] * Math.cos(r)); }, SA = new THREE.Vector3(...SUN_AIR), SB = low(5);
  const bake = pass(/* glsl */ `
    precision highp float; precision highp sampler3D; in vec2 vUv; out vec4 o; uniform sampler3D tVol; uniform vec3 uA, uB; const float Re = 6360e3;
    ${SKYMAP}
    float up(vec3 o, vec3 d, float r){ float b = dot(o, d), c = dot(o, o) - r * r; return -b + sqrt(max(b * b - c, 0.)); }
    const float B0 = 700., B1 = 2500.; const vec2 AZM = vec2(${AZ[0].toFixed(3)}, ${AZ[1].toFixed(3)});
    float cov(vec2 p){ // where the clouds are: large groups, with separate puffs inside; a gap is left towards the setting sun
      float a = texture(tVol, vec3(p / 26000. + .31, .13)).r, b = texture(tVol, vec3(p / 9000. + .07, .61)).r, c = texture(tVol, vec3(p / 4700., .37)).r; float r = length(p), al = dot(p, AZM), pe = abs(p.x * AZM.y - p.y * AZM.x), gap = 1. - .97 * exp(-pow(pe / (max(al, 1.) * .22 + 400.), 4.)) * smoothstep(0., 3000., al);
      float t = (a - .5) * .9 + (b - .5) * 1.05 + (c - .5) * .62; return smoothstep(-.03, .40, t) * smoothstep(2200., 7500., r) * gap; }
    float dens(vec3 p, float h, bool fine){
      float c = cov(p.xz); if (c <= .02) return 0.;
      float H = mix(.16, 1., c * (.45 + .55 * c)), hh = h / H; if (hh > 1.3) return 0.;
      float E = min(c, .62) * 1.30 - .20 - .62 * pow(hh, 2.4); // domes: flat at the bottom, narrowing upwards
      vec4 n = texture(tVol, p / 2300. + .1); float bil = n.g * .60 + n.b * .28 + n.a * .12; float d = E + (bil - .56) * 1.35; if (d <= -.24) return 0.;
      if (fine) { vec4 e = texture(tVol, p / 640. + n.r * .10), f = texture(tVol, p / 170.); float m = e.g * .55 + e.b * .30 + e.a * .15, k = f.g * .6 + f.b * .4; d += (m - .54) * .52 + (mix(1. - k, k, smoothstep(.02, .20, h)) - .52) * .17; }
      return clamp(d * 3.4, 0., 1.) * smoothstep(0., .035, h + (n.r - .5) * .05); }
    float hg(float c, float g){ return .0796 * (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5); }
    vec2 lit(vec3 q, vec3 s){ float od = 0., ls = 60., lt = 0.; for (int j = 0; j < 7; j++) { lt += ls; vec3 lp = q + s * lt; float lh = (lp.y - B0) / (B1 - B0); if (lh > 1. || lh < 0.) break; od += dens(lp, lh, j < 3) * ls; ls *= 1.6; } return vec2(exp(-od * .011) * .75 + exp(-od * .0022) * .25, od); }
    float alto(vec2 p){ // fish-scale clouds: small puffs in rows that only ripple inside the veil of cirrus, so they never break up into specks
      vec4 a = texture(tVol, vec3(p / vec2(9000., 7600.), .4)), b = texture(tVol, vec3(p / vec2(2700., 2300.) + (a.r - .5) * .5, .9)); float k = b.g * .52 + b.b * .26 + (.5 + .5 * sin(p.y / 300. + a.r * 10. + b.r * 2.)) * .22; return smoothstep(.36, .78, k); }
    void main(){
      vec3 d = skyDir(vUv), L = vec3(0.); float T = 1., ma = dot(d, uA), mb = dot(d, uB);
      // low volumetric clouds
      if (d.y > .003) {
        vec3 ro = vec3(0., Re + 5., 0.); float t0 = up(ro, d, Re + B0), t1 = min(up(ro, d, Re + B1), t0 + 15000.);
        if (t0 < 62000.) { const int N = ${big ? 460 : 260}; float ds = (t1 - t0) / float(N), pa = mix(hg(ma, .75), hg(ma, -.15), .55) * 6., pb = mix(hg(mb, .72), hg(mb, -.12), .5) * 6., jit = fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
          for (int i = 0; i < N; i++) { float t = t0 + ds * (float(i) + jit); vec3 p = ro + d * t; float y = length(p) - Re, h = (y - B0) / (B1 - B0); vec3 q = vec3(p.x, y, p.z); float a = dens(q, h, true);
            if (a > .003) { float pw = 1. - exp(-a * 5.) * .55, st = exp(-a * .035 * ds); vec3 S = vec3(lit(q, uA).x * pa * pw, lit(q, uB).x * pb * pw, mix(.45, 1.1, clamp(h * 1.6, 0., 1.))); L += T * (1. - st) * S; T *= st; if (T < .01) break; } } } }
      // high thin clouds: wisps and rows of fish-scale cloud that catch the sun from below at sunset
      if (d.y > .015) {
        vec2 q = d.xz * (6500. / (d.y + .035)); vec3 w = vec3(q / 21000., .3); vec2 wa = vec2(texture(tVol, w).r, texture(tVol, w + .37).r) - .5; vec2 q1 = mat2(.83, .56, -.56, .83) * q + wa * 3600.;
        float reg = texture(tVol, vec3(q / 46000. + .2, .77)).r, cir = texture(tVol, vec3(q1 / vec2(42000., 9500.), .7)).r * .55 + texture(tVol, vec3(q1 / vec2(15000., 3000.), .2)).r * .3 + texture(tVol, vec3(q1 / vec2(5200., 1300.), .5)).r * .15;
        float ci = smoothstep(.46, .82, cir + (reg - .5) * .7) * .42;
        vec2 q2 = mat2(.42, -.91, .91, .42) * q + wa * 900.; vec2 hA = mat2(.42, -.91, .91, .42) * normalize(uA.xz) * 150., hB = mat2(.42, -.91, .91, .42) * normalize(uB.xz) * 150.; float gate = smoothstep(.45, .62, reg) * smoothstep(.10, .60, ci / .42), ac = alto(q2), ra = (ac - alto(q2 + hA)) * gate, rb = (ac - alto(q2 + hB)) * gate;
        ci *= mix(1., .50 + 1.02 * ac, gate * .85); float body = ac * gate;
        float a = min(ci, .72) * smoothstep(.015, .2, d.y); float fa = .34 + .9 * hg(ma, .6) * 2.2, fb = .30 + .9 * hg(mb, .55) * 2.4; vec3 S = vec3(fa * (1. - .12 * body) * clamp(1. + ra * .45, .75, 1.15), fb * mix(.9, .98, body) * clamp(1. + rb * .6, .62, 1.3), .8); L += T * a * S; T *= 1. - a; }
      o = vec4(min(L, vec3(30.)), T); }`, { tVol: { value: vol }, uA: { value: SA }, uB: { value: SB } });
  // split into small tiles so that the GPU never stalls for long
  const tiles = big ? 32 : 16; /* must divide W evenly, otherwise a black column opens in the sky */ clouds.scissorTest = true;
  for (let i = 0; i < tiles; i++) { clouds.scissor.set((W / tiles) * i, 0, W / tiles, H); draw(renderer, bake, clouds); progress?.((i + 1) / tiles); await new Promise((r) => setTimeout(r, 0)); }
  clouds.scissorTest = false;

  const air = rt(256, 128, { wrapS: THREE.RepeatWrapping }), sky = rt(W, H, { wrapS: THREE.RepeatWrapping, anisotropy: 4 }), env = rt(1024, 512, { wrapS: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
  const V3 = (a = [0, 0, 0]) => new THREE.Vector3(...a), u = { uSun: { value: SA.clone() }, uMoon: { value: V3() }, uK: { value: V3([1, 0, 0]) }, uA: { value: V3() }, uB: { value: V3() }, uM: { value: V3() }, uBase: { value: V3() }, uGlowA: { value: V3() }, uGlowB: { value: V3() }, uZen: { value: V3() }, uArt: { value: 0 }, uSea: { value: V3([0.012, 0.05, 0.085]) } };
  const aim = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform vec3 uSun, uMoon, uK; ${ATMO} void main(){ float e = 1.5708 * vUv.y * vUv.y, a = (vUv.x - .5) * 6.2831853; vec3 d = vec3(cos(a) * cos(e), sin(e), sin(a) * cos(e)); vec3 c = uK.x > .001 ? atmo(d, uSun, uK.z) * uK.x : vec3(0.); if (uK.y > .001) c += atmo(d, uMoon, .4) * uK.y * vec3(.62, .82, 1.15); o = vec4(c, 1.); }`, u);
  const mix = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D tC, tA; uniform vec3 uSun, uA, uB, uM, uBase, uGlowA, uGlowB, uZen; uniform float uDrift, uArt; ${SKYMAP}
    void main(){ vec3 d = skyDir(vUv); float el = max(d.y, 0.); vec3 s = texture(tA, vec2(vUv.x, sqrt(max(asin(clamp(el, 0., 1.)), .002) / 1.5708))).rgb * mix(vec3(1.), vec3(.88, .96, 1.07), exp(-el * 7.)) + uBase * (.45 + .55 * exp(-el * 3.));
      if (uArt > .001) { // sunset: an orange glow around the sun, pink and violet on the opposite horizon, dark blue overhead
        float az = dot(normalize(d.xz + 1e-5), normalize(uSun.xz)) * .5 + .5, w = pow(az, 2.6); vec3 hz = mix(uGlowB, uGlowA, w); vec3 g = mix(hz, mix(uGlowB * vec3(.62, .72, 1.05), uGlowA * vec3(.80, .74, .86), w), smoothstep(.0, .22, el)); g = mix(g, uZen, smoothstep(.10, .72, el)); s = mix(s, g, uArt); }
      vec4 c = texture(tC, vec2(vUv.x + uDrift, vUv.y)); float td = min(1500. / (el + .016), 60000.), f = exp(-td / 42000.), hi = smoothstep(.02, .5, el);
      vec3 cl = uA * c.r + mix(uB, uB * vec3(1.05, 1.18, 1.35), hi) * c.g + uM * c.b; o = vec4(min(s * c.a + cl * f + s * (1. - c.a) * (1. - f), vec3(40.)), c.a); }`, { ...u, tC: { value: clouds.texture }, tA: { value: air.texture }, uDrift: { value: 0 } });
  const envMat = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D tSky; uniform vec3 uSea; ${SKYMAP}
    void main(){ float a = (vUv.x - .5) * 6.2831853, e = (vUv.y - .5) * 3.14159265; vec3 d = vec3(cos(a) * cos(e), sin(e), sin(a) * cos(e)), c = textureLod(tSky, skyUv(vec3(d.x, max(d.y, .002), d.z)), 0.).rgb; if (d.y < 0.) c = mix(c * .55, uSea, smoothstep(0., -.12, d.y)); o = vec4(min(c, vec3(9.)), 1.); }`, { tSky: { value: sky.texture }, uSea: u.uSea });
  const S = { sky: sky.texture, env: env.texture, vol, u, drift: 0, stripes: 0,
    /** Mixes the whole sky again (when the time changes). */
    bake() { const t = renderer.getRenderTarget(); draw(renderer, aim, air); draw(renderer, mix, sky); draw(renderer, envMat, env); renderer.setRenderTarget(t); },
    /** Drifting clouds: each frame mixes only one narrow strip, so it costs next to nothing. */
    flow(dt) { S.drift += dt; const n = 16; if (S.stripes === 0) mix.uniforms.uDrift.value = Math.sin(S.drift * 0.004) * 0.018; const t = renderer.getRenderTarget(); sky.scissorTest = true; sky.scissor.set((W / n) * S.stripes, 0, W / n, H); draw(renderer, mix, sky); sky.scissorTest = false; renderer.setRenderTarget(t); S.stripes = (S.stripes + 1) % n; },
  };
  return S;
}

/** The sky seen directly: sun, moon, stars, the Milky Way, shooting stars. Added to the background shader. */
export const DOME = /* glsl */ `
uniform sampler2D tSky; uniform highp sampler3D tCl; uniform vec3 uSunD, uMoonD, uSunC, uMoonC; uniform vec4 uMetA, uMetB; uniform float uStar, uSunR, uPix;
${SKYMAP}
float hs(vec3 p){ p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
vec3 starry(vec3 d, float S, float dens, float px){ vec3 q = d * S, i = floor(q); float h = hs(i); if (h > dens) return vec3(0.); vec3 r = vec3(hs(i + 7.1), hs(i + 13.7), hs(i + 29.3)); vec3 c = normalize(i + .15 + r * .7); if (floor(c * S) != i) return vec3(0.);
  float a = length(d - c), m = pow(hs(i + 41.9), 5.), w = px * (.85 + m * .75), tw = .78 + .22 * sin(uTime * (1.5 + 4. * r.x) + r.y * 40.); return mix(vec3(1., .84, .66), vec3(.72, .84, 1.), r.z) * (.06 + 2.2 * m) * smoothstep(w, w * .2, a) * tw; }
vec3 domeCol(vec3 d){
  vec4 s = textureLod(tSky, skyUv(vec3(d.x, max(d.y, .0), d.z)), 0.); vec3 c = s.rgb; float T = s.a, T2 = T * T;
  if (uStar > .002) { vec3 st = starry(d, 40., .10, uPix) * 1.3 + starry(d, 120., .10, uPix) * .55; float b = dot(d, normalize(vec3(.62, .38, .685))); vec3 q = d * 1.1; float n1 = texture(tCl, q).r, n2 = texture(tCl, q * 2.7 + .3).r, n3 = texture(tCl, q * 7.3 + .7).r, f = n1 * .5 + n2 * .32 + n3 * .18, w = exp(-pow(b / (.13 + .12 * n1), 2.)); float dust = smoothstep(.40, .60, f + .16 * exp(-pow((b + .02) / .045, 2.)) - .04);
    st += vec3(.085, .11, .185) * w * (.30 + 1.5 * smoothstep(.36, .7, f)) * (1. - .82 * dust * w) + vec3(.12, .085, .11) * exp(-pow(b / .07, 2.)) * smoothstep(.45, .7, n2) * .5 * (1. - dust); st += starry(d, 210., .22 * w, uPix) * .5 * w; c += st * uStar * T2 * T * smoothstep(.0, .16, d.y); }
  if (uMetA.w > .001) { vec3 ab = uMetB.xyz - uMetA.xyz, h = uMetA.xyz + ab * uMetB.w; vec3 v = d - h, e = -normalize(ab); float t = clamp(dot(v, e), 0., .16), r = length(v - e * t); c += vec3(.8, .92, 1.) * uMetA.w * uStar * T2 * smoothstep(uPix * 2.2, 0., r) * pow(1. - t / .16, 2.5) * 3.; }
  if (uSunC.r > .001) { float a = acos(min(dot(d, uSunD), 1.)), r = a / uSunR, e = uPix / uSunR; c += uSunC * T2 * (smoothstep(1. + e, 1. - e, r) * (.45 + .55 * sqrt(max(1. - r * r, 0.))) * 34. + .55 * exp(-a * 26.) + .10 * exp(-a * 7.)); }
  if (uMoonC.r > .001) { float R = .0165, a = acos(min(dot(d, uMoonD), 1.)), r = a / R, e = uPix / R; vec3 X = normalize(cross(vec3(0., 1., 0.), uMoonD)), Y = cross(uMoonD, X); vec2 m = vec2(dot(d, X), dot(d, Y)) / R; float z = sqrt(max(1. - dot(m, m), 0.)), k = sat(dot(vec3(m, z), normalize(vec3(-.42, .22, .88))) * 1.6), mr = texture(tCl, vec3(m * .21 + .4, .35)).r * .6 + texture(tCl, vec3(m * .55 + .1, .8)).r * .4; float al = mix(.50, 1.08, smoothstep(.38, .60, mr)) * (.92 + .16 * texture(tCl, vec3(m * 1.7, .1)).g);
    float dsk = smoothstep(1. + e, 1. - e, r); c = mix(c, uMoonC * k * al * 1.9 + c * .25, dsk * T2) + uMoonC * T2 * (.10 * exp(-max(a - R, 0.) * 34.) + .030 * exp(-a * 8.)) * (1. - dsk); }
  return c; }
`;
