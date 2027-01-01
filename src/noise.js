// Shared noise textures: a 3D block for the clouds, a tiling 2D sheet for the foam
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';

export function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

export function cloudVolume(n = 64) {
  const R = rng(7), data = new Uint8Array(n * n * n * 4);
  const lattice = (f) => { const g = new Float32Array(f * f * f); for (let i = 0; i < g.length; i++) g[i] = R(); return g; };
  const sm = (t) => t * t * (3 - 2 * t);
  const val = (g, f, x, y, z) => {
    x *= f; y *= f; z *= f; const i = x | 0, j = y | 0, k = z | 0, a = sm(x - i), b = sm(y - j), c = sm(z - k);
    const i1 = (i + 1) % f, j1 = (j + 1) % f, k1 = (k + 1) % f, G = (p, q, r) => g[(r * f + q) * f + p];
    const l = (p, q, t) => p + (q - p) * t;
    return l(l(l(G(i, j, k), G(i1, j, k), a), l(G(i, j1, k), G(i1, j1, k), a), b), l(l(G(i, j, k1), G(i1, j, k1), a), l(G(i, j1, k1), G(i1, j1, k1), a), b), c);
  };
  const pts = (f) => { const p = new Float32Array(f * f * f * 3); for (let i = 0; i < p.length; i++) p[i] = R(); return p; };
  const wor = (p, f, x, y, z) => {
    x *= f; y *= f; z *= f; const i = x | 0, j = y | 0, k = z | 0; let m = 9;
    for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) {
      const q = ((((k + c + f) % f) * f + ((j + b + f) % f)) * f + ((i + a + f) % f)) * 3;
      const dx = i + a + p[q] - x, dy = j + b + p[q + 1] - y, dz = k + c + p[q + 2] - z, d = dx * dx + dy * dy + dz * dz; if (d < m) m = d;
    }
    return 1 - Math.min(1, Math.sqrt(m));
  };
  const L = [4, 8, 16, 32].map(lattice), W = [4, 8, 16].map(pts);
  let o = 0;
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const u = x / n, v = y / n, w = z / n;
    data[o++] = 255 * (val(L[0], 4, u, v, w) * 0.5 + val(L[1], 8, u, v, w) * 0.27 + val(L[2], 16, u, v, w) * 0.15 + val(L[3], 32, u, v, w) * 0.08);
    data[o++] = 255 * wor(W[0], 4, u, v, w); data[o++] = 255 * wor(W[1], 8, u, v, w); data[o++] = 255 * wor(W[2], 16, u, v, w);
  }
  const t = new THREE.Data3DTexture(data, n, n, n);
  t.format = THREE.RGBAFormat; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true;
  return t;
}

export function foamTexture(renderer, size = 1024) {
  const target = rt(size, size, { type: THREE.UnsignedByteType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 8 });
  const m = pass(/* glsl */ `
    precision highp float; in vec2 vUv; out vec4 o;
    vec2 h2(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
    float h1(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    float vn(vec2 p, float f){ p *= f; vec2 i = floor(p), t = fract(p); t = t*t*t*(t*(t*6.-15.)+10.);
      return mix(mix(h1(mod(i,f)+f), h1(mod(i+vec2(1,0),f)+f), t.x), mix(h1(mod(i+vec2(0,1),f)+f), h1(mod(i+1.,f)+f), t.x), t.y); }
    float fbm(vec2 p, float f){ float a=.5,s=0.; for(int i=0;i<6;i++){ s+=a*vn(p,f); f*=2.; a*=.5; } return s/.984; }
    // distance to the edge of a Voronoi cell: makes the net of foam
    vec2 vor(vec2 p, float f){ p *= f; vec2 i=floor(p), t=fract(p), mr; float md=8.;
      for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 g=vec2(x,y), r=g+h2(mod(i+g,f)+f*3.)-t; float d=dot(r,r); if(d<md){md=d;mr=r;} }
      float me=8.; for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){ vec2 g=vec2(x,y), r=g+h2(mod(i+g,f)+f*3.)-t; vec2 d=r-mr; if(dot(d,d)>1e-5) me=min(me,dot(.5*(mr+r),normalize(d))); }
      return vec2(sqrt(md), me); }
    void main(){
      vec2 p = vUv;
      vec2 w = vec2(fbm(p, 4.), fbm(p + .37, 4.)) - .5;
      vec2 w2 = vec2(fbm(p + .11, 12.), fbm(p + .71, 12.)) - .5;
      vec2 q = p + w * .16 + w2 * .05;
      float a = 1. - smoothstep(0., .42, vor(q, 7.).y);
      float b = 1. - smoothstep(0., .45, vor(q + .3, 17.).y);
      float c = 1. - smoothstep(0., .5, vor(q + w2*.03, 41.).y);
      float low = fbm(p + .5, 3.);
      float lace = a * .42 + b * .34 + c * .24;
      lace = lace * .62 + smoothstep(.28, .72, low) * .38;
      float bub = 1. - vor(p + w2 * .02, 96.).x;
      o = vec4(lace, bub * .6 + fbm(p, 64.) * .4, low, fbm(p + .23, 9.));
    }`);
  draw(renderer, m, target); renderer.setRenderTarget(null);
  target.texture.userData.rt = target;
  return target.texture;
}
