// Loads the baked terrain and the rock and sand materials
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { lit, U } from './water.js';
import { CAST } from './shadows.js';

/** Reef rock pattern: rgb = normal + height, a = pits. It tiles. */
export function rockTexture(renderer, size = 1024) {
  const NO = `vec2 h2(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); } float h1(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    float vn(vec2 p, float f){ p *= f; vec2 i = floor(p), t = fract(p); t = t*t*t*(t*(t*6.-15.)+10.); return mix(mix(h1(mod(i,f)+f), h1(mod(i+vec2(1,0),f)+f), t.x), mix(h1(mod(i+vec2(0,1),f)+f), h1(mod(i+1.,f)+f), t.x), t.y); }
    float fbm(vec2 p, float f, int n){ float a=.5,s=0.; for(int i=0;i<n;i++){ s+=a*vn(p,f); f*=2.; a*=.5; } return s; }
    vec2 vor(vec2 p, float f){ p *= f; vec2 i=floor(p), t=fract(p); float a=8., b=8.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 g=vec2(x,y), r=g+h2(mod(i+g,f)+f*3.)-t; float d=dot(r,r); if(d<a){b=a;a=d;} else if(d<b) b=d; } return sqrt(vec2(a,b)); }`;
  const h = rt(size, size, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping }), t = rt(size, size, { type: THREE.UnsignedByteType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 8 });
  draw(renderer, pass(`precision highp float; in vec2 vUv; out vec4 o; ${NO}
    void main(){ vec2 p = vUv, w = (vec2(fbm(p, 5., 4), fbm(p + .37, 5., 4)) - .5) * .12, q = p + w; vec2 a = vor(q, 6.), b = vor(q + .3, 15.), c = vor(p + w * .4, 38.); float lump = (1. - a.x) * .42 + (1. - b.x) * .27 + (1. - c.x) * .12 + fbm(p, 12., 5) * .34;
      vec2 e = vor(q + w, 24.); float pit = smoothstep(.34, .08, e.x) * step(.5, h1(floor(mod((q + w) * 24., 24.)) + 5.)); float crack = smoothstep(.07, .0, a.y - a.x) * .35; float poly = smoothstep(.5, .1, vor(p, 72.).x); o = vec4(lump - pit * .3 - crack * .3 + poly * .035, pit, poly, crack); }`), h);
  draw(renderer, pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D t; void main(){ float e = 1. / ${size}.; float a = texture(t, vUv - vec2(e, 0)).r, b = texture(t, vUv + vec2(e, 0)).r, c = texture(t, vUv - vec2(0, e)).r, d = texture(t, vUv + vec2(0, e)).r; vec4 m = texture(t, vUv); vec3 n = normalize(vec3((a - b), (c - d), .021)); o = vec4(n.xy * .5 + .5, clamp(m.r * .82, 0., 1.), clamp(m.g + m.a, 0., 1.)); }`, { t: { value: h.texture } }), t);
  renderer.setRenderTarget(null); h.dispose(); return t.texture;
}

export async function loadWorld(renderer, scene, buf) {
  if (!buf) throw new Error('could not load the terrain');
  const hl = new DataView(buf).getUint32(0, true), meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))), base = 4 + hl;
  const vol = new THREE.Data3DTexture(new Uint8Array(buf, base + meta.vol.at, meta.vol.n[0] * meta.vol.n[1] * meta.vol.n[2] * 2), ...meta.vol.n); vol.format = THREE.RGFormat; vol.minFilter = vol.magFilter = THREE.LinearFilter; vol.unpackAlignment = 1; vol.needsUpdate = true;
  U.tVol.value = vol; const S = meta.vol.s; U.uVolMin.value.set(...meta.vol.min).addScalar(-S / 2); U.uVolInv.value.set(...meta.vol.n.map((n) => 1 / (n * S)));
  const rock = rockTexture(renderer);
  const look = { uniforms: { tRock: { value: rock }, uGray: { value: 0 } } };
  const mat = lit({ uniforms: look.uniforms,
    vpars: `in vec4 aNor; in vec4 aDat; out vec4 vD;`,
    vert: `P = position / 1024. + modelMatrix[3].xyz; N = aNor.xyz; vD = aDat;`,
    pars: look.pars = /* glsl */ `in vec4 vD; uniform sampler2D tRock; uniform float uGray;
      float h13(vec3 p){ p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
      float vn(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(mix(h13(i), h13(i + vec3(1,0,0)), f.x), mix(h13(i + vec3(0,1,0)), h13(i + vec3(1,1,0)), f.x), f.y), mix(mix(h13(i + vec3(0,0,1)), h13(i + vec3(1,0,1)), f.x), mix(h13(i + vec3(0,1,1)), h13(i + 1.), f.x), f.y), f.z); }
      vec4 tri(vec3 p, vec3 w, float k, inout vec3 dn){ vec4 a = texture(tRock, p.zy * k), b = texture(tRock, p.xz * k), c = texture(tRock, p.xy * k); vec2 na = a.xy * 2. - 1., nb = b.xy * 2. - 1., nc = c.xy * 2. - 1.; dn += vec3(0., na.y, na.x) * w.x + vec3(nb.x, 0., nb.y) * w.y + vec3(nc.x, nc.y, 0.) * w.z; return a * w.x + b * w.y + c * w.z; }`,
    frag: look.frag = /* glsl */ `vec3 w = pow(abs(s.N), vec3(4.)); w /= w.x + w.y + w.z; vec3 dn = vec3(0.); float sand = vD.y, dist = length(vP - cameraPosition);
      vec4 t1 = tri(vP, w, .23, dn), t2, t3 = vec4(.5); vec3 dn2 = vec3(0.), dn3 = vec3(0.); t2 = tri(vP + 3.7, w, .83, dn2); float far = smoothstep(9., 34., dist), nr = 1. - smoothstep(5., 13., dist); if (nr > 0.) t3 = tri(vP * 1.01 + 1.3, w, 3.1, dn3);
      float hgt = t1.z * .45 + t2.z * .35 + t3.z * .2, m2 = vn(vP * 1.1 + 7.);
      float sm = smoothstep(.36, .64, sand + (hgt - .45) * -.55 + (m2 - .5) * .25);
      vec3 rk = vec3(0.), sd = rk, sn = dn2 * .12; // where it is all sand the rock colour is not computed, and the other way round
      if (sm < .998) {
      float e1 = vn(vP * .9 + 3.) + (t2.z - .5) * .5, e2 = vn(vP * 1.7 + 21.) + (t2.z - .5) * .6, e3 = vn(vP * .6 + 40.) + (t1.z - .5) * .4, e4 = vn(vP * 2.6 + 11.) + (t2.z - .5) * .5; // patches of coralline algae along the ridges of the rock
      rk = mix(vec3(.235, .175, .115), vec3(.40, .325, .225), smoothstep(.3, .7, vn(vP * .33) + (t1.z - .5) * .5)); rk = mix(rk, vec3(.42, .17, .17), smoothstep(.56, .66, e1) * .8); rk = mix(rk, vec3(.30, .28, .10), smoothstep(.55, .68, e3) * sat(s.N.y + .3) * .75); rk = mix(rk, vec3(.30, .15, .24), smoothstep(.62, .7, e2) * .7); rk = mix(rk, vec3(.62, .27, .07), smoothstep(.70, .76, e4) * .8);
      float lv = smoothstep(.04, .34, vis(vP + s.N * 1.2)) + smoothstep(-44., -50., vP.y); if (lv < 1.) { vec3 lime = mix(vec3(.30, .255, .20), vec3(.46, .41, .335), smoothstep(.25, .75, vn(vP * vec3(.5, .16, .5) + 9.) + (t1.z - .5) * .4)) * (.82 + .3 * sin(vP.y * 5. + vn(vP * .4) * 9.) * .4); rk = mix(lime, rk, clamp(lv, 0., 1.)); }
      rk *= .42 + 1.0 * hgt; rk *= 1. - (t1.w * .45 + t2.w * .4 + t3.w * .3 * nr) * (1. - far * .6); rk *= mix(1., .72 + .56 * h13(floor(vP * 70.)), nr * .35); }
      if (sm > .002) { // sand: ripples that bend with the current
      float m3 = vn(vP * .11 + 3.), amp = 1. - smoothstep(10., 40., dist), rp = 0.; if (amp > 0.) { vec2 sp = vP.xz; amp *= smoothstep(.25, .6, vn(vec3(sp * .13, 9.))); float ph = dot(sp, vec2(1.6, 4.4)) + vn(vec3(sp * .22, 2.)) * 6. + vn(vec3(sp * .9, 5.)) * 1.3; rp = sin(ph) * amp; sn += vec3(1.6, 0., 4.4) * cos(ph) * -.055 * amp; }
      sd = mix(vec3(.37, .303, .211), vec3(.465, .391, .281), m3) * (.93 + .1 * rp) * (.9 + .2 * h13(floor(vP * 190.)) * (1. - far)); sd = mix(sd, sd * vec3(.74, .7, .64), smoothstep(.62, .8, vn(vP * vec3(2.3, 1., 2.3))) * .5); }
      s.alb = mix(rk, sd, sm); vec3 rn = dn * .85 + dn2 * .85 * (1. - far * .7) + dn3 * .55 * nr; 
      s.N = normalize(s.N + mix(rn, sn, sm)); s.ao = vD.x * mix(mix(1., .35 + .95 * hgt, .85), 1., sm); s.ro = mix(.8, .92, sm); s.spec = .5;
      float dp = smoothstep(-45., -53., vP.y); if (dp > 0.) { float n1 = vn(vP * .42 + 50.), n2 = vn(vP * 1.7 + 70.), v1 = abs(n1 - .5 + (n2 - .5) * .32), ve = smoothstep(.055, .0, v1) + .22 * smoothstep(.17, .0, v1), sp = smoothstep(.74, .84, vn(vP * 6.3)) * smoothstep(.45, .7, n2); vec3 gc = mix(vec3(.02, .62, .66), vec3(.36, .14, 1.), smoothstep(.38, .62, vn(vP * .075 + 9.))); float me = length(vP - uTorch), pu = .7 + .3 * sin(uTime * .7 + vP.y * .5 + n1 * 12.); s.emi = gc * (ve * (1. - sm * .7) * .30 + sp * .55) * pu * dp * (.35 + 1.5 * smoothstep(14., 2., me)) * (.5 + hgt); }
      if (uGray > .5) { s.alb = vec3(.42); }` });
  const G = new THREE.Group();
  for (const c of meta.chunks) {
    const g = new THREE.BufferGeometry(), u16 = new THREE.InterleavedBuffer(new Uint16Array(buf.slice(base + c.vo, base + c.vo + c.nv * 16)), 8), i8 = new THREE.InterleavedBuffer(new Int8Array(u16.array.buffer), 16), u8 = new THREE.InterleavedBuffer(new Uint8Array(u16.array.buffer), 16);
    g.setAttribute('position', new THREE.InterleavedBufferAttribute(u16, 3, 0, false)); g.setAttribute('aNor', new THREE.InterleavedBufferAttribute(i8, 4, 8, true)); g.setAttribute('aDat', new THREE.InterleavedBufferAttribute(u8, 4, 12, true));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(buf.slice(base + c.io, base + c.io + c.ni * 2)), 1));
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < c.nv; i++) for (let d = 0; d < 3; d++) { const v = u16.array[i * 8 + d] / 1024; if (v < lo[d]) lo[d] = v; if (v > hi[d]) hi[d] = v; }
    g.boundingBox = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)); g.boundingSphere = g.boundingBox.getBoundingSphere(new THREE.Sphere());
    const m = new THREE.Mesh(g, mat); m.position.set(...c.o); m.updateMatrixWorld(); m.matrixAutoUpdate = false; if (!c.far) m.layers.enable(CAST); m.userData.terrain = true; m.userData.c = g.boundingSphere.center.clone().add(m.position); m.userData.r = g.boundingSphere.radius; G.add(m);
  }
  scene.add(G); 
  // quick CPU lookups in the distance/skylight volume, for the fish and the animals
  const [nx, ny, nz] = meta.vol.n, D = vol.image.data, m0 = meta.vol.min;
  const read = (x, y, z, ch) => { x = (x - m0[0]) / S; y = (y - m0[1]) / S; z = (z - m0[2]) / S; x = x < 0 ? 0 : x > nx - 1.001 ? nx - 1.001 : x; y = y < 0 ? 0 : y > ny - 1.001 ? ny - 1.001 : y; z = z < 0 ? 0 : z > nz - 1.001 ? nz - 1.001 : z; const i = x | 0, j = y | 0, k = z | 0, a = x - i, b = y - j, c = z - k, o = ((k * ny + j) * nx + i) * 2 + ch, sy = nx * 2, sz = nx * ny * 2;
    return (((D[o] * (1 - a) + D[o + 2] * a) * (1 - b) + (D[o + sy] * (1 - a) + D[o + sy + 2] * a) * b) * (1 - c) + ((D[o + sz] * (1 - a) + D[o + sz + 2] * a) * (1 - b) + (D[o + sz + sy] * (1 - a) + D[o + sz + sy + 2] * a) * b) * c); };
  // a piece of ground too far away is hidden by the water, so it is not drawn
  const cull = (p, far) => { for (const m of G.children) { const u = m.userData; if (u.c) m.visible = (u.c.x - p.x) ** 2 + (u.c.y - p.y) ** 2 + (u.c.z - p.z) ** 2 < (far + u.r) ** 2; } };
  return { group: G, mat, rock, look, vol, meta, cull, dist: (x, y, z) => (read(x, y, z, 1) - 100) / 12, sky: (x, y, z) => read(x, y, z, 0) / 255 };
}
