// Post-processing: adds the sun rays, glow, slight motion blur, soft lens edges and colour grading
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { U, SEA } from './water.js';

export function makePost(renderer) {
  let main, bloom = [], W = 0, H = 0, ms = 4;
  const down = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D t, tR; uniform vec2 px; uniform float first;
    vec3 s(vec2 d){ vec3 c = texture(t, vUv + d * px).rgb; return first > .5 ? min(c + texture(tR, vUv + d * px).rgb, vec3(14.)) : c; }
    void main(){ vec3 a = s(vec2(-1,-1)) + s(vec2(1,-1)) + s(vec2(-1,1)) + s(vec2(1,1)); vec3 b = s(vec2(-2,-2)) + s(vec2(2,-2)) + s(vec2(-2,2)) + s(vec2(2,2)); vec3 c = s(vec2(0,-2)) + s(vec2(0,2)) + s(vec2(-2,0)) + s(vec2(2,0)); vec3 e = a * .125 + b * .03125 + c * .0625 + s(vec2(0)) * .125; o = vec4(e, 1.); }`, { t: { value: null }, tR: { value: null }, px: { value: new THREE.Vector2() }, first: { value: 0 } });
  const up = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D t; uniform vec2 px;
    void main(){ vec3 c = vec3(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) c += texture(t, vUv + vec2(x, y) * px).rgb * float((2 - abs(x)) * (2 - abs(y))); o = vec4(c / 16. * .85, 1.); }`, { t: { value: null }, px: { value: new THREE.Vector2() } }, { blending: THREE.AdditiveBlending });
  const fin = pass(/* glsl */ `precision highp float; in vec2 vUv; out vec4 o;
    uniform sampler2D t, tD, tB, tR; uniform mat4 uInv, uPrev; uniform float uT, uBlur, uAsp, uFade, uExp, uSat, uFocus, uDof; uniform vec2 uRes, uRpx; uniform vec3 uTint, uFlash, uCam; uniform float uTime, uMode, uLens, uWet, uSheet, uVig, uNight; uniform sampler2D tWave; ${SEA}
    float h(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    vec3 aces(vec3 x){ x = mat3(.59719,.07600,.02840,.35458,.90834,.13383,.04823,.01566,.83777) * x; vec3 a = x * (x + .0245786) - .000090537, b = x * (.983729 * x + .4329510) + .238081; x = a / b; return clamp(mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602) * x, 0., 1.); }
    float lz(vec2 u){ float z = textureLod(tD, u, 0.).r; return .12 * 6000. / (6000. - z * (6000. - .12)); }
    vec4 rays(vec2 uv){ // enlarges the sun rays from their small frame, using the depth at four points around each pixel so that edges are not jagged
      vec2 g = uv / uRpx - .5, i = floor(g), f = g - i; vec4 R[4]; float Z[4], B[4]; for (int k = 0; k < 4; k++) { vec2 o2 = vec2(k & 1, k >> 1), u = (i + o2 + .5) * uRpx; R[k] = texture(tR, u); Z[k] = lz(u); B[k] = mix(1. - f.x, f.x, o2.x) * mix(1. - f.y, f.y, o2.y) + .002; }
      vec4 s = vec4(0.); for (int j = 0; j < 4; j++) { float z0 = lz(uv + (vec2(j & 1, j >> 1) - .5) * 1.5 / uRes), w = 1e-5; vec4 q = vec4(0.); for (int k = 0; k < 4; k++) { float b = B[k] / (.02 + abs(Z[k] - z0) / z0); q += R[k] * b; w += b; } s += q / w; } return s * .25; }
    float line(vec2 uv){ vec4 q = uInv * vec4(uv * 2. - 1., 1., 1.); vec3 L = uCam + normalize(q.xyz / q.w - uCam) * uLens; return L.y - seaH(L.xz, tWave, uTime, 0.); } // > 0: this part of the glass is above the water
    vec3 drops(vec2 uv){ // drops that cling and run on the glass right after surfacing: xy = image offset, z = light or dark along the rim of the drop: the lower rim catches the sky and is bright, the upper rim is dark
      vec3 s = vec3(0.); for (int k = 0; k < 2; k++) { float S = k == 0 ? 7. : 15.; vec2 p = vec2(uv.x * uAsp, uv.y) * S; p.x += float(k) * 3.7; float col = floor(p.x), sp = (.25 + .9 * h(vec2(col, 3.1 + float(k)))) * (k == 0 ? .55 : .16); p.y += uTime * sp + h(vec2(col, 7.7)) * 9.; vec2 i = floor(p), f = fract(p) - .5; float a = h(i + 11.3), b = h(i + 5.9); if (a > (k == 0 ? .10 : .20) * uWet + .01) continue; vec2 c = (vec2(b, h(i + 2.3)) - .5) * .5; c.x += sin(p.y * 2.3) * .06; float R = (k == 0 ? .07 + .17 * b * b : .05 + .13 * b * b) * smoothstep(0., .5, uWet), r = length((f - c) * vec2(1., f.y > c.y ? .62 : 1.)); if (r < R) { float n = r / R; s.xy += (f - c) / S * vec2(1. / uAsp, 1.) * (1. - n * n) * -.82; s.z += smoothstep(.25, .8, n) * smoothstep(1., .8, n) * (c.y - f.y) / R; } } return s; }
    void main(){
      vec2 uv = vUv, cc = vUv - .5; float air = uMode > .5 ? 1. : 0., px = 99.; vec2 nw = vec2(0.); vec3 dr = vec3(0.);
      if (abs(uMode) < .5) { float w = line(uv); vec2 g = vec2(dFdx(w), dFdy(w)); float l = max(length(g), 1e-6); px = w / l / uRes.y * 720.; nw = g / l * vec2(uRes.y / uRes.x, 1.) / 720.; air = smoothstep(-1.2, 1.2, px); } // px: how many pixels from the waterline on the glass
      if (uWet > .003) { dr = drops(vUv) * air; uv += dr.xy; float sh = uSheet * air; uv += vec2(sin(vUv.y * 23. + uTime * 5. + sin(vUv.x * 13.) * 2.), cos(vUv.x * 31. + sin(vUv.y * 9. - uTime * 7.) * 2.) * 1.6) * .011 * sh * sh; } uv = clamp(uv, .001, .999);
      cc = uv - .5; float r2 = dot(cc * vec2(uAsp, 1.), cc * vec2(uAsp, 1.)) / (.25 + .25 * uAsp * uAsp);
      float dz = texture(tD, uv).r; vec4 p = uInv * vec4(uv * 2. - 1., dz * 2. - 1., 1.); p /= p.w; vec4 q = uPrev * vec4(p.xyz, 1.); vec2 vel = q.w > 0. ? (uv - (q.xy / q.w * .5 + .5)) : vec2(0.);
      float solid = texture(t, uv).a; vel *= uBlur * step(.5, solid); float vl = length(vel); vel *= min(1., .02 / max(vl, 1e-5)); vec2 ab = cc * r2 * .0016;
      float j = h(gl_FragCoord.xy + fract(uT) * 61.) - .5; vec3 c = vec3(0.); float w = 0.;
      if (vl * uRes.x < .7) { c = vec3(texture(t, uv + ab).r, texture(t, uv).g, texture(t, uv - ab).b); w = 1.; }
      else for (int i = 0; i < 7; i++) { vec2 s = uv + vel * ((float(i) + j) / 6. - .5); vec4 q4 = texture(t, s); float k = step(.5, q4.a) + .0001; c += min(q4.rgb, vec3(20.)) * k; w += k; } c /= w;
      if (uDof > .001) { float zf = lz(uv), co = clamp(abs(1. / uFocus - 1. / zf) * uDof, 0., 1.) * .011; if (co > .0006) { vec3 a = c; float n = 1.; for (int i = 0; i < 22; i++) { float an = float(i) * 2.39996 + j, r = sqrt((float(i) + .5) / 22.) * co; vec2 u = uv + vec2(cos(an), sin(an) * uAsp) * r; float zz = lz(u); float k = zz < zf - .4 ? clamp(abs(1. / uFocus - 1. / zz) * uDof, 0., 1.) : 1.; a += min(texture(t, u).rgb, vec3(12.)) * k; n += k; } c = a / n; } }
      if (abs(px) < 16.) { float k = exp(-px * px / 40.); vec3 A = min(texture(t, vUv + nw * (k * 4. + 2.)).rgb, vec3(20.)), B = min(texture(t, vUv - nw * (k * 11. + 3.)).rgb, vec3(20.)); c = mix(B, A, air); } // the waterline bends like a lens, which also hides jagged edges
      vec4 ry = rays(uv); float dist = length(p.xyz - uCam); c = min(c, vec3(24.)) * mix(vec3(1.), pow(vec3(ry.a), vec3(1.15, 1.05, .95)), exp(-vec3(.062, .0365, .0275) * dist)) + ry.rgb * (1. - air); vec3 bl = texture(tB, uv).rgb; c = mix(c, bl * .32, .085); 
      c *= 1. - .62 * exp(-pow((px + 3.2) / 3., 2.)) - .12 * exp(-pow((px + 10.) / 9., 2.)); c += c * .5 * exp(-pow((px - 2.) / 1.5, 2.)); c *= 1. + dr.z * .3 * uWet; c *= 1. - r2 * uVig; c *= uExp * uTint; c = aces(c);
      float l = dot(c, vec3(.2126, .7152, .0722)); c = mix(vec3(l), c, uSat); c = mix(c, c * c * (3. - 2. * c), .28); c = max(c + uFlash, 0.);
      c = pow(c, vec3(1. / 2.2)); c += (h(gl_FragCoord.xy + uT * 37.) - .5) * .014; o = vec4(c * uFade, 1.); }`,
    { uTime: U.uTime, uMode: U.uMode, uLens: U.uLens, tWave: U.tWave, uNight: U.uNight, uWet: { value: 0 }, uSheet: { value: 0 }, uVig: { value: 0.5 }, t: { value: null }, tD: { value: null }, tB: { value: null }, tR: { value: null }, uInv: { value: new THREE.Matrix4() }, uPrev: { value: new THREE.Matrix4() }, uT: { value: 0 }, uBlur: { value: 0.4 }, uAsp: { value: 1 }, uFade: { value: 1 }, uExp: { value: 1 }, uSat: { value: 1.16 }, uFocus: { value: 5 }, uDof: { value: 0 }, uTint: { value: new THREE.Vector3(1, 1, 1) }, uFlash: { value: new THREE.Vector3() }, uCam: { value: new THREE.Vector3() }, uRes: { value: new THREE.Vector2() }, uRpx: { value: new THREE.Vector2() } });
  function resize(w, h, samples = 4) {
    if (w === W && h === H && ms === samples) return; W = w; H = h; ms = samples; main?.dispose(); main?.depthTexture?.dispose(); bloom.forEach((b) => b.dispose());
    const d = new THREE.DepthTexture(w, h); d.type = THREE.UnsignedIntType; main = rt(w, h, { depthBuffer: true, depthTexture: d, samples });
    bloom = []; let x = w >> 1, y = h >> 1; for (let i = 0; i < 6 && y > 6; i++) { bloom.push(rt(x, y)); x >>= 1; y >>= 1; }
  }
  return {
    resize, fin, get target() { return main; },
    render(rays, target = null) {
      let src = main.texture, sw = W, sh = H; down.uniforms.tR.value = rays;
      bloom.forEach((b, i) => { down.uniforms.t.value = src; down.uniforms.px.value.set(1 / sw, 1 / sh); down.uniforms.first.value = i ? 0 : 1; draw(renderer, down, b); src = b.texture; sw = b.width; sh = b.height; });
      for (let i = bloom.length - 1; i > 0; i--) { up.uniforms.t.value = bloom[i].texture; up.uniforms.px.value.set(1 / bloom[i].width, 1 / bloom[i].height); draw(renderer, up, bloom[i - 1]); }
      const u = fin.uniforms; u.t.value = main.texture; u.tD.value = main.depthTexture; u.tB.value = bloom[0].texture; u.tR.value = rays; u.uAsp.value = W / H; u.uRes.value.set(W, H); u.uRpx.value.set(1 / rays.image.width, 1 / rays.image.height); draw(renderer, fin, target);
    },
  };
}
