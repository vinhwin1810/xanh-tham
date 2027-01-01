// Real sun rays: walk along each line of sight and ask whether sunlight reaches this spot, using the same light pattern that crawls over the sand
import * as THREE from 'three';
import { pass, draw, rt } from './gpu.js';
import { U, WATER } from './water.js';
export function makeRays(renderer) {
  let A = null, B = null, W = 0, H = 0; const own = { tD: { value: null }, uInv: { value: new THREE.Matrix4() }, uCam: { value: new THREE.Vector3() }, uAmt: { value: 1 }, uBeam: { value: 1 }, uProj: { value: 1 }, uAsp: { value: 1.6 } };
  const make = (N) => pass(`${WATER}
    in vec2 vUv; out vec4 o; uniform sampler2D tD; uniform mat4 uInv; uniform vec3 uCam; uniform float uAmt, uBeam, uProj, uAsp;
    float shv(vec3 p){ vec3 q = (uS1 * vec4(p, 1.)).xyz, a = abs(q - .5); return max(a.x, a.y) < .49 ? texture(tS1, q) : shadeS0(p); }
    vec3 wp(vec2 u){ vec2 ts = vec2(textureSize(tD, 0)); u = (floor(u * ts) + .5) / ts; /* read exactly at the pixel centre, otherwise horizontal bands appear on the sand */ vec4 h = uInv * vec4(u * 2. - 1., textureLod(tD, u, 0.).r * 2. - 1., 1.); return h.xyz / h.w; }
    float contact(vec2 uv, vec3 P, float s, float j){ // narrow gaps between coral and rock get darker
      vec2 e = 1. / vec2(textureSize(tD, 0)); vec3 px1 = wp(uv + vec2(e.x, 0.)) - P, px0 = P - wp(uv - vec2(e.x, 0.)), py1 = wp(uv + vec2(0., e.y)) - P, py0 = P - wp(uv - vec2(0., e.y)); vec3 dx = dot(px1, px1) < dot(px0, px0) ? px1 : px0, dy = dot(py1, py1) < dot(py0, py0) ? py1 : py0, N = normalize(cross(dx, dy)); if (dot(N, P - uCam) > 0.) N = -N;
      const float R = .42; float sc = uProj * R / s, sum = 0.; for (int i = 0; i < 10; i++) { float a = (float(i) + j) * 2.39996, r = sqrt((float(i) + fract(j * 7.3)) / 10.); vec3 v = wp(uv + vec2(cos(a) / uAsp, sin(a)) * r * sc) - P; float vv = dot(v, v), vn = dot(v, N) - .004 * s; float f = max(R * R - vv, 0.) / (R * R); sum += f * f * max(vn, 0.) / (vv + .012); } return clamp(1. - sum * .115, 0., 1.); }
    void main(){
      vec2 ts = vec2(textureSize(tD, 0)), uv = (floor(vUv * ts - .25) + .5) / ts; float z = textureLod(tD, uv, 0.).r; vec4 h = uInv * vec4(uv * 2. - 1., z * 2. - 1., 1.); vec3 rd = h.xyz / h.w - uCam; float s = length(rd); rd /= s; if (rd.y > 1e-3 && uCam.y < -1.) s = min(s, -uCam.y / rd.y); float sm = min(s, 74.); if (airAt(uCam, rd) > .5) sm = 0.;
      float j = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715)))), mu = max(dot(rd, uSunW), 0.); vec3 L = vec3(0.), TL = vec3(0.);
      for (int i = 0; i < ${N}; i++) { float f = (float(i) + j) / ${N}.; float t = .35 + sm * pow(f, 1.75), dt = sm * 1.75 * pow(max(f, .004), .75) / ${N}.; if (sm <= 0. || t > sm) break; vec3 p = uCam + rd * t; float d = max(-p.y, 0.); vec2 q = sunUv(p); vec3 T = exp(-KC * t);
        if (uAmt > 0.) { float c = causAt(textureLod(tCaus, q / TILE, 1.5 + t * .05).rgb, max(d, 5.)), g = gobo(q); float b = mix(1., c, .75) * mix(.05, 2.1, g * g) * (1. - smoothstep(34., 58., d)); L += T * sunAt(p.y) * b * shv(p) * (dt * (1. - exp(-d * .6 - t * .25))); }
        if (uTorchI > .001) { vec3 l = p - uTorch; float r = length(l); l /= max(r, .05); float cs = dot(l, uTorchD), sp = smoothstep(.86, .985, cs); TL += T * sp * exp(-KC * r) / (.35 + r * r * .35) * dt; } }
      float ph = .26 + .62 * mu * mu + 1.7 * pow(mu, 10.); o = vec4(L * vec3(.0030, .0051, .0058) * ph * uAmt * uRaysK() + TL * vec3(.052, .086, .096) * uTorchI * uBeam, s < 34. && z < 1. ? mix(contact(uv, uCam + rd * s, s, j), 1., smoothstep(20., 34., s)) : 1.); }`.replace('uRaysK()', '1.'), { ...U, ...own });
  const hi = make(28), lo = make(15);
  // smoothing, without letting light bleed over the edges of things
  const blur = pass(`precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D t, tD; uniform vec2 px; float lz(vec2 u){ float z = textureLod(tD, u, 0.).r; return .12 * 6000. / (6000. - z * (6000. - .12)); }
    void main(){ float z0 = lz(vUv); vec4 s = texture(t, vUv) * 1.2; float w = 1.2; for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { if (x == 0 && y == 0) continue; vec2 u = vUv + vec2(x, y) * px * 1.35; float k = exp(-abs(lz(u) - z0) / (z0 * .06 + .05)); s += texture(t, u) * k; w += k; } o = s / w; }`, { t: { value: null }, tD: own.tD, px: { value: new THREE.Vector2() } });
  return { own, quality: 1, get texture() { return B.texture; }, scale: 0.5,
    render(w, h, tD, inv, cam, proj) { own.uProj.value = proj * 0.5; own.uAsp.value = w / h; const x = Math.max(1, Math.round(w * this.scale)), y = Math.max(1, Math.round(h * this.scale)); if (x !== W || y !== H) { W = x; H = y; A?.dispose(); B?.dispose(); A = rt(W, H); B = rt(W, H); } own.tD.value = tD; own.uInv.value.copy(inv); own.uCam.value.copy(cam); draw(renderer, this.quality > 0.5 ? hi : lo, A); blur.uniforms.t.value = A.texture; blur.uniforms.px.value.set(1 / W, 1 / H); draw(renderer, blur, B); } };
}
