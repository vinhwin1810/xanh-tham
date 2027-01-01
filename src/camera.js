// The camera: one beat behind the diver, never inside rock, never upside down. Left alone for a while it films by itself.
// Two points of view: from behind, and through the diver's mask. When the diver surfaces, the camera rises out of the water too.
import * as THREE from 'three';
import { sdf, grad, clamp, lerp, ss } from './terrain.js';
const V = () => new THREE.Vector3(), a = V(), b = V(), c = V(), g = [0, 0, 0], wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x)), qa = new THREE.Quaternion(), qe = new THREE.Euler(0, 0, 0, 'YXZ');
// the shots it takes on its own: [angle around the diver, elevation, distance, field of view, how far the diver sits off centre, seconds]
const SHOTS = [[0.35, 0.10, 5.2, 58, 0.5, 9], [1.25, -0.06, 4.6, 52, 0.9, 9], [2.5, -0.16, 5.4, 50, 0.6, 8], [-0.5, 0.42, 9.5, 54, 0, 9], [-1.5, -0.24, 6.4, 56, -0.8, 9], [0.1, -0.3, 6.5, 62, 0, 8], [-2.7, 0.06, 4.4, 48, -0.6, 7]];
// at the surface, the last number is how far the camera is above the water: some shots are half and half, some take in the whole sky
const ABOVE = [[0.3, 0, 4.4, 58, 0.5, 9, 0.75], [-0.35, 0, 3.2, 64, -0.5, 9, 0.02], [0.1, 0, 7.5, 50, 0, 10, 1.5], [2.6, 0, 3.4, 50, 0.5, 7, 0.45], [-0.6, 0, 5.4, 66, 0.9, 10, 0.3]];
export function makeCamera(cam) {
  const C = { yaw: 0, pitch: 0, dist: 4.6, zoom: 1, ly: 0, lp: 0, hold: 0, reach: 1, fov: 60, side: 0, snap: true, cine: 0, shot: 0, st: 0, sy: 0, sp: 0, sd: 0, sf: 60, ss: 0, sh: 0.75, pos: V(), tgt: V(), bob: 0, focus: null, fk: 0, fs: 1, fp: V(), first: false, eye: 0, air: 0, lvl: null, px: 0, py: 0, ex: V(), eq: new THREE.Quaternion() };
  C.look = (dx, dy) => { C.ly = wrap(C.ly + dx); C.lp = clamp(C.lp + dy, -1.3, 1.3); C.hold = 1.6; };
  /** Swimming towards where you look: the diver turns gradually to the camera's heading, and the picture does not jerk because the camera holds still while the diver turns. */
  C.steer = (dt, S, on) => {
    const fast = C.first; if (!on && !fast) return; const k = 1 - Math.exp(-dt * (fast ? 11 : 2.4)), m = fast ? 9 : 1.5, dy = clamp(C.ly * k, -m * dt, m * dt), dp = clamp(C.lp * k, -m * dt, m * dt); S.yaw += dy; C.ly -= dy; if (!fast) C.yaw += dy;
    if (S.surf || S.dive > 0.55) return; if (fast) { S.pitch = clamp(S.pitch + dp, -1.32, 1.32); C.lp -= dp; } else { S.pitch = clamp(S.pitch + dp / 0.72, -1.32, 1.32); C.pitch += dp; C.lp -= dp; } };
  C.step = (dt, S, mode, t) => { // mode: 'play' | 'cine' | 'title'
    const k = (r) => (C.snap ? 1 : 1 - Math.exp(-dt * r)), cine = mode !== 'play', lv = (x, z) => (C.lvl ? C.lvl(x, z) : 0); C.cine += ((cine ? 1 : 0) - C.cine) * k(0.7);
    C.hold -= dt; if (C.hold < 0 && !cine) { const r = C.first ? (S.surf ? 0.25 : 0) : S.surf ? 0.06 : S.idle < 0.4 ? 1.1 : 0.05; C.ly -= C.ly * k(r); C.lp -= C.lp * k(r); }
    C.air += ((S.surf ? 1 : 0) - C.air) * k(S.surf ? 1.5 : 2.6); const up = ss(0.08, 0.86, C.air);
    const dy = wrap(S.yaw - C.yaw); C.yaw = wrap(C.yaw + dy * k(cine ? 0.8 : 2.1 + Math.abs(dy) * 1.2)); C.pitch += ((S.dive > 0.3 ? -0.35 : S.pitch * 0.72) - 0.05 - C.pitch) * k(cine ? 0.8 : 1.9);
    C.st += dt; if (cine) { const L = S.surf ? ABOVE : SHOTS; if (C.shot >= L.length) { C.shot = 0; C.st = 0; } let s = L[C.shot]; if (C.st > s[5]) { C.shot = (C.shot + 1 + Math.floor(Math.random() * (L.length - 1))) % L.length; C.st = 0; s = L[C.shot]; } if (mode === 'title') s = [0.62 + 0.25 * Math.sin(t * 0.05), 0.0, 5.8, 56, -1.9, 99]; // a large animal nearby: stand at an angle behind the diver and face it, so that both are in the frame
      if (C.focus && mode !== 'title' && !S.surf) { C.fp.copy(C.focus); a.copy(C.fp).sub(S.pos); const L2 = a.length(); a.divideScalar(L2); s = [wrap(Math.atan2(-a.x, -a.z) + C.fs * lerp(0.62, 0.36, ss(5, 18, L2)) - C.yaw), clamp(Math.asin(clamp(a.y, -0.8, 0.8)) * 0.7 - 0.04 - C.pitch * 0.45, -0.7, 0.6), lerp(4.6, 6.6, ss(4, 16, L2)), 60, 0, 99]; } C.fk += ((C.focus && !S.surf ? 1 : 0) - C.fk) * k(0.55);
      const r = k(C.focus ? 0.75 : 0.42), d = wrap(s[0] - C.sy); C.sy = wrap(C.sy + (d + Math.sin(t * 0.11) * 0.1) * r); C.sp += (s[1] - C.sp) * r; C.sd += (s[2] - C.sd) * r; C.sf += (s[3] - C.sf) * r; C.ss += (s[4] - C.ss) * r; C.sh += ((s[6] ?? 0.75) - C.sh) * r; }
    const m = C.cine, lk = C.lp, look = lk * up, yaw = C.yaw + C.ly + C.sy * m, pit = clamp(C.pitch * (1 - m * 0.55) + lk * (1 - up) + C.sp * m, -1.35, 1.35), D = lerp((4.5 + S.speed * 0.17) * C.zoom, C.sd || 5, m);
    a.set(Math.sin(yaw) * Math.cos(pit), -Math.sin(pit), Math.cos(yaw) * Math.cos(pit)); c.copy(S.pos); c.y += lerp(0.62, 0.25, m) * (1 - Math.abs(S.pitch) * 0.3); b.set(Math.cos(yaw), 0, -Math.sin(yaw)); // a: back, b: to the right
    // rock between the diver and the camera pulls the camera closer
    let r = D, s = 0.5; for (let i = 0; i < 14 && s < D; i++) { const d = sdf(c.x + a.x * s, c.y + a.y * s, c.z + a.z * s) - 0.42; if (d < 0.02) { r = Math.max(0.9, s - 0.1); break; } s += Math.max(d, 0.16); } r /= D; C.reach += (Math.min(1, r) - C.reach) * k(r < C.reach ? 11 : 1.1);
    C.pos.copy(c).addScaledVector(a, D * C.reach); const w = lv(C.pos.x, C.pos.z), hi = lerp(0.85, C.sh, m) * lerp(1, C.zoom, 0.5 * (1 - m)) + Math.sin(clamp(-look, 0, 1.2)) * D * 0.8; C.pos.y = lerp(Math.min(C.pos.y, w - 0.62), w * 0.6 + hi, up);
    for (let i = 0; i < 3; i++) { const d = sdf(C.pos.x, C.pos.y, C.pos.z); if (d > 0.46) break; grad(C.pos.x, C.pos.y, C.pos.z, g); C.pos.addScaledVector(a.set(...g), 0.47 - d); }
    if (C.soft && up < 0.5) for (let i = 0; i < 2; i++) { const q = C.soft(C.pos.x, C.pos.y, C.pos.z); if (q.d > 0.3) break; C.pos.addScaledVector(a.set(q.x, Math.max(q.y, -0.2), q.z), Math.min(0.31 - q.d, 0.9)); }
    if (C.snap) C.ex.copy(C.pos); else C.ex.lerp(C.pos, k(9));
    for (let i = 0; i < 2; i++) { const p = C.ex, d = sdf(p.x, p.y, p.z); if (d > 0.3) break; grad(p.x, p.y, p.z, g); p.addScaledVector(a.set(...g), 0.31 - d); } // nor may it scrape the rock while it catches up with the diver
    C.bob = lerp(C.bob, 1, k(1)); const wob = 0.012 + 0.01 * Math.min(2, S.speed); C.tgt.copy(c).addScaledVector(S.fwd, lerp(1.7, 0.45, m) + S.speed * 0.12 * (1 - m)).addScaledVector(b, C.ss * m * (innerWidth > innerHeight ? 1 : 0.15)); if (C.fk * m > 0.01) { a.copy(C.fp).sub(c); const L = a.length(); C.tgt.addScaledVector(a.divideScalar(L), Math.min(5.5, L * 0.34) * C.fk * m); }
    if (up > 0.001) { const y = S.pos.y * 0.35 + lerp(1.15, lerp(0.95, 1.25, ss(0.2, 1.4, C.sh)), m) + Math.tan(clamp(look, 0, 1.25)) * (D + 1.4); C.tgt.y = lerp(C.tgt.y, y, up); }
    C.tgt.y += Math.sin(t * 0.83) * wob * 2 + lerp(0.1, 0.05, m) * (1 - up); C.tgt.x += Math.sin(t * 0.61 + 1) * wob * 2;
    cam.position.copy(C.ex); cam.up.set(Math.sin(t * 0.37) * 0.008 + S.roll * -0.09 * Math.cos(yaw) * (1 - m), 1, S.roll * 0.09 * Math.sin(yaw) * (1 - m)).normalize(); cam.lookAt(C.tgt);
    C.fov += (lerp(lerp(60, 64, up) + ss(2.6, 5.4, S.speed) * 11, C.sf, m) - C.fov) * k(2); let fov = C.fov;
    // through the mask: the camera sits at the eyes, leans with the body, and bobs slightly with breathing and kicking
    const fe = C.first && !cine ? 1 : 0; C.eye += (fe - C.eye) * k(fe ? 3.4 : 2.6); if (C.eye < 0.002) C.eye = 0; if (C.eye > 0.998) C.eye = 1;
    if (C.eye > 0) { const e = ss(0, 1, C.eye), pw = C.px * 0.17, ph = C.py * 0.11, lp = S.surf || S.dive > 0.55 ? C.lp : C.lp; C.eyePos(S, a); a.y += Math.sin(S.kick * 2) * 0.012 * S.effort + S.breath * 0.012; let d = sdf(a.x, a.y, a.z); if (d < 0.26) { grad(a.x, a.y, a.z, g); a.addScaledVector(b.set(...g), 0.27 - d); }
      qe.set(clamp(lerp(S.pitch, S.vp, 0.35 * (1 - S.float)) + lp + ph + Math.sin(t * 0.7) * 0.008 + S.float * 0.05, -1.45, 1.45), S.yaw + C.ly - pw + Math.sin(t * 0.43) * 0.008 + Math.sin(S.kick) * 0.006 * S.effort, S.roll * 0.4 + S.jr * 0.4 + Math.sin(t * 0.53) * 0.008); qa.setFromEuler(qe); cam.position.lerp(a, e); cam.quaternion.slerp(qa, e); fov = lerp(fov, 76 + ss(2.6, 5.4, S.speed) * 8, e); }
    const asp = innerWidth / innerHeight; cam.fov = asp < 1 ? Math.min(96, fov * lerp(1.32, 1, asp)) : fov; C.snap = false;
  };
  /** Where the diver's eyes are */
  C.eyePos = (S, o) => o.copy(S.pos).addScaledVector(S.axis, lerp(0.58, 0.74, S.float)).addScaledVector(S.up, lerp(0.17, -0.12, S.float * (1 - S.sw)));
  return C;
}
