// Swimming: the diver weighs just enough to hover; kick to move, let go to drift. At the surface they float with the head out. There is nothing to lose.
import * as THREE from 'three';
import { sdf, grad, clamp, lerp, ss, BOX, AZ } from './terrain.js';
const V = () => new THREE.Vector3(), a = V(), b = V(), n = V(), hn = V(), ax = V(), rt = V(), w = V(), g = [0, 0, 0], wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));
// points along the body that feel for rock: [distance from the centre of the body, radius, towards the nose]
const PTS = [[1.15, 0.36, 1], [0.5, 0.48, 1], [-0.5, 0.42, 0], [-1.2, 0.3, 0]];
export class Swimmer {
  constructor() {
    Object.assign(this, { pos: V(), vel: V(), fwd: V().set(0, 0, -1), up: V().set(0, 1, 0), axis: V(), yaw: 0, pitch: 0, roll: 0, wy: 0, wp: 0, tw: 0, speed: 0, effort: 0, kick: 0, idle: 0, glide: 0, touch: 0, torch: 0, torchOn: false, breath: 0, breathT: 0, q: new THREE.Quaternion(), e: new THREE.Euler(0, 0, 0, 'YXZ'), calm: 1, lookP: 0,
      // the surface: lvl is the height of the waves right where the diver is, surf is floating, dive is heading down, float 0..1, sw: upright or swimming at the surface, vo: how far the body lifts above the swimming direction
      lvl: 0, lvl0: 0, lv: 0, surf: false, dive: 0, down: 0, float: 0, sw: 0, vo: 0, vp: 0, fold: 0,
      // touch: hand is reaching out to soften it, push is pushing off, low is close to the bottom, jp jr is the body shaking lightly like a spring, rim is being at the edge of the sea
      hand: 0, push: 0, low: 0, lean: 0, jp: 0, jpv: 0, jr: 0, jrv: 0, rim: 0, flow: V(), ev: [],
      cf: V(), cy: 0, cp: 0 }); this.reset(); } // cf is how hard the cushion of water holds the diver, cy cp is how fast the wall turns the nose: all three rise and fall gradually
  reset(x = 1.5, y = -6.2, z = 52, yaw = 0) { this.pos.set(x, y, z); this.vel.set(0, 0, 0); this.yaw = yaw; this.pitch = 0; this.roll = this.wy = this.wp = this.tw = this.vo = this.jp = this.jpv = this.jr = this.jrv = this.dive = this.down = this.lean = this.hand = 0; this.surf = false; this.float = 0; this.ev.length = 0; this.cf.set(0, 0, 0); this.cy = this.cp = 0; }
  say(k, v) { this.ev.push({ k, v, x: this.pos.x, y: this.pos.y, z: this.pos.z }); if (this.ev.length > 8) this.ev.shift(); }
  /** I: { turn, pitch, thrust, rise, boost, brake, ptr } */
  step(dt, I, t) {
    const k = (r) => 1 - Math.exp(-dt * r), boost = I.boost ? 1 : 0, rise = I.rise || 0, yaw0 = this.yaw, P = this.pos, vel = this.vel; let thrust = clamp(I.thrust || 0, 0, 1);
    const dep = this.lvl - P.y; this.lv += (clamp((this.lvl - this.lvl0) / Math.max(dt, 1e-3), -1.6, 1.6) - this.lv) * k(9); this.lvl0 = this.lvl;
    // ---- surfacing and diving
    this.dive = Math.max(0, this.dive - dt);
    if (!this.surf) { if (this.dive <= 0 && dep < 1.15 && (vel.y > 0.28 || rise > 0.3 || (this.pitch > 0.15 && thrust > 0.05))) { this.surf = true; this.down = 0; this.say('out', clamp(vel.y, 0.5, 3)); } }
    else { const quick = rise < -0.35, want = (quick || (rise < 0.3 && ((I.pitch || 0) < -0.6 || (this.lookP < -0.5 && thrust > 0.3)))) && vel.y - this.lv < 0.7; /* while still rising the diver cannot head down yet */ this.down = want ? this.down + dt : 0; if (this.down > (quick ? 0.05 : 0.32)) { this.surf = false; this.dive = 1.5; this.say('in', 1); } }
    if (this.dive > 0) thrust = Math.max(thrust, 0.8 * ss(0, 0.5, this.dive)); this.fold += ((this.dive > 0.75 ? 1 : 0) - this.fold) * k(this.dive > 0.75 ? 7 : 3.2);
    const surf = this.surf; this.float += ((surf ? 1 : 0) - this.float) * k(surf ? 2.2 : 3);
    // ---- turning
    this.wy += ((I.turn || 0) * (surf ? -1.05 : -1.25) - this.wy) * k(3.6); this.wp += ((surf || this.dive > 0.6 ? 0 : I.pitch || 0) - this.wp) * k(3.6); this.yaw += this.wy * dt; this.pitch += this.wp * dt;
    if (surf) this.pitch -= this.pitch * k(3); else if (this.dive > 0.55) this.pitch += (-1.25 - this.pitch) * k(3.4); else if (!I.pitch) this.pitch -= this.pitch * k(thrust > 0.05 ? 0.12 : 0.5);
    this.pitch = clamp(this.pitch, -1.32, 1.32); const cp = Math.cos(this.pitch), sy = -Math.sin(this.yaw), cy = -Math.cos(this.yaw); this.fwd.set(sy * cp, Math.sin(this.pitch), cy * cp);
    // ---- pushing forward. Sideways drift fades faster than forward drift
    if (surf) {
      const want = thrust * (boost ? 3.3 : 1.8), al = vel.x * sy + vel.z * cy, na = al + (want - al) * k(want > al ? 1.25 : I.brake ? 2 : 0.8), d = Math.exp(-dt * 1.9); vel.x = sy * na + (vel.x - sy * al) * d; vel.z = cy * na + (vel.z - cy * al) * d;
      this.sw += (ss(0.4, 1.35, Math.hypot(vel.x, vel.z)) - this.sw) * k(2.2); const yT = this.lvl - lerp(0.50, 0.27, this.sw); vel.y += ((yT - P.y) * 15 - (vel.y - this.lv) * 3.3) * ss(0, 0.45, this.float) * dt; // a slightly loose spring: rises a little too far, then bobs with the waves
    } else {
      const want = thrust * (boost ? 5.4 : 2.7) - (I.brake ? 0.9 : 0), al = vel.dot(this.fwd), na = al + (want - al) * k(want > al ? (boost ? 1.5 : 1.15) : thrust > 0.05 ? 0.9 : I.brake ? 1.8 : 0.42); a.copy(vel).addScaledVector(this.fwd, -al).multiplyScalar(Math.exp(-dt * 2.1)); vel.copy(this.fwd).multiplyScalar(na).add(a); vel.y += rise * 3.4 * dt; this.sw += (1 - this.sw) * k(2);
      const still = 1 - ss(0.3, 1.6, this.speed); vel.y += Math.sin(t * 0.9) * 0.165 * still * dt; vel.x += Math.sin(t * 0.31) * 0.05 * dt; vel.z += Math.cos(t * 0.27) * 0.05 * dt; // the current carries gently
      const room = dep - 0.62, cap = 2.7 + Math.max(0, room) * 1.5; if (room < 4 && vel.y > cap) vel.y -= (vel.y - cap) * k(5); // when rising too fast the water holds back, so the diver never shoots out of it
      if (room < 1.2 && this.dive <= 0) { const lim = Math.max(0, room) * 1.7; if (vel.y > lim) vel.y -= (vel.y - lim) * k(9 * ss(1.2, 0.5, room) * ss(2.2, 1, vel.y)); if (room < 0) vel.y += room * 7 * dt; if (this.pitch > 0) this.pitch -= this.pitch * k(1.5); } // swimming level just under the surface: the water holds the diver, there is no hard ceiling
      if (dep < 0.25) vel.y -= 9.8 * ss(0.25, -0.2, dep) * dt; // the part of the body above the water weighs as much as on land
      if (P.y < -79) vel.y += (-79 - P.y) * 5 * dt;
    }
    // ---- the edge of the sea: water flows back inward, stronger further out, and the diver turns with it
    const cx = ss(BOX.min[0] + 28, BOX.min[0] + 9, P.x) - ss(BOX.max[0] - 28, BOX.max[0] - 9, P.x), cz = ss(BOX.min[2] + 28, BOX.min[2] + 9, P.z) - ss(BOX.max[2] - 28, BOX.max[2] - 9, P.z); this.flow.set(cx, 0, cz); this.rim = Math.max(Math.abs(cx), Math.abs(cz));
    if (this.rim > 0.01) { for (const [ax2, c] of [['x', cx], ['z', cz]]) { const m = Math.abs(c), s = Math.sign(c); if (m < 0.01) continue; const out = -vel[ax2] * s, lim = 3.4 * (1 - 1.35 * m); if (out > lim) vel[ax2] += s * (out - lim) * k(1.7); }
      const l = Math.hypot(cx, cz), ox = -cx / l, oz = -cz / l, f = sy * ox + cy * oz; if (f > -0.25) { let tx = sy - ox * f, tz = cy - oz * f; if (Math.hypot(tx, tz) < 0.15) { tx = oz * (this.wy >= 0 ? 1 : -1); tz = -ox * (this.wy >= 0 ? 1 : -1); } tx -= ox * 0.45; tz -= oz * 0.45; this.yaw += wrap(Math.atan2(-tx, -tz) - this.yaw) * k((thrust > 0.05 ? 0.95 : 0.35) * this.rim); } }
    P.addScaledVector(vel, dt);
    // ---- rock and sand: water builds a cushion ahead, the closer the slower, and the nose steers itself along the wall. There is never a sudden stop
    ax.copy(this.axis); w.copy(vel); let hit = 0, hand = 0, low = 0, lean = 0, ry = 0, rp = 0; rt.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
    for (const [o, r, nose] of PTS) {
      b.copy(P).addScaledVector(ax, o); if (b.y > 0.4) continue; const d = sdf(b.x, b.y, b.z), c = r + 0.5 + this.speed * 0.66; if (d > c) continue; grad(b.x, b.y, b.z, g); n.set(...g); const room = d - r, vn = w.dot(n), lim = Math.max(0, room) * 1.6 + 0.02;
      if (-vn > lim) { w.addScaledVector(n, Math.min((-vn - lim) * k(12), Math.max(6, (0.7 * vn * vn) / Math.max(room, 0.08)) * dt)); if (room < 0.3 && -vn > hit) { hit = -vn; hn.copy(n); } }
      if (room < 0) { w.addScaledVector(n, Math.min(-room * 20, 3) * dt); P.addScaledVector(n, -room * k(4)); if (d < r * 0.45) P.addScaledVector(n, r * 0.45 - d); }
      if (o > 1) hand = ss(1.05, 0.2, room) * ss(-0.25, -0.65, ax.dot(n)); if (!nose && n.y > 0.5) low = Math.max(low, ss(1.0, 0.15, room)); lean += rt.dot(n) * ss(0.95, 0.1, room) * 0.16;
      const fn = this.fwd.dot(n); if (nose && fn < -0.04) { const e = ss(c, r + 0.1, d) * (thrust > 0.05 ? 2.2 : 0.66); b.copy(this.fwd).addScaledVector(n, -fn * 1.05); if (b.lengthSq() < 0.09) { b.y += n.y > -0.3 ? 0.35 : -0.35; b.addScaledVector(rt, this.wy > 0 ? -0.25 : 0.25); } b.normalize(); ry += wrap(Math.atan2(-b.x, -b.z) - this.yaw) * e; if (!surf) rp += (clamp(Math.asin(clamp(b.y, -1, 1)), -1.2, 1.2) - this.pitch) * e; }
    }
    // large corals: the water thickens around them and the diver glides past without ever stalling
    if (this.soft && !surf) for (const [o, r, nose] of PTS) { b.copy(P).addScaledVector(ax, o); const c = this.soft(b.x, b.y, b.z), R = r * 0.62; if (c.d > R + 0.75) continue; n.set(c.x, c.y, c.z); const room = c.d - R, vn = w.dot(n), lim = Math.max(0, room) * 2 + 0.06; if (-vn > lim) w.addScaledVector(n, Math.min((-vn - lim) * k(7), Math.max(6, (0.6 * vn * vn) / Math.max(room, 0.12)) * dt)); if (room < 0) { w.addScaledVector(n, Math.min(-room * 13, 2.4) * dt); P.addScaledVector(n, -room * k(2)); }
      if (nose) { const fn = this.fwd.dot(n); if (fn < -0.05) { const e = ss(R + 0.75, R, c.d) * (thrust > 0.05 ? 1.7 : 0.5); b.copy(this.fwd).addScaledVector(n, -fn); b.y += 0.12; b.normalize(); ry += wrap(Math.atan2(-b.x, -b.z) - this.yaw) * e; rp += (clamp(Math.asin(clamp(b.y, -1, 1)), -1.2, 1.2) - this.pitch) * e; } } }
    w.sub(vel).multiplyScalar(1 / dt); this.cf.lerp(w, k(20)); vel.addScaledVector(this.cf, dt); this.cy += (clamp(ry, -2, 2) - this.cy) * k(9); this.cp += (clamp(rp, -2, 2) - this.cp) * k(9); this.yaw += this.cy * dt; if (!surf) this.pitch += this.cp * dt;
    this.touch *= Math.exp(-dt * 3); this.push = Math.max(0, this.push - dt * 1.3);
    if (hit > 0.32 && this.touch < 0.12) { const p = Math.min(hit, 2.5); this.touch = Math.min(1, 0.35 + p * 0.4); if (hand > 0.35) { this.push = 1; vel.addScaledVector(hn, 0.25 + p * 0.3); } this.jpv += p * (hn.y > 0.5 ? 1.1 : -ax.dot(hn) * 1.6); this.jrv -= rt.dot(hn) * p * 1.5; this.say('hit', p); this.ev[this.ev.length - 1].n = [hn.x, hn.y, hn.z]; }
    // ---- pose: everything goes through a spring or lags one beat
    for (const j of ['jp', 'jr']) { this[j + 'v'] += (-34 * this[j] - 6.6 * this[j + 'v']) * dt; this[j] = clamp(this[j] + this[j + 'v'] * dt, -0.5, 0.5); }
    this.hand += (hand - this.hand) * k(hand > this.hand ? 5 : 2.4); this.low += (low - this.low) * k(2.5); this.lean += (clamp(lean, -0.35, 0.35) - this.lean) * k(2.5);
    const vt = surf ? lerp(1.26, 0.2, this.sw) - this.pitch : 0; this.vo += (vt - this.vo) * k(surf ? 2.3 : 3.1); this.vp = this.pitch + this.vo + this.jp;
    this.speed = surf ? Math.hypot(vel.x, vel.z) : vel.length(); this.idle = (I.thrust || 0) > 0.05 || Math.abs(I.turn || 0) > 0.05 || Math.abs(rise) > 0.05 || Math.abs(I.pitch || 0) > 0.05 ? 0 : this.idle + dt; this.tw += (clamp(wrap(this.yaw - yaw0) / Math.max(dt, 1e-3), -2.4, 2.4) - this.tw) * k(6);
    this.effort += (Math.max(thrust * (boost ? 1.55 : 0.92), Math.abs(rise) * 0.45, Math.abs(I.turn || 0) * 0.32, surf ? 0.3 : 0.13) - this.effort) * k(2.4); this.kick += dt * (1.9 + this.effort * 5.4); this.glide += ((thrust < 0.05 && this.speed > 0.7 ? 1 : 0) - this.glide) * k(1.6);
    this.roll += (clamp(this.tw * 0.55 * (0.35 + Math.min(1, this.speed / 2.5)), -0.75, 0.75) * (1 - this.float * 0.8) - this.roll) * k(3); this.calm += ((this.speed > 3.4 ? 0 : 1) - this.calm) * k(this.speed > 3.4 ? 2.2 : 0.7);
    this.torch += ((this.torchOn ? 1 : 0) - this.torch) * k(9); this.breathT += dt * (0.21 + Math.min(1.5, this.effort) * 0.06); this.breath = Math.sin(this.breathT * 6.2832);
    this.e.set(this.vp, this.yaw, this.roll + this.lean + this.jr); this.q.setFromEuler(this.e); this.up.set(0, 1, 0).applyQuaternion(this.q); this.axis.set(0, 0, -1).applyQuaternion(this.q);
  }
}
/** The sightseeing bot: follows the drawn route, lingers by animals, avoids rock, and comes up now and then to look at the sky. It is also the bot that tests the game. */
export class Tour {
  constructor(path) { this.path = path; this.u = 0; this.i = 0; this.t = 0; this.air = 0; this.airT = 45; this.I = { turn: 0, pitch: 0, thrust: 0, rise: 0, boost: false, brake: false }; }
  /** Start from the nearest point that can be reached in a straight line */
  near(p) { const L = this.path.map((s, i) => [Math.hypot(s[0] - p.x, s[1] - p.y, s[2] - p.z), i]).sort((x, y) => x[0] - y[0]); let pick = L[0][1]; for (const [d, i] of L.slice(0, 160)) { const s = this.path[i]; let ok = true; for (let k = 1; k < 14 && ok; k++) { const t = k / 14; if (sdf(p.x + (s[0] - p.x) * t, p.y + (s[1] - p.y) * t, p.z + (s[2] - p.z) * t) < 0.45) ok = false; } if (ok && d < 60) { pick = i; break; } } this.u = this.i = pick; this.t = 0; }
  /** Is the way overhead clear up to the surface */
  open(p) { for (let y = p.y + 0.8; y < -0.4; y += 0.8) for (const [x, z] of [[0, 0], [1, 0], [-1, 0], [0, 1.4], [0, -1.4]]) if (sdf(p.x + x, y, p.z + z) < 0.7) return false; return true; }
  step(dt, S, watch, title) {
    const m = this.path.length, I = this.I; I.rise = 0; I.boost = false; this.airT -= dt;
    if (S.surf && !this.air) { this.air = 2; this.t = 0; }
    if (this.air) { this.t += dt; const dy = wrap(Math.atan2(-AZ[0], -AZ[1]) + 0.18 * Math.sin(this.t * 0.2) - S.yaw);
      if (this.air === 1) { I.turn = 0; I.pitch = clamp((1.0 - S.pitch) * 1.4, -0.8, 0.8) || 1e-4; I.thrust = 0.72; I.rise = 0.2; if (S.surf) { this.air = 2; this.t = 0; } else if (this.t > 9) this.air = 3; }
      else if (this.air === 2) { I.pitch = 0; I.turn = this.t < 2 ? 0 : clamp(-dy * 0.8, -0.5, 0.5); I.thrust = this.t > 5 && this.t < 9 ? 0.55 : 0; if (this.t > 19) this.air = 3; }
      else { I.turn = I.pitch = 0; I.thrust = 0; I.rise = -1; if (!S.surf) { this.air = 0; this.airT = 110 + Math.random() * 70; this.near(S.pos); } }
      return I; }
    if (this.airT < 0 && !title && !watch && S.pos.y > -9.5 && this.open(S.pos)) { this.air = 1; this.t = 0; }
    const at = (u) => this.path[((Math.floor(u) % m) + m) % m]; let p = at(this.u), d = Math.hypot(p[0] - S.pos.x, p[1] - S.pos.y, p[2] - S.pos.z); this.t += dt; const ahead = watch ? 3.4 : 4.6;
    for (let k = 0; k < 12 && d < ahead; k++) { this.u = (this.u + 1) % m; this.t = 0; p = at(this.u); d = Math.hypot(p[0] - S.pos.x, p[1] - S.pos.y, p[2] - S.pos.z); } this.i = Math.floor(this.u); if (this.t > 25) this.near(S.pos);
    a.set(p[0], p[1], p[2]).sub(S.pos).normalize(); let slow = 1; if (watch && d < 9) { b.copy(watch).sub(S.pos); const w = b.length(); if (w > 1) { const k = 0.5 * (1 - ss(4, 9, d)); b.divideScalar(w); if (b.dot(a) > -0.35) a.lerp(b, k); slow = w < 6 ? 0.55 : 0.9; } } a.normalize();
    for (const [f, w] of [[1.6, 1.4], [3.4, 0.8]]) { b.copy(S.pos).addScaledVector(S.fwd, f); const q = sdf(b.x, b.y, b.z); if (q < 1.5) { grad(b.x, b.y, b.z, g, 0.4); b.set(...g); a.addScaledVector(b, w * clamp((1.5 - q) / 1.5, 0, 1.4)); } } a.normalize();
    const dy = wrap(Math.atan2(-a.x, -a.z) - S.yaw), dp = Math.asin(clamp(a.y, -1, 1)) - S.pitch; I.turn = clamp(-dy * 1.15, -0.9, 0.9); I.pitch = clamp(dp * 1.3, -0.8, 0.8) || 1e-4; I.thrust = slow * 0.68 * clamp(1.15 - Math.abs(dy) * 0.6, 0.3, 1); return I;
  }
}
