import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { makeSky } from './sky.js';
import { makePost } from './post.js';
import { U, makeWater } from './water.js';
import { makeShadows } from './shadows.js';
import { makeRays } from './rays.js';
import { makeSurface } from './surface.js';
import { makeDay } from './day.js';
import { loadWorld } from './world.js';
import { loadReef } from './reef.js';
import { makeFish, SPECIES, BALL, TORNADO } from './fish.js';
import { makeAnimals, makeJellies } from './animals.js';
import { makeDiver } from './diver.js';
import { makeFx } from './fx.js';
import { makeAbove } from './above.js';
import { makeAudio } from './audio.js';
import { makeHud, LOG } from './hud.js';
import { say, onLang, setLang } from './text.js';
import { makeInput } from './input.js';
import { makeCamera } from './camera.js';
import { Swimmer, Tour } from './swim.js';
import { PATH } from './tour.js';
import { bytes, net, TOTAL } from './net.js';
import { sdf, clamp, lerp, ss, zEdge, channelX, caveDist, ARCH, CAVE, SUN_W, BOAT, AZ } from './terrain.js';

const opt = new URLSearchParams(location.search), phone = opt.has('phone') || matchMedia('(pointer:coarse)').matches || Math.min(innerWidth, innerHeight) < 480;
const canvas = document.getElementById('c'), hud = makeHud(document.getElementById('ui')), load = Object.assign(document.createElement('div'), { className: 'load', innerHTML: `${say('loading')}<i></i>` }); document.body.append(load);
const prog = (v) => { load.querySelector('i').style.transform = `scaleX(${v})`; return new Promise((r) => setTimeout(r, 0)); }, die = (t) => { load.firstChild.textContent = t; throw new Error(t); };
let renderer; try { renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', stencil: false }); } catch { die(say('no_webgl')); }
renderer.outputColorSpace = THREE.LinearSRGBColorSpace; renderer.setPixelRatio(1); renderer.info.autoReset = false; renderer.extensions.get('EXT_color_buffer_float'); renderer.extensions.get('EXT_color_buffer_half_float'); renderer.extensions.get('OES_texture_float_linear');
const Qy = phone ? { ms: 2, fish: 0.62, sh: 1024, shR: 18, snow: 0.45, near: 3.6, mid: 15, far: 56, size: 80, seen: 105, rays: 0.42, jelly: 40, max: 1.5 } : { ms: 4, fish: 1, sh: 2048, shR: 30, snow: 1, near: 7, mid: 24, far: 78, size: 120, seen: 145, rays: 0.5, jelly: 64, max: 1.5 };

// load everything from the very start, while the machine builds the sky and the water
const files = Object.fromEntries(['./world/world.bin', './world/reef.bin', ...['corals', 'fish', 'whale', 'manta', 'turtle', 'shark', 'dolphin', 'ray', 'moray', 'diver', 'surface', 'isles'].map((n) => `./models/${n}.bin`), ...['whale_c', 'whale_n', 'turtle_c', 'turtle_n'].map((n) => `./models/${n}.jpg`)].map((f) => [f, bytes(f).catch(() => null)])); let sky01 = 0; net.on = () => prog(0.04 + sky01 * 0.12 + net.got / TOTAL * 0.46);
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(60, 1, 0.12, 6000); await prog(0.04);
const water = makeWater(renderer), sky = await makeSky(renderer, (v) => { sky01 = v; return prog(0.04 + v * 0.12 + Math.min(1, net.got / TOTAL) * 0.46); }, !phone), post = makePost(renderer), rays = makeRays(renderer), sh = makeShadows(renderer, scene, Qy.sh), surf = makeSurface(sky, phone), day = makeDay(sky, surf), sea = new THREE.Scene(); day.set(+(opt.get('time') || 0)); rays.quality = phone ? 0 : 1; rays.scale = Qy.rays;
const loader = new GLTFLoader(), glb = async (n) => files[`./models/${n}.bin`].then((b) => loader.parseAsync(b, '')).then((g) => g.scene).catch((e) => { console.warn(`missing model ${n}`); return null; }), skin = async (n, srgb) => { const b = await files[`./models/${n}.jpg`]; if (!b) return null; const im = await createImageBitmap(new Blob([b], { type: 'image/jpeg' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none', ...(phone && n[0] === 'w' ? { resizeWidth: 1024, resizeHeight: 1024, resizeQuality: 'high' } : {}) }).catch(() => null); if (!im) return null; const t = new THREE.Texture(im); Object.assign(t, { flipY: false, colorSpace: srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: phone ? 4 : 8, needsUpdate: true }); return t; }, json = (n) => fetch(new URL(`./models/${n}.json`, document.baseURI)).then((r) => r.json()).catch(() => null);
const [world, mCoral, mFish, mWhale, mManta, mTurtle, mShark, mDolphin, mRay, mMoray, mDiver, mTop, mIsle, wC, wN, tC, tN, jAnimals, jDiver, jTop] = await Promise.all([files['./world/world.bin'].then((b) => loadWorld(renderer, scene, b)), glb('corals'), glb('fish'), glb('whale'), glb('manta'), glb('turtle'), glb('shark'), glb('dolphin'), glb('ray'), glb('moray'), glb('diver'), glb('surface'), glb('isles'), skin('whale_c', 1), skin('whale_n'), skin('turtle_c', 1), skin('turtle_n'), json('animals'), json('diver'), json('surface')]).catch(() => die(say('no_sea'))); await prog(0.62);
scene.add(surf.mesh, surf.bg); U.uTime.value = 0; water.update(0);
const reef = await loadReef(renderer, scene, mCoral || new THREE.Group(), await files['./world/reef.bin']); Object.assign(reef.S, { near: Qy.near, mid: Qy.mid, far: Qy.far, shadow: Qy.shR, size: Qy.size, sh1: phone ? 36 : 130 }); reef.S.uCull.value = Qy.size; await prog(0.72);
const fish = makeFish(scene, mFish || new THREE.Group(), world, reef, Qy.fish), jelly = makeJellies(scene, Qy.jelly); fish.near = phone ? 0.72 : 1; await prog(0.8);
const geoOf = (g) => { let r = null; g?.traverse((o) => { if (o.isMesh && !r) r = o.geometry; }); return r; }, models = { whale: geoOf(mWhale), manta: geoOf(mManta), turtle: geoOf(mTurtle), shark: geoOf(mShark), dolphin: geoOf(mDolphin), ray: geoOf(mRay), moray: geoOf(mMoray) }, meta = {}, skins = {}, NEED = { whale: 13.5, manta: 2.4, turtle: 1.3, shark: 1.7 }; if (wC && wN && models.whale?.attributes.uv) skins.whale = { c: wC, n: wN }; if (tC && tN && models.turtle?.attributes.uv) skins.turtle = { c: tC, n: tN }; for (const k in models) { if (!models[k] && k in NEED) { const g = new THREE.SphereGeometry(0.5, 24, 12); g.scale(0.25, 0.2, 1); const n = g.attributes.position.count; g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 4).fill(0.4), 4)); g.setAttribute('_mat', new THREE.BufferAttribute(new Float32Array(n * 4), 4)); models[k] = g; } meta[k] = { length: { ...NEED, dolphin: 2, ray: 0.75, moray: 0.9 }[k], ...(jAnimals?.[k] || {}) }; }
const zoo = makeAnimals(scene, models, meta, skins, (x, y, z) => reef.touch(x, y, z), world.look, (...a) => reef.clear(...a)), fx = makeFx(scene, reef.stars, Qy.snow), diver = makeDiver(scene, mDiver, jDiver), audio = makeAudio(), top1 = makeAbove({ scene, sea, surf, water, day, uH: fx.uH, model: mTop, isles: mIsle, info: jTop }); await prog(0.86);

zoo.cam = cam; zoo.lvl = (x, z) => water.height(x, z, G.t);
// ---------- state ----------
const S = new Swimmer(), C = makeCamera(cam); C.lvl = (x, z) => water.height(x, z, G.t); S.soft = C.soft = (x, y, z) => reef.touch(x, y, z); const N = LOG.length, V3 = () => new THREE.Vector3(), a = V3(), b = V3(), c = V3();
const tour = new Tour(PATH), G = (window.G = { t: 0, state: 'title', auto: false, hold: false, R: S, S, C, cam, scene, renderer, post, rays, surf, sea, sky, day, water, world, reef, fish, zoo, jelly, fx, top: top1, diver, audio, hud, tour, U, THREE, sdf, got: {}, shots: [], fps: 0, tier: 0, scale: +(opt.get('scale') || Math.min(devicePixelRatio || 1, 1.25)), log: LOG });
try { G.got = JSON.parse(localStorage.getItem('xanhtham.log') || localStorage.getItem('xanhtham.so') || '{}'); } catch { /* the browser blocks saving; .so is the older name */ } const save = () => { try { localStorage.setItem('xanhtham.log', JSON.stringify(G.got)); } catch { /* full or blocked: never mind */ } }; const nGot = () => LOG.filter((id) => G.got[id]).length; hud.count(nGot(), N);
const ZONE = { reef: 'reef', cave: 'p-cave', blue: 'p-blue', deep: 'p-deep', top: 'p-top' }; /* the key of each place's name */ let zone = 'reef', exp = 1, fade = 0, quiet = 0, hints = [], wasAuto = false;
const moodOf = () => { const n = U.uNight.value, dusk = day.k.art > 0.4; return zone === 'top' ? (n > 0.5 ? 'night' : dusk ? 'dusk' : 'top') : zone === 'reef' && n > 0.5 ? 'night' : zone; };
const zoneOf = (p) => (S.surf ? 'top' : p.y < -46 ? 'deep' : p.x < -24 && caveDist(p.x, p.y, p.z) < 0.6 ? 'cave' : p.z < zEdge(p.x) - 3 ? 'blue' : 'reef');
const cine = () => G.auto || G.state === 'title' || S.idle > 26;

function title() { G.state = 'title'; const n = nGot(); hud.panel({ title: say('name'), text: n ? say('back', { n, all: N }) : say('intro'), btn: say('dive') }); }
const byTouch = () => input.dev === 'touch' || (phone && matchMedia('(pointer:coarse)').matches);
function start() { input.menu = false; audio.start(); if (S.pos.z < 24) { fade = 0; S.reset(); C.snap = true; tour.u = 0; } G.state = 'play'; G.auto = false; S.idle = 0; startT = G.t; hud.panel(null); hud.el.go.blur(); hints = byTouch() ? [['go_touch', 2.5], ['slowly', 16], ['touch_up', 34], ['touch_pause', 56]] : [[{ kb: 'go_kb', pad: 'go_pad', track: 'go_track' }[input.dev] || 'go_mouse', 2.5], ['slowly', 17], ['try_light', 38], ['try_eyes', 56], ['try_up', 76], ['try_watch', 100]]; hintT = 0; }
const rest = () => hud.panel({ title: say('paused'), text: say('waiting'), btn: say('resume') }); onLang(() => { hud.words(); if (G.state === 'title') title(); else if (G.state === 'pause') rest(); });
let hintT = 0; function pause(p) { if (p && G.state === 'play') { G.state = 'pause'; input.menu = true; input.cruise = false; audio.pause(true); rest(); } else if (!p && G.state === 'pause') { G.state = 'play'; input.menu = false; audio.pause(false); hud.panel(null); S.idle = 0; } }
function openLog(o = !hud.isLog()) { if (G.state !== 'play') return; if (o) hud.openLog(G.got, G.shots, () => openLog(false)); else { hud.closeLog(); S.idle = 0; } G.reading = o; }
const setAuto = (v) => { G.auto = v; hud.el.auto.classList.toggle('on', v); if (v) { tour.near(S.pos); hud.hint(say(byTouch() ? 'touch_touring' : 'touring'), 3.5); } S.idle = 0; };
function grab(id, x, y, w, tw = 420) { const cw = canvas.width, ch = canvas.height, k = Math.min(1, w), sw = Math.round(Math.min(cw, ch * 1.5) * k), shh = Math.round(sw / 1.5), sx = clamp(x * cw - sw / 2, 0, cw - sw), sy = clamp(y * ch - shh / 2, 0, ch - shh), q = document.createElement('canvas'); q.width = tw; q.height = Math.round(tw / 1.5); q.getContext('2d').drawImage(canvas, sx, sy, sw, shh, 0, 0, q.width, q.height); return q.toDataURL('image/jpeg', 0.78); }
let want = null, foundT = -9; function record(id, q) { if (G.got[id] || want || G.t - foundT < 3.4) return false; foundT = G.t; G.got[id] = { t: Date.now(), img: '' }; want = { id, q }; audio.found(); }
function photo() { if (G.state !== 'play' || G.reading) return; want2 = true; } let want2 = false;
function shoot() { const q = document.createElement('canvas'); q.width = Math.min(1600, canvas.width); q.height = Math.round((q.width * canvas.height) / canvas.width); q.getContext('2d').drawImage(canvas, 0, 0, q.width, q.height); const s = { url: q.toDataURL('image/jpeg', 0.9), what: subject() || ZONE[zone], depth: Math.max(0, Math.round(-S.pos.y)) }; G.shots.unshift(s); G.shots.length = Math.min(G.shots.length, 24); audio.shutter(); hud.shot(s); }

// ---------- watching animals: stay near one long enough and it goes into the log ----------
let topT = 0; const obs = { id: null, k: 0, p: V3(), t: 0, i: -1, r: 1 }, RANGE = { clown: 3.4, anthias: 5.5, fusilier: 8, butterfly: 4.6, bluetang: 5.4, banner: 5, idol: 5, parrot: 6, jack: 9.5, sardine: 10, turtle: 8, manta: 13, shark: 16, whale: 32, jelly: 9, snapper: 6, chromis: 4.6, sergeant: 4.8, barracuda: 11, batfish: 6, lionfish: 4.2, napoleon: 8, angel: 5, trigger: 5, boxfish: 3.6, dolphin: 14, ray: 6, moray: 4.6 }, best = {}; let cand = [];
const seen = (p, m = 0.82) => { b.copy(p).project(cam); return b.z < 1 && Math.abs(b.x) < m && Math.abs(b.y) < m; }, clear = (p) => { c.copy(p).sub(cam.position); const d = c.length(); c.divideScalar(d); for (let i = 1; i < 9; i++) { const s = (d * i) / 9; if (sdf(cam.position.x + c.x * s, cam.position.y + c.y * s, cam.position.z + c.z * s) < 0.05) return false; } return true; };
function scan() { cand = []; for (const k in best) best[k] = null; const P = fish.P; for (let i = 0; i < fish.N; i++) { const o = i * 3, dx = P[o] - S.pos.x, dy = P[o + 1] - S.pos.y, dz = P[o + 2] - S.pos.z, d = dx * dx + dy * dy + dz * dz, id = fish.order[fish.sid[i]], R = RANGE[id]; if (d < R * R && (!best[id] || d < best[id].d)) best[id] = { d, i }; } for (const id in best) if (best[id]) cand.push({ id, i: best[id].i, d: Math.sqrt(best[id].d) / RANGE[id] });
  for (const A of zoo.all) { const d = A.pos.distanceTo(S.pos) / RANGE[A.id]; if (d < 1) cand.push({ id: A.id, A, d }); } let j = null, jd = RANGE.jelly; for (const q of jelly.J) { const d = Math.hypot(q.x - S.pos.x, q.y - S.pos.y, q.z - S.pos.z); if (d < jd) { jd = d; j = q; } } if (j) cand.push({ id: 'jelly', J: j, d: jd / RANGE.jelly }); }
const posOf = (q, o) => (q.A ? o.copy(q.A.pos) : q.J ? o.set(q.J.x, q.J.y, q.J.z) : o.fromArray(fish.P, q.i * 3));
function subject() { let r = null, m = 1e9; for (const q of cand) { posOf(q, a); if (!seen(a, 0.9)) continue; const k = q.d + Math.hypot(b.x, b.y) * 0.5 - (q.A || q.J ? 0.5 : 0); if (k < m) { m = k; r = q.id; } } return r; }
function observe(dt) {
  obs.t -= dt; if (obs.t < 0) { obs.t = 0.15; scan(); if (obs.q) { const s = cand.find((q) => q.id === obs.id); if (s) { if (!s.A && !s.J && obs.q.i !== undefined) { a.fromArray(fish.P, obs.q.i * 3); if (a.distanceTo(S.pos) < RANGE[obs.id] * 1.15) s.i = obs.q.i; } obs.q = s; } else obs.q = null; }
    if (!obs.q) { let m = 9; for (const q of cand) { if (G.got[q.id]) continue; posOf(q, a); if (q.d < m && seen(a) && clear(a)) { m = q.d; obs.q = q; obs.id = q.id; } } } }
  const ok = obs.q && !G.got[obs.id] && S.speed < 3.6; if (obs.q) { posOf(obs.q, a); if (!seen(a, 0.95)) obs.q = null; else { obs.x = b.x * 0.5 + 0.5; obs.y = 0.5 - b.y * 0.5; } } obs.k = clamp(obs.k + (ok && obs.q ? dt / 2.3 : -dt * 1.6), 0, 1); if (obs.k <= 0 && !obs.q) obs.id = null;
  if (obs.k >= 1 && obs.id && obs.q) { if (record(obs.id, obs.q) !== false) obs.k = 0; else obs.k = 0.97; if (!obs.k) obs.q = null; } // something else was just logged: wait a moment, without losing the time already spent watching
  hud.ring(obs.x * innerWidth, obs.y * innerHeight, G.state === 'play' && obs.id && !G.got[obs.id] ? obs.k : 0);
  const p = S.pos, place = zone === 'cave' && caveDist(p.x, p.y, p.z) < -2.5 && p.x < -50 ? 'p-cave' : zone === 'blue' && p.z < zEdge(p.x) - 10 ? 'p-blue' : zone === 'deep' && p.y < -50 ? 'p-deep' : Math.hypot(p.x - ARCH.x, p.y - ARCH.y - 2, p.z - ARCH.z) < 6.5 ? 'p-arch' : null; if (place && !G.got[place]) record(place, null);
  topT = air > 0.6 ? topT + dt : 0; if (topT > 1.6 && !G.got['p-top']) record('p-top', null); if (topT > 2.5 && U.uNight.value > 0.8 && !G.got['p-star']) record('p-star', null); if (Math.hypot(p.x - BOAT.x, p.z - BOAT.z) < 9 && p.y > -5.4 && !G.got['p-boat']) record('p-boat', null);
}

// ---------- controls ----------
const I0 = { turn: 0, pitch: 0, thrust: 0, rise: 0, boost: false, brake: false };
const input = makeInput(canvas, (n, x, y) => {
  if (n === 'look') { if (cine() && G.state === 'play') { setAuto(false); } C.look(x, y); S.idle = 0; return; } if (n === 'zoom') { C.zoom = clamp(C.zoom * (1 + x * 0.09), 0.55, 1.9); return; }
  if (n === 'dev') { if (input.menu || x === 'touch') hud.dev(x); else if (!told[x]) { told[x] = 1; hud.dev(x); if (G.state === 'play' && G.t - startT > 4) { const k = { track: 'new_track', kb: 'new_kb', pad: 'go_pad' }[x]; if (k) hud.hint(say(k), 6); } } return; }
  if (n === 'cruise') { if (G.state === 'play' && x && !told.cruise) { told.cruise = 1; hud.hint(say('following'), 4); } return; }
  if (n === 'esc') { if (G.reading) openLog(false); else pause(G.state === 'play'); return; } if (n === 'mute') return mute(); if (n === 'log') return openLog(); if (n === 'ok' || n === 'space') { if (G.state === 'title') start(); else if (G.state === 'pause') pause(false); return; } if (G.state !== 'play' || G.reading) return;
  if (n === 'torch') { S.torchOn = !S.torchOn; audio.click(S.torchOn); hud.el.touch.children[0].classList.toggle('on', S.torchOn); } if (n === 'photo') photo(); if (n === 'auto') setAuto(!G.auto); if (n === 'view') setView(!C.first); if (n === 'time') setTime(); });
const told = {}; let startT = 0;
const setView = (v) => { C.first = v; C.ly = C.lp = 0; hud.view(v); try { localStorage.setItem('xanhtham.view', v ? '1' : ''); } catch { /* never mind */ } }, setTime = (u) => { if (u === undefined) day.next(); else day.go(u); hud.time(((Math.round(day.goal) % 3) + 3) % 3); };
const mute = () => { const m = audio.toggle(); hud.put(hud.el.mute, m ? 'unmute' : 'mute'); }; hud.el.go.onclick = () => (G.state === 'pause' ? pause(false) : start()); const E = hud.el; E.viewb.onclick = () => { setView(!C.first); E.viewb.blur(); }; E.timeb.onclick = () => { setTime(); E.timeb.blur(); }; E.menu.onclick = () => { pause(true); E.menu.blur(); }; for (const q of E.pickT.children) q.onclick = () => setTime(+q.dataset.u); for (const q of E.pickV.children) q.onclick = () => setView(q.dataset.u === '1'); for (const q of E.pickL.children) q.onclick = () => setLang(q.dataset.u); for (const box of [E.pickT, E.pickV, E.pickL, E.tabs]) box.addEventListener('click', (e) => { if (e.detail) document.activeElement.blur(); }); // after a click with the mouse, Enter starts the dive again for (const q of E.tabs.children) q.onclick = () => { input.dev = q.dataset.d; hud.dev(q.dataset.d); };
hud.time(Math.round(day.u) % 3); try { if (localStorage.getItem('xanhtham.view')) setView(true); } catch { /* never mind */ }
hud.el.mute.onclick = () => { mute(); hud.el.mute.blur(); }; hud.el.auto.onclick = () => { setAuto(!G.auto); hud.el.auto.blur(); }; hud.el.logb.onclick = () => { openLog(true); hud.el.logb.blur(); };
for (const q of hud.el.touch.children) { const k = q.dataset.t; q.onpointerdown = (e) => { e.preventDefault(); e.stopPropagation(); if (k === 'boost') { input.held.boost = true; q.classList.add('on'); } else if (k === 'photo') photo(); else { S.torchOn = !S.torchOn; audio.click(S.torchOn); q.classList.toggle('on', S.torchOn); } }; q.onpointerup = q.onpointercancel = q.onpointerleave = () => { if (k === 'boost') { input.held.boost = false; q.classList.remove('on'); } }; }
addEventListener('blur', () => pause(true)); document.addEventListener('visibilitychange', () => { if (document.hidden) pause(true); });
addEventListener('pointermove', () => { quiet = 0; });

// ---------- simulation ----------
const clearTo = (p) => { for (let i = 1; i < 8; i++) { const k = i / 8; if (sdf(lerp(S.pos.x, p.x, k), lerp(S.pos.y, p.y, k), lerp(S.pos.z, p.z, k)) < 0.05) return false; } return true; };
let fo = null, foT = 0; const watchP = V3(), seenT = {}; let watch = null, wt = 0;
const wl = (t) => { S.lvl = water.height(S.pos.x, S.pos.z, t); };
G.sim = (dt) => {
  G.t += dt; const t = G.t, play = G.state === 'play'; let I = I0; if (G.input) I = G.input; else if (play && !G.reading) { I = input.read(); const act = I.thrust || I.turn || I.rise || I.pitch; if (act && (G.auto || S.idle > 26)) setAuto(false); if (G.auto || S.idle > 26) I = null; } else if (!play) I = null;
  if (!I) { const id0 = S.idle; wt -= dt; if (wt < 0) { wt = 0.4; watch = null; let m = 1; for (const q of cand) { const u = (seenT[q.id] ??= { k: 0, t: -99 }); if (t - u.t > 45) u.k = 0; if ((!G.got[q.id] || q.A) && u.k < (q.A ? 14 : 7) && q.d < m) { m = q.d; watch = q; } } if (watch) { const u = seenT[watch.id]; u.k += 0.4; u.t = t; } } I = tour.step(dt, S, watch ? posOf(watch, watchP) : null, G.state === 'title'); if (G.state === 'title') { I.thrust *= 0.55; } wl(t); S.step(dt, I, t); S.idle = G.auto || !play ? 0 : id0 + dt; }
  else { S.lookP = I.ptr ? 0 : C.lp; C.steer(dt, S, I.thrust > 0.05 && !I.ptr); if (S.surf && I.rq) { I = { ...I, rise: I.rq, pitch: I.ptr || I.stick ? I.pitch : 0 }; } wl(t); S.step(dt, I, t); }
  // the camera keeps an eye on the nearest large animal, a few seconds for each and then no more
  foT -= dt; if (foT < 0) { foT = 0.3; const R = { whale: 36, manta: 14, shark: 16, turtle: 8.5, dolphin: 13, ray: 5.5 }; if (fo) { fo.fT = (fo.fT || 0) + 0.3; if (fo.pos.distanceTo(S.pos) > R[fo.id] * 1.25 || fo.fT > (fo.id === 'whale' ? 32 : 13)) { fo.fC = t + (fo.id === 'whale' ? 22 : 16); fo.fT = 0; fo = null; } } if (!fo) { let m = 1; for (const A of zoo.all) { const d = A.pos.distanceTo(S.pos) / R[A.id]; if (d < m && t > (A.fC || 0) && clearTo(A.pos)) { m = d; fo = A; } } if (fo) { const w = Math.atan2(-(fo.pos.x - S.pos.x), -(fo.pos.z - S.pos.z)) - (C.yaw + C.sy); C.fs = Math.sin(w) > 0 ? -1 : 1; } } }
  C.focus = fo ? fo.pos : null;
  if (G.auto && zone === 'cave') S.torchOn = false;
  { const M = input.M, on = play && C.first && !M.out && input.dev !== 'touch' && input.dev !== 'pad' && input.dev !== 'kb', kk = 1 - Math.exp(-dt * 2.6); C.px += ((on ? clamp(M.x / innerWidth * 2 - 1, -1, 1) : 0) - C.px) * kk; C.py += ((on ? clamp(1 - M.y / innerHeight * 2, -1, 1) : 0) - C.py) * kk; }
  diver.pose(S, dt, t); C.step(dt, S, G.state === 'title' ? 'title' : cine() ? 'cine' : 'play', t); zone = zoneOf(S.pos); const preds = zoo.L.shark.map((s) => ({ x: s.pos.x, y: s.pos.y, z: s.pos.z, w: 3.6 })); for (const s of zoo.L.dolphin) preds.push({ x: s.pos.x, y: s.pos.y, z: s.pos.z, w: 2.7 }); preds.push({ x: zoo.whale.pos.x, y: zoo.whale.pos.y, z: zoo.whale.pos.z, w: 9 });
  fish.step(dt, t, S, preds); zoo.step(dt, t, S); jelly.step(dt, t, S, cam); lights(); if (play || G.auto) observe(dt); else hud.ring(0, 0, 0);
  // bubbles, glowing trails
  if (S.rim > 0.01) { fx.drift.addScaledVector(S.flow, dt * 2.6); if (S.rim > 0.32 && play && !cine() && t - rimT > 70) { rimT = t; hud.hint(say('current'), 4.5); } } fx.step(dt, t); touchFx(dt, t); top1.step(dt, t, cam.position); if (S.speed > 3.6 && !S.surf && Math.random() < dt * 22) { diver.at(Math.random() < 0.5 ? 'finL' : 'finR', a); fx.bubble(a, b.copy(S.vel).multiplyScalar(0.2), 0.011, 1, 0.16); } const dark = zone === 'deep' ? 1 : S.surf ? 0 : Math.max(zone === 'cave' ? 0.55 : 0, U.uNight.value * 0.75); if (dark && Math.random() < dt * (3 + S.speed * 26) * dark) { for (const k of ['finL', 'finR', 'handL', 'handR']) if (Math.random() < 0.5) { diver.at(k, a); fx.spark(a, S.vel, 1, 0.22); } }
  diver.at('torch', U.uTorch.value); b.copy(S.fwd).multiplyScalar(9).add(S.pos); b.y -= 0.6; U.uTorchD.value.lerp(c.copy(b).sub(U.uTorch.value).normalize(), 1 - Math.exp(-dt * 9)).normalize(); U.uTorchI.value = S.torch; reef.uDiver.value.copy(S.pos); reef.uShy.value += ((S.speed < 0.6 ? 0.42 : 0.62 + S.speed * 0.42) - reef.uShy.value) * (1 - Math.exp(-dt * (S.speed < 0.6 ? 0.8 : 5)));
  const rich = zone === 'reef' ? 1 : zone === 'blue' ? 0.3 : 0.08; audio.update(dt, S, zone, zoo.whale.dist ?? 99, rich, () => { diver.at('mouth', a); if (a.y > S.lvl - 0.05) return; for (let i = 0; i < 5; i++) later.push([G.t + i * 0.16, 0.012 + Math.random() * 0.022]); }, air, moodOf(), U.uNight.value);
  while (later.length && later[0][0] <= t) { const [, s] = later.shift(); diver.at('mouth', a); fx.bubble(a, b.copy(S.vel).multiplyScalar(0.6), s, 4, 0.07); }
  // the eye gets used to the dark
  exp += (eye() * day.k.exp - exp) * (C.snap ? 1 : 1 - Math.exp(-dt * 0.8)); fade += (1 - fade) * (1 - Math.exp(-dt * 1.6));
  if (play && hints.length && !G.reading) { hintT += dt; if (hintT > hints[0][1]) hud.hint(say(hints.shift()[0]), 5); } quiet += dt; hud.frame({ depth: Math.max(0, -S.pos.y), zone: ZONE[zone], quiet: quiet > 4, cine: play && cine() && quiet > 2.5, stick: play && !cine() ? input.stick : null, aim: play && !G.reading && input.cruise && !input.M.out && !cine() ? [input.M.x, input.M.y] : null });
}; const later = []; let air = 0, rimT = -99, wakeT = 0, sandT = 0;
// touching water, touching rock, surfacing, diving: each brings a little foam, sand or sound
function touchFx(dt, t) {
  for (const e of S.ev.splice(0)) {
    if (e.k === 'out') { top1.wake(e.x, e.z, 1); for (let i = 0; i < 16; i++) later.push([t + i * 0.02, 0.01 + Math.random() * 0.02]); later.sort((x, y) => x[0] - y[0]); outT = 0.32; audio.surface(true, e.v); }
    if (e.k === 'in') { top1.wake(e.x, e.z, 0.8); inT = 0.75; audio.surface(false, 1); }
    if (e.k === 'hit') { a.copy(S.pos).addScaledVector(S.axis, 0.8); if (e.n && e.n[1] > 0.5) fx.puff(a.set(e.x, e.y - 0.35, e.z), S.vel, 0.5, 5); audio.bump(Math.min(1, e.v * 0.5)); } }
  for (const e of zoo.ev.splice(0)) { const d = Math.hypot(e.x - cam.position.x, (e.y ?? 0) - cam.position.y, e.z - cam.position.z);
    if (e.k === 'splash') { top1.spray(e.x, e.y + 0.05, e.z, Math.round(70 * e.v), 2.7 * e.v + 0.6, 0.45); top1.wake(e.x, e.z, 0.7 + 0.7 * e.v); top1.burst(e.x, e.y - 0.02, e.z, e.v > 0.8 ? 'in' : 'out', e.v > 0.8 ? 1 : 0.8, e.dx, e.dz); if (d < 26) { b.set(0, -0.8, 0); for (let i = 0; i < 12 * e.v; i++) fx.bubble(a.set(e.x, e.y - 0.3, e.z), b, 0.022, 1, 0.7); } audio.splash(e.v * Math.exp(-d / 26)); }
    if (e.k === 'blow') { top1.spray(e.x, e.y + 0.1, e.z, 16, 1.7, 0.08); top1.wake(e.x, e.z, 0.45); top1.burst(e.x, e.y, e.z, 'blow', 1, e.dx, e.dz); audio.blow(Math.exp(-d / 18) * (air > 0.4 ? 1 : 0.35)); }
    if (e.k === 'sand' && e.d < 14) fx.puff(a.set(e.x, e.y + 0.06, e.z), b.copy(e.v).multiplyScalar(1.4), 0.34, 7);
    if (e.k === 'drip') top1.burst(e.x, e.y, e.z, 'drip', e.vy, e.dx, e.dz);
    if (e.k === 'call') audio.dolphin(1); }
  callT -= dt; if (callT < 0) { callT = 4 + Math.random() * 7; const n = 1 - (zoo.pod.dist ?? 99) / 45; if (n > 0.05 && air < 0.5) audio.dolphin(n); }
  if (outT > 0 && (outT -= dt) <= 0) { diver.at('mouth', a); top1.spray(a.x, S.lvl + 0.05, a.z, 46, 1.5, 0.32); top1.burst(a.x, S.lvl, a.z, 'in', 0.34); top1.wake(a.x, a.z, 0.9); }
  if (inT > 0 && (inT -= dt) <= 0) { diver.at('finL', a); top1.spray(a.x, S.lvl + 0.05, a.z, 60, 1.9, 0.35); top1.burst(a.x, S.lvl, a.z, 'in', 0.5); top1.wake(a.x, a.z, 1.1); for (let i = 0; i < 22; i++) { b.set(0, -0.6, 0); fx.bubble(a.set(a.x, S.lvl - 0.25, a.z), b, 0.02, 1, 0.5); } }
  if (S.surf) { wakeT -= dt; if (wakeT < 0) { const m = S.sw * Math.min(1, S.speed / 1.2); wakeT = lerp(0.95, 0.24, m); a.copy(S.pos).addScaledVector(S.axis, m > 0.4 ? -1.0 : 0.3); top1.wake(a.x, a.z, lerp(0.22, 0.5 + S.speed * 0.1, m)); if (m > 0.5) { diver.at(Math.random() < 0.5 ? 'finL' : 'finR', a); if (a.y > S.lvl - 0.22) top1.spray(a.x, S.lvl + 0.03, a.z, 5, 0.9 + S.speed * 0.2, 0.12); } } }
  // fins passing close to the sand stir it up
  sandT -= dt; if (S.low > 0.35 && S.speed > 0.8 && sandT < 0) { sandT = 0.16; diver.at(Math.random() < 0.5 ? 'finL' : 'finR', a); const d = sdf(a.x, a.y, a.z, sO); if (d < 0.75 && sO.sand > 0.5) fx.puff(a.set(a.x, a.y - d + 0.1, a.z), S.vel, 0.28 + Math.random() * 0.2, 1); }
}
const sO = { sand: 0 }; let outT = 0, inT = 0, callT = 3; const GLOWS = [[CAVE.c[0] + (SUN_W[0] * (CAVE.floor + 0.5 - CAVE.c[1])) / SUN_W[1], CAVE.floor + 4.2, CAVE.c[2] + (SUN_W[2] * (CAVE.floor + 0.5 - CAVE.c[1])) / SUN_W[1], 11, 0.34, 0.66, 0.67], [-60, -24.5, -66, 9, 0.07, 0.36, 0.72], [-38, -13.5, -17, 7, 0.2, 0.56, 0.66], [CAVE.c[0] + 5, -13.5, CAVE.c[2] - 8, 7, 0.16, 0.42, 0.5]];
function caveLight() { if (caveDist(cam.position.x, cam.position.y, cam.position.z) > 6) return; GLOWS.forEach((h, i) => { const nt = U.uNight.value, f = (i === 0 ? 0.9 + 0.12 * Math.sin(G.t * 0.9) + 0.06 * Math.sin(G.t * 2.3) : 1) * lerp(1, 0.17, nt), cr = lerp(1, 0.75, nt), cb = lerp(1, 1.7, nt); U.uGlow.value[i].set(h[0], h[1], h[2], h[3]); U.uGlowC.value[i].set(h[4] * f * cr, h[5] * f, h[6] * f * cb); }); U.uGlowN.value = GLOWS.length; }
const lights = () => { caveLight(); top1.glow(cam.position); };
const inHole = () => ss(3, -3, caveDist(cam.position.x, cam.position.y, cam.position.z));

// ---------- drawing ----------
const vp = new THREE.Matrix4(), prev = new THREE.Matrix4(), inv = new THREE.Matrix4(), foc = V3(); let first = true, under = true;
function frame(dt, still) {
  const w = Math.max(2, Math.round(innerWidth * G.scale)), h = Math.max(2, Math.round(innerHeight * G.scale)); if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false); post.resize(w, h, Qy.ms); cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); cam.updateMatrixWorld(); renderer.info.reset(); fx.uH.value = (h / 2) * cam.projectionMatrix.elements[5];
  water.update(G.t); const lv = water.height(cam.position.x, cam.position.z), dh = cam.position.y - lv, R0 = U.uLens.value, mode = dh < -R0 - 0.16 ? -1 : dh > R0 + 0.16 ? 1 : 0; U.uMode.value = mode; U.uLens.value = lerp(0.36, 0.2, C.eye); diver.first(C.eye); reef.uClose.value = lerp(0.9, 0.34, C.eye) * U.uClear.value; day.step(dt, dh > -9); const wt2 = post.fin.uniforms; if (dh > 0.02 && under && !still && !first) { wt2.uWet.value = 1; wt2.uSheet.value = 1; } under = dh < 0.02; wt2.uSheet.value *= Math.exp(-dt * 2.6); wt2.uWet.value = Math.max(0, wt2.uWet.value - dt * (under ? 2 : 0.27)); air = ss(-0.12, 0.2, dh); const so = surf.own; so.uAmp.value = ss(-8, -3.4, dh); so.uNear.value = Math.max(0.9, Math.abs(dh) * 1.1); surf.dome.uPix.value = (cam.fov * Math.PI) / 180 / h;
  cam.getWorldDirection(foc); so.uFwdV.value.copy(foc); foc.multiplyScalar(Qy.shR * 0.55).add(cam.position); foc.y = clamp(foc.y, cam.position.y - 12, 1); reef.S.far = mode >= 0 ? Math.min(Qy.far, 34) : Qy.far; world.cull(cam.position, Qy.seen); reef.cull(cam, foc); zoo.cull(cam, foc, Qy.shR); fish.draw(cam); sh.near(foc, Qy.shR + 2); const two = mode >= 0; top1.show(two); if ((surf.mesh.parent === sea) !== two) (two ? sea : scene).add(surf.mesh);
  renderer.setClearColor(0, 0); renderer.setRenderTarget(post.target); renderer.autoClear = false; renderer.clear(); renderer.render(scene, cam);
  if (two) { so.tCol.value = post.target.texture; so.tDep.value = post.target.depthTexture; so.uRes.value.set(w, h); so.uVP.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); renderer.setRenderTarget(post.target); renderer.render(sea, cam); }
  vp.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); inv.copy(vp).invert(); const u = post.fin.uniforms; u.uInv.value.copy(inv); u.uPrev.value.copy(first ? vp : prev); prev.copy(vp); first = false; u.uT.value = G.t % 100; u.uBlur.value = still ? 0 : clamp(0.3 / 60 / Math.max(dt, 1e-3), 0, 0.6); u.uExp.value = exp * (G.exp || 1); u.uFade.value = fade; u.uVig.value = mode > 0 ? 0.34 : 0.5;
  u.uCam.value.copy(cam.position); rays.own.uAmt.value = 1 + 1.3 * inHole(); rays.own.uBeam.value = lerp(1, 0.2, C.eye); /* looking along the torch beam, little light scatters back to the eye; left as it was it became a milky white spot */ rays.render(w, h, post.target.depthTexture, inv, cam.position, cam.projectionMatrix.elements[5]); post.render(rays.texture);
}
const SPOT = { 'p-arch': [-5.3, -7.2, -7.5, 0, 0.02, 64], 'p-cave': [-60, -21.4, -49, 2.55, 0.09, 66], 'p-blue': [4, -12, -66, 0.1, -0.08, 62], 'p-deep': [-14, -62.5, -117, -0.35, -0.1, 60],
  'p-top': () => [S.pos.x, water.height(S.pos.x, S.pos.z, G.t) + 0.55, S.pos.z, Math.atan2(-AZ[0], -AZ[1]) + 0.42, 0.17, 62], 'p-star': () => [S.pos.x, water.height(S.pos.x, S.pos.z, G.t) + 0.6, S.pos.z, 2.31, 0.5, 66], 'p-boat': () => [BOAT.x - 12.5, water.height(BOAT.x - 12.5, BOAT.z - 9, G.t) + 0.9, BOAT.z - 9, Math.atan2(-12.5, -9) , 0.05, 52] }, BIG = { whale: 8.6, manta: 3.2, turtle: 1.35, shark: 1.7, jelly: 1.6, clown: 0.24, anthias: 0.34, fusilier: 0.75, jack: 1.7, sardine: 1.5, butterfly: 0.24, bluetang: 0.36, idol: 0.3, banner: 0.3, parrot: 0.62, snapper: 1.1, chromis: 0.3, sergeant: 0.34, barracuda: 1.9, batfish: 0.7, lionfish: 0.44, napoleon: 1.45, angel: 0.42, trigger: 0.44, boxfish: 0.22, dolphin: 2.1, ray: 0.8, moray: 0.8 }, keep = { p: V3(), q: new THREE.Quaternion(), f: 60, pv: new THREE.Matrix4(), t: V3(), s: V3() };
function portrait(id, q) { // three-quarter view, on the side where the camera already is, moving back until no rock is in the way
  keep.p.copy(cam.position); keep.q.copy(cam.quaternion); keep.f = cam.fov; keep.pv.copy(prev); const sp = typeof SPOT[id] === 'function' ? SPOT[id]() : SPOT[id]; if (sp) { cam.position.set(sp[0], sp[1], sp[2]); cam.up.set(0, 1, 0); cam.rotation.set(sp[4], sp[3], 0, 'YXZ'); cam.fov = sp[5]; return snap(id); } posOf(q, keep.t); const L = id === 'jelly' ? 1.3 + q.J.s * 3.2 : BIG[id] || 0.4, f = a; if (q.A) f.copy(q.A.fwd); else if (q.J) f.set(0.6, 0, 0.8); else f.fromArray(fish.Fw, q.i * 3); if (q.J) keep.t.y -= q.J.s * 0.7; b.set(f.z, 0, -f.x).normalize(); c.copy(keep.p).sub(keep.t); if (b.dot(c) < 0) b.negate();
  let ok = false; for (const [fw, up, k] of [[0.55, 0.12, 1.5], [0.2, 0.3, 1.5], [0.9, 0.35, 1.6], [-0.2, 0.5, 1.6], [0.4, 0.9, 1.7], [0.3, 1.8, 1.6], [0, 3, 1.5], [0.55, 0.12, 1.05]]) { keep.s.copy(b).addScaledVector(f, fw).setY(up).normalize().multiplyScalar(Math.max(0.34, L * k)).add(keep.t); keep.s.y = Math.min(keep.s.y, -0.5); let m = sdf(keep.s.x, keep.s.y, keep.s.z) - 0.22; for (let i = 1; i < 6; i++) m = Math.min(m, sdf(lerp(keep.s.x, keep.t.x, i / 6.5), lerp(keep.s.y, keep.t.y, i / 6.5), lerp(keep.s.z, keep.t.z, i / 6.5)) - (L < 0.4 ? 0.06 : 0.2)); if (m > 0) { ok = true; break; } }
  if (!ok) return null; cam.position.copy(keep.s); cam.up.set(0, 1, 0); cam.lookAt(keep.t); cam.fov = 40; return snap(id);
}
function snap(id) { const e0 = exp, sp = SPOT[id]; if (sp && typeof sp !== 'function') { fish.step(0, G.t, S, []); jelly.step(0, G.t, S, cam); } exp = eye() * day.k.exp; first = true; lights(); diver.root.visible = !sp && keep.s.distanceTo(S.pos) > 1.6; U.uClear.value = sp ? 1 : clamp(keep.s.distanceTo(keep.t) * 0.67, 0.15, 1); frame(1 / 60, true); U.uClear.value = 1; diver.root.visible = true; const im = grab(id, 0.5, 0.5, 1); exp = e0; cam.position.copy(keep.p); cam.quaternion.copy(keep.q); cam.fov = keep.f; prev.copy(keep.pv); first = false; return im;
}
G.render = (dt) => {
  if (want && G.state === 'play') { const { id, q } = want; want = null; let im = portrait(id, q); frame(dt, !im); G.got[id].img = im || grab(id, 0.5, 0.5, 1); hud.found(id, nGot(), N); save(); } else frame(dt, want2); if (want2) { want2 = false; shoot(); }
};
const eye = () => { const v = world.sky(cam.position.x, cam.position.y, cam.position.z), d = -cam.position.y; return 1 + 0.95 * (1 - ss(0.05, 0.6, v)) * (1 - ss(40, 50, d)) + 0.45 * ss(20, 42, d) + 0.75 * ss(44, 58, d); };
G.view = (x, y, z, yaw, pitch, fov = 60) => { cam.position.set(x, y, z); cam.up.set(0, 1, 0); cam.rotation.set((pitch * Math.PI) / 180, (yaw * Math.PI) / 180, 0, 'YXZ'); cam.fov = fov; first = true; fade = 1; exp = eye() * day.k.exp; lights(); };
G.settle = (s, dt = 1 / 30) => { for (let i = 0; i < s / dt; i++) { fish.step(dt, (G.t += dt), S, []); zoo.step(dt, G.t, S); jelly.step(dt, G.t, S, cam); } };
G.advance = (s, dt = 1 / 60) => { G.hold = true; const n = Math.round(s / dt); for (let i = 0; i < n; i++) G.sim(dt); G.render(dt); }; G.start = start; G.zone = () => zone; G.photo = photo; G.setAuto = setAuto; G.setView = setView; G.setTime = setTime; G.openLog = openLog; G.pause = pause; G.nGot = nGot; G.obs = obs; G.cand = () => cand;

// ---------- opening the game ----------
reef.everything(); renderer.info.reset(); sh.world((o) => o.userData.terrain || o.userData.w); reef.done(); G.setup = () => { world.group.children.forEach((m) => (m.visible = true)); reef.everything(); sh.world((o) => o.userData.terrain || o.userData.w); reef.done(); };
S.reset(); C.snap = true; title(); G.sim(1 / 60); C.snap = true; for (let i = 0; i < 90; i++) { fish.step(1 / 30, G.t, S, []); } G.sim(1 / 60); reef.cull(cam, cam.position); await prog(0.92); for (const A of zoo.all) A.mesh.material = A.m1; const c1 = renderer.compileAsync(scene, cam).catch(() => {}); for (const A of zoo.all) A.mesh.material = A.m0; await renderer.compileAsync(scene, cam).catch(() => {}); await c1; await renderer.compileAsync(sea, cam).catch(() => {});
zoo.cull.off = true; for (const [i, v] of [[-5.3, -7.2, -7.5, 0, 0], [4, -5.6, 26, 60, -20], [-60, -21.4, -49, 146, 5], [8, -26, -78, 0, 40], [20, -20, -84, -60, 0], [-14, -62.5, -117, -20, -6], [4, 0.05, 30, 40, 4], [4, 1.2, 30, -29, 8]].entries()) { zoo.cull.off = i % 2 ? 2 : true; if (i === 6) for (const k of ['in', 'out', 'blow', 'drip']) { top1.burst(1, 0.3, 26, k); top1.step(0.02, G.t, cam.position); } // the last two views: half in half out, and above the surface, so that really surfacing does not stall
  const o = zoo.all.map((A) => A.mesh.matrixWorld.clone()); G.view(...v); S.torch = i === 5 ? 1 : 0; U.uTorchI.value = S.torch; cam.updateMatrixWorld(); zoo.all.forEach((A, k) => { A.mesh.matrix.setPosition(b.set((k % 4) * 4 - 6, (k >> 2) * 3 - 3, -22).applyMatrix4(cam.matrixWorld)); A.mesh.matrixWorld.copy(A.mesh.matrix); }); G.render(1 / 60); zoo.all.forEach((A, k) => { A.mesh.matrix.copy(o[k]); A.mesh.matrixWorld.copy(o[k]); }); await prog(0.93 + i * 0.008); }
zoo.cull.off = false; S.torch = 0; U.uTorchI.value = 0; first = true; fade = 0; exp = 1; C.snap = true; G.sim(1 / 60); G.render(1 / 60); G.render(1 / 60); await prog(1); G.ready = true; load.classList.add('done'); setTimeout(() => load.remove(), 1600);
let last = performance.now(), acc = 0, cnt = 0, good = 0, warm = 60;
function loop(now) {
  requestAnimationFrame(loop); const gap = (now - last) / 1000; last = now; if (G.hold) return; const dt = clamp(gap, 1e-3, 1 / 20); if (G.state === 'pause') { if (input.read) input.read(); return; } if (G.state === 'title') input.read(); G.sim(dt); G.render(dt);
  if (gap > 0.5 || warm-- > 0) { acc = cnt = 0; return; } acc += gap; if (++cnt && acc > 0.8) { G.fps = cnt / acc; if (!opt.has('scale')) pace((acc / cnt) * 1000, now / 1000); acc = cnt = 0; }
}
// keeps itself at 60 frames: when slow it lowers the sharpness, then the distant coral; a level that has just failed is not tried again for a long time
G.pace = (ms, now) => { pace(ms, now); return [+G.scale.toFixed(2), G.tier]; };
const top = () => Math.min(devicePixelRatio || 1, Qy.max); let lim = 17.9, bar = 9, barT = 0, hold = 15, tried = null;
const level = (s, k) => { G.scale = clamp(s, 0.55, top()); G.tier = Math.min(k, 4); reef.S.size = Qy.size * 0.8 ** G.tier; reef.S.near = Qy.near * 0.7 ** G.tier; reef.S.uCull.value = reef.S.size; fish.near = (phone ? 0.72 : 1) * 0.86 ** G.tier; rays.quality = phone || G.tier > 0 ? 0 : 1; };
const low = phone ? 1 : 0.8; // while it is sharper than this, the coral is left alone
function pace(ms, now) {
  if (ms < Math.max(17.2, lim * 0.8)) lim = 17.9; if (ms > lim) {
    good = 0; if (!tried) { tried = { a: ms, b: ms, s: G.scale, k: G.tier, n: 0 }; hold = Math.min(hold * 1.5, 90); } tried.a = Math.min(tried.a, ms); tried.b = Math.max(tried.b, ms); bar = G.scale; barT = now;
    if (++tried.n > 5 && tried.a > tried.b * 0.95) { lim = ms * 1.06; level(tried.s, tried.k); tried = null; return; } // lowering it does not help at all: the screen itself runs no faster (an iPhone saving battery, for example)
    const s = G.scale * (ms > 23 ? 0.84 : 0.92); level(s, G.tier + (tried.n > 2 && s < low ? 1 : 0));
  } else {
    tried = null; if (ms >= Math.max(17, lim * 0.95) || (G.scale >= top() && !G.tier) || ++good <= 4) return; const late = now - barT > hold, s = Math.min(top(), G.scale * (late ? 1.1 : 1.06));
    if (late && G.tier) { level(G.scale, G.tier - 1); good = 0; } else if (s > G.scale && (late || s < bar * 0.985)) { level(s, G.tier); good = 0; } // after a long easy stretch bring the coral back first, then the sharpness
  }
}
requestAnimationFrame((n) => { last = n; loop(n); });
