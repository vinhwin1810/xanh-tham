"""Blue-spotted ray (Taeniura lymma), 0.75 m long with its tail (ray.glb). The shape of the disc, spots, eyes and tail come from real photographs.
The back is a constrained 2D triangulation (CDT): each blue spot is a polygon inside the skin mesh (edge vertices split by colour),
so spot edges are sharp without any patches, and however much it bends there are no gaps and no flicker.
_MAT.z = distance to the edge of the disc 0..1, signed by side (0 on the centre line), _MAT.w = tail (0 at the base to 1 at the end)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
from mathutils.geometry import delaunay_2d_cdt
reset(); rng = np.random.default_rng(23); CD = .176                                         # CD = centre of the disc, d measured from the nose back; flat coordinates (x, d)

# ===== SHAPE OF THE DISC =====
OUTL = np.array([(0, 0), (.024, .0025), (.050, .0125), (.078, .031), (.104, .058), (.127, .093), (.1425, .133), (.1490, .174), (.1460, .214), (.1335, .252), (.1120, .285), (.0840, .3085), (.0560, .3200), (.0340, .3190), (.0200, .3090), (.0, .3010)])
_t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(OUTL, axis=0), axis=1))]; _t /= _t[-1]; ox, od = mono(_t, OUTL[:, 0]), spline(np.r_[-_t[3:0:-1], _t], np.r_[OUTL[3:0:-1, 1], OUTL[:, 1]])
g_ = np.linspace(0, 1, 600); half = np.stack([ox(g_), od(g_)], -1); half[0] = half[-1] * 0; half[-1, 0] = 0; loop = np.concatenate([half, half[-2:0:-1] * [-1, 1]]); NR = 100; RIM = by_arc(np.concatenate([loop, loop[:1]]), np.arange(NR) / NR)
_an = np.arctan2(loop[:, 0], CD - loop[:, 1]); _k = np.argsort(_an); _an, _rr = _an[_k], np.hypot(loop[:, 0], CD - loop[:, 1])[_k]                                       # angle 0 = towards the nose
def polar(p): p = np.asarray(p, float); an = np.arctan2(p[..., 0], CD - p[..., 1]); return np.hypot(p[..., 0], CD - p[..., 1]) / np.interp(an, _an, _rr, period=2 * np.pi), an
EX, EDD, SPX, SPD = .0325, .0935, .0412, .1205                                            # eyes, spiracles
dome = lambda x, d, cx, cd, a, b: np.exp(-(((np.abs(x) - cx) / a) ** 2 + ((d - cd) / b) ** 2))
def wave(an, r): return (.0042 * np.sin(np.abs(an) * 5.0 + .6) + .0020 * np.sin(np.abs(an) * 11 + 2)) * np.sin(np.clip(np.abs(an), 0, np.pi)) ** .5 * np.clip(r, 0, 1) ** 5
def top(p):
    x, d = np.asarray(p, float).T; r, an = polar(np.stack([x, d], -1)); r = np.clip(r, 0, 1); b = np.hypot(x / .082, (d - .170) / np.where(d < .17, .150, .175)); y = .0010 + .0115 * (1 - r ** 2.3) + .0215 * bump(b) ** .8 + wave(an, r)
    y = y + .0030 * np.exp(-(x / .010) ** 2) * smooth(.12, .16, d) * smooth(.31, .26, d)                                                                                            # the ridge of the spine
    m = np.exp(-(((np.abs(x) - EX) / .0135) ** 2 + ((d - EDD) / .0175) ** 2) ** 1.5); y = y + .0165 * m - .0025 * dome(x, d, 0, EDD + .004, .014, .020)                                                                  # the bumps of the eyes, the hollow between them
    q = np.hypot((np.abs(x) - SPX) / .0072, (d - SPD) / .0105); return y + .0026 * np.exp(-((q - 1.2) / .40) ** 2)                                                                  # a raised rim around the spiracles
def bot(p): p = np.asarray(p, float); r, an = polar(p); r = np.clip(r, 0, 1); return -.0010 - .0085 * (1 - r ** 3) + wave(an, r)
def nrm_(f, p, s): p = np.asarray(p, float); e = 6e-4; gx, gd = (f(p + [e, 0]) - f(p - [e, 0])) / (2 * e), (f(p + [0, e]) - f(p - [0, e])) / (2 * e); return unit(np.stack([-gx, np.ones(len(p)), gd], -1)) * s                                # z = -d, so the sign of d flips

# ===== SCATTERING SPOTS: large and sparse in the middle, small and dense at the edge =====
def ell(c, a, b, rot, n, ph=0., wob=0.): t = np.arange(n) / n * 2 * np.pi + ph; r = 1 + wob * np.sin(2 * t + rng.random() * 6.3) + wob * .7 * np.sin(3 * t + rng.random() * 6.3); q = np.stack([a * np.cos(t), b * np.sin(t)], -1) * r[:, None]; ca, sa = math.cos(rot), math.sin(rot); return q @ np.array([[ca, sa], [-sa, ca]]) + c
spots, cen_ = [], []; ban = [((s * EX, EDD), .0195, .024) for s in (1, -1)] + [((s * SPX, SPD), .0125, .0165) for s in (1, -1)]
for _ in range(26000):
    p = np.array([rng.uniform(-.15, .15), rng.uniform(0, .325)]); r, an = polar(p)
    if r > .925: continue
    u = float(smooth(.35, .92, r)); f = float(smooth(.10, .05, p[1])); a = lerp(.0062, .0024, max(u, .8 * f)) * rng.uniform(.72, 1.22); gap = lerp(.0118, .0088, max(u, f)); b = a / rng.uniform(1.0, 1.45)
    if any(((p - c) / [q, w]) @ ((p - c) / [q, w]) < (1 + a / q) ** 2 for c, q, w in ban) or any(np.hypot(*(p - c)) < a + a2 + gap for c, a2 in cen_): continue
    if abs(p[0]) < .012 and p[1] > .27: continue
    cen_.append((p, a)); spots.append(ell(p, a, b, math.pi / 2 - an * .55 + rng.normal(0, .45), 11 if a > .0052 else 9 if a > .0040 else 7 if a > .0029 else 6, rng.random() * 6, .05))
    if len(spots) >= 172: break
nS = len(spots); spir = [ell(np.array([s * SPX, SPD]), .0092, .0062, math.pi / 2 - s * .35, 14) for s in (1, -1)]; print('spots', nS)
# ===== MESH OF THE BACK =====
pts, faces = [np.array(p) for p in RIM], [list(range(NR))]
def poly(P): i = len(pts); pts.extend(P); faces.append(list(range(i, i + len(P))))
inn = lambda k: CD_c + (RIM - CD_c) * k; CD_c = np.array([0, CD]); poly(inn(.983)); poly(inn(.958))
for s in spots: poly(s)
for s in spir: poly(s)
free = []
for s in (1, -1):
    for q, n in ((.34, 5), (.68, 10), (.98, 14), (1.30, 15)): free += list(ell(np.array([s * EX, EDD]), .0175 * q, .0135 * q, math.pi / 2, n, q * 3))
    free += [np.array([s * SPX, SPD])] + list(ell(np.array([s * SPX, SPD]), .0054, .0034, math.pi / 2 - s * .35, 8)) + list(ell(np.array([s * SPX, SPD]), .0122, .0088, math.pi / 2 - s * .35, 14, .22))
def in_sp(p, k): s = 1 if p[0] > 0 else -1; q = np.array(p) - [s * SPX, SPD]; a_ = math.pi / 2 - s * .35; u, w = q @ [math.cos(a_), math.sin(a_)], q @ [-math.sin(a_), math.cos(a_)]; return math.hypot(u / .0122, w / .0088) < k
def in_ey(p, k): s = 1 if p[0] > 0 else -1; return math.hypot((p[1] - EDD) / .0175, (p[0] - s * EX) / .0135) < k
nE = 2 * (5 + 10 + 14 + 15); fr_ = []
for i, p in enumerate(free):                                                               # on each side the first half is the eye ring, the second half the spiracle ring
    j = i % (len(free) // 2); eye_ = j < nE // 2
    if eye_ and in_sp(p, 1.28): continue
    if not eye_ and j > nE // 2 + 8 and in_ey(p, 1.02): continue
    fr_.append(p)
for s in (1, -1): fr_ += [np.array([s * x_, d_]) for x_, d_ in ((.0290, .1095), (.0345, .1085), (.0265, .1165), (.0300, .1235), (.0470, .1070), (.0520, .1130), (.0535, .1220), (.0475, .1345), (.0390, .1370), (.0315, .1320))]
fr_ = [p for i, p in enumerate(fr_) if all(np.hypot(*(p - q)) > .0030 for q in fr_[:i])]; free = fr_; have = np.concatenate([np.array(pts), np.array(free)])
cand = np.stack([rng.uniform(-.15, .15, 9000), rng.uniform(0, .33, 9000)], -1); cand = cand[polar(cand)[0] < .955]; ext = []
for p in cand:
    A = have if not ext else np.concatenate([have, np.array(ext)])
    if np.hypot(*(A - p).T).min() > .0112: ext.append(p)
nf0 = len(pts); pts += free + ext; vo, eo, fo, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], [], faces, 1, 1e-7, True); P2 = np.array([tuple(v) for v in vo]); F = np.array([tuple(f) for f in fo]); own = np.array([max(o) if o else -1 for o in of]); print('back mesh', len(P2), len(F))
a, b, c = P2[F[:, 0]], P2[F[:, 1]], P2[F[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F = np.where((ar < 0)[:, None], F[:, ::-1], F)                                                       # (x, d) in order: seen from above, faces outwards
blue, blu2, sand, oliv, dkol, gold, rimc, white, dirt = (srgb(h) for h in ('#2148e8', '#3f70ff', '#94782a', '#6d5f22', '#4a431d', '#a8741c', '#c9c7ae', '#e6e3d8', '#8d8468'))
def skin_col(p):
    x, d = p.T; r, an = polar(p); q3 = np.stack([x, np.zeros(len(x)), d], -1); n1, n2, n3 = fbm(q3, 14, 3, 3), fbm(q3, 45, 3, 4), fbm(q3, 130, 2, 5); c = mix(np.tile(oliv, (len(x), 1)), sand, np.clip(.50 + .7 * n1 + .35 * n2, 0, 1)[:, None]); c = mix(c, dkol, np.clip(.55 * smooth(.45, .95, r) + .25 * n2, 0, .75)[:, None])
    c = mix(c, gold, (.85 * dome(x, d, EX, EDD, .019, .024) + .30 * np.exp(-(np.hypot(x / .055, (d - .12) / .07)) ** 2)).clip(0, .9)[:, None]); return c * (1 + .10 * n3 + .06 * n2)[:, None]
V, N, C, M, T = [], [], [], [], []; cnt = 0
def add(v, n, c, m, t): global cnt; V.append(v); N.append(n); C.append(c); M.append(m); T.append(np.asarray(t, int) + cnt); cnt += len(v)
def matz(p): r, an = polar(p); x = np.abs(np.asarray(p)[:, 0]); return np.sign(np.asarray(p)[:, 0]) * smooth(.22, 1.0, np.clip(r, 0, 1)) * smooth(.004, .085, x)
def mat4(p, ro, sss, w=0.): r, _ = polar(p); return np.stack([np.full(len(p), ro), sss * smooth(.6, 1, r), matz(p), np.zeros(len(p)) + w], -1)
P3 = lambda p, y: np.stack([p[:, 0], y, -p[:, 1]], -1)
r_, an_ = polar(P2); onR = r_ > .9985; Yt = top(P2); Nt = unit(nrm_(top, P2, 1) * .35 + vnormals(P3(P2, Yt), F)); out = unit(np.stack([np.sin(an_), np.zeros(len(P2)), np.cos(an_)], -1)); Nt = np.where(onR[:, None], unit(Nt * .8 + out), Nt); Cs = skin_col(P2); Cs = mix(Cs, rimc, np.where(onR, .95, .30 * smooth(.972, .980, r_))[:, None]); Yt = np.where(onR, wave(an_, r_), Yt)
base = own <= 2; u_, iv = np.unique(F[base], return_inverse=True); cc = Cs[u_].copy(); add(P3(P2[u_], Yt[u_]), Nt[u_], cc, mat4(P2[u_], .52, .18), iv.reshape(-1, 3))
for k in range(3, 3 + nS):                                                                 # each spot: its own vertices, flat blue
    f = F[own == k]; u_, iv = np.unique(f, return_inverse=True); t = rng.random(); add(P3(P2[u_], Yt[u_]), Nt[u_], np.tile(mix(blue, blu2, .15 + .55 * t), (len(u_), 1)), mat4(P2[u_], .46, .10), iv.reshape(-1, 3))
for j, s in enumerate((1, -1)):                                                            # spiracle: a deep pit with a pale rim
    f = F[own == 3 + nS + j]; u_, iv = np.unique(f, return_inverse=True); q = P2[u_]; ds = np.hypot(q[:, 0] - s * SPX, q[:, 1] - SPD); lv = np.where(ds < .002, 2, np.where(ds < .0057, 1, 0)); lv[np.array([np.hypot(*(spir[j] - w).T).min() < 1e-5 for w in q])] = 0; y = Yt[u_] - np.array([0, .0058, .0088])[lv]; ce = np.stack([s * SPX - q[:, 0], np.zeros(len(q)), q[:, 1] - SPD], -1); n = np.where((lv == 2)[:, None], [0, 1, 0], unit(Nt[u_] * np.array([.7, .45, 1])[lv][:, None] + unit(ce) * .9)); add(P3(q, y), n, np.array([srgb('#6b5220'), srgb('#241a0c'), srgb('#0c0805')])[lv], mat4(q, .6, 0), iv.reshape(-1, 3))
nTop = sum(len(t) for t in T)
# ===== THE BELLY =====
pb, fb = [np.array(p) for p in RIM], [list(range(NR))]; pb += list(inn(.95)) + list(inn(.86)[::2]); fr2 = []
for p in np.stack([rng.uniform(-.14, .14, 3000), rng.uniform(0, .32, 3000)], -1):
    if polar(p)[0] < .80 and np.hypot(*(np.array(pb + fr2) - p).T).min() > .0225: fr2.append(p)
pb += fr2; vo, eo, fo, *_ = delaunay_2d_cdt([Vector(p) for p in pb], [], fb, 1, 1e-7, True); B2 = np.array([tuple(v) for v in vo]); Fb = np.array([tuple(f) for f in fo]); a, b, c = B2[Fb[:, 0]], B2[Fb[:, 1]], B2[Fb[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); Fb = np.where((ar > 0)[:, None], Fb[:, ::-1], Fb)
rb, ab = polar(B2); oR = rb > .9985; Yb = np.where(oR, wave(ab, rb), bot(B2)); Nb = nrm_(bot, B2, -1); ob_ = unit(np.stack([np.sin(ab), np.zeros(len(B2)), np.cos(ab)], -1)); Nb = np.where(oR[:, None], unit(Nb * .8 + ob_), Nb); Cb = mix(np.tile(white, (len(B2), 1)), dirt, (.55 * smooth(.86, .97, rb))[:, None]); add(P3(B2, Yb), Nb, Cb, mat4(B2, .55, .18), Fb)

# ===== TAIL: tapering, two blue stripes along the sides, a fold of fin below =====
zt = np.r_[.248, .268, .288, .308, .328, .348, .372, .40, .43, .46, .49, .52, .55, .58, .61, .64, .67, .70, .725, .742]; wT = spline([.248, .28, .310, .36, .44, .54, .65, .742], [.0090, .0140, .0150, .0125, .0092, .0062, .0036, .0011]); hU = spline([.248, .28, .310, .36, .44, .54, .65, .742], [.0110, .0140, .0133, .0108, .0080, .0056, .0034, .0011]); fold = mono([.248, .47, .51, .57, .64, .70, .742], [0, 0, .0030, .0105, .0110, .0070, .0008]); yt = lambda d: .0045 - .0010 * smooth(.3, .5, d)
AN = np.radians([90, 52, 44, 8, 0, -45, -90, -135, -180, -188, -224, -232]); KD = ['o', 'o', 'b', 'b', 'w', 'w', 'w', 'w', 'w', 'b', 'b', 'o']; rows = []
for d in zt:
    w, h, fo_ = float(wT(d)), float(hU(d)), float(fold(d)); c_, s_ = np.cos(AN), np.sin(AN); y = np.where(s_ > 0, h * s_, .72 * h * s_); x = w * np.sign(c_) * np.abs(c_) ** .9; y = np.where(np.abs(AN + np.pi / 2) < 1e-6, y - fo_, y); rows.append(np.stack([x, y + yt(d), np.full(12, -d)], -1))
Vt = np.concatenate(rows + [np.array([[0, yt(.75) - .0004, -.75]])]); nz, na = len(zt), 12; tq = []
for i in range(nz - 1):
    for j in range(na): j2 = (j + 1) % na; tq += [(i * na + j, (i + 1) * na + j, (i + 1) * na + j2), (i * na + j, (i + 1) * na + j2, i * na + j2)]
tq += [((nz - 1) * na + j, nz * na, (nz - 1) * na + (j + 1) % na) for j in range(na)]; tq = np.array(tq)
if (Vt[tq[:, 0]] * np.cross(Vt[tq[:, 1]], Vt[tq[:, 2]])).sum() < 0: tq = tq[:, ::-1]
td = np.r_[np.repeat(zt, na), .75]; kd = KD * nz + ['b']; n2 = fbm(Vt, 60, 3, 9); ot = mix(oliv, dkol, np.clip(.45 + .7 * n2, 0, 1)[:, None]); wd = mix(mix(white, dirt, .45) * np.ones((len(Vt), 1)), dkol, smooth(.36, .52, td)[:, None] * .75); ct = np.array([ot[i] if k == 'o' else mix(blue, blu2, .30) if k == 'b' else wd[i] for i, k in enumerate(kd)]); fd = np.abs(np.tile(AN, nz) + np.pi / 2) < 1e-6; ct[:-1][fd] = mix(ct[:-1][fd], srgb('#3b62c8'), (.75 * smooth(.50, .56, td[:-1][fd]))[:, None])
mt = np.zeros((len(Vt), 4)); mt[:, 0] = .5; mt[:-1, 1] = np.where(fd, .5, .05); mt[:, 3] = np.clip((td - .30) / .45, 0, 1) ** 1.2; add(Vt, vnormals(Vt, tq), ct, mt, tq)
# the spine of the tail
for z0, L_, y_ in ((.505, .030, .0062), (.519, .022, .0066)): q = np.array([[-.0011, y_, -z0], [.0011, y_, -z0], [0, y_ + .0014, -z0], [0, y_ + .0032, -z0 - L_]]); t_ = np.array([(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)]); t_ = t_ if (q[t_[:, 0]] * np.cross(q[t_[:, 1]] - q.mean(0) * 0, q[t_[:, 2]])).sum() * 0 + np.dot(np.cross(q[1] - q[0], q[3] - q[0]), q[0] + q[1] + q[3] - 3 * q.mean(0)) > 0 else t_[:, ::-1]; add(q, vnormals(q, t_), np.tile(srgb('#cbb98c'), (4, 1)), np.tile([.5, 0, 0, ((z0 - .30) / .45) ** 1.2], (4, 1)), t_)
# ===== PELVIC FINS: two round lobes showing behind the disc =====
Lp = np.array([(.010, .292), (.032, .300), (.052, .312), (.061, .326), (.058, .340), (.046, .3485), (.032, .3490), (.020, .3420), (.012, .3280)])
for s in (1, -1):
    k = len(Lp); ce = np.array([.024, .318]); mid = ce + (Lp - ce) * .55; pl = np.concatenate([Lp, mid, ce[None]]) * [s, 1]; yT = np.r_[np.full(k, -.0005), np.full(k, .0022), .0042]; yT[[0, 8]] += .003; y0_ = .0012 - .05 * np.maximum(pl[:, 1] - .32, 0); f = [q for j in range(k) for q in ((j, (j + 1) % k, k + (j + 1) % k), (j, k + (j + 1) % k, k + j), (k + j, k + (j + 1) % k, 2 * k))]; f = np.array(f); a, b, c = pl[f[:, 0]], pl[f[:, 1]], pl[f[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); f = np.where((ar < 0)[:, None], f[:, ::-1], f)
    vT, vB = P3(pl, y0_ + yT), P3(pl, y0_ - .0012 - np.r_[np.full(k, -.0012), np.full(k, .0015), .003]); cT = skin_col(pl); cT[:k] = mix(cT[:k], rimc, .45); m = np.tile([.52, .2, 0, 0], (len(pl), 1)); m[:, 2] = s * .22 * smooth(.02, .06, np.abs(pl[:, 0])); add(vT, vnormals(vT, f), cT, m, f); add(vB, vnormals(vB, f[:, ::-1]), np.tile(white, (len(pl), 1)), m, f[:, ::-1])
V, N, C, M, T = (np.concatenate(q) for q in (V, N, C, M, T)); body = dict(V=V, T=T, C=np.concatenate([np.clip(C, .003, .95), np.ones((len(V), 1))], 1), M=M, N=N); ao(body, dist=.05, samples=44, power=1.0); sf = Surf(V, T, N, body['C'], M); parts = [body]

# ===== EYES: the pupil sits on the outer side of the bump, with a golden lid =====
eyes = []
for s in (1, -1):
    d0 = unit(np.array([s * .82, .42, .34])); p0 = np.array([s * (EX - .002), float(top(np.array([[s * EX, EDD]]))[0]) - .0085, -EDD + .001]); h = sf.ray(p0 + d0 * .05, -d0, .1); e, n = h[0], unit(h[1] * .6 + d0); Rb = .0058; hb = .0024; sg_ = 18; ud = lambda a_, b_: updown(sg_, a_, b_); bh = lambda o: hb - Rb + np.sqrt(np.maximum(1e-9, Rb ** 2 - (o ** 2).sum(1))); r5 = oval(.0050, .0034, sg_, 1.12, -.0003)
    p = patch(sf, e, n, (0, 0, 1), [(oval(.0080, .0068, sg_), 0), (oval(.0069, .0054, sg_, 1, .0003), ud(.0014, .0007)), (oval(.0058, .0042, sg_, 1.08), ud(.0026, .0016)), (r5, bh(r5) + .0002)], sg_, sink=.0003, lift=.012); k = p['R']; p['C'][:, :3] = mix(p['C'][:, :3], gold, np.array([.0, .5, .6, .3])[k][:, None]) * np.array([1, 1, 1.1, .28])[k][:, None]; p['M'][:, 0] = .42; parts.append(p)
    pu = [(0, srgb('#050402'), .08), (11, srgb('#050402'), .08, 1.9), (15, srgb('#a9761f'), .08, 1.7), (30, srgb('#c99a35'), .08, 1.2), (42, srgb('#7d5a1e'), .08, 1.15), (62, srgb('#2a1e0c'), .1, 1.2)]; parts.append(ball(e + n * (hb - Rb), Rb, n, (0, 1, 0), pu, 16)); eyes.append(e + n * hb)
# the mouth and gill slits on the belly
def slit(c, a, b, rot, col): q = ell(np.array(c), a, b, rot, 8); q = np.concatenate([q, [c]]); y = bot(q) - .0005; f = np.array([(j, 8, (j + 1) % 8) for j in range(8)]); v = P3(q, y); f = f if np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]])[1] < 0 else f[:, ::-1]; parts.append(dict(V=v, T=f, C=np.tile([*col, 1], (9, 1)), M=mat4(q, .6, 0), N=nrm_(bot, q, -1), K=np.ones(9, bool)))
slit((0, .070), .0155, .0022, 0, srgb('#5d4038'))
for s in (1, -1):
    for i in range(5): slit((s * (.036 - .0022 * i), .104 + .0135 * i), .0062, .0011, s * .35, srgb('#6b5048'))
ex = merge_parts(parts[1:]); ao(ex, others=(body,), dist=.03, samples=32); W = merge_parts([body, ex]); cm = np.array([0, .004, -CD]); W['V'] = W['V'] - cm; ob = solid('ray', W); nt = tris(ob)
info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=np.array([.040, .0, -CD]) - cm * [0, 0, 1], pivotSecond=np.array([0, .0045, -.300]) - cm, eye=eyes[0] - cm, tris=nt); print('TOTAL', nt, 'back', nTop, 'belly', len(Fb), info)
if 'draft' in ARGS: export(SHOT + '/out/ray.glb', [ob])
if 'view' not in ARGS and 'draft' not in ARGS: ship('ray', ob, info)
E = np.array(info['eye']); VW = dict(all=dict(views=(('3q', 35, 28), ('top', .01, 89), ('side', 90, 4), ('below', 40, -50)), size=(1400, 900)), q=dict(views=(('q', 40, 32),), cols=1, size=(1400, 900), dist=.85), head=dict(views=(('h1', 60, 22), ('h2', 10, 25)), target=E * [0, 1, 1] + [0, 0, -.01], dist=.32, cols=2, size=(1400, 620)))
for k in ARGS:
    if k in VW: preview(f'{SHOT}/ray_{k}.png', [ob], **VW[k])
