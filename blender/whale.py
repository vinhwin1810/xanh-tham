"""Humpback whale 13.5 m: whale.glb + whale_c.jpg + whale_n.jpg. d = metres from the nose towards the tail, y = 0 is the line from the nose to the notch of the tail.
This file shapes the mesh and lays out the UVs; whale_skin.py paints the skin. Run: Blender ... whale.py -- [final]  (without "final" it only exports to the draft folder)
_MAT.z = flippers (signed), _MAT.w = tail (0 at the stalk, 1 at the rear tips)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
reset(); rng = np.random.default_rng(11); Q = np.sqrt; ZN = 5.9
CM, SC = np.array([0, -.331047054, .127625815]), .98250330                              # centre and scale fixed since the first version: the game already relies on this length and these pivots

# ===== outline of the body (measured from real side photographs) =====
TOP = spline([0, .04, .16, .45, .8, 1.3, 1.9, 2.2, 2.45, 2.9, 3.4, 4.2, 5.2, 6.2, 7.2, 8.2, 9.2, 10.2, 11.2, 12, 12.6, 13, 13.2], [.01, .10, .168, .245, .305, .355, .42, .48, .54, .555, .615, .735, .855, .92, .92, .855, .72, .56, .395, .235, .105, .034, .008], Q)
BOT = spline([0, .04, .16, .36, .8, 1.5, 2.2, 2.75, 3.2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12.6, 13, 13.2], [.01, -.095, -.215, -.32, -.45, -.655, -.885, -1.065, -1.2, -1.41, -1.59, -1.68, -1.64, -1.45, -1.15, -.82, -.5, -.215, -.08, -.022, -.006], Q)
WID = spline([0, .04, .16, .36, .8, 1.5, 2.2, 2.75, 3.2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12.6, 13, 13.2], [0, .2, .38, .53, .72, .9, 1.03, 1.11, 1.17, 1.25, 1.32, 1.325, 1.24, 1.06, .83, .6, .385, .225, .175, .085, .03], Q)
YC = mono([0, 1, 2.5, 3.2, 5, 6.5, 8, 10, 11, 12, 13.2], [-.05, -.15, -.25, -.35, -.45, -.45, -.36, -.13, -.04, .01, .0])
YM = mono([0, .3, .8, 1.5, 2, 2.35, 2.55, 2.72, 2.86, 2.97, 3.1, 3.3, 3.8, 4.5, 5.2, 6, 7, 8, 9, 10, 11, 12, 13.2], [.01, .045, .075, .115, .12, .085, .02, -.1, -.27, -.46, -.66, -.84, -1.0, -1.15, -1.18, -1.08, -.9, -.66, -.42, -.2, -.05, .012, .0])   # the mouth line: runs level, bends down sharply below the eye, then becomes the upper edge of the throat pleats
NT = mono([0, 3, 6, 9, 11, 13.2], [2.1, 2.15, 2.15, 1.9, 1.7, 1.9]); NB = mono([0, 1, 3, 5, 7, 9, 11, 13.2], [2.1, 2.35, 2.4, 2.3, 2.15, 1.9, 1.7, 1.9])
QL = mono([0, .5, 1.6, 2.4, 2.9, 3.3, 4.5, 13.2], [.3, .3, .3, .26, .16, .1, .08, .1])   # a smooth strip of lip above the throat pleats (fraction of the length)
G = np.linspace(0, 1, 241); TM = .4; NP = 8.5                                          # TM = parameter of the mouth column; 8.5 pleats on each side -> 18 grooves
G0 = [1.15, .85, .62, .68, .42, .5, .28, .4, .22]; G1 = [4.05, 5.55, 6.35, 6.6, 7.0, 6.9, 7.3, 7.15, 7.45]                       # at which d groove k starts / ends (k = 0 next to the mouth)

def sect(d):
    """Half section on +X: the upper line (top of the back -> mouth) and the lower line (mouth -> middle of the belly), evenly spaced points"""
    t, b, w, yc, ym = (float(f(d)) for f in (TOP, BOT, WID, YC, YM)); lo = quarter(w, yc - b, float(NB(d)))[::-1] * [1, -1]; P = np.concatenate([quarter(w, t - yc, float(NT(d))), lo[1:]]) + [0, yc]
    ym = np.clip(ym, b + .02 * (t - b), t - .02 * (t - b)); i = int(np.searchsorted(-P[:, 1], -ym)); f = (P[i - 1, 1] - ym) / (P[i - 1, 1] - P[i, 1]); m = lerp(P[i - 1], P[i], f); U, L = np.vstack([P[:i], m]), np.vstack([m, P[i:]]); U, L = by_arc(U, G), by_arc(L, G)
    k = float(smooth(2.3, 3.1, d))
    if k < 1:   # head: the flat upper jaw sits inside the rim of the lower lip
        lip = min(.125, .34 * w) * (1 - .6 * float(smooth(2.1, 3, d))); xr = w - lip; hl = min(.17, .42 * (ym - b)); U2 = quarter(xr, t - ym, 2.25) + [0, ym]; r = quarter(lip - .012, hl, 2.1) + [xr + .012, ym + .014 - hl]; q = quarter(w, ym + .014 - hl - b, 2.35)[::-1] * [1, -1] + [0, ym + .014 - hl]
        U = lerp(by_arc(U2, G), U, k); L = lerp(by_arc(np.vstack([r, q[1:]]), G), L, k)
    return U, L

def point(d, t):
    """A point on the body (+X half) at d and column parameter t (array, 0..1), with the mouth groove, throat pleats and ridge of the snout"""
    U, L = sect(d); t = np.asarray(t, float); u = np.clip(t / TM, 0, 1); p = np.clip((t - TM) / (1 - TM), 0, 1); ql = float(QL(d)); q = np.where(p < .1, p / .1 * ql, ql + (1 - ql) * (p - .1) / .9); up = t <= TM
    A = np.stack([np.where(up, np.interp(u, G, U[:, k]), np.interp(q, G, L[:, k])) for k in (0, 1)], -1); e = .004
    B1 = np.stack([np.where(up, np.interp(u + e, G, U[:, k]), np.interp(q + e, G, L[:, k])) for k in (0, 1)], -1); B0 = np.stack([np.where(up, np.interp(u - e, G, U[:, k]), np.interp(q - e, G, L[:, k])) for k in (0, 1)], -1)
    g = unit(B1 - B0); n = np.stack([-g[:, 1], g[:, 0]], -1); n[t <= 1e-9] = (0, 1); n[t >= 1 - 1e-9] = (0, -1); h = np.zeros(len(t))
    # throat pleats
    f = (p - .1) / .9 * NP; per = np.linalg.norm(np.diff(L, axis=0), axis=1).sum() * (1 - ql) / NP
    for k in range(9): fade = float(smooth(G0[k], G0[k] + .5, d) * (1 - smooth(G1[k] - .9, G1[k], d))); h += np.where(up, 0, -min(.05, .24 * per) * fade * np.exp(-((f - k) / .1) ** 2))
    fd = float(smooth(.5, 1, d) * (1 - smooth(6, 7.3, d))); h += np.where(up | (f < 0), 0, .012 * fd * np.sin(np.pi * np.clip(f % 1, 0, 1)))
    # mouth groove, central ridge of the snout, the mound of the blowhole
    away = np.where(up, (1 - u) * np.linalg.norm(np.diff(U, axis=0), axis=1).sum(), q * np.linalg.norm(np.diff(L, axis=0), axis=1).sum()); away = lerp(np.abs(A[:, 1] - float(YM(d))), away, float(smooth(.05, .2, d))); h -= .055 * float(smooth(.03, .26, d)) * np.exp(-(away / .02) ** 2) * float(1 - smooth(2.7, 3.1, d))
    x = A[:, 0]; h += np.where(up, .022 * np.exp(-(x / .06) ** 2) * float(smooth(.1, .4, d) * (1 - smooth(1.9, 2.3, d))) + .06 * np.exp(-(x / .27) ** 2) * math.exp(-((d - 2.42) / .3) ** 2), 0)
    if 9.4 < d < 12: h += np.where(up, .024 * np.exp(-(x / .07) ** 2) * math.cos((d - 9.6) / .28 * 2 * math.pi) * float(smooth(9.4, 10, d) * (1 - smooth(11.4, 12, d))), 0)
    h += .05 * np.exp(-((d - 3.27) / .25) ** 2 - ((A[:, 1] + .53) / .19) ** 2)
    sl = float((WID(d + .004) - WID(max(0, d - .004))) / .008) * float(1 - smooth(.4, 1.2, d)); g = unit(np.concatenate([n, np.full((len(t), 1), sl)], 1)) * h[:, None]
    A = A + g[:, :2]; A[t <= 1e-9, 0] = 0; A[t >= 1 - 1e-9, 0] = 0; return np.stack([A[:, 0], A[:, 1], ZN - d + g[:, 2]], -1)

# ===== body mesh =====
tu = np.r_[np.linspace(0, .955, 16), 1] * TM; tl = np.array([.01, .036, .068]); lo_ = lambda p: TM + (1 - TM) * p
H_tip = np.r_[tu, lo_(tl), lo_(.1 + .9 * np.r_[np.arange(8) + .5, 8.5] / NP)]
H_mid = np.r_[tu, lo_(tl), lo_(.1 + .9 * np.r_[[k + f for k in range(8) for f in (0, .2, .5, .8)], 8, 8.2, 8.5] / NP)]
H_end = np.r_[np.linspace(0, 1, 17) * TM, lo_(np.array([.075, .15, .225, .3, .4, .5, .6, .7, .8, .9, 1]))]; JM = 16
D = [(d, H_tip) for d in (.006, .025, .06, .11, .175)] + [(d, H_mid) for d in np.r_[.25, .34, .44, np.linspace(.55, 3.4, 27), np.linspace(3.4, 5.25, 16)[1:], np.linspace(5.25, 7.5, 14)[1:]]]
D += [(d, H_end) for d in np.r_[np.linspace(7.66, 9.32, 13), np.arange(9.45, 12, .13), np.linspace(12.05, 13.05, 11), 13.085]]
sk = Skin(); rings, ts, td, tt = [], [], [], []
for d, H in D:
    P = point(d, H); full = np.r_[H, 2 - H[-2:0:-1]]; rings.append(sk.add(np.concatenate([P, P[-2:0:-1] * [-1, 1, 1]]))); ts.append(full); td += [d] * len(full); tt += list(full)
dv = np.array([d for d, _ in D]); mirror = {}
for r in rings:
    n = len(r)
    for j in range(n): mirror[r[j]] = r[(n - j) % n]
near = lambda d: int(np.abs(dv - d).argmin()); base = Skin(); base.V = sk.V.copy(); base.grid(rings, ts); bN = vnormals(sk.V, base.tris()); skip, tags, limbs = [], [], []

# ===== fins: the rim of the hole in the body leads to a section with more points (mostly at the leading edge), so the outline has no corners =====
CS = np.array([.008, .03, .07, .13, .21, .31, .43, .57, .72, .87, .9985]); K2 = len(CS); c2, d2 = np.r_[0, CS, CS[::-1]], np.r_[0, np.ones(K2), -np.ones(K2)]; M2 = len(c2)
def phi(c, sd): a = np.arccos(np.clip(1 - 2 * np.asarray(c, float), -1, 1)) / np.pi; return np.where(np.asarray(sd) >= 0, a, 2 - a)   # 0 = leading edge, 0..1 upper side, 1 = trailing edge, 1..2 lower side
p2 = phi(c2, d2)
def wing(kind, win, foilp, secs, ts_, fil, N0, tip, k0=1., k1=.9, both=True):
    """win = (i0, i1, j0, j1) the hole in the body; secs = sections (M2, 3); ts_ = parameters of the fil rounded loops, then of each section, then of the tip"""
    i0, i1, j0, j1 = win; Lp, s_ = hole(rings, i0, i1, j0, j1); s_ = [(i, j % len(rings[i])) for i, j in s_]; skip.extend(s_ + ([(i, len(rings[i]) - 1 - j) for i, j in s_] if both else [])); c, sd = foil_map(i1 - i0, j1 - j0, *foilp); ph = phi(c, sd); k = np.argsort(ph); Ls, ph, c, sd = Lp[k], ph[k], c[k], sd[k]; M0 = len(Ls); assert ph[0] == 0
    P0 = sk.V[Ls]; N0 = N0(Ls); ci = lambda A: np.stack([np.interp(p2, np.r_[ph, 2], np.r_[A[:, q], A[0, q]]) for q in range(3)], -1); Pd, Nd = ci(P0), unit(ci(N0)); P1 = secs[0]; Dl = np.linalg.norm(P1 - Pd, axis=1, keepdims=True); T0 = P1 - Pd; T0 = unit(T0 - Nd * dot(T0, Nd)) * Dl * k0; T1 = unit(secs[1] - secs[0]) * Dl * k1; R = []
    for q in range(1, fil + 1): t = q / (fil + 1); R.append((1 + 2 * t) * (1 - t) ** 2 * Pd + t * (1 - t) ** 2 * T0 + t * t * (3 - 2 * t) * P1 + t * t * (t - 1) * T1)
    R += list(secs); nr = len(R); new = np.concatenate(R + [np.asarray([tip], float)]); ts_ = np.asarray(ts_, float); assert len(ts_) == nr + 1
    A, B = np.arange(M0), M0 + np.arange(M2); Tn = [t[::-1] for t in stitch(A, ph, B, p2)]; Fq = [(M0 + r * M2 + q, M0 + (r + 1) * M2 + q, M0 + (r + 1) * M2 + (q + 1) % M2, M0 + r * M2 + (q + 1) % M2) for r in range(nr - 1) for q in range(M2)]; e = M0 + (nr - 1) * M2; Tn += [(e + q, e + M2, e + (q + 1) % M2) for q in range(M2)]
    fr, fc, fs = np.r_[np.repeat(ts_[:-1], M2), ts_[-1]], np.r_[np.tile(c2, nr), 1], np.r_[np.tile(d2, nr), 0]
    # flat coordinates: u along the fin, v across it from the middle of the chord, separate for the upper and the lower side
    st = [np.linalg.norm(b - a, axis=1).mean() if r <= fil else np.linalg.norm((b - a).mean(0)) for r, (a, b) in enumerate(zip([Pd] + R[:-1], R))]; u = np.r_[0, np.cumsum(st)]; uL = u[-1] + np.linalg.norm(tip - R[-1].mean(0)); U = np.r_[np.full(M0, u[0]), np.repeat(u[1:], M2), uL]; Va = np.zeros((2, M0 + len(new))); lim = np.zeros((nr + 2, 5)); lim[-1, 0] = uL; kt_ = int(np.nonzero(ph == 1)[0][0]); isT = np.zeros((2, M0 + len(new)), bool); isT[:, -1] = True
    for r in range(nr + 1):
        o = 0 if r == 0 else M0 + (r - 1) * M2; Pr, cr = (P0, c) if r == 0 else (R[r - 1], c2); sq = (np.arange(kt_ + 1), np.r_[0, np.arange(M0 - 1, kt_ - 1, -1)]) if r == 0 else (np.arange(K2 + 2), np.r_[0, np.arange(M2 - 1, K2, -1)]); lim[r, 0] = u[r]
        for s, q in enumerate(sq): a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pr[q], axis=0), axis=1))]; a = a * min(1, (1.1 if kind != 'dorsal' else 2.2) * np.linalg.norm(np.diff(R[fil + 1][np.arange(K2 + 2)], axis=0), axis=1).sum() / a[-1]); m = np.interp(.5, np.maximum.accumulate(cr[q]), a); Va[s, o + q] = m - a; lim[r, 1 + 2 * s:3 + 2 * s] = m, m - a[-1]; isT[s, o + q] = True   # the base of the fin flares out: squeeze it to fit on the image
    for sg in ((1, -1) if both else (1,)):
        L_ = Ls if sg > 0 else np.array([mirror[i] for i in Ls]); ids = sk.add(new * [sg, 1, 1]); m = np.r_[L_, ids]; o = 1 if sg > 0 else -1; sk.Q += [tuple(m[list(f[::o])]) for f in Fq]; sk.T += [tuple(m[list(t[::o])]) for t in Tn]; tags.append((kind, ids, fr, fc, fs, sg)); limbs.append(dict(kind=kind, sg=sg, m=m, U=U, Va=Va, isT=isT, lim=lim, new=ids))
    return Ls

# ===== flippers =====
W1 = (near(3.95), near(5.08), 11, 15); root = sk.V[hole(rings, *W1)[0]].mean(0); FL = 4.35; KN = [(.2, .035), (.285, .06), (.375, .08), (.455, .05), (.53, .055), (.61, .08), (.69, .05), (.76, .045), (.825, .038), (.885, .032), (.94, .024)]   # knobs on the leading edge: (position, height)
kt = sorted([t + x for t, _ in KN for x in (-.024, -.012, 0, .012, .024)] + [.02, .042, .066, .092, .12, .148, .972, .988]); gap = [(a + b) / 2 for a, b in zip(kt, kt[1:]) if b - a > .021]; kt = np.array(sorted(kt + gap)); kt = kt[np.r_[True, np.diff(kt) > .005]]
eL = spline([0, .15, .33, .5, .65, .8, .92, 1], [.5, .50, .47, .41, .335, .24, .14, .03]); eT = spline([0, .12, .3, .45, .6, .75, .88, .96, 1], [-.52, -.5, -.53, -.5, -.42, -.32, -.205, -.11, -.03]); tH = spline([0, .2, .5, .75, .93, 1], [.34, .225, .16, .105, .055, .02])
def axis_f(t):
    g = np.linspace(0, t, 40); ph = np.radians(24 + 22 * smooth(0, 1, g) + 6 * g); dl = np.radians(15 - 9 * g); v = np.stack([np.cos(ph) * np.cos(dl), -np.sin(dl), -np.sin(ph) * np.cos(dl)], -1); return root + [.02, .0, .0] + (v[:-1] + v[1:]).sum(0) / 2 * FL * t / 39, v[-1], ph[-1]
secs = []
for t in kt:
    P, v, ph = axis_f(t); e = unit(mix(np.array([.0, 0, 1]), np.array([math.sin(ph), 0, math.cos(ph)]), float(smooth(0, .22, t)))); e = unit(e - v * np.dot(e, v) * float(smooth(.05, .2, t))); up = unit(np.cross(e, v)); kb = sum(a * float(bump((t - q) / .029)) for q, a in KN)
    te = eT(t) + (.011 * math.sin(t * 61) + .006 * math.sin(t * 143 + 1)) * float(smooth(.2, .4, t)); secs.append(foil(P + e * (eL(t) + kb), P + e * te, up, tH(t) * (1 + 1.1 * kb), c2, d2, camber=.03 * (1 - t), edge=.014))
P, v, ph = axis_f(1.0); wing('flip', W1, (.075, .94), secs, np.r_[[kt[0] * (q / 5) ** 2 for q in range(1, 5)], kt, 1.0], 4, lambda i: bN[i], P)

# ===== flukes: a scalloped trailing edge with a pointed notch =====
W2 = (near(12.05), near(13.05), 12, JM + 4)
dL = spline([.1, .22, .4, .7, 1, 1.3, 1.6, 1.85, 2.03, 2.13, 2.17], [12.0, 12.11, 12.25, 12.44, 12.63, 12.83, 13.06, 13.29, 13.5, 13.64, 13.71]); dT = spline([.1, .2, .35, .55, .8, 1.05, 1.35, 1.6, 1.85, 2.03, 2.13, 2.17], [13.1, 13.2, 13.36, 13.48, 13.535, 13.535, 13.5, 13.49, 13.535, 13.64, 13.71, 13.735]); tF = mono([.1, .3, .8, 1.5, 2, 2.17], [.21, .165, .115, .075, .04, .014])
nd = [.47]
while nd[-1] < 1.93: nd.append(nd[-1] + rng.uniform(.06, .17))
nd = np.array(nd); am = rng.uniform(.012, .034, len(nd)); xs = np.r_[.37, .42, np.concatenate([a + (b - a) * np.array([0, .22, .5, .78]) for a, b in zip(nd, nd[1:])]), nd[-1], 2.04, 2.085, 2.12, 2.147]; xs = np.unique(np.round(xs, 4)); xs = xs[np.r_[True, np.diff(xs) > .008]]; yf = lambda x: .012 - .035 * (x / 2.17) ** 2 + .02 * (x / 2.17) ** 4
def saw(x):
    i = np.searchsorted(nd, x + 1e-9) - 1
    if i < 0 or i >= len(nd) - 1: return 0.
    q = (x - nd[i]) / (nd[i + 1] - nd[i]); return float(am[i] * (np.sqrt(max(0, 1 - (2 * q - 1) ** 2)) - .55) * smooth(.45, .7, x) * (1 - smooth(1.8, 1.98, x)))
secs = [foil((x, yf(x), ZN - dL(x)), (x, yf(x) + .004, ZN - dT(x) - saw(x)), (0, 1, 0), tF(x), c2, d2, edge=.012) for x in xs]
wing('fluke', W2, (.07, .95, 1.15), secs, np.r_[np.linspace(.12, .32, 5), xs, 2.17] / 2.17, 5, lambda i: unit(sk.V[i] * [1, .6, 0]), (2.168, yf(2.17), ZN - 13.735))

# ===== small dorsal fin with a hump =====
W3 = (near(8.2), near(9.32), -3, 3); hs = np.array([.04, .075, .11, .145, .18, .212, .24, .262, .278, .288]); hL = spline([0, .05, .1, .155, .205, .245, .272, .29], [8.12, 8.36, 8.54, 8.7, 8.83, 8.935, 9.02, 9.08]); hT = spline([0, .05, .1, .155, .205, .245, .272, .29], [9.27, 9.19, 9.14, 9.115, 9.12, 9.14, 9.15, 9.14]); hH = spline([0, .1, .2, .3], [.27, .16, .1, .05])
y0 = lambda d: float(TOP(d)); secs = [foil((0, y0(hL(h)) + h * 1.0, ZN - hL(h)), (0, y0(hT(h)) + h, ZN - hT(h)), (-1, 0, 0), hH(h), c2, d2, edge=.012) for h in hs]
wing('dorsal', W3, (.08, .93), secs, np.r_[.02, .05, .09, .13, .14 + .86 * hs / .29, 1], 4, lambda i: unit(sk.V[i] * [1, 0, 0] + [0, 1.6, 0]), (0, y0(9.1) + .293, ZN - 9.1), .8, .8, False)

# ===== eyes: cut a hole and join it to the eyelid loops (one skin) =====
def side(d, y): P = point(d, np.linspace(.12, .56, 220)); k = np.argsort(P[:, 1]); return np.array([np.interp(y, P[k, 1], P[k, 0]), y, ZN - d])
def side_n(d, y): return unit(np.cross(side(d, y + .02) - side(d, y - .02), side(d - .02, y) - side(d + .02, y)))
ED, EY, seg = 3.27, -.53, 28; eye_at = side(ED, EY); eye_n = side_n(ED, EY); eye_f = np.array([0, -.2, 1.]); eye_f = unit(eye_f - eye_n * np.dot(eye_f, eye_n)); eye_u = unit(np.cross(eye_f, eye_n)); eye_u = eye_u * np.sign(eye_u[1])
Rb, top, a = .098, .041, np.arange(seg) / seg * 2 * np.pi; hi_ = smooth(-.45, .45, np.sin(a)); two = lambda u_, d_: d_ + (u_ - d_) * hi_
sup = lambda A, B, q, dy=0: np.stack([A * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** q, B * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q + dy], -1); ballh = lambda o: top - Rb + np.sqrt(np.maximum(1e-6, Rb ** 2 - (o ** 2).sum(1))); r7 = sup(.078, .040, 1.12, -.002)
lids = [(sup(.2, .146, 1), 0), (sup(.176, .118, 1, .004), two(.022, .013)), (sup(.154, .097, 1.02, .007), two(.012, .006)), (sup(.128, .076, 1.05, .004), two(.04, .028)), (sup(.103, .058, 1.08, .001), two(.051, .037)), (sup(.088, .048, 1.1), two(.049, .036)), (r7, ballh(r7) + .003)]
E_ = []
for off, h in lids:
    h = np.broadcast_to(h, (seg,))
    for o, hh in zip(off, h): q = eye_at + eye_f * o[0] + eye_u * o[1]; E_.append(side(ZN - q[2], q[1]) + side_n(ZN - q[2], q[1]) * hh)
i0, i1 = near(2.96), near(3.6); Lp, s4 = hole(rings, i0, i1, 11, 16); rel = sk.V[Lp] - eye_at; x_, y_ = rel @ eye_f, rel @ eye_u; aL = np.arctan2(y_, x_); k = np.argsort(aL); rl = np.interp(np.arctan2(lids[0][0][:, 1], lids[0][0][:, 0]), aL[k], np.hypot(x_, y_)[k], period=2 * np.pi); r0 = np.hypot(*lids[0][0].T); o2 = lids[0][0] * (lerp(r0, rl, .42) / r0)[:, None]
lids.insert(0, (o2, 0)); q = [eye_at + eye_f * o[0] + eye_u * o[1] for o in o2]; E_ = np.array([side(ZN - v[2], v[1]) for v in q] + E_); skip += s4 + [(i, len(rings[i]) - 1 - j) for i, j in s4]; eI = []
for sg in (1, -1):
    m_ = np.array([sg, 1, 1]); L_ = Lp if sg > 0 else np.array([mirror[i] for i in Lp]); ids = sk.add(E_ * m_); eI.append(ids); rel = sk.V[L_] * m_ - eye_at; aL = np.arctan2(rel @ eye_u, rel @ eye_f) / np.pi % 2; k = np.argsort(aL); aR = np.arctan2(lids[0][0][:, 1], lids[0][0][:, 0]) / np.pi % 2; kr = np.argsort(aR); F_ = stitch(L_[k], aL[k], ids[:seg][kr], aR[kr])
    for r in range(len(lids) - 1):
        for j in range(seg): A_, B_, j2 = r * seg, (r + 1) * seg, (j + 1) % seg; F_ += [(ids[A_ + j], ids[A_ + j2], ids[B_ + j2]), (ids[A_ + j], ids[B_ + j2], ids[B_ + j])]
    q = sk.V[list(F_[len(F_) // 2])]; w = np.dot(np.cross(q[1] - q[0], q[2] - q[0]), eye_n * m_) > 0; sk.T += [t if w else t[::-1] for t in F_]

# ===== closing the nose and the notch of the tail =====
sk.grid(rings, ts, skip); nose = sk.add([(0, .01, ZN)])[0]; sk.fan(rings[0], nose); tail = sk.add([(0, .0, ZN - 13.095)])[0]; sk.fan(rings[-1], tail, True)
V, T = sk.V, sk.tris(); N = vnormals(V, T); nV = len(V); print('BODY TRIANGLES', len(T), 'centre', centroid(V, T)[0], 'fins', M2, 'x', len(kt), len(xs))

# ===== UNROLLING THE SKIN: each triangle corner has flat coordinates (metres) within its piece; left and right share a piece (mirrored) =====
FT_, FL_, BACK, PT, PB, UT, UB, DOR, EYE, BARN = range(10)                             # head and front of the back, jaw and throat, rear body, flippers upper/lower, flukes upper/lower, dorsal fin, eyes, barnacles
iS = near(6.4); nb = sum(len(r) for r in rings); tf = np.linspace(0, 1, 1001); jt = tf <= TM + 1e-9; F3 = np.array([point(d, tf) for d in dv]); sg_len = np.linalg.norm(np.diff(F3, axis=1), axis=2); arc = np.concatenate([np.zeros((len(dv), 1)), np.cumsum(sg_len, 1)], 1); aM = np.array([np.interp(TM, tf, a) for a in arc]); aE = arc[:, -1]
adv = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(F3[:, q], axis=0), axis=2).mean(1))] + np.linalg.norm(F3[0][q] - [0, .01, ZN], axis=1).mean()
aT, aL_, aR = adv(np.nonzero(jt)[0][::10]), adv(np.nonzero(~jt)[0][::10]), adv(np.arange(0, 1001, 10)); FA = np.zeros((nV, 8))      # aT bT | aL bL | aR bR | d t
o = 0
for r, ids in enumerate(rings): t = np.array(tt[o:o + len(ids)]); o += len(ids); t = np.where(t > 1, 2 - t, t); s = np.interp(t, tf, arc[r]); FA[ids] = np.stack([np.full(len(t), aT[r]), s, np.full(len(t), aL_[r]), aE[r] - s, np.full(len(t), aR[r]), s, np.full(len(t), dv[r]), t], -1)
FA[nose] = [0, aM[0] / 2, 0, (aE[0] - aM[0]) / 2, 0, aE[0] / 2, 0, TM]; FA[tail] = [aT[-1], 0, aL_[-1], 0, aR[-1] + .012, aE[-1] / 2, 13.095, .5]
for ids, s1 in zip(eI, (1, -1)):
    for i in ids: p = V[i] * [s1, 1, 1]; d = ZN - p[2]; f = point(d, tf); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; q = np.linalg.norm(f - p, axis=1).argmin(); FA[i] = [np.interp(d, dv, aT), a[q], np.interp(d, dv, aL_), a[-1] - a[q], np.interp(d, dv, aR), a[q], d, tf[q]]
rid = np.full(nV, 0); o = 0
for r, ids in enumerate(rings): rid[ids] = r
rid[tail] = len(rings); rid[np.concatenate(eI)] = near(ED); front = rid[T].max(1) <= iS; up = (FA[T, 7] <= TM + 1e-9).all(1); isl = np.where(front, np.where(up, FT_, FL_), BACK); pick = np.array([0, 2, 4])[isl.clip(0, 2)]; pc = np.stack([np.take_along_axis(FA[T], pick[:, None, None] + q, 2)[..., 0] for q in (0, 1)], -1)
mo = np.zeros(nV); o = np.concatenate([np.arange(nb), *eI]); mo[o] = FA[o, 1] - np.interp(FA[o, 6], dv, aM); ex = np.stack([FA[:, 6], FA[:, 7], mo], -1)[T]; spans = {}
for L in limbs:
    k0 = {'flip': PT, 'fluke': UT, 'dorsal': DOR}[L['kind']]; loc = np.full(nV, -1); loc[L['m']] = np.arange(len(L['m'])); new = np.zeros(nV, bool); new[L['new']] = True; tm = np.nonzero(new[T].any(1))[0]; lt = loc[T[tm]]; assert (lt >= 0).all(); u_ = L['isT'][0][lt].all(1); b_ = L['isT'][1][lt].all(1); assert (u_ | b_).all(), 'a triangle crosses the edge of the fin'
    isl[tm] = k0 if L['kind'] == 'dorsal' else np.where(u_, k0, k0 + 1); pc[tm] = np.stack([L['U'][lt], np.where(u_[:, None], L['Va'][0][lt], L['Va'][1][lt])], -1); spans[L['kind']] = L['lim']; g = next(t for t in tags if t[1] is L['new']); fr, fc, fs = (np.zeros(nV) for _ in range(3)); fr[g[1]], fc[g[1]], fs[g[1]] = g[2], g[3], g[4]; M0 = len(L['m']) - len(g[1]); fc[L['m'][:M0]] = .5; ex[tm] = np.stack([fr[T[tm]], fc[T[tm]], np.where(u_, 1., -1.)[:, None].repeat(3, 1)], -1)

# ===== mask, AO =====
d_ = ZN - V[:, 2]; MT = np.zeros((nV, 4)); MT[:, 0] = .6; s = np.clip((d_ - 11.95) / (13.735 - 11.95), 0, 1); MT[:, 3] = s * s * (1.6 - .6 * s)
for kind, ids, fr, fc, fs, sg in tags:
    if kind == 'flip': MT[ids, 2] = fr * sg; MT[ids, 1] = .14 * smooth(.55, 1, fc) * smooth(.1, .4, fr)
    if kind == 'fluke': MT[ids, 1] = .16 * smooth(.6, 1, fc)
body = dict(V=V, T=T, C=np.ones((nV, 4)), M=MT, N=N); ao(body, dist=.7, samples=44, power=1.15); sf = Surf(V, T, N, np.concatenate([body['C'], FA], 1), MT); cen = V[T].mean(1)

# ===== patches: bumps and blowhole (sharing the body's pieces), barnacles and pupils (their own pieces) =====
parts, P_isl, P_pc, P_ex, P_bk = [body], [isl], [pc], [ex], [np.ones(len(T), bool)]
def glue(e, k, pc_, ex_, bake=False): parts.append(e); P_isl.append(np.full(len(e['T']), k)); P_pc.append(pc_[e['T']]); P_ex.append(ex_[e['T']]); P_bk.append(np.full(len(e['T']), bake))
def on_body(d, t, sg=1): return sf.near(point(d, np.array([t]))[0] * [sg, 1, 1])
tub = []                                                                                 # (centre on the skin of the +X side, normal, radius) to paint hair dots on the skin
def dome(d, t, sg, r, h, seg=12):
    q = on_body(d, t, sg); mid = t < 1e-6
    if mid: q = (q[0] * [0, 1, 1], unit(q[1] * [0, 1, 1]), *q[2:])
    st = rng.uniform(.9, 1.12); e = patch(sf, q[0], q[1], (0, 0, 1), [((r * 1.6 * st, r * 1.6 / st), 0), ((r * 1.13 * st, r * 1.13 / st), h * .10), ((r * .78 * st, r * .78 / st), h * .52), ((r * .42, r * .42), h * .88), ((0, 0), h)], seg, sink=.0015, phase=0 if mid else rng.random(), flush=2)
    up_ = e['C'][:, 11].mean() <= TM; a, b = (4, 5) if up_ else (6, 7); fa = e['C'][:, 4:]; e['C'] = e['C'][:, :4]; e['dome'] = True; glue(e, FT_ if up_ else FL_, np.stack([fa[:, a - 4], fa[:, b - 4]], -1), np.stack([fa[:, 6], fa[:, 7], fa[:, 0] * 0 + 9], -1)); p = q[0] * [abs(sg), 1, 1]; tub.append((np.abs(q[0][0]), q[0][1], q[0][2], r, d, t, sg)); return q[0] + q[1] * h, q[1], r
knob = []
for d in (.16, .38, .62, .88, 1.16, 1.46, 1.78, 2.08): knob.append(dome(d, 0, 1, .064 + .012 * rng.random(), .040))
plan = [(d, TM * (.80 + .03 * rng.normal()), .06) for d in np.arange(.36, 2.35, .235) + rng.normal(0, .03, 9)] + [(d, TM * (.44 + .05 * rng.normal()), .05) for d in np.arange(.5, 2.1, .36) + rng.normal(0, .05, 5)] + [(d, lo_(.034 + .008 * rng.normal()), .058) for d in np.arange(.48, 2.5, .27) + rng.normal(0, .035, 8)] + [(d + rng.normal(0, .03), lo_(.085 + .02 * rng.random()), .052) for d in (.2, .34, .55, .8, 1.15)]
for d, t, r in plan:                                                                     # both sides are almost symmetric, shifted slightly
    k = (.85 + .35 * rng.random()) * lerp(.72, 1, float(smooth(.3, 1, d))); mq = point(d, np.array([TM]))[0]; go = .006 if t > TM else -.006
    while np.linalg.norm(point(d, np.array([t]))[0] - mq) < r * k * 1.6 + .035: t += go                                                  # bumps may not cover the mouth line
    for sg in (1, -1): knob.append(dome(d, t, sg, r * 1.08 * k, r * .66 * k))
blow = []
for sg in (1, -1):
    q = sf.ray((sg * .085, 3, ZN - 2.56), (0, -1, 0)); f = np.array([-sg * .28, 0, 1.]); e = patch(sf, q[0], q[1], f, [((.25, .12), 0), ((.19, .08), .012), ((.15, .045), .026), ((.125, .02), .005), ((0, 0), .004)], 14, sink=.004); fa = e['C'][:, 4:]; e['C'] = e['C'][:, :4]; glue(e, FT_, fa[:, :2], np.stack([fa[:, 6], fa[:, 7], fa[:, 0] * 0 + 9], -1))
    if sg > 0: blow = [*q[0], *unit(f)]
# barnacles: bell-shaped shells with an opening, growing in clusters
RB = [(1., -.32, 1.), (.93, .40, .80), (.66, .80, .56), (.52, .84, .46), (.36, .52, .30), (0, .47, 0)]; RS = [(1., -.32, 1.), (.80, .62, .68), (.52, .84, .46), (0, .47, 0)]; nbar = 0
def barn(p, n, r, M_, big):
    global nbar
    R_, seg = (RB, 9) if big else (RS, 7); n = unit(n + rng.normal(0, .1, 3)); f = unit(np.cross(n, rng.normal(size=3))); g = np.cross(n, f); A_ = np.arange(seg) / seg * 2 * np.pi; V_, O_, idx = [], [], []; hk = rng.uniform(.85, 1.15); var = int(rng.integers(4)); tw = rng.random() * 6.28; ov = rng.uniform(.88, 1.12)
    for rr, h, rho in R_: m = 1 if rr == 0 else seg; an = A_[:m]; idx.append(len(V_) + np.arange(m)); V_ += [p + r * rr * (f * math.cos(x) * ov + g * math.sin(x) / ov) + n * h * hk * r for x in an]; O_ += [(rho * math.cos(x + tw) + 2.12 * (var % 2), rho * math.sin(x + tw) + 2.12 * (var // 2)) for x in an]
    T_ = []
    for A, B in zip(idx, idx[1:]):
        for j in range(seg): k = (j + 1) % seg; T_ += [(A[j], A[k], B[0])] if len(B) == 1 else [(A[j], A[k], B[k]), (A[j], B[k], B[j])]
    e = dict(V=np.array(V_), T=np.array(T_), C=np.ones((len(V_), 4)), M=np.tile(M_, (len(V_), 1)), N=np.full((len(V_), 3), np.nan)); O_ = np.array(O_); glue(e, BARN, O_, np.zeros((len(V_), 3)), True); nbar += 1
clus = []
def colony(q, n, spread, r0=.016, r1=.034, big=.4):
    got = []
    for _ in range(n * 14):
        if len(got) >= n: break
        h = sf.near(q + rng.normal(0, spread, 3)); r = rng.uniform(r0, r1) * (1.08 - .35 * len(got) / n)
        if all(np.linalg.norm(h[0] - g[0]) > (r + g[2]) * .86 for g in got): got.append((h[0], h[1], r)); barn(h[0], h[1], r, h[3], r > lerp(r0, r1, 1 - big))
    clus.append((abs(q[0]), q[1], q[2], spread * 2.2))
for d, t, n, sp in ((.2, .99, 20, .055), (.4, .95, 11, .05), (.66, .985, 8, .045), (1.0, .93, 4, .04), (.3, .80, 5, .04)): colony(on_body(d, t, rng.choice((-1, 1)))[0], n, sp)
for i in rng.choice(np.arange(8, len(knob)), 10, False): p, n, r = knob[i]; h = sf.near(p); barn(p - n * r * .12, n, r * rng.uniform(.42, .66), h[3], True)                                        # barnacles sitting on top of the bumps
for i in rng.choice(np.arange(8, len(knob)), 9, False): colony(knob[i][0] - knob[i][1] * .03, int(rng.integers(2, 5)), .05, .012, .027)
for d, t in ((4.3, .95), (5.1, .7), (3.2, .86), (8.6, .75)): colony(on_body(d, t, rng.choice((-1, 1)))[0], 2, .05, .016, .028)
for kind, ids, fr, fc, fs, sg in tags:
    if kind == 'flip':
        w = np.where((fc < .02) & (fr > .18))[0]
        for t, n in ((.2, 3), (.285, 5), (.375, 7), (.53, 3), (.61, 6), (.76, 4), (.885, 4), (.975, 7)): colony(V[ids[w[np.abs(fr[w] - t).argmin()]]], n if sg > 0 else max(2, n - 1), .035 + .002 * n, .014, .029)
    if kind == 'fluke':
        colony(V[ids[-1]] + [-.03 * sg, 0, .05], 7, .04, .013, .025); w = np.where((fc > .98) & (fr > .3) & (fr < .9))[0]
        for i in rng.choice(w, 2, False): colony(V[ids[i]], 3, .03, .012, .02)
ap = merge_parts(parts[1:]); ao(ap, others=(body,), dist=.3, samples=32); rr = np.concatenate([p['R'] if p.get('dome') else np.full(len(p['V']), -1) for p in parts[1:]]); ap['C'][:, 3] = np.where((rr == 1) | (rr == 2), lerp(ap['C'][:, 3], 1, .5), np.where(rr >= 3, lerp(ap['C'][:, 3], 1, .3), ap['C'][:, 3])); parts = [body, ap]
# pupils
E2 = []
for sg in (1, -1):
    m = np.array([sg, 1, 1]); c0 = (eye_at + eye_n * (top - Rb)) * m; b = ball(c0, Rb, eye_n * m, eye_u * m, [(0, (0, 0, 0), .08)] + [(g, (0, 0, 0), .08, o) for g, o in ((9, 1.), (18, 1.), (27, 1.1), (38, 1.25), (50, 1.4), (66, 1.5))], 18); d = (b['V'] - c0) / Rb; g = np.arccos(np.clip(d @ (eye_n * m), -1, 1)); sd_ = eye_f * m; qx, qy = d @ sd_, d @ (eye_u * m); l = np.hypot(qx, qy) + 1e-9; e = np.stack([g * qx / l, g * qy / l], -1) * Rb; parts.append(b); P_isl.append(np.full(len(b['T']), EYE)); P_pc.append(e[b['T']]); P_ex.append(np.zeros((len(b['T']), 3, 3))); P_bk.append(np.ones(len(b['T']), bool))
W = merge_parts(parts); isl, pc, ex, bk = (np.concatenate(q) for q in (P_isl, P_pc, P_ex, P_bk)); assert len(isl) == len(W['T']) == len(pc) == len(bk); fin = lambda p: (np.asarray(p, float) - CM) * SC; W['V'] = fin(W['V'])
for k in range(10): q = pc[(isl == k) & bk].reshape(-1, 2); print('PIECE', k, len(q) // 3, 'triangles', q.min(0).round(2), q.max(0).round(2), 'size', np.ptp(q, 0).round(2))
Gd, Gt = np.linspace(.02, 13.05, 261), np.linspace(0, 1, 161); GP = fin(np.array([point(d, Gt) for d in Gd])); per = np.array([(np.interp(1, tf, a) - np.interp(lo_(.1), tf, a)) / NP for a in arc])
np.savez(SHOT + '/whale_geo.npz', V=W['V'], T=W['T'], N=W['N'], C=W['C'], M=W['M'], isl=isl, pc=pc, ex=ex, bk=bk, GP=GP, Gd=Gd, Gt=Gt, tub=np.array(tub), clus=np.array(clus), eye=np.array([eye_at, eye_f, eye_u, eye_n]), blow=np.array(blow), dv=dv, per=per, spP=spans['flip'], spU=spans['fluke'], spD=spans['dorsal'], cm=CM, sc=SC, TM=TM, NP=NP, G0=G0, G1=G1, KN=KN)

# ===== PAINTING THE SKIN AND EXPORTING =====
OUT = SHOT + '/out'; info = dict(length=13.5, pivotMain=fin(root), pivotSecond=fin([0, (TOP(11.95) + BOT(11.95)) / 2, ZN - 11.95]), eye=fin(eye_at + eye_n * top), tris=len(W['T'])); print('TOTAL', len(W['T']), 'length', np.ptp(W['V'][:, 2]), 'body', len(T), 'bumps', len(tub), 'barnacles', nbar, info)
if 'mesh' not in ARGS:
    import whale_skin, shutil
    sk_ = whale_skin.Skin(dict(np.load(SHOT + '/whale_geo.npz', allow_pickle=True))); cI, nI_ = sk_.paint(); vertex_paint(W, W['T'], sk_.uvc, whale_skin.dec(cI).astype(np.float32), nI_[..., 2:]); ob = solid('whale', W); dress(ob, W['T'], sk_.uvc, whale_skin.SIZE); info['tris'] = tris(ob)
    export_uv(OUT + '/whale.glb', ob); whale_skin.jpg(OUT + '/whale_c.jpg', cI); whale_skin.jpg(OUT + '/whale_n.jpg', nI_)
    if 'final' in ARGS:
        for f in ('whale.glb', 'whale_c.jpg', 'whale_n.jpg'): shutil.copyfile(f'{OUT}/{f}', f'{MODELS}/{f}')
        note('whale', info)
