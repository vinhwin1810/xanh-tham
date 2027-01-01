"""Spinner dolphin (Stenella longirostris), 2.0 m long (dolphin.glb). The outline and the three bands of colour (dark cape, grey side, white belly) were measured from side photographs.
Grid columns run exactly along the edges of the colour bands, the mouth line and the eye-to-flipper stripe, so the bands are sharp even with few triangles.
_MAT.z = flippers (signed), _MAT.w = flukes (0 at the stalk to 1 at the tips), as for the whale."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
reset(); rng = np.random.default_rng(5); TM = .5; G = np.linspace(0, 1, 161)

# ===== BODY: d = distance from the tip of the beak =====
smax = lambda a, b, k: (a + b + np.sqrt((a - b) ** 2 + k * k)) / 2
late = lambda f, d0, s: lambda d: np.where(np.asarray(d) < d0, f(d0) - s * (d0 - np.asarray(d)), f(d))                                          # a steep drop just ahead of d0: where the forehead meets the beak it forms a crease
bT = spline([0, .012, .03, .08, .13, .18, .24, .3], [.003, .0100, .0132, .0168, .0205, .0258, .032, .035], np.sqrt); bW = spline([0, .012, .03, .08, .13, .18, .24, .3], [.002, .0105, .0142, .0172, .0200, .0240, .029, .030], np.sqrt)
mT = late(spline([.182, .195, .212, .235, .27, .31, .36, .43, .53, .66, .8, .94, 1.08, 1.2, 1.35, 1.5, 1.63, 1.73, 1.80, 1.85, 1.885, 1.92], [.0270, .0440, .0610, .0775, .0955, .1105, .1245, .1395, .1545, .1665, .1710, .1680, .1560, .1395, .1125, .0845, .0620, .0470, .0360, .0265, .0170, .0085]), .182, 2.)
mW = late(spline([.180, .195, .215, .245, .285, .335, .40, .49, .61, .75, .9, 1.05, 1.18, 1.3, 1.42, 1.55, 1.66, 1.75, 1.81, 1.86, 1.92], [.0200, .0335, .0480, .0640, .0805, .0965, .1125, .1275, .1395, .1440, .1390, .1230, .1010, .0785, .0570, .0385, .0275, .0225, .0215, .0195, .0090]), .180, 1.5)
T_ = lambda d: np.where(np.asarray(d) < .3, smax(bT(d), mT(d), .0035), mT(d)); W_ = lambda d: np.where(np.asarray(d) < .3, smax(bW(d), mW(d), .0035), mW(d))
B_ = spline([0, .012, .03, .08, .13, .18, .215, .255, .30, .36, .43, .52, .64, .78, .92, 1.05, 1.16, 1.28, 1.40, 1.52, 1.64, 1.73, 1.80, 1.85, 1.885, 1.92], [-.003, -.0095, -.0125, -.0160, -.0200, -.0268, -.0370, -.0520, -.0710, -.0935, -.1130, -.1310, -.1465, -.1540, -.1525, -.1430, -.1255, -.0990, -.0750, -.0550, -.0390, -.0290, -.0200, -.0120, -.0035, .0045], np.sqrt)
Yc = mono([0, .1, .2, .3, .5, .8, 1.1, 1.5, 1.92], [0, .002, .010, .016, .012, .006, .008, .010, .0068]); nT = mono([0, .15, .25, .5, 1.0, 1.35, 1.7, 1.92], [2.1, 2.1, 2.25, 2.1, 2.0, 1.85, 1.6, 1.45]); nB = mono([0, .15, .3, .6, 1.0, 1.35, 1.7, 1.92], [2.2, 2.2, 2.15, 2.1, 2.0, 1.85, 1.6, 1.45])
def sect(d): w, t, b, y = max(float(W_(d)), 1e-4), float(T_(d)), float(B_(d)), float(Yc(d)); up = quarter(w, max(t - y, 1e-4), float(nT(d))); lo = quarter(w, max(y - b, 1e-4), float(nB(d)))[::-1] * [1, -1]; return by_arc(up + [0, y], G), by_arc(lo + [0, y], G)
def point(d, t, hx=0):
    U, L = sect(d); t = np.asarray(t, float); u, q, up = np.clip(t / TM, 0, 1), np.clip((t - TM) / (1 - TM), 0, 1), t <= TM; f = lambda s_: np.stack([np.where(up, np.interp(u + s_, G, U[:, k]), np.interp(q + s_, G, L[:, k])) for k in (0, 1)], -1); A = f(0); g = f(.012) - f(-.012); a = np.abs(t - TM) < 1e-9
    if a.any(): g[a] = np.array([0, -1.0])
    g = unit(g); n = np.stack([-g[:, 1], g[:, 0]], -1); n[t <= 1e-9] = (0, 1); n[t >= 1 - 1e-9] = (0, -1); A = A + n * (np.zeros(len(t)) + hx)[:, None]; A[(t <= 1e-9) | (t >= 1 - 1e-9), 0] = 0; return np.stack([A[:, 0], A[:, 1], np.full(len(t), -d)], -1)
def t_at(d, y): U, L = sect(d); ys = np.r_[U[:, 1], L[1:, 1]]; return float(np.interp(-y, -ys, np.r_[G * TM, TM + (1 - TM) * G[1:]]))                                 # height y on the ring d -> parameter t

# ===== LINES: mouth, edge of the cape, eye-to-flipper stripe, edge of the white belly (height by d) =====
MB = .266; yM = spline([0, .06, .12, .185, .225, .25, .266], [0, .0005, .002, .0035, .0060, .0100, .0145]); yS = spline([.266, .30, .336, .375, .43, .49, .56], [.0125, .0100, .0015, -.0135, -.0395, -.0620, -.070]); hS = mono([.266, .30, .336, .375, .43, .48, .56], [.0030, .0032, .0036, .0060, .0100, .0125, .0130])
yC = spline([0, .08, .15, .19, .22, .26, .31, .38, .47, .58, .72, .87, 1.0, 1.12, 1.25, 1.4, 1.55, 1.91], [.0045, .0085, .0125, .0170, .0290, .0480, .0610, .0660, .0640, .0550, .0420, .0340, .0360, .0480, .0660, .0760, .0600, .020])
yB = spline([0, .08, .15, .20, .25, .30, .36, .42, .48, .56, .70, .85, 1.0, 1.12, 1.22, 1.4, 1.55, 1.91], [-.0045, -.0080, -.0110, -.0120, -.0160, -.0290, -.0520, -.0740, -.0900, -.0950, -.0920, -.0920, -.0945, -.1000, -.0980, -.060, -.038, -.008])
hw = lambda d: lerp(.0016, .0055, smooth(.16, .27, d)); K = 23; IDX = [0, 6, 7, 11, 12, 13, 14, 16, 17, 22]
def cols(d):
    """Positions of the 23 columns of the ring d (0 = spine, 22 = middle of the belly) and the extra bulge at the lips"""
    a = [0.] + [t_at(d, y) for y in (float(yC(d)) + hw(d), float(yC(d)) - hw(d))]; m = float(yM(d)) if d <= MB else None; g = float(smooth(MB + .004, MB - .03, d)); lp = lerp(.0012, .0024, g); hx = np.zeros(K)
    if m is not None: q = [m + lp, m, m - lp, m - lp - .0024]
    else: s, h = float(yS(min(d, .56))), float(hS(min(d, .56))); q = [s + h + .0035, s + h - .0010, s - h + .0010, s - h - .0035 - .0100 * float(bump((d - .304) / .034))]
    b = [t_at(d, y) for y in q]; e = [t_at(d, float(yB(d)) + .0045), t_at(d, float(yB(d)) - .0045), 1.]; A = np.array(a + b + e); A[1] = max(A[1], .16); A[2] = max(A[2], A[1] + .03); A[-2] = min(A[-2], .90); A[-3] = min(A[-3], A[-2] - .03)
    w = float(smooth(.52, .68, d)); ev = np.interp(IDX[3:7], [IDX[2], IDX[7]], [A[2], A[7]]); A[3:7] = lerp(A[3:7], ev, w); 
    for i in range(1, len(A)): A[i] = max(A[i], A[i - 1] + .006)
    A = A / A[-1]
    if m is not None: st = float(smooth(.0, .02, d)) * g; hx[12] = -.0026 * st - .0006; hx[11] = .0007 * st; hx[13] = .0006 * st; hx[10] = .0003 * st
    return np.interp(np.arange(K), IDX, A), hx
D = np.r_[.0025, .008, .017, .030, .048, .070, .094, .118, .140, .158, .171, .180, .187, .194, .203, .214, .227, .241, .255, .266, .274, .288, .303, .319, .336, .354, .375, .398, .424, .451, .476, .502, .528, .554, .582, .615, .655, .70, .745, .79, .835, .88, .925, .97, 1.012, 1.052, 1.095, 1.14, 1.19, 1.24, 1.29, 1.34, 1.39, 1.44, 1.49, 1.54, 1.59, 1.64, 1.69, 1.735, 1.77, 1.80, 1.83, 1.86, 1.884, 1.900]
sk = Skin(); rings, ts, tt, dd = [], [], [], []; H = np.linspace(0, 1, K); full = np.r_[H, 2 - H[-2:0:-1]]
few = np.array([0, 2, 4, 6, 7, 9, 11, 12, 13, 14, 16, 17, 19, 22]); jj = []                                                                                              # the beak is small: fewer columns
for d in D:
    h_, hx = cols(d); u = few if d < .176 else np.arange(K); h_, hx = h_[u], hx[u]; P = point(d, h_, hx); rings.append(sk.add(np.concatenate([P, P[-2:0:-1] * [-1, 1, 1]]))); ts.append(np.r_[H[u], 2 - H[u][-2:0:-1]]); q = np.r_[h_, 2 - h_[-2:0:-1]]; tt.extend(q); dd.extend([d] * len(q)); jj.extend(np.r_[u, u[-2:0:-1]])
n = len(full); mirror = {r[j]: r[(len(r) - j) % len(r)] for r in rings for j in range(len(r))}; jj = np.array(jj)
near = lambda d: int(np.abs(D - d).argmin()); skip, tags = [], []; other = lambda q: [(i, (n - 1 - j) % n) for i, j in q]
base = Skin(); base.V = sk.V.copy(); base.grid(rings, ts); bN = vnormals(sk.V, base.tris())
def fin(i0, i1, j0, j1, secs, zt, c, sd, kind, fil=3, tip=None, pair=True, k0=1., k1=.9):
    Lp, s_ = hole(rings, i0, i1, j0, j1); skip.extend(s_ + (other(s_) if pair else [])); nv, F, Tn, _ = limb(sk.V[Lp], bN[Lp], secs, fil=fil, k0=k0, k1=k1, tip=tip); M = len(Lp); z = np.r_[[zt[0] * (q / (fil + 1)) ** 2 for q in range(1, fil + 1)], zt, 1.0]; nr = len(z) - 1; fr, fc, fs = np.r_[np.repeat(z[:-1], M), 1], np.r_[np.tile(c, nr), .5], np.r_[np.tile(sd, nr), 0]
    for sg, L_ in (((1, Lp), (-1, np.array([mirror[i] for i in Lp]))) if pair else ((1, Lp),)): tags.append((kind, plug(sk, L_, nv * [sg, 1, 1], F, Tn, sg < 0), fr, fc, fs, sg))
    return sk.V[Lp].mean(0)
cen = lambda i0, i1, j0, j1: sk.V[hole(rings, i0, i1, j0, j1)[0]].mean(0)

# ===== FINS =====
# flippers: curved like a sickle, pointed
i0, i1, j0, j1 = near(.451), near(.554), 12, 16; c, sd = foil_map(i1 - i0, j1 - j0, .07, .94); rP = cen(i0, i1, j0, j1); LF = .285; tP = np.r_[.10, .17, .25, .34, .44, .54, .64, .74, .83, .91, .97]
eL, eT = spline([0, .15, .35, .55, .75, .9, 1], [.050, .051, .049, .040, .0265, .0125, .001]), spline([0, .12, .3, .5, .7, .88, 1], [-.051, -.050, -.049, -.0385, -.0235, -.0105, -.003]); tH = spline([0, .2, .5, .8, 1], [.036, .025, .0155, .0075, .002])
def ax(t): g = np.linspace(0, max(t, 1e-6), 40); p, q = np.radians(30 + 30 * g ** 1.2), np.radians(40 - 16 * g); v = np.stack([np.cos(p) * np.cos(q), -np.sin(q), -np.sin(p) * np.cos(q)], -1); return rP + [.004, -.002, .004] + (v[:-1] + v[1:]).sum(0) / 2 * LF * max(t, 1e-6) / 39, v[-1], p[-1]
secs = []
for t in tP: P, v, p = ax(t); e = np.array([math.sin(p) * .45, 0, 1.0]); e = unit(e - v * np.dot(e, v) * .75); up = unit(np.cross(e, v)); up = up if up[1] > 0 else -up; secs.append(foil(P + e * float(eL(t)), P + e * float(eT(t)), up, float(tH(t)), c, sd, camber=.004 * (1 - t), edge=.0016))
rootP = fin(i0, i1, j0, j1, secs, tP, c, sd, 'pec', 3, ax(1.0)[0])
# dorsal fin: tall, a triangle curved slightly back. (height, leading edge, trailing edge, thickness)
i0, i1 = near(.835), near(1.14); c, sd = foil_map(i1 - i0, 2, .06, .95); y0 = float(T_(.95)); rows = [(.010, .856, 1.096, .040), (.027, .879, 1.069, .031), (.048, .902, 1.0535, .0255), (.072, .926, 1.047, .0215), (.097, .9495, 1.0455, .0178), (.121, .971, 1.0465, .0140), (.143, .9905, 1.049, .0106), (.161, 1.0075, 1.0525, .0078), (.174, 1.0215, 1.056, .0056), (.182, 1.0325, 1.0583, .0040), (.187, 1.0420, 1.0595, .0026)]
zD = np.array([r[0] for r in rows]) / .19 * .9 + .08; fin(i0, i1, -1, 1, [foil(np.array([0, y0 + h, -a]), np.array([0, y0 + h, -b]), np.array([-1, 0, 0.]), th, c, sd, edge=.0014) for h, a, b, th in rows], zD, c, sd, 'dor', 3, np.array([0, y0 + .1895, -1.0545]), False)
# flukes
i0, i1, j0, j1 = near(1.77), near(1.900), 8, 15; c, sd = foil_map(i1 - i0, j1 - j0, .07, .95); xs = np.r_[.030, .044, .060, .077, .096, .116, .137, .158, .178, .196, .211, .223, .232, .238]
dL = spline([.0, .024, .052, .09, .134, .177, .212, .234, .241], [1.742, 1.772, 1.801, 1.833, 1.868, 1.905, 1.943, 1.974, 1.990]); dT = spline([0, .02, .034, .050, .07, .1, .134, .177, .212, .234, .241], [1.8975, 1.9080, 1.9165, 1.9235, 1.9285, 1.9325, 1.9380, 1.951, 1.973, 1.992, 1.998]); tF = mono([0, .034, .06, .12, .18, .225, .241], [.034, .0225, .0170, .0118, .0072, .0038, .0016]); yF = lambda x: .0065 + .012 * (x / .24) - .010 * (x / .24) ** 2
fin(i0, i1, j0, j1, [foil((x, yF(x), -float(dL(x))), (x, yF(x) + .001, -float(dT(x)) - .0012 * math.sin(x * 210)), (0, 1, 0), float(tF(x)), c, sd, edge=.0016) for x in xs], xs / .241, c, sd, 'fluke', 3, np.array([.2415, yF(.241), -1.998]))

# ===== EYES =====
def on(p):
    d, y = -p[2], p[1]; f = lambda d_, y_: point(d_, np.array([t_at(d_, y_)]))[0]; e = .003; q = f(d, y); m = unit(np.cross(f(d + e, y) - f(d - e, y), f(d, y + e) - f(d, y - e))); return q, m * np.sign(m[0])
sg_ = 24; Rb, top = .0150, .0036; bh = lambda o: top - Rb + np.sqrt(np.maximum(1e-9, Rb ** 2 - (o ** 2).sum(1))); r6 = oval(.0118, .0068, sg_, 1.16, -.0003); ud = lambda a, b: updown(sg_, a, b)
lids = [(oval(.0285, .0215, sg_, 1, .0008), 0, 0), (oval(.0232, .0160, sg_, 1, .0010), ud(.0018, .0006), .2), (oval(.0196, .0122, sg_, 1.04, .0008), ud(.0008, .0000), .6), (oval(.0160, .0092, sg_, 1.10, .0003), ud(.0036, .0022), 1), (oval(.0136, .0076, sg_, 1.16), ud(.0041, .0026), 1), (r6, bh(r6) + .0003, 1)]
Le, s_ = hole(rings, near(.274), near(.336), 7, 14); skip += s_ + other(s_); eA, eN, eF, eU, eI = socket(sk, (Le, np.array([mirror[i] for i in Le])), on, (.08, .0245, -.3045), (0, -.12, 1), lids, sg_); tags += [('eye', ids, np.repeat(np.arange(len(lids) + 1), sg_), None, None, s1) for ids, s1 in zip(eI, (1, -1))]
sk.grid(rings, ts, skip); nose = sk.add([(0, .0002, 0)])[0]; sk.fan(rings[0], nose); ce_ = np.array([0, .0068, 0]); q_ = sk.V[rings[-1]]; e1 = sk.add((q_ - ce_) * [.72, .80, 0] + ce_ + [0, 0, -1.9022]); e2 = sk.add((q_ - ce_) * [.36, .46, 0] + ce_ + [0, 0, -1.9043]); tail = sk.add([(0, .0068, -1.9049)])[0]     # the end of the tail stalk, rounded between the flukes
sk.grid([rings[-1], e1, e2], [ts[-1]] * 3); sk.fan(e2, tail, True)
V, T = sk.V, sk.tris(); N = vnormals(V, T); nb = len(tt); t_, d_ = np.full(len(V), -1.0), np.zeros(len(V)); t_[:nb] = tt; t_ = np.where(t_ > 1, 2 - t_, t_); d_[:nb] = dd; d_[nb:] = -V[nb:, 2]; n1, n2, n3 = fbm(V, 3, 3, 1), fbm(V, 9, 3, 2), fbm(V, 32, 2, 4); x, y = np.abs(V[:, 0]), V[:, 1]

# ===== COLOUR =====
cape, cap2, side, sid2, bel, dark, blk = (srgb(h) for h in ('#2e353e', '#3e4751', '#9aa5ac', '#7d8992', '#ebeae4', '#262c33', '#12161a')); one = np.ones((len(V), 1))
dc = np.minimum(d_, 1.91); yc_, yb_ = yC(dc), yB(dc); fl = mix(side * one, sid2, np.clip(.35 + .9 * n1 + .3 * n2, 0, 1)[:, None]); tl = smooth(1.05, 1.55, dc); fl = mix(fl, mix(cap2, sid2, .35), (.85 * tl)[:, None])                                          # the sides darken towards the tail stalk
cp = mix(cape * one, cap2, np.clip(.35 + .8 * n1 + .4 * n2, 0, 1)[:, None]); w = smooth(-.8, .8, (y - yc_ + .0010 * n2 * (d_ > .25)) / hw(d_)); C = mix(fl, cp, w[:, None])
bl = np.where(d_ < .2, smooth(yb_ + .003, yb_ - .003, y), smooth(yb_ + .0040, yb_ - .0040, y)) * smooth(1.30, 1.08, dc + .05 * n1); C = mix(C, mix(bel * one, side, np.clip(.05 + .25 * n2, 0, .3)[:, None]), bl[:, None])
C = mix(C, side * 1.06, (.45 * np.exp(-((y - yc_ + .020) / .014) ** 2) * smooth(.36, .5, dc) * smooth(1.25, .95, dc))[:, None])                                                                                                                                     # a pale streak under the edge of the cape
bk = d_ < .30; C = np.where(bk[:, None], mix(C, sid2, (.75 * smooth(yM(np.minimum(d_, MB)) - .001, yM(np.minimum(d_, MB)) + .002, y) * (1 - w) * smooth(.27, .18, d_))[:, None]), C)                                                              # the upper beak is medium grey
jS = np.zeros(len(V)); 
for i in range(nb):
    k, d = jj[i], dd[i]
    if d <= MB: jS[i] = {11: .5, 12: 1, 13: .6}.get(k, 0)
    elif k in (12, 13): jS[i] = float(smooth(.555, .50, d)) * (.35 if k == 13 and d < .28 else 1)
C = mix(C, dark, np.clip(jS, 0, 1)[:, None]); brg = np.exp(-((y - lerp(.019, .0245, np.clip((d_ - .2) / .1, 0, 1))) / .0075) ** 2) * smooth(.190, .215, d_) * smooth(.30, .28, d_); C = mix(C, dark, (.8 * brg)[:, None])                       # a dark ring around the eye and the eye-to-beak stripe
C = mix(C, blk, (smooth(.034, .010, d_ + .004 * n3) * .92)[:, None]); C *= (1 + .05 * n3 + .04 * n2)[:, None]; MT = np.zeros((len(V), 4)); MT[:, 0] = .44 + .04 * n2; s = np.clip((d_ - 1.735) / (2.0 - 1.735), 0, 1); MT[:, 3] = s * s * (1.6 - .6 * s)
for kind, ids, fr, fc, fs, s1 in tags:
    k = n2[ids]
    if kind == 'eye': 
        a_ = np.tile(np.arange(sg_) / sg_ * 360, len(lids) + 1); df = lambda c_: np.abs((a_ - c_ + 180) % 360 - 180); ln = np.maximum(smooth(28, 10, df(214)), .8 * smooth(36, 12, df(352))); q = np.array([.0, .26, .72, .86, .9, .92, .95])[fr]; C[ids] = mix(fl[ids], dark * .85, np.maximum(q, ln * .95)[:, None]); C[ids] *= np.array([1, 1, 1, .85, 1.25, 1.15, .5])[fr][:, None]; MT[ids[fr >= 5], 0] = .25; continue
    c0 = mix(cape * np.ones((len(ids), 1)), cap2, np.clip(.4 + .8 * k, 0, 1)[:, None])
    if kind == 'pec': c0 = mix(c0, blk, (.5 * smooth(.90, 1., fc) * smooth(.2, .5, fr) + .45 * smooth(.06, .0, fc) * smooth(.1, .3, fr))[:, None]); c0 = mix(c0, side, (.22 * (fs < 0) * smooth(.15, .4, fr))[:, None]); c0 = mix(mix(dark, fl[ids], smooth(.35, .8, fc)[:, None]), c0, smooth(.0, .20, fr)[:, None]); MT[ids, 2] = fr * s1; MT[ids, 1] = .10 * smooth(.3, .8, fr) * smooth(.3, .8, fc)
    if kind == 'dor': c0 = mix(c0, sid2, (.55 * np.exp(-((fc - .52) / .24) ** 2) * smooth(.12, .3, fr) * smooth(1.0, .7, fr))[:, None]); c0 = mix(c0, dark, (.8 * smooth(.9, 1., fc) + .6 * smooth(.08, 0, fc))[:, None]); c0 = mix(C[ids], c0, smooth(.02, .14, fr)[:, None]); MT[ids, 1] = .10 * smooth(.3, .8, fr)
    if kind == 'fluke': c0 = mix(c0, sid2, (.35 * np.exp(-((fc - .5) / .22) ** 2) * smooth(.15, .35, fr) * smooth(.95, .6, fr))[:, None]); c0 = mix(c0, blk, (.55 * smooth(.88, 1., fc) + .35 * smooth(.06, 0, fc))[:, None]); c0 = mix(C[ids], c0, smooth(.02, .2, fr)[:, None]); MT[ids, 1] = .12 * smooth(.3, .9, fr) * smooth(.4, .9, fc)
    C[ids] = c0
body = dict(V=V, T=T, C=np.concatenate([np.clip(C, .003, .9), np.ones((len(V), 1))], 1), M=MT, N=N); ao(body, dist=.18, samples=44, power=1.1); sf = Surf(V, T, N, body['C'], MT); parts = [body]
# a crescent-shaped blowhole, the pupil
q = sf.ray((0, 1, -.322), (0, -1, 0)); a = np.arange(14) / 14 * 2 * np.pi; cr = lambda A, B, h: (np.stack([A * np.cos(a) - .010 * (np.sin(a) * B / .020) ** 2 + .004, B * np.sin(a)], -1), h); e = patch(sf, q[0], unit(q[1] * [0, 1, 1]), (0, 0, 1), [cr(.0165, .0290, 0), cr(.0105, .0225, .0009), cr(.0058, .0180, -.0002), ((0, 0), -.0006)], 14, sink=.0006, lift=.08)
e['C'][e['R'] == 1, :3] *= .9; e['C'][e['R'] >= 2, :3] = blk; parts.append(e)
for s1 in (1, -1): m = np.array([s1, 1, 1]); parts.append(ball((eA + eN * (top - Rb)) * m, Rb, eN * m, eU * m, [(0, srgb('#020203'), .08), (10, srgb('#020203'), .08, 1.45), (13, srgb('#1a100a'), .08, 1.4), (24, srgb('#38241a'), .08, 1.1), (33, srgb('#1d1512'), .08, 1.1), (50, srgb('#3a3432'), .1, 1.3), (66, srgb('#181616'), .12, 1.3)], 16))
W = merge_parts(parts); cm, vol = centroid(V, T); off = np.array([0, cm[1], cm[2]]); W['V'] = W['V'] - off; ob = solid('dolphin', W); nt = tris(ob); piv2 = np.array([0, float(T_(1.735) + B_(1.735)) / 2, -1.735]); info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=rootP - off, pivotSecond=piv2 - off, eye=eA + eN * top - off, tris=nt); print('TOTAL', nt, 'body', len(T), 'volume', round(vol, 4), info)
if 'draft' in ARGS: export(SHOT + '/out/dolphin.glb', [ob])
if 'view' not in ARGS and 'draft' not in ARGS: ship('dolphin', ob, info)
E = np.array(info['eye']); VW = dict(all=dict(views=(('3q', 40, 18), ('side', 90, 3), ('top', .01, 89), ('below', 45, -35)), size=(1400, 900)), side=dict(views=(('s', 90, 2),), cols=1, size=(1400, 700), dist=3.0), q=dict(views=(('q', 45, 15),), cols=1, size=(1400, 850), dist=2.7),
    head=dict(views=(('h1', 90, 0), ('h2', 35, 12), ('h3', 0, 4), ('h4', 55, -35)), target=E * [0, 1, 1] + [0, .0, .02], dist=1.0, size=(1400, 900)), eye=dict(views=(('e', 78, 4),), target=E * [.6, 1, 1], dist=.36, cols=1, size=(1100, 800)), tail=dict(views=(('t', 150, 35), ('t2', 90, 5), ('t3', 180, 70), ('t4', 150, -30)), target=np.array([0, .02, -.98]), dist=1.0, cols=2, size=(1400, 900)), dor=dict(views=(('d', 90, 8), ('d2', 150, 25)), target=np.array([0, .2, -.13]), dist=.9, cols=2, size=(1400, 600)), mouth=dict(views=(('m', 90, 0), ('m2', 60, 12)), target=E * [.3, 0, 1] + [0, -.005, .16], dist=.42, cols=2, size=(1400, 600)))
if 'fill' in ARGS: L = bpy.data.lights.new('fill', 'SUN'); L.energy = 1.5; o = bpy.data.objects.new('fill', L); o.rotation_euler = (math.radians(160), .3, 0); bpy.context.scene.collection.objects.link(o)
for k in ARGS:
    if k in VW: preview(f'{SHOT}/dolphin_{k}.png', [ob], **VW[k])
