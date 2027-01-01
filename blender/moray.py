"""Giant moray (Gymnothorax javanicus), the part that sticks out of its hole is 0.9 m long: the base at z = 0, the tip of the snout at z = 0.9 (moray.glb). The proportions of the head, eyes, gills and spots come from real photographs.
The skin unrolls into (a, d): a = around from the spine (0) down to the belly (±A), d = from the tip of the snout back; leopard spots are scattered and then triangulated with constraints (CDT), so their edges are sharp and bending opens no gaps.
The mouth is the line a = ±S0 from the snout to the corner, with its vertices split in two; the lower jaw is already open by about 9 degrees around the hinge pivotSecond.
_MAT.z = z / 0.9 (0 at the base, 1 at the head), _MAT.w = 1 on the lower jaw, fading out behind the throat."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
from mathutils.geometry import delaunay_2d_cdt
reset(); rng = np.random.default_rng(41); LEN, S0, D0, DC, DE, AF = .900, .110, .0035, .086, .212, .0060; A = 2 * S0; TH = math.radians(9.5)

# ===== SHAPE: top of the back, widest level (the mouth line at the head), belly, half width =====
yT = spline([0, .0035, .010, .022, .034, .046, .060, .076, .095, .120, .150, .190, .240, .320, .450, .650, .900], [-.0040, .0045, .0110, .0180, .0235, .0300, .0395, .0530, .0690, .0850, .0950, .0995, .0985, .0920, .0860, .0815, .0770], np.sqrt)
yB = spline([0, .0035, .010, .022, .040, .060, .086, .120, .170, .240, .330, .500, .900], [-.0130, -.0190, -.0242, -.0300, -.0378, -.0480, -.0600, -.0730, -.0840, -.0880, -.0845, -.0800, -.0770], np.sqrt)
yC = mono([0, .008, .022, .045, .086, .130, .190, .260, .900], [-.0112, -.0108, -.0112, -.0138, -.0215, -.0190, -.0090, -.0010, 0]); WD = spline([0, .0035, .010, .022, .040, .060, .086, .120, .165, .225, .320, .500, .900], [.0, .0082, .0132, .0180, .0225, .0285, .0370, .0480, .0565, .0585, .0540, .0510, .0475], np.sqrt)
nU, nL = mono([0, .04, .09, .15, .25, .9], [2.0, 2.1, 2.15, 2.35, 2.1, 2.05]), mono([0, .05, .12, .25, .9], [2.0, 2.1, 2.3, 2.1, 2.05]); HF = lambda d: .0215 * smooth(.150, .300, d) * (1 + .05 * np.sin(np.asarray(d) * 61) + .04 * np.sin(np.asarray(d) * 143 + 1))
HG = np.array([0, float(yC(DC)), LEN - DC - .002])                                         # the hinge of the jaw
_t = np.linspace(0, np.pi / 2, 41)
def arc(q, W, H, n):
    x, y = W[:, None] * np.sin(_t) ** (2 / n[:, None]), H[:, None] * np.cos(_t) ** (2 / n[:, None]); s = np.concatenate([np.zeros((len(q), 1)), np.cumsum(np.hypot(np.diff(x), np.diff(y)), 1)], 1); L = s[:, -1]; f = [(np.interp(q[i], s[i] / L[i], x[i]), np.interp(q[i], s[i] / L[i], y[i])) for i in range(len(q))]; return (*np.array(f).reshape(-1, 2).T, L)
def wmask(a, d, low): v = np.abs(a) / A; dl = .035 + 1.6 * np.maximum(d - DC, 0); fv = np.where(d < DC - 1e-6, low * 1., smooth(.5 - dl, .5 + dl, v)); return fv * smooth(DE, .068, d)
def swing(P, w, th=TH): c, s = np.cos(th * w), np.sin(th * w); y, z = P[:, 1] - HG[1], P[:, 2] - HG[2]; return np.stack([P[:, 0], HG[1] + y * c - z * s, HG[2] + y * s + z * c], -1)
def pos(a, d, low=None, fin=1., open_=True):
    a, d = np.asarray(a, float), np.asarray(d, float); v = np.abs(a) / A; low = v > .5 if low is None else np.asarray(low, bool); yt, yc, yb, W = yT(d), yC(d), yB(d), WD(d); q = np.clip(np.where(low, (1 - v) / .5, v / .5), 0, 1)
    x, y, _ = arc(q, W, np.where(low, yc - yb, yt - yc), np.where(low, nL(d), nU(d))); y = np.where(low, yc - y, yc + y); g = smooth(DC + .004, DC - .016, d)                                    # g: the lips curl inwards, only where there is a mouth
    x = x - g * .0030 * smooth(.80, 1, q) ** 2 + g * .0011 * bump((q - .84) / .15); y = y + np.where(low, -1, 1) * 0 * g
    x = x + .0038 * bump((d - .150) / .075) * bump((v - .27) / .20) + .0022 * bump((d - .205) / .07) * bump((v - .72) / .2); y = y - .0030 * np.exp(-(x / .0095) ** 2) * bump((d - .125) / .055) * ~low      # jaw muscles bulging on both sides, a groove down the middle of the head
    t = np.clip(1 - np.abs(a) / AF, 0, 1) * fin; y = y + HF(d) * t; dd = d + low * .0055 * np.clip(1 - d / DC, 0, 1) ** 1.5; P = np.stack([x * np.sign(a), y, LEN - dd], -1); return swing(P, wmask(a, d, low)) if open_ else P
_g = np.r_[np.linspace(.0035, .12, 60), np.linspace(.13, .9, 40)]; _su = arc(np.ones(100), WD(_g), yT(_g) - yC(_g), nU(_g))[2]; _sl = arc(np.ones(100), WD(_g), yC(_g) - yB(_g), nL(_g))[2]
def mu(a, d): return np.where(np.abs(a) / A > .5, np.interp(d, _g, _sl), np.interp(d, _g, _su)) / S0                                                                                         # how many real metres 1 unit of a is

# ===== CONSTRAINTS =====
def rows(d0, d1, f): r = [d0]; [r.append(r[-1] + f(r[-1])) for _ in range(400) if r[-1] < d1]; r = np.array(r[:-1] if len(r) > 2 else r); return d0 + (r - d0) * (d1 - d0) / (r[-1] - d0)
stp = lambda d: float(np.interp(d, [0, .05, .12, .25, .9], [.0055, .0085, .0135, .0225, .0290])); DM = np.array([D0, .0075, .0130, .0200, .0280, .0370, .0460, .0550, .0640, .0720, .0790, DC]); DV = rows(D0, LEN, stp); DU = np.r_[rows(D0, .150, stp)[:-1], rows(.150, LEN, lambda d: .023)]
fa = np.array([-1, -.85, -.68, -.5, -.36, -.18, 0, .18, .36, .5, .68, .85, 1]) * A; ba = np.linspace(-A, A, 19); ba[np.abs(ba) < 1e-9] = 0
pts, edges, faces = [], [], []
def ccw(q): q = np.asarray(q, float); r = np.roll(q, -1, 0); return q if (q[:, 0] * r[:, 1] - r[:, 0] * q[:, 1]).sum() > 0 else q[::-1]
def put(P): i = len(pts); pts.extend([np.array(p, float) for p in P]); return list(range(i, i + len(P)))
fr = put([(a, D0) for a in fa]); rt = put([(A, d) for d in DV[1:-1]]); bs = put([(a, LEN) for a in ba[::-1]]); lt = put([(-A, d) for d in DV[1:-1][::-1]]); faces.append(fr + rt + bs + lt); chain = lambda I: edges.extend(zip(I[:-1], I[1:]))
for s, k in ((1, 9), (-1, 3)): chain([fr[k]] + put([(s * S0, d) for d in DM[1:]]))         # the mouth line
LW = lambda d: .0046 / float(mu(S0 * .99, d)) if d < DC else 0
for s in (1, -1):
    for e in (-1, 1): chain(put([(s * (S0 + e * (.0046 / float(mu(S0 * (1 + e * .01), d)) if d > .010 else .32 * S0)), d) for d in DM[1:-1]]))
top_ = [fr[6]] + put([(0, d) for d in DU[1:-1]]) + [bs[9]]; chain(top_); dF = DU[DU > .1499][:-1]
for s in (1, -1): chain(put([(s * AF, d) for d in dF] + [(s * AF, LEN - .0002)]))
nEdge = len(pts)
# ===== SCATTERING SPOTS =====
eyeA = lambda s: s * float(np.interp(0, -(pos(np.linspace(.02, .1, 60), np.full(60, .0415), open_=False)[:, 1] - .0095), np.linspace(.02, .1, 60)))
EY = np.array([eyeA(1), .0415]); GL = np.array([.1130, .2400]); NO = np.array([.5 * EY[0], .0335])
def far(p, q, r): m = float(mu(p[0], p[1])); return math.hypot((p[0] - q[0]) * m, p[1] - q[1]) > r
def blot(p, r, n, el, rot, wob):
    t = (np.arange(n) + rng.uniform(-.09, .09, n)) / n * 2 * np.pi + rng.random() * 6.3; q = r * (1 + wob * rng.uniform(-1, 1, n)); u, w = q * np.cos(t) * el, q * np.sin(t) / el; c, s = math.cos(rot), math.sin(rot); m = float(mu(p[0], p[1])); return np.stack([p[0] + (u * c - w * s) / m, p[1] + (u * s + w * c)], -1)
rad = lambda d: float(np.interp(d, [0, .03, .07, .12, .20, .30, .45, .9], [.0016, .0022, .0033, .0053, .0092, .0136, .0172, .0196])); spots, cen = [], []
_dd = np.linspace(.004, .895, 400); _pw = np.cumsum((np.interp(_dd, _g, _su) + np.interp(_dd, _g, _sl)) / np.array([rad(x) for x in _dd]) ** 2); _pw /= _pw[-1]
def scatter(N, k0, k1, gap, cap, lo=0., hi=1.):
    for _ in range(N):
        d = float(np.interp(rng.random(), _pw, _dd))
        if not lo <= d < hi: continue
        p = np.array([rng.uniform(-A, A), d]); v = abs(p[0]) / A; r = rad(d) * rng.uniform(k0, k1) * (1 - .30 * float(smooth(.72, .95, v))); m = float(mu(p[0], d)); R = r * 1.2
        if d < D0 + R + .003 or d > LEN - R * 1.15 - .003 or (abs(p[0]) - (AF if d > .14 else 0)) * m < R + .003 or (A - abs(p[0])) * m < R + .004: continue
        if d < DC + R + .003 and abs(abs(p[0]) - S0) * m < R + .0066: continue
        s = 1 if p[0] > 0 else -1
        if not far(p, EY * [s, 1], R + .0112) or not far(p, NO * [s, 1], R + .0045) or not far(p, GL * [s, 1], R + .0190): continue
        if .5 < v < .93 and .105 < d < .215 and r > .0046: continue
        if v > .62 and d < .20 and rng.random() < .55: continue
        if cen:
            C_ = np.array(cen); 
            if (np.hypot((C_[:, 0] - p[0]) * m, C_[:, 1] - d) < (C_[:, 2] + r) * 1.08 + gap * r).any(): continue
        cen.append((p[0], d, r)); spots.append(blot(p, r, 5 if r < .0026 else 6 if r < .0060 else 7 if r < .0120 else 8, rng.uniform(1, 1.20), rng.random() * 3.14, .06 + .07 * float(smooth(.006, .015, r))))
        if len(spots) >= cap: break
scatter(40000, .85, 1.22, .22, 999, .26); n0 = len(spots); scatter(26000, .85, 1.25, .36, n0 + 150, 0, .27); n1 = len(spots); scatter(5000, .40, .50, .40, n1 + 12, .2); nS = len(spots); print('spots', n1, nS)
for q in spots: faces.append(put(ccw(q)))
gill = []
for s in (1, -1):
    for ra, rb, n in ((.0150, .0100, 12), (.0074, .0036, 10)): t = np.arange(n) / n * 2 * np.pi; m = float(mu(GL[0], GL[1])); gill.append(len(faces)); faces.append(put(ccw(np.stack([s * (GL[0] + (rb * np.sin(t) + .35 * ra * np.cos(t) * .5) / m), GL[1] + ra * np.cos(t)], -1))))
fold = []
for s in (1, -1):                                                                          # throat wrinkles
    for k, v0 in enumerate((.60, .675, .75, .825, .90)):
        d0, d1 = .118 + .006 * (k % 2), .196 - .007 * abs(k - 1.5); u = np.linspace(0, 1, 5); dd = d0 + (d1 - d0) * u; aa = (v0 + .020 * np.sin(u * 3.0 + k)) * A; hw = .0014 * np.sin(np.pi * np.clip(u, .0, 1)) + .0001; m = mu(aa, dd); up_ = np.stack([aa - hw / m, dd], -1); dn = np.stack([aa + hw / m, dd], -1); pl = np.concatenate([up_, dn[-2:0:-1]]) * [s, 1]
        if any(any(np.hypot((q[:, 0] - w[0]) * .9, q[:, 1] - w[1]).min() < .0022 for w in pl) for q in spots): continue
        fold.append(len(faces)); faces.append(put(ccw(pl)))
have = np.array(pts); ext = []; free = [np.array([s * GL[0], GL[1]]) for s in (1, -1)]
for s in (1, -1):
    for r_, n in ((.0040, 5), (.0082, 9), (.0118, 11)): t = np.arange(n) / n * 2 * np.pi + r_ * 99; m = float(mu(EY[0], EY[1])); free += list(np.stack([s * (EY[0] + r_ * np.sin(t) / m), EY[1] + r_ * np.cos(t)], -1))
have = np.concatenate([have, np.array(free)]); rho = lambda d: float(np.interp(d, [0, .04, .09, .16, .30, .9], [.0050, .0072, .0105, .0150, .0235, .0290]))
for _ in range(14000):
    d = rng.random() ** 1.6 * .89 + .006; p = np.array([rng.uniform(-A, A), d]); m = float(mu(p[0], d)); Q = have if not ext else np.concatenate([have, np.array(ext)])
    if np.hypot((Q[:, 0] - p[0]) * m, Q[:, 1] - d).min() > rho(d) * .92: ext.append(p)
put(free + ext); vo, eo, fo, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], edges, faces, 1, 1e-7, True); P2 = np.array([tuple(v) for v in vo]); F = np.array([tuple(f) for f in fo]); own = np.array([max(o) if o else 0 for o in of])
a, b, c = P2[F[:, 0]], P2[F[:, 1]], P2[F[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F = np.where((ar < 0)[:, None], F[:, ::-1], F); print('skin mesh', len(P2), len(F), 'smallest', np.abs(ar).min())
# ===== SPLITTING THE MOUTH, STITCHING THE BELLY LINE =====
cn = P2[F].mean(1); lowF = (np.abs(cn[:, 0]) > S0) & (cn[:, 1] < DC); onM = (np.abs(np.abs(P2[:, 0]) - S0) < 1e-6) & (P2[:, 1] < DC - 1e-6); K = {}; G2 = []; FL = np.zeros_like(F)
def vid(i, lo):
    p = P2[i]; q = (round(abs(p[0]) if abs(abs(p[0]) - A) < 1e-6 else p[0], 7), round(p[1], 7), bool(lo and onM[i]))
    if q not in K: K[q] = len(G2); G2.append((abs(p[0]) if abs(abs(p[0]) - A) < 1e-6 else p[0], p[1], bool(lo) if onM[i] else abs(p[0]) > S0 + 1e-6))
    return K[q]
for i, f in enumerate(F):
    for j in range(3): FL[i, j] = vid(f[j], lowF[i])
G2 = np.array([(g[0], g[1], float(g[2])) for g in G2]); ga, gd, gl = G2[:, 0], G2[:, 1], G2[:, 2] > .5; P = pos(ga, gd, gl); Wm = wmask(ga, gd, gl)
# the gill opening sinks in, the neck folds sink slightly
for s in (1, -1): c_ = (np.abs(ga - s * GL[0]) < 1e-6) & (np.abs(gd - GL[1]) < 1e-6); P[c_, 0] -= s * .0075
NG = vnormals(P, FL); r0_ = np.abs(gd - D0) < 1e-6; NG[r0_] = unit(NG[r0_] + np.array([0, .05, 1.0])); tan, tan2, back, bell, frh, snt, lip_, dk1, dk2, blk, fdk = (srgb(h) for h in ('#a07a40', '#7f5d2e', '#57401f', '#b29a6c', '#553a1e', '#84542a', '#6a421f', '#24160c', '#3d2815', '#0c0806', '#4e381d'))
def skin_col(p, a, d):
    v = np.abs(a) / A; n1, n2, n3 = fbm(p, 22, 3, 3), fbm(p, 60, 3, 4), fbm(p, 170, 2, 5); c = mix(np.tile(tan2, (len(p), 1)), tan, np.clip(.55 + .8 * n1 + .35 * n2, 0, 1)[:, None]); c = mix(c, back, np.clip(.62 * smooth(.30, .04, v) + .2 * n1, 0, .8)[:, None]); c = mix(c, bell, (.65 * smooth(.62, .92, v))[:, None])
    c = mix(c, frh, (.62 * smooth(.16, .07, d) * smooth(.40, .12, v))[:, None]); c = mix(c, snt, (.65 * smooth(.055, .015, d))[:, None]); return c * (1 + .12 * n3 + .10 * n2)[:, None]
CS = skin_col(P, ga, gd); lp = (np.abs(np.abs(ga) - S0) < 1e-6) & (gd <= DC + 1e-6); CS[lp] = mix(CS[lp], lip_, .55); fe = (np.abs(ga) < 1e-6) & (gd > .16); q_ = fbm(np.stack([0 * gd, 0 * gd, gd * 1.0], -1), 55, 2, 8); CS[fe] = mix(back * .75 * np.ones((fe.sum(), 1)), dk1, np.clip(.55 + 2.6 * q_[fe], 0, .95)[:, None]); fb = (np.abs(np.abs(ga) - AF) < 1e-6) & (gd > .16); CS[fb] = mix(mix(CS[fb], back, .6), dk1, np.clip(.30 + 2.2 * q_[fb], 0, .85)[:, None])
MZ = lambda p: np.clip(p[:, 2] / LEN, 0, 1); MS = np.stack([.48 + .06 * fbm(P, 40, 2, 6) + .10 * fe, np.where(fe, .12, .02), MZ(P), Wm], -1)
V, N, C, M, T = [], [], [], [], []; cnt = 0
def add(v, n, c, m, t): global cnt; V.append(v); N.append(n); C.append(np.asarray(c, float) * np.ones((len(v), 1))); M.append(m); T.append(np.asarray(t, int) + cnt); cnt += len(v)
def part_(sel, col=None, k=1.):
    u_, iv = np.unique(FL[sel], return_inverse=True); c = CS[u_] if col is None else mix(CS[u_], col, k); add(P[u_], NG[u_], c, MS[u_], iv.reshape(-1, 3))
part_(own == 0)
for k in range(1, 1 + nS): u = rng.random(); d_ = cen[k - 1][1]; part_(own == k, mix(dk1, dk2, .10 + .9 * u * u), .93 if d_ > .12 else .80)
for i, k in enumerate(gill): part_(own == k, blk, .90 if i % 2 == 0 else 1.)
for k in fold: part_(own == k, fdk * .60, .72)
nSkin = sum(len(t) for t in T)
# ===== TIP OF THE SNOUT + INSIDE OF THE MOUTH =====
idx = lambda a_, d_, lo: K[(round(A if abs(abs(a_) - A) < 1e-6 else a_, 7), round(d_, 7), lo)]; near2 = lambda a_, d_, lo: int(np.argmin((ga - a_) ** 2 + (gd - d_) ** 2 + 10 * (gl != lo) * (abs(abs(a_) - S0) < 1e-6)))
upA = [near2(x, D0, False) for x in fa[3:10]]; loA = [near2(x, D0, True) for x in list(fa[9:13]) + list(fa[1:4])]                                                                             # upper arc left -> right; lower arc right -> belly -> left
tipU = np.array([[0, float(yC(0)) + .0022, LEN]]); tipL = swing(np.array([[0, float(yC(0)) - .0016, LEN - .0040]]), np.ones(1))
def cap(I, tip, w, front):  # NG at this ring is already tilted forward
    v = np.concatenate([P[I], tip]); k = len(I); t = np.array([(k, j, j + 1) for j in range(k - 1)]); x = np.cross(v[t[2][1]] - v[t[2][0]], v[t[2][2]] - v[t[2][0]]); t = t if np.dot(x, front) > 0 else t[:, ::-1]; m = np.zeros((k + 1, 4)); m[:, 0] = .4; m[:, 2] = MZ(v); m[:, 3] = w; add(v, np.concatenate([NG[I], [front]]), np.concatenate([CS[I], [mix(snt, lip_, .4)]]), m, t)
cap(upA, tipU, 0, unit([0, .15, 1])); cap(loA, tipL, 1, unit([0, -.2, 1]))
flesh, deep, gum = srgb('#43313b'), srgb('#150e12'), srgb('#5f453c'); X_ = np.array([-1, -.80, -.45, 0, .45, .80, 1]); arch = np.array([0, .42, .85, 1, .85, .42, 0]); tun = ((DC + .012, .72), (DC + .026, .38))
def sheet(lo, sg):
    R, W_, D_ = [], [], []
    for d in DM:
        e = P[near2(S0, d, lo if d < DC - 1e-6 else False)]; h = min(.0105, .55 * abs(float((yB if lo else yT)(d)) - float(yC(d)))) * (1 if not lo else .85); r = np.stack([X_ * e[0], np.full(7, e[1]) + sg * h * arch, np.full(7, e[2])], -1); R.append(r); W_.append(1. if lo else 0.); D_.append(d)
    e = P[near2(S0, DC, False)]
    for d, k in tun: R.append(np.stack([X_ * e[0] * k, np.full(7, e[1] - (d - DC) * .12) + sg * .0085 * k * arch, np.full(7, LEN - d)], -1)); W_.append(.6 * k if lo else 0.); D_.append(d)
    tip = tipL[0] if lo else tipU[0]; R = np.array(R); n = len(R); v = np.concatenate([R.reshape(-1, 3), [tip + [0, sg * .0004, -.0004]], [[0, e[1] - .005, LEN - DC - .040]]]); t = [q for i in range(n - 1) for j in range(6) for q in ((i * 7 + j, (i + 1) * 7 + j, (i + 1) * 7 + j + 1), (i * 7 + j, (i + 1) * 7 + j + 1, i * 7 + j + 1))] + [(n * 7, j, j + 1) for j in range(6)] + [((n - 1) * 7 + j, n * 7 + 1, (n - 1) * 7 + j + 1) for j in range(6)]
    t = np.array(t); f = np.cross(v[t[40][1]] - v[t[40][0]], v[t[40][2]] - v[t[40][0]]); t = t if f[1] * -sg > 0 else t[:, ::-1]; D_ = np.r_[np.repeat(D_, 7), 0, DC + .04]; e_ = np.r_[np.tile(np.abs(X_), n), 1, 0]; col = mix(mix(np.tile(flesh, (len(v), 1)), gum, smooth(.7, 1, e_)[:, None] * .8), deep, smooth(.045, .100, D_)[:, None]); m = np.zeros((len(v), 4)); m[:, 0] = .28; m[:, 1] = .08; m[:, 2] = MZ(v); m[:, 3] = np.r_[np.repeat(W_, 7), 1. if lo else 0., 0]; add(v, vnormals(v, t), col, m, t)
sheet(False, 1); sheet(True, -1)
V, N, C, M, T = (np.concatenate(q) for q in (V, N, C, M, T)); body = dict(V=V, T=T, C=np.concatenate([np.clip(C, .003, .95), np.ones((len(V), 1))], 1), M=M, N=N); ao(body, dist=.075, samples=48, power=1.0); sf = Surf(V, T, N, body['C'], M); parts = [body]

# ===== TEETH =====
def cone(p, d, L, r, w, col=srgb('#eee6d2')):
    d = unit(d); s = unit(np.cross(d, [0, .2, 1.])); f = np.cross(s, d); ring = np.array([p + s * r, p + f * r * 1.2, p - s * r, p - f * r * 1.2]); v = np.concatenate([ring, [p + d * L]]); t = np.array([(j, (j + 1) % 4, 4) for j in range(4)]); t = t if np.dot(np.cross(v[1] - v[0], v[4] - v[0]), s + f) > 0 else t[:, ::-1]; m = np.tile([.22, .10, 0, w], (5, 1)); m[:, 2] = MZ(v); parts.append(dict(V=v, T=t, C=np.concatenate([np.tile(np.r_[mix(col, gum, .35), 1], (4, 1)), [np.r_[col, 1]]]), M=m))
for lo, ds, sg in ((False, (.0060, .0115, .0180, .0250, .0325, .0405, .0490, .0580), -1), (True, (.0085, .0150, .0220, .0300, .0385, .0475, .0570), 1)):
    for s in (1, -1):
        for i, d in enumerate(ds): p = pos([s * S0], [d], [lo])[0]; q = p * [1, 1, 1] - [s * .0021, -sg * -.0002, 0]; L = (.0072 if i in (1, 2) else .0056 if i < 5 else .0044) * rng.uniform(.9, 1.1) * (1 if not lo else .92); cone(q + [0, -sg * .0012, 0], [s * .10, sg, -.32], L, .00135, 1. if lo else 0.)
for z_, L in ((.0125, .0078), (.0200, .0070)): q = np.array([0, float(yC(z_)) + .0065, LEN - z_]); cone(q, [0, -1, -.30], L + .002, .0014, 0.)                                               # fangs in the middle of the palate
# ===== EYES =====
eyes = []
for s in (1, -1):
    p0 = pos([s * EY[0]], [EY[1]])[0]; h = sf.near(p0); e, n = h[0], unit(h[1] * 1.0 + np.array([s * .5, .05, .22])); Rb = .0078; hb = .0028; sg_ = 18; ud = lambda a_, b_: updown(sg_, a_, b_); bh = lambda o: hb - Rb + np.sqrt(np.maximum(1e-9, Rb ** 2 - (o ** 2).sum(1))); r5 = oval(.0057, .0049, sg_, 1.02, -.0003)
    p = patch(sf, e, n, (0, 0, 1), [(oval(.0102, .0094, sg_), 0), (oval(.0082, .0072, sg_, 1, .0002), ud(.0018, .0008)), (oval(.0067, .0058, sg_, 1.02, -.0002), ud(.0027, .0014)), (r5, bh(r5) + .0002)], sg_, sink=.0003, lift=.02); k = p['R']; p['C'][:, :3] = mix(p['C'][:, :3], srgb('#5d4632'), np.array([.0, .35, .7, .5])[k][:, None]) * np.array([1, 1, .85, .35])[k][:, None]; p['M'][:, 0] = .36; parts.append(p)
    pu = [(0, srgb('#040303'), .06), (18, srgb('#040303'), .06), (20.5, srgb('#c98f35'), .08), (33, srgb('#8f5423'), .08), (36.5, srgb('#7f949c'), .1), (52, srgb('#5f7077'), .12)]; parts.append(ball(e + n * (hb - Rb), Rb, n, (0, 1, 0), pu, 18)); parts[-1]['M'][:, 2] = MZ(parts[-1]['V']); eyes.append(e + n * hb)
# ===== TUBE NOSTRILS =====
def tube(p, d, L, r0, r1, cols, seg=6):
    d = unit(d); s = unit(np.cross(d, [0, 1, 0])); u = np.cross(s, d); t = np.arange(seg) / seg * 2 * np.pi; o = np.cos(t)[:, None] * s + np.sin(t)[:, None] * u; v = np.concatenate([p + o * r0 * 1.5, p + d * L * .35 + o * r0, p + d * L + o * r1, p + d * L * .98 + o * r1 * .62, [p + d * L * .55]]); f = [q for i in range(3) for j in range(seg) for q in ((i * seg + j, (i + 1) * seg + j, (i + 1) * seg + (j + 1) % seg), (i * seg + j, (i + 1) * seg + (j + 1) % seg, i * seg + (j + 1) % seg))] + [(3 * seg + j, 4 * seg, 3 * seg + (j + 1) % seg) for j in range(seg)]; f = np.array(f); x = v[f[0]]
    f = f if np.dot(np.cross(x[1] - x[0], x[2] - x[0]), o[0]) > 0 else f[:, ::-1]; c = np.concatenate([np.repeat(np.array(cols), seg, 0), [srgb('#0c0806')]]); m = np.tile([.42, .15, 0, 0], (len(v), 1)); m[:, 2] = MZ(v); parts.append(dict(V=v, T=f, C=np.concatenate([c, np.ones((len(c), 1))], 1), M=m))
for s in (1, -1):
    p = pos([s * .55 * S0], [.0062])[0]; tube(p - unit([s * .5, .1, .7]) * .0012, [s * .50, -.22, .84], .0082, .0015, .0011, [snt * .9, mix(snt, tan2, .4), mix(tan, snt, .3), srgb('#1d120a')])
    p = pos([s * NO[0]], [NO[1]])[0]; n = sf.near(p)[1]; tube(p - n * .0012, n + [0, .2, .35], .0034, .0019, .0017, [mix(frh, snt, .5), mix(frh, snt, .5), tan2, srgb('#1d120a')])
ex = merge_parts(parts[1:]); ao(ex, others=(body,), dist=.03, samples=32); W = merge_parts([body, ex]); ob = solid('moray', W); nt = tris(ob)
info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=np.zeros(3), pivotSecond=HG, eye=eyes[0], tris=nt); print('TOTAL', nt, 'skin', nSkin, info)
if 'draft' in ARGS: export(SHOT + '/out/moray.glb', [ob])
if 'view' not in ARGS and 'draft' not in ARGS: ship('moray', ob, info)
VW = dict(all=dict(views=(('3q', 40, 18), ('side', 90, 3), ('top', 60, 60), ('front', 8, 5)), size=(1400, 900)), head=dict(views=(('h1', 70, 8), ('h2', 25, 12)), target=(0, .0, .80), dist=.62, cols=2, size=(1400, 620)))
for k in ARGS:
    if k in VW: preview(f'{SHOT}/moray_{k}.png', [ob], **VW[k])
