"""Blacktip reef shark (Carcharhinus melanopterus), 1.7 m long (shark.glb). The outline was measured from side photographs.
_MAT.z = pectoral fins (signed), _MAT.w = 0."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
reset(); rng = np.random.default_rng(3); S = 1.7 / 553; px = lambda x, y: np.array([(395 - y) * S, -(674 - x) * S])   # pixels -> (y, z)

# ===== BODY =====
T_ = spline([0, .016, .045, .105, .197, .289, .381, .473, .566, .673, .787, .904, 1.027, 1.15, 1.2265, 1.303, 1.33], [.005, .0235, .0345, .0465, .059, .079, .100, .119, .133, .133, .1235, .1045, .078, .048, .031, .015, .0095], np.sqrt)
B_ = spline([0, .016, .045, .085, .125, .166, .2275, .32, .412, .535, .658, .781, .904, .996, 1.15, 1.242, 1.33], [.003, -.0145, -.029, -.0485, -.070, -.089, -.106, -.120, -.129, -.131, -.120, -.1025, -.089, -.077, -.056, -.049, -.046], np.sqrt)
W_ = spline([0, .016, .045, .085, .135, .2, .28, .37, .47, .57, .67, .8, .93, 1.06, 1.18, 1.27, 1.33], [0, .025, .0425, .0555, .067, .0785, .089, .098, .104, .106, .102, .090, .072, .052, .035, .0265, .0235], np.sqrt)
Yc = mono([0, .05, .135, .25, .45, .7, 1.0, 1.33], [.004, -.002, -.012, -.022, -.024, -.012, -.004, -.018]); nT = mono([0, .1, .3, .7, 1.33], [2.1, 2.3, 2.1, 2, 2]); nB = mono([0, .08, .2, .4, .8, 1.33], [2.1, 2.5, 2.6, 2.3, 2.05, 2]); G = np.linspace(0, 1, 161); TM = .5
GIL = [(.332, -.012, -.071), (.355, -.008, -.080), (.378, -.009, -.083), (.400, -.014, -.074), (.422, -.020, -.060)]; MF, MB, MX, JM = .098, .205, .067, 13
def sect(d): w, t, b, y = max(float(W_(d)), 1e-4), float(T_(d)), float(B_(d)), float(Yc(d)); up = quarter(w, max(t - y, 1e-4), float(nT(d))); lo = quarter(w, max(y - b, 1e-4), float(nB(d)))[::-1] * [1, -1]; return by_arc(up + [0, y], G), by_arc(lo + [0, y], G)
def point(d, t, plain=False, hx=0):
    U, L = sect(d); t = np.asarray(t, float); u, q, up = np.clip(t / TM, 0, 1), np.clip((t - TM) / (1 - TM), 0, 1), t <= TM; f = lambda s_: np.stack([np.where(up, np.interp(u + s_, G, U[:, k]), np.interp(q + s_, G, L[:, k])) for k in (0, 1)], -1); A = f(0); e = .012; g = f(e) - f(-e); a, b = np.abs(t - TM) < 1e-9, None
    if a.any(): g[a] = np.array([0, -1.0])
    g = unit(g); n = np.stack([-g[:, 1], g[:, 0]], -1); n[t <= 1e-9] = (0, 1); n[t >= 1 - 1e-9] = (0, -1); h = np.zeros(len(t)) + hx
    if not plain:
        for g0, y1, y2 in GIL:                                                                                            # gill slits: sunken, the rear edge slightly raised
            win = smooth(y2 - .008, y2 + .010, A[:, 1]) * smooth(y1 + .008, y1 - .010, A[:, 1]); h += win * (-.0058 * np.exp(-((d - g0) / .0022) ** 2) + .0019 * np.exp(-((d - g0 - .0042) / .0030) ** 2) + .0012 * np.exp(-((d - g0 + .0055) / .0035) ** 2))
    A = A + n * h[:, None]; A[(t <= 1e-9) | (t >= 1 - 1e-9), 0] = 0; return np.stack([A[:, 0], A[:, 1], np.full(len(t), -d)], -1)
H = np.r_[0, .055, .115, .18, .245, .31, .37, .43, .485, .54, .595, .65, .70, .75, .80, .85, .90, .95, 1]; K = len(H)
def cols(d):
    """Column positions of the ring d and the extra bulge: around the mouth, column JM lies exactly on the U-shaped mouth line"""
    w = float(smooth(.045, MF - .006, d) * smooth(MB + .075, MB + .01, d)); hx = np.zeros(K)
    if w <= 0: return H, hx
    x = .018 + (MX - .018) * math.sqrt(np.clip((d - MF) / (MB - MF), 0, 1)); L = sect(d)[1]; tm = TM + (1 - TM) * float(np.interp(-x, -L[:, 0], G)); dt = .0036 / np.linalg.norm(np.diff(L, axis=0), axis=1).sum() * (1 - TM); h = H.copy(); h[9:JM] = np.linspace(H[9], tm - dt, JM - 9); h[JM] = tm; h[JM + 1:] = np.linspace(tm + dt, 1, K - JM - 1)
    st = .0085 * float(smooth(MF - .0005, MF + .003, d) * lerp(1, .30, smooth(MF + .02, MB, d)) * smooth(MB + .05, MB, d)); gr = float(smooth(MF - .003, MF - .0002, d) * smooth(MB + .012, MB - .002, d)); hx[JM + 1:] = st - .0045 * float(np.exp(-((d - MF) / .0012) ** 2)); hx[JM - 1] = .0008 * gr; hx[JM] = -.0045 * gr; return lerp(H, h, w), hx
D = np.r_[.0035, .011, .022, .036, .052, .068, .084, .0945, .098, .1012, .1075, .1185, .130, .1415, .153, .165, .179, .194, .210, .23, .255, .28, .305, [x for g0, *_ in GIL for x in (g0 - .0055, g0, g0 + .0042)], .445, .47, .495, .52, .55, .58, .61, .64, .67, .70, .73, .76, .79, .825, .86, .895, .93, .965, 1.0, 1.04, 1.08, 1.115, 1.15, 1.185, 1.215, 1.25, 1.285, 1.325]
sk = Skin(); rings, ts, tt, dd = [], [], [], []; full = np.r_[H, 2 - H[-2:0:-1]]
def put(P, d): rings.append(sk.add(np.concatenate([P, P[-2:0:-1] * [-1, 1, 1]]))); ts.append(full); tt.extend(full); dd.extend([d] * len(full))
for d in D: h_, hx = cols(d); put(point(d, h_, hx=hx), d)

# ===== TAIL: the body mesh flares straight into the uneven tail fin (a Coons patch between its leading and trailing edges) =====
Pp = point(1.325, H); ped = Pp[:, 1:]; upx = [(215, 373), (185, 352), (150, 329.5), (121, 314)]; lox = [(233, 424), (214, 444), (193, 460)]
crv = lambda p0, L: (lambda P: (lambda t: lambda g: np.array([float(spline(t, P[:, k])(g)) for k in (0, 1)]))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))(np.vstack([p0] + [px(*q) for q in L]))
UE, LO = crv(ped[0], upx), crv(ped[-1], lox); TE = np.array([px(*p) for p in ((121, 314), (121.5, 324), (125.5, 335.5), (132, 345), (146.5, 352), (151.5, 356.5), (159, 363), (169, 370.5), (180, 378.5), (191, 386.5), (200, 393.5), (206.5, 402), (207, 412), (205, 422), (202, 431), (199, 440), (196.5, 448), (194.5, 455), (193, 460))])
edge_ = np.clip(1 - np.abs(2 * H - 1) ** 7, 0, 1) ** .5; GT = [.09, .20, .32, .45, .58, .71, .83, .92, .97, 1.0]
for g in GT:
    h = H[:, None]; C_ = (1 - h) * UE(g) + h * LO(g) + (1 - g) * ped + g * TE - ((1 - h) * (1 - g) * ped[0] + h * (1 - g) * ped[-1] + (1 - h) * g * TE[0] + h * g * TE[-1]); x = Pp[:, 0] * (1 - g) ** 1.7 * (1 - float(smooth(.0, .9, g))) + edge_ * (.0085 * (1 - g) ** .75 + .0011) * float(smooth(0, .4, g)) * (1 + .2 * np.exp(-((H - .13) / .14) ** 2)); x[[0, -1]] = 0; put(np.column_stack([x, C_]), 1.325 + g)
n = len(full); mirror = {r[j]: r[(n - j) % n] for r in rings for j in range(n)}; near = lambda d: int(np.abs(D - d).argmin()); skip, tags = [], []; other = lambda q: [(i, (n - 1 - j) % n) for i, j in q]
base = Skin(); base.V = sk.V.copy(); base.grid(rings, ts); bN = vnormals(sk.V, base.tris())
def fin(i0, i1, j0, j1, secs, zt, c, sd, kind, fil=3, tip=None, pair=True, k0=1., k1=.9):
    Lp, s_ = hole(rings, i0, i1, j0, j1); skip.extend(s_ + (other(s_) if pair else [])); nv, F, Tn, _ = limb(sk.V[Lp], bN[Lp], secs, fil=fil, k0=k0, k1=k1, tip=tip); M = len(Lp); z = np.r_[[zt[0] * (q / (fil + 1)) ** 2 for q in range(1, fil + 1)], zt, 1.0]; nr = len(z) - 1; fr, fc, fs = np.r_[np.repeat(z[:-1], M), 1], np.r_[np.tile(c, nr), .5], np.r_[np.tile(sd, nr), 0]
    for sg, L_ in (((1, Lp), (-1, np.array([mirror[i] for i in Lp]))) if pair else ((1, Lp),)): tags.append((kind, plug(sk, L_, nv * [sg, 1, 1], F, Tn, sg < 0), fr, fc, fs, sg))
    return sk.V[Lp].mean(0)
def blade(root, L, ph, dl, eL, eT, tH, ts_, c, sd, camber=0.0):
    def ax(t): g = np.linspace(0, max(t, 1e-6), 40); p, d = np.radians(ph(g)), np.radians(dl(g)); v = np.stack([np.cos(p) * np.cos(d), -np.sin(d), -np.sin(p) * np.cos(d)], -1); return root + (v[:-1] + v[1:]).sum(0) / 2 * L * max(t, 1e-6) / 39, v[-1], p[-1]
    out = []
    for t in ts_: P, v, p = ax(t); e = np.array([math.sin(p) * .35, 0, 1.0]); e = unit(e - v * np.dot(e, v) * .6); up = unit(np.cross(e, v)); up = up if up[1] > 0 else -up; out.append(foil(P + e * float(eL(t)), P + e * float(eT(t)), up, float(tH(t)), c, sd, camber=camber * (1 - t), edge=.0012))
    return out, ax(1.0)[0]
cen = lambda i0, i1, j0, j1: sk.V[hole(rings, i0, i1, j0, j1)[0]].mean(0)
# pectoral fins
i0, i1, j0, j1 = near(.4042), near(.52), 11, 14; c, sd = foil_map(i1 - i0, j1 - j0, .07, .94); rP = cen(i0, i1, j0, j1); tP = np.r_[.10, .18, .27, .37, .47, .57, .66, .715, .735, .80, .87, .93, .975]
sP, tipP = blade(rP + [.006, -.002, .006], .325, lambda g: 24 + 22 * g, lambda g: 24 - 8 * g, spline([0, .2, .45, .7, .88, 1], [.054, .052, .042, .029, .0165, .002]), spline([0, .12, .3, .5, .7, .88, 1], [-.054, -.053, -.040, -.028, -.019, -.0125, -.004]), spline([0, .2, .5, .8, 1], [.030, .020, .012, .006, .002]), tP, c, sd, .006); rootP = fin(i0, i1, j0, j1, sP, tP, c, sd, 'pec', 3, tipP)
# pelvic fins
i0, i1, j0, j1 = near(.86), near(.965), 14, 16; c2, d2 = foil_map(i1 - i0, j1 - j0, .1, .92); rV = cen(i0, i1, j0, j1); tV = np.r_[.2, .4, .6, .74, .78, .9, .97]; sV, tipV = blade(rV + [.002, -.002, .002], .095, lambda g: 40 + 14 * g, lambda g: 38 - 10 * g, spline([0, .5, .85, 1], [.044, .030, .015, .002]), spline([0, .3, .7, 1], [-.046, -.038, -.020, -.006]), spline([0, .5, 1], [.018, .009, .002]), tV, c2, d2); fin(i0, i1, j0, j1, sV, tV, c2, d2, 'pel', 2, tipV)
# first dorsal, second dorsal, anal fin: horizontal sections by height
def upright(i0, i1, j0, j1, rows, tip, sx, kind, fil=3):
    c, sd = foil_map(i1 - i0, j1 - j0, .06, .95); y0 = rows[0][0]; ye = tip[0]; z = np.array([(r[0] - y0) / (ye - y0) * .9 + .1 for r in rows]); return fin(i0, i1, j0, j1, [foil(np.array([0, y, -a]), np.array([0, y, -b]), np.array([sx, 0, 0.]), th, c, sd, edge=.0012) for y, a, b, th in rows], z, c, sd, kind, fil, np.array([0, tip[0], -tip[1]]), False)
upright(near(.58), near(.79), -1, 1, [(.152, .588, .806, .030), (.166, .600, .790, .025), (.185, .6145, .770, .021), (.206, .630, .757, .017), (.226, .6445, .7505, .0145), (.243, .6575, .7495, .0125), (.250, .6635, .750, .0118), (.268, .680, .7525, .0095), (.284, .6975, .756, .0075), (.297, .7155, .759, .0055), (.306, .734, .761, .003)], (.3095, .756), -1, 'dor')
upright(near(1.15), near(1.25), -1, 1, [(.056, 1.146, 1.258, .014), (.070, 1.160, 1.243, .010), (.084, 1.174, 1.232, .0075), (.0925, 1.184, 1.2285, .0062), (.0965, 1.189, 1.2275, .0055), (.107, 1.203, 1.2275, .0035), (.113, 1.213, 1.228, .002)], (.1155, 1.223), -1, 'dor2', 2)
upright(near(1.15), near(1.25), K - 2, K, [(-.064, 1.148, 1.250, .014), (-.080, 1.161, 1.230, .010), (-.094, 1.171, 1.2185, .0075), (-.103, 1.1775, 1.2145, .0062), (-.107, 1.180, 1.2135, .0055), (-.118, 1.189, 1.2125, .0035), (-.126, 1.197, 1.2125, .002)], (-.129, 1.206), 1, 'ana', 2)
# eyes
def on(p): P = point(-p[2], np.linspace(.12, .95, 240), True); k = int(np.abs(P[:, 1] - p[1]).argmin()); e = .003; f = lambda dz, dy: (lambda Q: Q[int(np.abs(Q[:, 1] - p[1] - dy).argmin())])(point(-p[2] - dz, np.linspace(.12, .95, 240), True)); a = f(e, 0) - f(-e, 0); b = P[min(k + 4, 239)] - P[max(k - 4, 0)]; m = unit(np.cross(a, b)); q = P[k].copy(); q[0] += (p[1] - P[k][1]) * (b[0] / (b[1] + 1e-12)); q[1] = p[1]; return q, m * np.sign(m[0])
sg_ = 18; Rb, top = .0165, .0045; bh = lambda o: top - Rb + np.sqrt(np.maximum(1e-9, Rb ** 2 - (o ** 2).sum(1))); r6 = oval(.0128, .0113, sg_, 1.03); ud = lambda a, b: updown(sg_, a, b)
lids = [(oval(.0205, .0185, sg_), 0, 0), (oval(.0182, .0162, sg_), ud(.0012, .0010), .4), (oval(.0166, .0147, sg_), ud(-.0004, -.0004), .8), (oval(.0150, .0133, sg_), ud(.0022, .0018), 1), (oval(.0138, .0122, sg_), ud(.0029, .0024), 1), (r6, bh(r6) + .0004, 1)]
Le, s_ = hole(rings, near(.1075), near(.165), 5, 10); skip += s_ + other(s_); eA, eN, eF, eU, eI = socket(sk, (Le, np.array([mirror[i] for i in Le])), on, (.066, -.004, -.1355), (0, 0, 1), lids, sg_); tags += [('eye', ids, np.repeat(np.arange(len(lids) + 1), sg_), None, None, s1) for ids, s1 in zip(eI, (1, -1))]
sk.grid(rings, ts, skip); nose = sk.add([(0, .004, 0)])[0]; sk.fan(rings[0], nose); r = rings[-1]; cap = [t for j in range(K - 1) for t in ((r[j], r[j + 1], r[(n - j - 1) % n]), (r[j], r[(n - j - 1) % n], r[(n - j) % n])) if len(set(t)) == 3]; q = sk.V[list(cap[len(cap) // 2])]; w = np.cross(q[1] - q[0], q[2] - q[0])[2] < 0; sk.T += [t if w else t[::-1] for t in cap]
V, T = sk.V, sk.tris(); N = vnormals(V, T); nb = len(tt); t_, d_ = np.full(len(V), -1.0), np.zeros(len(V)); t_[:nb] = tt; t_ = np.where(t_ > 1, 2 - t_, t_); d_[:nb] = dd; d_[nb:] = -V[nb:, 2]; n1, n2, n3 = fbm(V, 4, 3, 1), fbm(V, 14, 3, 2), fbm(V, 45, 2, 4)

# ===== COLOUR: grey-brown back, light brown sides, white belly =====
dk, br, tan, wh, bk, pale = (srgb(h) for h in ('#463d37', '#75685b', '#a99a86', '#e9e6df', '#0f0d0c', '#d6cdbd')); body_col = lambda V_, d, k1, k2: None
dc = np.minimum(d_, 1.325); Tt, Bb = T_(dc), B_(dc); rel = (V[:, 1] - Bb) / (Tt - Bb + 1e-9); lim = mono([0, .06, .135, .25, .40, .6, .8, 1.0, 1.2, 1.33], [.52, .47, .36, .33, .33, .32, .33, .36, .38, .30])(dc) + .03 * n1 + .02 * n2
f = rel - lim; C = mix(np.tile(br, (len(V), 1)), dk, smooth(.16, .50, f + .05 * n1)[:, None]); C = mix(C, tan, (smooth(.24, .03, f + .04 * n2) * .85)[:, None]); C = mix(wh * np.ones((len(V), 1)), C, smooth(-.035, .055, f)[:, None])
C = mix(C, pale, (.60 * np.exp(-((f - .15 + .10 * smooth(.6, 1.0, dc)) / .055) ** 2) * smooth(.50, .72, dc + .05 * n1) * smooth(1.10, .92, dc))[:, None]); C *= (1 + .07 * n3)[:, None]
for g0, y1, y2 in GIL: C *= (1 - .62 * np.exp(-((d_ - g0) / .0026) ** 2) * smooth(y2 - .004, y2 + .010, V[:, 1]) * smooth(y1 + .004, y1 - .010, V[:, 1]) * (t_ >= 0))[:, None]
for r, d in zip(rings, D):
    w = float(smooth(MB + .010, MB - .004, d)) if d >= MF - 1e-6 else 0
    for j in (range(JM, n - JM + 1) if abs(d - MF) < 1e-6 else (JM, n - JM)): C[r[j]] = mix(C[r[j]], srgb('#1d1311'), .93 * w)
MT = np.zeros((len(V), 4)); MT[:, 0] = np.where(rel > lim, .5, .55)
cau = np.zeros(len(V), bool); cau[np.concatenate(rings[len(D):])] = True; g_ = d_ - 1.325; y, z = V[:, 1], V[:, 2]
cc = mix(mix(br, tan, np.clip(.45 + .6 * n2, 0, 1)[:, None]), pale, (.55 * smooth(.35, .95, g_) * smooth(.2, .4, t_))[:, None]); C = np.where(cau[:, None], mix(C, cc, smooth(0, .35, g_)[:, None]), C)
low = smooth(px(0, 434)[0], px(0, 441)[0], y); m1 = smooth(.915, .965, g_) * smooth(.9, .3, t_) * .9; upt = smooth(px(0, 336)[0], px(0, 328)[0], y) * smooth(.25, .55, g_); C = np.where(cau[:, None], mix(C, bk, np.clip(np.maximum(np.maximum(low, m1), upt), 0, 1)[:, None]), C); C = np.where(cau[:, None], mix(C, pale, (.7 * np.exp(-((y - px(0, 427)[0]) / .013) ** 2) * smooth(.3, .6, t_) * smooth(.3, .6, g_))[:, None]), C); MT[cau, 1] = .22 * smooth(.3, .9, g_[cau])
for kind, ids, fr, fc, fs, s1 in tags:
    k = n2[ids]
    if kind == 'eye': C[ids] = mix(C[ids], srgb('#b8ad9c'), np.array([0, .1, .2, .3, .5, .6, .4])[fr][:, None]) * np.array([1, 1, .85, .7, .95, 1.0, .35])[fr][:, None]; MT[ids[fr >= 5], 0] = .25; continue
    a, b = dict(pec=(.716, .734), pel=(.742, .778), dor=(.625, .655), dor2=(.655, .71), ana=(.642, .694))[kind]; ed = .05 * (fc - .5) if kind == 'pec' else 0; top_ = fs >= 0 if kind in ('pec', 'pel') else np.ones(len(ids), bool); c0 = np.where(top_[:, None], mix(br, tan, np.clip(.25 + .5 * k + .35 * smooth(.3, .6, fr), 0, 1)[:, None]), wh * .96)
    if kind == 'ana': c0 = mix(tan, wh, .5) * np.ones((len(ids), 1))
    c0 = mix(c0, C[ids], smooth(.16, .0, fr)[:, None]); pw = .28 if kind in ('pec', 'dor') else .16; c0 = mix(c0, pale, (smooth(a - pw, a - pw * .2, fr) * (.85 if pw > .2 else .6))[:, None]); c0 = mix(c0, bk, smooth(a, b, fr + ed)[:, None]); c0 = mix(c0, bk, (.55 * smooth(.88, .99, fc) * smooth(.25, .5, fr))[:, None]); C[ids] = c0; MT[ids, 1] = .25 * smooth(.2, .7, fr) * smooth(.15, .5, fc)
    if kind == 'pec': MT[ids, 2] = fr * s1
body = dict(V=V, T=T, C=np.concatenate([C, np.ones((len(V), 1))], 1), M=MT, N=N); ao(body, dist=.16, samples=44, power=1.1); sf = Surf(V, T, N, body['C'], MT); parts = [body]
# nostrils, pupils
pu, ir, i2 = srgb('#030303'), srgb('#8d8468'), srgb('#5d5542')
for s1 in (1, -1):
    m = np.array([s1, 1, 1]); parts.append(ball((eA + eN * (top - Rb)) * m, Rb, eN * m, eU * m, [(0, pu, .08), (13, pu, .08, .62), (16.5, i2, .08, .70), (27, ir, .08, .95), (42, i2, .08, 1.02), (55, srgb('#1a1612'), .1, 1.08)], 16))
    o = point(.056, np.array([.70]))[0] * m; h = sf.ray(o + np.array([s1 * .05, -.04, .01]), unit(np.array([-s1 * .05, .04, -.01])), .2)
    if h: parts.append(patch(sf, h[0], h[1], (s1 * .8, 0, .6), [((.0084, .0038), 0), ((.0072, .0027), .0008), ((0, 0), .0002)], 12, sink=.0003, lift=.05)); q = parts[-1]; q['C'][q['R'] == 1, :3] = srgb('#2a201b'); q['C'][q['R'] == 2, :3] = pu
W = merge_parts(parts); cm, vol = centroid(V, T); off = np.array([0, cm[1], cm[2]]); W['V'] = W['V'] - off; ob = solid('shark', W); nt = tris(ob); info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=rootP - off, pivotSecond=np.zeros(3), eye=eA + eN * top - off, tris=nt); print('TOTAL', nt, 'body', len(T), info)
if 'view' not in ARGS or 'export' in ARGS: ship('shark', ob, info)
E = info['eye']; VW = dict(all=dict(views=(('3q', 40, 18), ('side', 90, 3), ('top', .01, 89), ('below', 45, -35)), size=(1400, 900)), side=dict(views=(('s', 90, 2),), cols=1, size=(1400, 700), dist=2.7), q=dict(views=(('q', 45, 15),), cols=1, size=(1400, 850), dist=2.5),
    head=dict(views=(('h1', 90, 0), ('h2', 35, 12), ('h3', 0, -4), ('h4', 55, -35)), target=E * [0, 1, 1] + [0, 0, -.06], dist=.95, size=(1400, 900)), eye=dict(views=(('e', 78, 4),), target=E * [.6, 1, 1], dist=.34, cols=1, size=(1100, 800)), tail=dict(views=(('t', 90, 5),), target=np.array([0, .03, -.75]), dist=1.1, cols=1, size=(1200, 850)))
if 'fill' in ARGS: L = bpy.data.lights.new('fill', 'SUN'); L.energy = 1.5; o = bpy.data.objects.new('fill', L); o.rotation_euler = (math.radians(160), .3, 0); bpy.context.scene.collection.objects.link(o)
for k in ARGS:
    if k in VW: preview(f'{SHOT}/shark_{k}.png', [ob], **VW[k])
