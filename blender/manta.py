"""Oceanic manta ray (Mobula birostris), wingspan 4.5 m (manta.glb). The proportions of the wings, the white patches and the gill slits were measured from photographs of the back and the belly.
The mesh is made of slices along the body (like aircraft wing sections) from the +X wingtip to the -X wingtip. _MAT.z = wings (signed), _MAT.w = head fins (signed)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
reset(); rng = np.random.default_rng(11)

# ===== OUTLINE: leading and trailing edges (x, z), z = 0 at the upper jaw =====
LE = np.array([(0, 0), (.2, 0), (.36, .004), (.455, -.004), (.520, -.045), (.548, -.115), (.560, -.20), (.582, -.29), (.628, -.385), (.70, -.465), (.80, -.54), (.95, -.625), (1.2, -.735), (1.5, -.85), (1.8, -.955), (2.05, -1.045), (2.25, -1.115)])
TE = np.array([(0, -2.25), (.11, -2.285), (.2, -2.205), (.28, -2.09), (.36, -2.005), (.42, -1.958), (.48, -1.912), (.55, -1.86), (.63, -1.80), (.72, -1.735), (.82, -1.665), (.96, -1.575), (1.2, -1.435), (1.5, -1.30), (1.8, -1.205), (2.05, -1.15), (2.25, -1.125)])
TT = [.25, .243, .222, .200, .184, .174, .166, .156, .142, .125, .106, .082, .055, .034, .018, .0085, .002]; TB = [.20, .195, .180, .162, .150, .142, .134, .124, .111, .096, .080, .060, .040, .025, .013, .006, .002]
kn = np.arange(-4, 17.0); ev = lambda a: np.r_[np.asarray(a)[4:0:-1], a]; od = lambda a: np.r_[-np.asarray(a)[4:0:-1], a]
Lx, Lz, Ex, Ez, Ht, Hb = spline(kn, od(LE[:, 0])), spline(kn, ev(LE[:, 1])), spline(kn, od(TE[:, 0])), spline(kn, ev(TE[:, 1])), spline(kn, ev(TT)), spline(kn, ev(TB))
gc = [0, .02, .05, .1, .16, .24, .34, .44, .54, .64, .74, .84, .92, 1]; BT = mono(gc, [.24, .36, .50, .66, .80, .92, .995, 1, .94, .80, .60, .38, .22, .10]); BB = mono(gc, [.35, .48, .62, .78, .90, .98, 1, .99, .95, .85, .68, .45, .27, .12])
naca = lambda c: (1.4845 * np.sqrt(c) - .63 * c - 1.758 * c ** 2 + 1.4215 * c ** 3 - .5075 * c ** 4) / .5
cn = np.array([.003, .009, .017, .027]); ct = np.array([.042, .062, .09, .125, .165, .21, .26, .315, .37, .43, .49, .55, .61, .67, .73, .79, .85, .905, .955, 1]); cb = np.array([.042, .065, .1, .145, .2, .26, .32, .38, .44, .5, .56, .615, .665, .70, .735, .78, .84, .90, .955, 1])
CC = np.r_[0, cn, ct, cb[::-1], cn[::-1]]; SD = np.r_[0, np.ones(24), -np.ones(24)]; NC = len(CC); TS = np.r_[np.linspace(0, 1, 25), 1 + np.linspace(.02, 1, 25)[:-1]]
Mz = np.array([-.36, -.14, -.02, 0, -.014, -.04, -.018, -.028, -.13]); My = np.array([-.004, .032, .043, .058, .084, -.098, -.070, -.052, -.040]); Mj = np.array([0, 1, 2, 3, 4, NC - 4, NC - 3, NC - 2, NC - 1])          # mouth: throat, roof, upper lip / lower lip
def ring(s):
    lx, lz, ex, ez, ht, hb = (float(f(s)) for f in (Lx, Lz, Ex, Ez, Ht, Hb)); w = float(smooth(.42, .85, lx)); c = CC; q = np.sqrt(np.clip(1 - (1 - np.minimum(c / .03, 1)) ** 2, 0, 1)); up = SD > 0
    y = np.where(up, ht * lerp(BT(c) * q, naca(c), w), -hb * lerp(BB(c) * q, naca(c), w)) + SD * np.minimum(.0022, .5 * ht) * (c > .5)
    P = np.stack([lx + (ex - lx) * c, y, lz + (ez - lz) * c], -1); P[:, 1] += .010 * np.exp(-(P[:, 0] / .06) ** 2) * np.where(up, smooth(.12, .3, c) * smooth(1, .8, c), 0)                                    # the ridge of the spine
    m = float(np.clip(1 - (lx / .43) ** 3.2, 0, 1) ** .7); Q = np.stack([np.where(Mj == 0, lx * .8, lx), My * lerp(.25, 1, m) + .012 * m * (My > 0), lz + Mz * lerp(.35, 1, m)], -1); P[Mj] = lerp(P[Mj], Q, m); return P
sts = np.r_[0, .35, .7, 1.05, 1.4, 1.7, 2.0, 2.3, 2.55, 2.8, 3.05, 3.35, 3.7, 4.05, 4.4, 4.75, 5.1, 5.45, 5.8, 6.15, 6.5, 6.9, 7.35, 7.8, 8.3, 8.8, 9.35, 9.9, 10.5, 11.1, 11.7, 12.3, 12.9, 13.5, 14.1, 14.65, 15.15, 15.55, 15.85]
keepB = np.array([j for j in range(NC) if j in (0, 2, 4, 24, 25, NC - 4, NC - 2) or (4 < j < 24 and j % 2 == 0) or (25 < j < NC - 4 and (j - 25) % 2 == 0)])
sk = Skin(); rings, ts, meta = [], [], []; order = np.r_[sts[::-1], -sts[1:]]
for s in order:
    P = ring(abs(s)) * [1 if s >= 0 else -1, 1, 1]; k = keepB if abs(s) > 13.2 else np.arange(NC); rings.append(sk.add(P[k])); ts.append(TS[k]); meta.append(np.stack([np.full(len(k), abs(s)), CC[k], SD[k]], -1))
Nc = len(sts) - 1; mirror = {a: b for i in range(2 * Nc + 1) for a, b in zip(rings[i], rings[2 * Nc - i])}; ir = lambda s: Nc - int(np.abs(sts - s).argmin()); skip, tags = [], []; other = lambda q: [(2 * Nc - 1 - i, j) for i, j in q]
base = Skin(); base.V = sk.V.copy(); base.grid(rings, ts); bT = base.tris(); bN = vnormals(sk.V, bT); bs = Surf(sk.V, bT, bN, np.ones((len(sk.V), 4)), np.zeros((len(sk.V), 4)))

# ===== HEAD FINS: upright flat blades that grow at the corners of the mouth, reach forward and twist slightly =====
i0, i1 = ir(4.05), ir(2.8); n1, n2 = i1 - i0, 10; Lp, s_ = hole(rings, i0, i1, -5, 5); skip += s_ + other(s_); Lp = np.roll(Lp, -n1); c, sd = foil_map(n2, n1, .06, .94, 1.0); R0 = sk.V[Lp].mean(0) + [0, -.004, .03]; LC = .50
tC = np.r_[.10, .2, .31, .43, .55, .67, .78, .87, .94, .985]; wU = spline([0, .15, .4, .65, .85, .95, 1], [.085, .088, .100, .102, .078, .048, .012]); wD = spline([0, .15, .4, .65, .85, .95, 1], [.085, .092, .108, .106, .082, .052, .012]); hC = spline([0, .2, .5, .8, 1], [.074, .050, .032, .020, .007])
def cax(t):
    g = np.linspace(0, max(t, 1e-6), 40); a = np.radians(-9 + 46 * smooth(.1, 1.1, g)); d = np.radians(6 + 20 * g); v = np.stack([-np.sin(a) * np.cos(d), -np.sin(d), np.cos(a) * np.cos(d)], -1); return R0 + (v[:-1] + v[1:]).sum(0) / 2 * LC * max(t, 1e-6) / 39, v[-1]
def csec(t):
    P, v = cax(t); tw = math.radians(4 + 34 * float(smooth(.1, 1, t))); out = unit(np.cross([0, 1, 0], v)); u0 = np.cross(v, out); e = u0 * math.cos(tw) + out * math.sin(tw); inn = -unit(np.cross(e, v)); inn = inn if inn[0] < 0 else -inn; b = .022 * float(smooth(.2, 1, t)); F = foil(P - e * float(wD(t)), P + e * float(wU(t)), inn, float(hC(t)), c, sd, edge=.004); k = ((F - P) @ e) / .1; return F + inn * (b * (k ** 2))[:, None]
secs = [csec(t) for t in tC]; nv, F, Tn, _ = limb(sk.V[Lp], bN[Lp], secs, fil=3, k0=.8, k1=.9, tip=cax(1.0)[0]); M = len(Lp); zz = np.r_[[tC[0] * (q / 4) ** 2 for q in (1, 2, 3)], tC, 1.0]; nr = len(zz) - 1; fr, fc, fs = np.r_[np.repeat(zz[:-1], M), 1], np.r_[np.tile(c, nr), .5], np.r_[np.tile(sd, nr), 0]
for sg, L_ in ((1, Lp), (-1, np.array([mirror[i] for i in Lp]))): tags.append(('ceph', plug(sk, L_, nv * [sg, 1, 1], F, Tn, sg < 0), fr, fc, fs, sg))

# ===== EYES: on both sides of the head, right behind the base of the head fins =====
eye0 = ring(5.8)[0] + [0, .004, 0]; en = bs.near(eye0)[1]; en = unit(en * [1, .4, 1])
def on(p): h = bs.ray(p + en * .15, -en, .5) or bs.near(p); return h[0], h[1]
sg_ = 18; Rb, top = .040, .0135; bh = lambda o: top - Rb + np.sqrt(np.maximum(1e-8, Rb ** 2 - (o ** 2).sum(1))); r6 = oval(.0275, .0195, sg_, 1.08); ud = lambda a, b: updown(sg_, a, b)
lids = [(oval(.056, .047, sg_), .001, 0), (oval(.047, .038, sg_), ud(.0075, .0055), .5), (oval(.041, .032, sg_), ud(.0068, .0052), .8), (oval(.0355, .0268, sg_, 1.03), ud(.0115, .0085), 1), (oval(.0305, .0222, sg_, 1.06), ud(.0125, .0090), 1), (r6, bh(r6) + .001, 1)]
Le, s_ = hole(rings, ir(6.5), ir(5.1), -4, 4); skip += s_ + other(s_); eA, eN, eF, eU, eI = socket(sk, (Le, np.array([mirror[i] for i in Le])), on, eye0, (-.05, 0, 1), lids, sg_); tags += [('eye', ids, np.repeat(np.arange(len(lids) + 1), sg_), None, None, s1) for ids, s1 in zip(eI, (1, -1))]
sk.grid(rings, ts, skip); tipR = sk.add([(2.262, 0, -1.128)])[0]; sk.fan(rings[0], tipR); tipL = sk.add([(-2.262, 0, -1.128)])[0]; sk.fan(rings[-1], tipL, True)
V, T = sk.V, sk.tris(); N = vnormals(V, T); mt = np.concatenate(meta); nb = len(mt); S_, C_, D_ = np.full(len(V), 16.0), np.full(len(V), .6), np.ones(len(V)); S_[:nb], C_[:nb], D_[:nb] = mt.T; X, Y, Z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
n1_, n2_, n3_ = fbm(V, 1.6, 3, 1), fbm(V, 5, 3, 2), fbm(V, 14, 2, 5)

# ===== COLOUR =====
blk, blk2, wht, gry, dgr = (srgb(h) for h in ('#10151a', '#28313a', '#e0e3de', '#8d9598', '#2b3238')); C = np.zeros((len(V), 3)); up = D_ > 0; C[:] = mix(blk, blk2, np.clip(.45 + .8 * n1_ + .35 * n2_, 0, 1)[:, None])
C = np.where(up[:, None], mix(C, gry, (.75 * smooth(1.93, 2.15, X) * smooth(.35, .7, C_))[:, None]), C)                                          # pale wingtips
cw = C_ + .02 * n2_ + .055 * smooth(.45, .0, X); band = smooth(.695, .738, cw); dark = band * lerp(.93, .55, smooth(.74, 1, C_)) * smooth(2.2, 1.7, X); belly = mix(mix(wht, gry, np.clip(.10 + .35 * n1_ + .3 * n3_, 0, .5)[:, None]), dgr, np.clip(dark, 0, 1)[:, None])
belly = mix(belly, blk, (smooth(.045, .012, C_ + .012 * n3_) * smooth(.62, .5, X))[:, None]); belly = mix(belly, dgr, (.6 * smooth(.02, .0, C_) * smooth(.6, .8, X))[:, None])     # edge of the lower lip, leading edge of the wings
belly = mix(belly, blk, np.clip(1.6 * np.exp(-((Z + .245 + .02 * n3_) / .10) ** 2) * smooth(.085, .02, C_ + .03 * n3_) * smooth(.48, .54, X), 0, 1)[:, None]); C = np.where((D_ < 0)[:, None], belly, C); jn = np.zeros(len(V), bool); jn[[r[j] for r in rings for j in (0, 1, -1) if len(r) == NC and abs(V[r[0], 0]) < .34]] = True; C[jn] = srgb('#0a0b0d')
for r, s in zip(rings, order):
    if abs(s) < 2.3: C[r[2]] = C[r[3]] = blk2; C[r[-2]] = mix(blk, gry, .15)
MT = np.zeros((len(V), 4)); MT[:, 0] = np.where(up, .6, .58); q = np.clip((X - .575) / (2.26 - .575), 0, 1); a_ = .22; MT[:, 2] = np.sign(V[:, 0]) * (np.sqrt(q * q + a_ * a_) - a_) / (math.sqrt(1 + a_ * a_) - a_); MT[:, 1] = .28 * smooth(1.1, 2.0, X) * smooth(.3, .7, C_)
for kind, ids, fr_, fc_, fs_, s1 in tags:
    MT[ids, 2] = 0
    if kind == 'eye': C[ids] = mix(blk, blk2, .8) * np.array([1, 1, 1.5, 1, 1.9, 1.2, .3])[fr_][:, None]; MT[ids[fr_ >= 5], 0] = .22; continue
    inn = fs_ > 0; f = n3_[ids]; w = np.where(inn, smooth(.02, .15, fc_) * smooth(.98, .85, fc_) * smooth(.05, .2, fr_ + .04 * f) * smooth(.93, .72, fr_ + .06 * f), .0); C[ids] = mix(mix(blk, blk2, np.clip(.5 + f, 0, 1)[:, None]), mix(wht, gry, np.clip(.45 + .8 * f, 0, 1)[:, None]), w[:, None]); MT[ids, 3] = fr_ * s1; MT[ids, 1] = .15 * smooth(.3, .8, fr_); MT[ids, 0] = .58
body = dict(V=V, T=T, C=np.concatenate([C, np.ones((len(V), 1))], 1), M=MT, N=N); ao(body, dist=.45, samples=44, power=1.1); sf = Surf(V, T, N, body['C'], MT); parts = [body]

# ===== sharp patches of colour: thin pieces lying on the skin =====
def blob(poly, down, rings_, h=.004, col=None, ce=None):
    """poly (n,2) along (x, z), star-shaped around its centre; rings_ = [shrink factors]; col(k, x, z, noise) -> colour"""
    P, NN, CC_, MM = [], [], [], []; n = len(poly); ce = poly.mean(0) if ce is None else np.array(ce, float); d = np.array([0, -1.0 if not down else 1.0, 0])
    for k, r in enumerate(rings_):
        for p in (ce + (poly - ce) * r if r > 0 else ce[None]):
            hit = sf.ray(np.array([p[0], -d[1] * .7, p[1]]), d, 1.4)
            if hit is None: return
            P.append(hit[0] + hit[1] * h); NN.append(hit[1]); CC_.append(np.r_[col(k, p[0], p[1], hit[2][:3]), hit[2][3]]); MM.append(hit[3])
    T_ = []
    for k in range(len(rings_) - 1):
        A, B = k * n, (k + 1) * n
        for j in range(n): j2 = (j + 1) % n; T_ += [(A + j, A + j2, B)] if rings_[k + 1] == 0 else [(A + j, A + j2, B + j2), (A + j, B + j2, B + j)]
    T_ = np.array(T_); P = np.array(P); q = P[T_[0]]; T_ = T_ if np.cross(q[1] - q[0], q[2] - q[0])[1] * -d[1] > 0 else T_[:, ::-1]; parts.append(dict(V=P, T=T_, C=np.array(CC_), M=np.array(MM), N=np.array(NN), K=np.ones(len(P), bool)))
def closed(pts, n): P = np.array(pts, float); m = len(P); t = np.arange(-3, m + 3); g = np.arange(n) / n * m; return np.stack([spline(t, P[t % m, k])(g) for k in (0, 1)], -1)
sh = closed([(.155, -.30), (.34, -.215), (.50, -.215), (.615, -.36), (.735, -.56), (.70, -.65), (.555, -.60), (.40, -.70), (.265, -.985), (.165, -.985), (.112, -.70), (.112, -.45)], 46)
for s1 in (1, -1):
    w = sh * [s1, 1]; w = w + .010 * np.stack([fbm(np.c_[w * 1.0, np.full(len(w), 3.0)], 9, 2, 7 + s1), fbm(np.c_[w, np.full(len(w), 9.0)], 9, 2, 17 + s1)], -1)
    def pc(k, x, z, skin_):
        g = float(np.clip(1.25 * smooth(.28, .62, abs(x) + .55 * (-z - .30)) + .5 * fbm(np.array([[x, 0, z]]), 7, 3, 3)[0], 0, 1)); g *= float(smooth(-.27, -.40, z)); c_ = mix(wht * .92, gry * .5, .9 * g); e = float(smooth(-.40, -.62, z + .30 * (.42 - abs(x)))); return mix(c_, skin_, max(e * (1, .72, .34, .08, 0, 0, 0, 0)[k], .35 if k == 0 else 0))
    gz = np.linspace(4.2, 12, 400); lim = np.interp(-w[:, 1], -Lz(gz), Lx(gz)) - .012; w[:, 0] = s1 * np.minimum(np.abs(w[:, 0]), lim); blob(w, False, [1, .94, .82, .68, .52, .36, .18, 0], .0075, pc, (.36 * s1, -.42))
# belly spots
for x, z, a, b, rot in ((.03, -1.36, .10, .15, .2), (-.12, -1.42, .08, .11, .5), (.16, -1.47, .07, .10, -.4), (.05, -1.58, .11, .07, .1), (-.20, -1.24, .035, .05, .3), (.26, -1.30, .045, .035, .6), (.33, -1.44, .03, .04, 0), (-.32, -1.40, .04, .03, .4), (-.06, -1.18, .03, .045, .2), (.62, -1.32, .035, .028, .3), (-.70, -1.22, .03, .036, .8), (.46, -1.52, .03, .04, .4)):
    t = np.arange(22) / 22 * 2 * np.pi; r = 1 + .24 * np.sin(2 * t + rng.random() * 6) + .12 * np.sin(4 * t + rng.random() * 6) + .16 * np.sin(3 * t + rng.random() * 6) + .05 * np.sin(7 * t + rng.random() * 6); p = np.stack([a * np.cos(t), b * np.sin(t)], -1) * r[:, None] * .85; ca, sa = math.cos(rot), math.sin(rot); blob(p @ np.array([[ca, sa], [-sa, ca]]) + [x, z], True, [1, .5, 0], .003 + .0007 * (len(parts) % 12), lambda k, x_, z_, sk_: blk2 * (1.25 if k == 0 else 1))
# 5 pairs of gill slits: a dark groove + a flap of skin raised slightly behind it
for s1 in (1, -1):
    for g in range(5):
        zc = -.40 - .148 * g; xi, xo = .165 + .012 * g, .545 - .032 * g; K_ = 9; P, NN, CC_, MM = [], [], [], []; rows = [(-.010, .001, 0), (0, .001, 1), (.017, .001, 1), (.0215, .013, 2), (.034, .0095, 3), (.062, .0005, 4)]
        for kk, (dz, h, tone) in enumerate(rows):
            for q_ in np.linspace(0, 1, K_):
                e = math.sin(math.pi * q_) ** .6; x = lerp(xi, xo, q_); z = zc + .055 * (1 - (2 * q_ - 1) ** 2) - .05 * q_ - dz * max(e, .05); hit = sf.ray(np.array([x * s1, -.7, z]), np.array([0, 1., 0]), 1.4); P.append(hit[0] + hit[1] * (.002 + h * e)); NN.append(hit[1] if tone in (0, 1, 4) else (np.nan,) * 3); sc_ = hit[2][:3]
                CC_.append(np.r_[{0: sc_ * .8, 1: srgb('#15100f'), 2: sc_ * 1.05, 3: sc_, 4: sc_}[tone] * (1 if tone != 1 or .02 < q_ < .98 else 3), hit[2][3]]); MM.append(hit[3])
        T_ = np.array([t for r in range(len(rows) - 1) for j in range(K_ - 1) for t in ((r * K_ + j, r * K_ + j + 1, (r + 1) * K_ + j + 1), (r * K_ + j, (r + 1) * K_ + j + 1, (r + 1) * K_ + j))]); P = np.array(P); q_ = P[T_[4]]; T_ = T_ if np.cross(q_[1] - q_[0], q_[2] - q_[0])[1] < 0 else T_[:, ::-1]; parts.append(dict(V=P, T=T_, C=np.array(CC_), M=np.array(MM), N=np.array(NN), K=np.ones(len(P), bool)))

# ===== small dorsal fin + a whip tail 1.5 m long =====
def part(V_, T_, col, ro=.6): V_ = np.asarray(V_, float); T_ = np.asarray(T_); return dict(V=V_, T=T_, C=np.concatenate([np.broadcast_to(col, (len(V_), 3)), np.ones((len(V_), 1))], 1), M=np.tile((ro, 0, 0, 0), (len(V_), 1)).astype(float), N=vnormals(V_, T_))
c, sd = foil_map(5, 1, .05, .97); M = len(c); sec = [foil(np.array([0, y_, zl]), np.array([0, y_, zt]), np.array([1., 0, 0]), th, c, sd, edge=.003) for y_, zl, zt, th in ((-.01, -1.96, -2.20, .046), (.04, -2.0, -2.215, .032), (.078, -2.045, -2.24, .023), (.108, -2.10, -2.268, .015), (.128, -2.155, -2.292, .009), (.136, -2.21, -2.302, .005))]; Vd = np.concatenate(sec + [np.array([[0, .1375, -2.265]])]); Td = [t for r in range(len(sec) - 1) for j in range(M) for t in ((r * M + j, r * M + (j + 1) % M, (r + 1) * M + (j + 1) % M), (r * M + j, (r + 1) * M + (j + 1) % M, (r + 1) * M + j))] + [((len(sec) - 1) * M + j, (len(sec) - 1) * M + (j + 1) % M, len(sec) * M) for j in range(M)]; Td = np.array(Td)
if (Vd[Td[:, 0]] * np.cross(Vd[Td[:, 1]], Vd[Td[:, 2]])).sum() < 0: Td = Td[:, ::-1]
parts.append(part(Vd, Td, mix(blk, blk2, .6)))
zt = np.r_[-2.12, -2.2, -2.27, -2.35, -2.5, -2.7, -2.95, -3.2, -3.45, -3.65, -3.77]; rt = np.interp(-zt, [2.12, 2.27, 2.5, 3.0, 3.77], [.036, .027, .018, .011, .004]); yt = .004 - .02 * smooth(2.2, 3.7, -zt); a = np.arange(7) / 7 * 2 * np.pi; Vt = np.concatenate([np.stack([r * np.cos(a), y_ + r * .85 * np.sin(a), np.full(7, z)], -1) for z, r, y_ in zip(zt, rt, yt)] + [np.array([[0, yt[-1], zt[-1] - .02]])]); nR = len(zt); Tt = np.array([t for r in range(nR - 1) for j in range(7) for t in ((r * 7 + j, (r + 1) * 7 + (j + 1) % 7, r * 7 + (j + 1) % 7), (r * 7 + j, (r + 1) * 7 + j, (r + 1) * 7 + (j + 1) % 7))] + [((nR - 1) * 7 + j, nR * 7, (nR - 1) * 7 + (j + 1) % 7) for j in range(7)])
if (Vt[Tt[:, 0]] * np.cross(Vt[Tt[:, 1]], Vt[Tt[:, 2]])).sum() < 0: Tt = Tt[:, ::-1]
parts.append(part(Vt, Tt, mix(blk, blk2, .4)))
ir_, pu, sc = srgb('#2a1c10'), srgb('#020202'), srgb('#0b0a0a')
for s1 in (1, -1): m = np.array([s1, 1, 1]); parts.append(ball((eA + eN * (top - Rb)) * m, Rb, eN * m, eU * m, [(0, pu, .08), (9, pu, .08, 1.3), (12, ir_, .08, 1.25), (22, srgb('#3b2a1b'), .08, 1.15), (28, ir_, .08, 1.2), (37, sc, .08, 1.36)], 16))
ex = merge_parts(parts[1:]); K0 = ex['K'] if 'K' in ex else None; ao(ex, others=(body,), dist=.2, samples=32); W = merge_parts([body, ex]); cm, vol = centroid(V, T); W['V'] = W['V'] - [0, cm[1], cm[2]]; off = np.array([0, cm[1], cm[2]])
ob = solid('manta', W); nt = tris(ob); rootW = np.array([.575, 0, -.95]); rootC = R0; info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=rootW - off, pivotSecond=rootC - off, eye=eA + eN * top - off, tris=nt); print('TOTAL', nt, 'body', len(T), 'span', np.ptp(W['V'][:, 0]), info)
if 'view' not in ARGS or 'export' in ARGS: ship('manta', ob, info)
E = info['eye']; hd = np.array([0, 0, E[2] + .1]); VW = dict(all=dict(views=(('3q', 35, 28), ('front', 0, 4), ('top', .01, 89), ('below', .01, -89)), size=(1400, 900)), head=dict(views=(('h1', 28, 12), ('h2', 90, 5), ('h3', 0, -8), ('h4', 40, 50)), target=hd, dist=2.6, size=(1400, 900)), eye=dict(views=(('e', 70, 5),), target=E, dist=.9, cols=1, size=(1100, 800)),
    q=dict(views=(('q', 35, 30),), cols=1, size=(1400, 900), dist=9), under=dict(views=(('u', 25, -35),), cols=1, size=(1400, 900), dist=9), gill=dict(views=(('g', 20, -50),), cols=1, size=(1200, 850), dist=2.6, target=hd - [0, 0, .7]))
if 'fill' in ARGS: L = bpy.data.lights.new('fill', 'SUN'); L.energy = 1.5; o = bpy.data.objects.new('fill', L); o.rotation_euler = (math.radians(160), .3, 0); bpy.context.scene.collection.objects.link(o)
for k in ARGS:
    if k in VW: preview(f'{SHOT}/manta_{k}.png', [ob], **VW[k])
