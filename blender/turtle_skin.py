"""Green turtle skin: paints turtle_c.jpg (colour) and turtle_n.jpg (r,g OpenGL normals, b roughness), 1024 x 1024.
turtle.py calls paint() once the mesh is built. To check it without Blender: python3 blender/turtle_skin.py <turtle_geo.npz> <output folder> [view names...]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paint import *
SIZE = 1024
HEAD, BODY, SHELL, RIM, EYE, FT, FB, RT, RB = 0, 1, 2, 3, 7, 8, 9, 10, 11
# piece: (pixels per metre, origin x, origin y, 2x2 matrix from flat (a, b) to image (x, y))
LAY = {SHELL: (815, 340, 339, (-1, 0, 0, -1)), FT: (780, 757, 630, (0, 1, -1, 0)), FB: (780, 901, 4, (0, 1, 1, 0)), RT: (740, 545, 1020, (0, 1, -1, 0)), RB: (660, 68, 828, (0, 1, -1, 0)),
       HEAD: (1000, 673 - 369, 1020, (1, 0, 0, -1)), BODY: (430, 4 + .671 * 430, 1020, (1, 0, 0, -1)), EYE: (2000, 950, 520, (1, 0, 0, -1)), 3: (500, 650, 4, (1, 0, 0, 1)), 4: (500, 650, 60, (1, 0, 0, 1)), 5: (500, 871, 641, (1, 0, 0, 1)), 6: (500, 702, 641, (1, 0, 0, 1))}
def place(isl, pc):
    uv = np.zeros_like(pc)
    for k, (s, ox, oy, m) in LAY.items(): i = isl == k; a, b = pc[i][..., 0], pc[i][..., 1]; uv[i] = np.stack([ox + s * (m[0] * a + m[1] * b), oy + s * (m[2] * a + m[3] * b)], -1)
    return uv
C = {k: srgb(v) for k, v in dict(cream='#e4bd72', cream2='#c08a3a', amber='#ad611b', brown='#7a390f', brown2='#54260e', dark='#2a1309', groove='#1f110a', algae='#445420', algae2='#7c8034', skin='#c9ba8b', skin2='#8b7e5e', grain='#5f4f38', belly='#e5d6a6', belly2='#cdb67e', scale='#6b3a1c', scale2='#23140d', edge='#d6bd84', beak='#cfae69', beak2='#5b3b23', mouth='#1d120c').items()}

class Skin:
    def __init__(s, g, k=2):
        s.g = g; s.isl, s.pc, s.ex = g['isl'], g['pc'], g['ex']; s.V, s.T = g['V'], g['T']; s.uvc = place(s.isl, s.pc); s.S = Sheet(s.uvc, SIZE, k); S = s.S; print('covered', round(S.used * 100, 1), '% of the image'); Tu, Tv = metric(s.V[s.T], s.uvc); sc = np.array([1 / LAY[i][0] for i in range(12)])[s.isl]
        s.su, s.sv = (np.clip(np.linalg.norm(q, axis=1), sc * .6, sc * 1.8)[S.t].astype(f4) for q in (Tu, Tv)); s.ti = s.isl[S.t]; s.P = S.at(s.V[s.T]); m_ = s.ti != SHELL; s.P[m_, 0] = np.abs(s.P[m_, 0]); s.ab = S.at(s.pc); s.e = S.at(s.ex); s.rnd = np.random.default_rng(8); s.alb = np.zeros((len(S.t), 3), f4); s.h = np.zeros(len(S.t), f4); s.ro = np.full(len(S.t), .6, f4); s.seeds()

    # ---------- shell ----------
    def shell(s):
        g, r = s.g, np.random.default_rng(3); n = g['scN']; o = np.r_[0, np.cumsum(n)]; idx = np.nonzero(s.ti == SHELL)[0]; sid = np.rint(s.ex[s.S.t[idx], 0, 2]).astype(int); ab = s.ab[idx]
        # scratches: thin slightly curved lines, mostly lengthwise
        A, B, Wd, U0, U1 = [], [], [], [], []
        for q in range(24):
            p = np.array([r.uniform(-.34, .34), r.uniform(-.46, .34)]); an = r.normal(math.pi / 2, .55); L = r.uniform(.035, .15); cv = r.normal(0, 4); w = r.uniform(.00035, .0008); K = 9; st = L / K
            for j in range(K): p2 = p + st * np.array([math.cos(an), math.sin(an)]); A.append(p); B.append(p2); Wd.append(w); U0.append(j / K); U1.append((j + 1) / K); p = p2; an += cv * st
        A, B, Wd, U0, U1 = map(np.array, (A, B, Wd, U0, U1))
        def one(k):
            i = idx[sid == k]
            if not len(i): return
            a, b = s.ab[i].T; P = s.P[i]; poly = g['scP'][o[k]:o[k + 1]]; rim = g['scO'][o[k]:o[k + 1]]; c = g['scC'][k]; kind = g['scK'][k]; q2 = np.roll(poly, -1, 0); out = rim & np.roll(rim, -1)
            wob = .0007 * fb2(a * 110, b * 110, 2, 5) + .00035 * pn2(a * 430, b * 430, 9); bd = seg_dist(a, b, poly[~out], q2[~out], .05)[0]; bo = seg_dist(a, b, poly[out], q2[out], .05)[0] if out.any() else np.full(len(a), 9, f4); bd = np.minimum(bd, .05) + wob
            da, db = a - c[0], b - c[1]; r_ = np.hypot(da, db) + 1e-6; th = np.arctan2(db, da); ph = np.linspace(-np.pi, np.pi, 721); d = np.stack([np.cos(ph), np.sin(ph)], -1); e = q2 - poly; pp = poly - c; den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]; den = np.where(np.abs(den) < 1e-12, 1e-12, den); t = (pp[None, :, 0] * e[None, :, 1] - pp[None, :, 1] * e[None, :, 0]) / den; u = (pp[None, :, 0] * d[:, None, 1] - pp[None, :, 1] * d[:, None, 0]) / den; t = np.where((t > 0) & (u >= -1e-6) & (u <= 1 + 1e-6), t, 9).min(1); f = np.clip(r_ / np.interp(th, ph, t), 0, 1.1).astype(f4)
            small = kind == 'm'; Rm = .026 if small else .075; w1, w2, w3 = (.0052, .0026, .0014) if small else (.0092, .0040, .0018); L1, L2, L3 = (.045, .024, .013) if small else (.13, .065, .034)
            tb = th + .045 * pn2(r_ / .06 + k * 3.1, th * 1.2, 40) + .014 * pn2(r_ / .02 + k * 1.7, th * 5, 41); cx, sx = np.cos(tb) * Rm, np.sin(tb) * Rm; N = lambda w, L, sd: pn3(np.stack([cx / w, sx / w, r_ / L + k * 9.73], -1), sd); n1, n2, n3 = N(w1, L1, 1), N(w2, L2, 2), N(w3, L3, 3); n0 = pn3(np.stack([np.cos(th) * 1.4, np.sin(th) * 1.4, np.full(len(a), k * 5.13)], -1), 4)
            # flames: noise stretched along the rays, with a threshold that rises towards the edge so that the ends taper to points
            tone = .16 * math.sin(k * 12.9898); fl = .72 * n1 + .66 * n2 + .42 * n3 + .34 * n0 + np.interp(f, [0, .18, .5, .8, 1], [.62, .52, .32, .08, -.10]) + tone; cw = smo(.34, .06, f + .12 * n0); fl = lerp(fl, .30 + .9 * fb3(P, 60, 3, 61) + .35 * n2, cw * .75); m1, m2, m3 = smo(-.12, 0., fl), smo(.16, .27, fl), smo(.52, .64, fl); fine = .5 + .5 * n3
            v1 = fb3(P, 9, 3, 6); v2 = fb3(P, 38, 3, 8); alb = mix(C['cream'], C['cream2'], np.clip(.35 + .6 * v2 + .4 * v1 - .4 * n2, 0, 1)); alb = mix(alb, mix(C['amber'], C['cream2'], np.clip(fine * .7 - .1, 0, 1)), m1 * .9); alb = mix(alb, mix(C['brown'], C['brown2'], np.clip(.4 + 1. * v1 - .6 * n3, 0, 1)), m2 * .93); alb = mix(alb, C['dark'], m3 * .8)
            core = np.exp(-(f / .22) ** 2); alb = mix(alb, mix(C['brown'], C['amber'], np.clip(.4 + v2 + .4 * n3, 0, 1)), core * .5)
            # growth lines: faint concentric lines, closer together near the edge
            rn = 5 if small else 9; rg = f ** .8 * rn + .16 * pn2(th * 1.6 + k, f * 3, 50) + .06 * v2; rl = np.abs(rg - np.floor(rg) - .5) * 2; ln = smo(.72, .97, rl) * smo(.16, .5, f); alb = alb * (1 - .12 * ln)[:, None]
            back = smo(.4, -.6, np.sin(th)); lip = smo(.0065 + .004 * back, .0024, bd) * (.35 + .4 * back) * (1 - .5 * m3); alb = mix(alb, C['cream'], lip); alb = mix(alb, C['cream2'], .55 * smo(.007, .001, bo))
            gv = 1 - smo(.0008, .0021, bd); alb = mix(alb, C['groove'], gv * .93); h = .0011 * smo(.0004, .0055, bd) + .00007 * n2 + .00009 * n3 * smo(.004, .012, bd) - .00007 * ln + .0004 * core * (0 if small else 1); ro = .36 + .05 * v2 + .1 * ln + .35 * gv + .06 * m2
            # algae: a few patches, thicker at the rear and along the grooves
            z = P[:, 2]; am = fb3(P, 7.5, 4, 12) + .22 * smo(.0, -.42, z) + .16 * smo(.012, .001, bd) - .1 * smo(.1, .3, z); fz = fb3(P, 95, 3, 14); al = smo(.44, .62, am + .42 * fz); alb = mix(alb, mix(C['algae'], C['algae2'], np.clip(.35 + .8 * fz, 0, 1)), al * .72); h = h + al * (.0004 + .0005 * fz); ro = lerp(ro, .86, al)
            d, si, u = seg_dist(a, b, A, B, .003); w = Wd[si] * np.sin(np.pi * np.clip(lerp(U0[si], U1[si], u), .02, .98)) ** .6; sc = (1 - smo(w * .7, w + .0007, d)) * (1 - gv); alb = mix(alb, C['cream'], sc * .42); h = h - .0002 * sc; ro = ro + .18 * sc
            s.alb[i], s.h[i], s.ro[i] = alb, h, ro
        with ThreadPoolExecutor(3) as ex: list(ex.map(one, range(len(n))))

    # ---------- lower edge of the shell ----------
    def rim(s):
        i = np.nonzero((s.ti >= RIM) & (s.ti < RIM + 4))[0]; u, v = s.e[i, 0], s.e[i, 1]; P = s.P[i]; sm = s.g['seams']; d = np.abs(u[:, None] - sm[None]); j = np.searchsorted(sm, u); bd = d.min(1) + .0008 * pn2(u * 200, v * 200, 3); n = fb3(P, 14, 3, 21); n2 = fb3(P, 70, 3, 22)
        l, r = np.r_[0, sm][j], np.r_[sm, 1.4][j]; q = (u - l) / (r - l + 1e-6); bl = smo(.35, .05, np.hypot((q - .5) * 1.5, (v - .012) / .055) - .35 + .22 * n); alb = mix(C['belly'], C['belly2'], np.clip(.35 + .7 * n, 0, 1)); alb = mix(alb, mix(C['brown'], C['amber'], np.clip(.5 + n2, 0, 1)), bl * .6 * smo(.07, .02, v)); gv = 1 - smo(.0012, .0034, bd); alb = mix(alb, C['brown2'], gv * .7); s.alb[i] = alb; s.h[i] = .0008 * smo(0, .005, bd) + .0001 * n2; s.ro[i] = .5 + .06 * n2

    # ---------- seeds for the scales ----------
    def seeds(s):
        r = s.rnd; half = [(.662, .0125), (.624, .029), (.571, .026), (.547, .013), (.549, .038), (.600, .046), (.596, .063), (.599, .080), (.609, .0935), (.577, .047), (.573, .064), (.575, .081), (.581, .098), (.555, .054), (.551, .071), (.553, .088), (.558, .105), (.596, .108), (.535, .028), (.532, .045), (.531, .062), (.530, .079), (.533, .096)]; mid = [(.628, 0), (.598, 0), (.566, 0), (.533, 0)]
        fx = [(z, a, .0088, 1) for z, a in half] + [(z, 0, .0105, 1) for z, a in mid] + [(.644, .0, .008, 1), (.684, .02, .011, 0), (.682, .035, .011, 0), (.69, 0, .011, 0), (.676, .058, .012, 0), (.672, .082, .012, 0), (.645, .034, .0082, 1), (.638, .053, .0112, 1), (.659, .047, .0085, .9), (.618, .047, .0075, 1), (.662, .068, .0085, .55), (.660, .098, .009, .5), (.642, .113, .010, .65), (.622, .116, .009, .8), (.636, .083, .017, 0)]; R = lambda z, a: lerp(.0072, .0046, smo(.535, .47, z)); D = darts(r, (.44, .66, .004, .23), R, 5000, [f[:3] for f in fx])
        kd = np.r_[[f[3] for f in fx], [np.clip((1 - smo(.105, .15, a)) * smo(lerp(.445, .468, min(1, a / .06)), lerp(.485, .53, min(1, a / .06)), z + r.normal(0, .012)) * (.75 + .5 * r.random()), 0, 1) if z > .470 + r.normal(0, .0025) else -1 for z, a, _ in D[len(fx):]]]; k = D[:, 1] > .0045; s.sH = np.vstack([D, (D * [1, -1, 1])[k]]); s.kH = np.r_[kd, kd[k]]; s.rH = np.random.default_rng(4).random((len(D), 4)); s.rH = np.vstack([s.rH, s.rH[k]])
        def limb(sp, L, row1, row2, rowT, mid0, mid1, under):
            u0, a1, b1, a2, b2 = sp[:-1].T; le, te = (a2, b2) if under else (a1, b1); lim = lambda u, w: lerp(np.interp(u, u0, te), np.interp(u, u0, le), w); fx = []
            for w, st, r0 in ((.93, row1, .5), (.735, row2, .42), (.075, rowT, .45)):
                if not st: continue
                x = .055 + r.random() * .01
                while x < L * .985: g_ = st * (1 - .42 * x / L) * r.uniform(.86, 1.16); fx.append((x + g_ / 2, float(lim(x + g_ / 2, w)) + r.normal(0, .0012), min(g_ * r0, .5 * abs(float(lim(x, 1) - lim(x, 0))) * .28 + .003))); x += g_
            nf = len(fx); D = darts(r, (.0, L, -.16, .16), lambda u, v: lerp(mid0, mid1, smo(.05, .3 * L + .06, u)) * lerp(1, .8, smo(.6 * L, L, u)), 7000, fx, lambda u, v: (v < lim(u, 1) + .004) & (v > lim(u, 0) - .004)); return D, nf, r.random((len(D), 4))
        s.sF, s.nF, s.rF = limb(s.g['spanF'], s.g['spanF'][-1, 0], .058, .05, .046, .0055, .0098, False); s.sFb, s.nFb, s.rFb = limb(s.g['spanF'], s.g['spanF'][-1, 0], .058, 0, .05, .0065, .0125, True); s.sB, s.nB, s.rB = limb(s.g['spanB'], s.g['spanB'][-1, 0], .036, 0, .036, .0055, .0098, False); s.sBb, s.nBb, s.rBb = limb(s.g['spanB'], s.g['spanB'][-1, 0], .036, 0, .04, .0065, .012, True)

    # ---------- soft skin: head, neck, body, four flippers ----------
    def soft(s):
        i = np.nonzero((s.ti == HEAD) | (s.ti == BODY) | (s.ti >= FT))[0]; q = dict(i=i, t=s.ti[i], P=s.P[i], ab=s.ab[i], e=s.e[i]); s.alb[i], s.h[i], s.ro[i] = run(s._soft, q, 1 << 15)
    def _soft(s, q):
        t, P, ab, e = q['t'], q['P'], q['ab'], q['e']; g = s.g; x, y, z = P.T; hb = (t == HEAD) | (t == BODY); up = np.where(hb, e[:, 0] / (e[:, 0] + e[:, 1] + 1e-6), np.where((t == FT) | (t == RT), .12, .9)).astype(f4); n1, n2, n3 = fb3(P, 9, 3, 31), fb3(P, 42, 3, 32), fb3(P, 170, 2, 33)
        root = np.where(hb, 0, smo(.02, .10, ab[:, 0])); dor = 1 - smo(.34, .62, up + .08 * n1)
        # grainy skin: small 3D cells, so it runs on across every seam
        bd, _, rn = cell3(P / .0078 + .22 * np.stack([n2, n1, n3], -1), 3); bd = bd * .0078; base = mix(mix(C['belly'], C['belly2'], np.clip(.3 + .6 * n1, 0, 1)), mix(C['skin'], C['skin2'], np.clip(.5 + .7 * n1 + .3 * n2, 0, 1)), dor); core = smo(.0004, .0015, bd); alb = mix(base * (1 - .06 * dor)[:, None], mix(base, C['grain'], (.75 * dor + .05) * (.45 + .8 * rn[:, 0])), core); alb = alb * (1 + .1 * n3)[:, None]; h = .00042 * smo(0, .0024, bd) * (.55 + .45 * dor) + .00006 * n3; ro = .62 + .05 * n2 - .06 * core
        # neck: the large folds match those of the mesh, small ones run around it
        nk = ((t == HEAD) * smo(.405, .432, z) * (1 - smo(.512, .54, z))).astype(f4); a_ = e[:, 0]; w = fb3(P, 7, 2, 46); cr = smo(.45, 1., -np.cos((z - .536) / .0143333 * np.pi + w * .9)); f1 = 1 - np.abs(pn2((z + .006 * w) / .0058, a_ / .11, 44)) * 2.6; f2 = 1 - np.abs(pn2((z + .008 * w) / .0029, a_ / .05, 45)) * 2.6; wr = np.clip(smo(.35, 1, f1) * .8 + smo(.4, 1, f2) * .4, 0, 1); nw = nk * (1 - .35 * smo(.75, 1, up)); alb = alb * (1 - nw * (.34 * cr + .30 * wr))[:, None]; h = h - nw * (.0007 * cr + .00045 * wr)
        def plates(id_, bd, dx, dy, dark, rnd, hot, m, wl=.0011, wh=.0021, hh=.0008):
            """Polygonal scales: dark ground, bright cream edges, slightly pale centres, faint growth lines"""
            nonlocal alb, h, ro
            k = smo(wl, wh, bd + .0003 * n3); ed = smo(wh, .0075, bd); c1 = mix(C['scale2'], C['brown2'], np.clip(rnd[:, 0] * 1.1 - .25, 0, 1)); c2 = mix(C['scale2'], C['scale'], np.clip(.35 + .65 * rnd[:, 1], 0, 1)); c2 = mix(c2, C['brown'], hot); c = mix(c1, c2, ed * (.55 + .45 * rnd[:, 2])); c = c * (1 + .34 * n3 + .30 * n2)[:, None]; c = mix(c, C['amber'], .20 * smo(.2, .8, n2 + .5 * n3) * ed); gl = .5 + .5 * np.sin(bd / .0011 * 2 * np.pi + n2 * 2); c = c * (1 - .10 * gl * smo(.002, .006, bd))[:, None]
            pale = mix(mix(C['belly'], C['belly2'], np.clip(.3 + .7 * n2, 0, 1)), C['skin'], .35 * dor); c = mix(pale * (.97 + .06 * ed)[:, None], c, dark); ln_ = mix(mix(C['skin2'], C['belly2'], .4), C['edge'], np.clip(dark * 1.6, 0, 1)); ln_ = ln_ * (1 + .08 * n3)[:, None]; al = mix(ln_, c, k); alb = mix(alb, al, m); h = lerp(h, hh * smo(.0004, .0042, bd) + .00005 * n3 - .00006 * gl * ed, m); ro = lerp(ro, .46 + .08 * (1 - k) + .05 * n2, m)
        # head
        hd = np.nonzero((t == HEAD) & (z > .455))[0]
        if len(hd):
            k_, b_, dx, dy = cells(z[hd], a_[hd], s.sH[:, :2], s.sH[:, 2] * .9, .0007, .06); dk = s.kH[k_].astype(f4); m = np.zeros(len(t), f4); m[hd] = dk >= 0; full = lambda v, d=0: (lambda o: (o.__setitem__(hd, v), o)[1])(np.full((len(t),) + v.shape[1:], d, f4)); top = full(1 - smo(.02, .05, a_[hd])); plates(None, full(b_), None, None, np.clip(full(np.maximum(dk, 0)), 0, 1), full(s.rH[k_].astype(f4)), top * .75, m)
        # beak, mouth line, nostrils, eyelids
        hh = t == HEAD
        if hh.any():
            yy = y + .0; bk = (hh * smo(.6545, .6685, z - .012 * smo(0, .04, yy) + .004 * n2)).astype(f4); st = pn2(z / .0016 + .6 * n2, a_ / .03, 51); st2 = pn2(z / .006, a_ / .05, 52); cb = mix(C['beak'], C['beak2'], np.clip(.10 + .30 * st + .35 * st2 + .55 * smo(.012, .045, yy) + .25 * n1, 0, 1)); alb = mix(alb, cb, bk); h = lerp(h, .00012 * st + .0001 * n2, bk); ro = lerp(ro, .36 + .08 * st, bk)
            mo = np.abs(e[:, 2]) + .0003 * n3; mz = hh * smo(.578, .592, z) * (1 - smo(.700, .708, z)); ln = mz * (1 - smo(.0008, .0022, mo)); lp = mz * smo(.0075, .002, mo) * (1 - ln); alb = mix(alb, C['beak'], lp * .45); alb = mix(alb, C['mouth'], ln * .95); h = h - .0011 * ln
            d = np.linalg.norm(np.stack([np.abs(x), y, z], -1) - g['nos'], axis=1); nz = hh * (1 - smo(.0019, .0034, d)); alb = mix(alb, C['mouth'], nz * .96); h = h - .0014 * nz + hh * .0005 * np.exp(-((d - .0046) / .0014) ** 2)
            dx, dy = ab[:, 0] - g['eQ'][0], ab[:, 1] - g['eQ'][1]; el = np.where(hh, np.hypot(dx / .0162, dy / .0105), 9); m = hh * (1 - smo(1.95, 2.35, el + .15 * n2)); an = np.arctan2(dy, dx); rr = el * 4.6 + .5 * n2 + .35 * pn2(an * 3, el * 2, 53); rl = smo(.55, .98, np.abs(rr - np.floor(rr) - .5) * 2); lid = mix(mix(C['skin'], C['skin2'], np.clip(.55 + .6 * n2, 0, 1)), C['grain'], np.clip(.62 * (1 - smo(1.05, 1.5, el)) + .5 * rl, 0, 1)); lid = mix(lid, C["mouth"], .92 * (1 - smo(1.09, 1.27, el))); alb = mix(alb, lid, m); h = lerp(h, -.00035 * rl + .0001 * n3, m); ro = lerp(ro, .5, m)
        # the four flippers
        for T_, sd, nf, rd, sp, und in ((FT, s.sF, s.nF, s.rF, 'spanF', 0), (FB, s.sFb, s.nFb, s.rFb, 'spanF', 1), (RT, s.sB, s.nB, s.rB, 'spanB', 0), (RB, s.sBb, s.nBb, s.rBb, 'spanB', 1)):
            j = np.nonzero(t == T_)[0]
            if not len(j): continue
            u, v = ab[j].T; k_, b_, dx, dy = cells(u, v, sd[:, :2], sd[:, 2] * .95, .0008, .07); L = g[sp][-1, 0]; S0 = g[sp][:-1]; le = np.interp(u, S0[:, 0], S0[:, 3 if und else 1]); te = np.interp(u, S0[:, 0], S0[:, 4 if und else 2]); us = sd[k_, 0]; w = np.clip((v - te) / (le - te + 1e-6), 0, 1); b_ = np.minimum(b_, np.maximum(np.minimum(le - v, v - te), 0) * 1. + .0006); rk = rd[k_].astype(f4)
            if und: big = k_ < nf; lead = big & (sd[k_, 1] > np.interp(us, S0[:, 0], (S0[:, 3] + S0[:, 4]) / 2)); dk = np.where(lead, .85 * (rk[:, 3] < .9), np.where(big, .55 * (rk[:, 3] < .35 + .4 * us / L), .9 * (rk[:, 3] < .42 * smo(.45 * L, .95 * L, us)))) * smo(.06, .13, us)
            else: dk = np.ones(len(j), f4)
            live = us > .052 + .018 * rk[:, 2]; full = lambda v, d=0: (lambda o: (o.__setitem__(j, v), o)[1])(np.full((len(t),) + v.shape[1:], d, f4)); plates(None, full(b_), None, None, full(dk.astype(f4)), full(rk), full((.35 * (rk[:, 0] > .6)).astype(f4)), full(live.astype(f4)), .0011, .0023, .0009)
        # plastron: cream-yellow plates, thin brown seams, amber halos
        bo = t == BODY
        if bo.any():
            bb = e[:, 1] + .0015 * n2; pl = (bo * smo(.2085, .205, bb - .03 * np.cos(z * 5) + .03) * smo(-.445, -.425, z) * smo(.40, .385, z)).astype(f4); zz = (z + .42 + .012 * np.sin(bb * 22)) / .1335; cz = np.abs(zz - np.round(zz)) * .1335; sm = np.minimum(np.minimum(cz, bb + .0), np.abs(bb - .205 + .03 * (1 - np.cos(z * 5)))); gv = 1 - smo(.0009, .0032, sm); rad = np.hypot(((zz % 1) - .5) * .13, bb - .1) * 9; c = mix(C['belly'], srgb('#d79f4e'), np.clip(.15 + .55 * n1 + .35 * smo(1, .2, rad), 0, .75)); c = c * (1 + .06 * n3 + .1 * n2)[:, None]; c = mix(c, C['brown2'], gv * .62); alb = mix(alb, c, pl); h = lerp(h, .0009 * smo(0, .006, sm) + .00008 * n3, pl); ro = lerp(ro, .45 + .05 * n2, pl)
        return np.clip(alb, .004, .95).astype(f4), h.astype(f4), np.clip(ro, .05, 1).astype(f4)

    # ---------- eyes ----------
    def eye(s):
        i = np.nonzero(s.ti == EYE)[0]; x, y = s.ab[i].T; g = np.degrees(np.hypot(x, y) / .0215); an = np.arctan2(y, x); st = pn3(np.stack([np.cos(an) * 9, np.sin(an) * 9, g / 9], -1), 3); st2 = pn3(np.stack([np.cos(an) * 24, np.sin(an) * 24, g / 14], -1), 4); ir = mix(srgb('#1d110a'), srgb('#5e3c1c'), np.clip(.42 + .55 * st + .5 * st2 + .35 * smo(26, 19, g), 0, 1)); c = mix(srgb('#040303'), ir, smo(15.4, 17, g + .3 * st)); c = mix(c, srgb('#0d0806'), smo(24.5, 28.5, g)); c = mix(c, srgb('#2a1d14'), .6 * smo(31, 38, g)); s.alb[i] = c; s.h[i] = 0; s.ro[i] = .1

    def paint(s):
        s.shell(); s.rim(); s.soft(); s.eye(); S = s.S; n = S.relief(s.h, s.su, s.sv); n[s.ti == EYE] = (0, 0, 1); c = S.small(s.alb); nr = nrm(S.small(n)); ro = S.small(s.ro); return enc(c), np.concatenate([nr[..., :2] * .5 + .5, ro], -1)

def views(G, tex, names, out, tag=''):
    """Checks it from the distance a diver sees it"""
    c0 = np.array([0, .03, 0]); eye = np.array([.07, .02, .64]); VW = dict(
        near=[((-.55, .62, .05), (-.12, .13, .0), 50)], near2=[((.62, .42, .62), (.12, .05, .30), 50)], head1=[((.42, .12, .92), (.03, .0, .60), 42)], neck=[((.48, .28, .62), (.05, .02, .47), 42)],
        shell=[((-.95, .75, -.15), (0, .1, -.02), 52), ((.55, .55, .25), (.12, .12, .05), 50)], far=[((1.25, .75, .9), c0, 48), ((0, 1.75, -.35), c0, 44), ((1.5, .15, 0), c0, 44), ((-1., -.9, .5), c0, 50)], head=[((.52, .16, .95), (.03, .0, .58), 40), ((.75, .1, .56), (.02, 0, .55), 40)], close=[((.30, .07, .72), (.06, .01, .60), 40), ((.10, .28, .85), (0, .02, .60), 40)], flippers=[((.75, .55, .65), (.5, -.08, .2), 46), ((.55, -.55, .75), (.45, -.08, .2), 46)], rear=[((.55, .45, -1.0), (.2, -.02, -.42), 44), ((-.1, -.75, -.2), (0, -.05, .05), 60)])
    for nm in names:
        raw = None
        if ':' in nm: nm, raw = nm.split(':')
        one = len(VW[nm]) == 1; board(f'{out}/turtle_{nm}{raw or ""}{tag}.png', [shot(G, tex, e, t, f, (1400, 900) if one else (700, 450), 1 if one else 2, -6., raw=raw, caus=.5 if one else 0) for e, t, f in VW[nm]], 2)
if __name__ == '__main__':
    import time; t0 = time.time(); g = dict(np.load(sys.argv[1], allow_pickle=True)); out = sys.argv[2]; sk = Skin(g); print('laid out', round(time.time() - t0, 1)); c, n = sk.paint(); print('painted', round(time.time() - t0, 1)); png(out + '/turtle_c.png', c); png(out + '/turtle_n.png', n)
    G = dict(V=g['V'], N=g['N'], T=g['T'], C=g['C'], M=g['M'], uvc=sk.uvc); views(G, (mips(dec(c).astype(f4)), mips(n)), sys.argv[3:], out); print('done', round(time.time() - t0, 1))
