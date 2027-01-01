"""Humpback whale skin: paints whale_c.jpg (colour) and whale_n.jpg (r,g OpenGL normals, b roughness), 2048 x 2048.
whale.py calls paint() once the mesh is built. To check it without Blender: python3 blender/whale_skin.py <whale_geo.npz> <output folder> [fast] [view names...]
Every pattern on the body is computed from 3D coordinates (|x|, y, z), so it runs on across the UV seams; left and right mirror each other."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paint import *
SIZE = 2048
FT, FL, BACK, PT, PB, UT, UB, DOR, EYE, BARN = range(10)
# piece: (pixels per metre, origin x, origin y, 2x2 matrix from flat (a, b) to image (x, y))
LAY = {FT: (273.817, 6, 6, (1.03719, 0.0, 0.0, 0.96415)), FL: (273.817, 6, 1198, (1.03719, 0.0, 0.0, -0.96415)), BACK: (208.844, -1600.4, 2042, (1.11088, 0.0, 0.0, -0.90019)), PT: (262.0, 1418.6, 1405.7, (-0.99452, -0.10453, -0.10453, 0.99452)), PB: (262.0, 1973.4, 1841.8, (-0.97815, -0.20791, -0.20791, 0.97815)),
       UT: (214.0, 753.4, 489.4, (-0.86603, -0.5, -0.5, 0.86603)), UB: (214.0, 1481.3, 1375.1, (0.95106, -0.30902, -0.30902, -0.95106)), DOR: (250.0, 498.4, 682.4, (-0.45399, -0.89101, -0.89101, 0.45399)), EYE: (440.0, 741.5, 1521.3, (1.0, 0.0, 0.0, -1.0)), BARN: (42.0, 1700.0, 1581.0, (1.0, 0.0, 0.0, -1.0))}
def place(isl, pc):
    uv = np.zeros_like(pc)
    for k, (s, ox, oy, m) in LAY.items(): i = isl == k; a, b = pc[i][..., 0], pc[i][..., 1]; uv[i] = np.stack([ox + s * (m[0] * a + m[1] * b), oy + s * (m[2] * a + m[3] * b)], -1)
    return uv
C = {k: srgb(v) for k, v in dict(dark='#1d242a', dark2='#333d45', grey='#5b676f', mist='#8d989e', white='#e3e4dd', white2='#b4bcbc', film='#c2b48c', groove='#0f1316', scar='#c9cfce', scar2='#8a959b', grey2='#4d585f', bump='#59646b', lid='#14181b').items()}
f3 = lambda *a: np.array(a, f4)

def seg3(P, A, B, near):
    """Distance from points to 3D segments (only nearby ones). Returns (distance, which segment, position along it)"""
    n = len(P); O, K, U = np.full(n, 9, f4), np.zeros(n, i4), np.zeros(n, f4)
    if not len(A): return O, K, U
    lo, hi = P.min(0) - near, P.max(0) + near; k = np.nonzero(((np.maximum(A, B) > lo) & (np.minimum(A, B) < hi)).all(1))[0]
    for a in range(0, len(k), 48):
        q = k[a:a + 48]; e = B[q] - A[q]; l = (e ** 2).sum(1) + 1e-12; d = P[:, None] - A[None, q]; t = np.clip((d * e[None]).sum(2) / l, 0, 1); r = np.sqrt(((d - t[..., None] * e[None]) ** 2).sum(2)); i = r.argmin(1); j = np.arange(n); m = r[j, i] < O; O[m] = r[j, i][m]; K[m] = q[i][m]; U[m] = t[j, i][m]
    return O, K, U

class Skin:
    def __init__(s, g, k=2):
        s.g = g; s.isl, s.pc, s.ex = g['isl'], g['pc'], g['ex']; s.V, s.T = g['V'], g['T']; s.uvc = place(s.isl, s.pc); s.b = np.nonzero(g['bk'])[0]; s.S = S = Sheet(s.uvc[s.b], SIZE, k); print('covered', round(S.used * 100, 1), '% of the image,', len(S.t) // 1000, 'thousand points'); s.ib = s.isl[s.b]
        Tu, Tv = metric(s.V[s.T[s.b]], s.uvc[s.b]); sc = np.array([1 / LAY[i][0] for i in range(10)])[s.ib]; s.mu, s.mv = (np.where(s.ib == BARN, np.linalg.norm(q, axis=1), np.clip(np.linalg.norm(q, axis=1), sc * .6, sc * 1.8)).astype(f4) for q in (Tu, Tv))
        Q = s.V[s.T[s.b]].astype(f4); Q[..., 0] = np.abs(Q[..., 0]); s.Pc, s.Ac, s.Ec = Q, s.pc[s.b].astype(f4), s.ex[s.b].astype(f4); s.TM, s.NP = float(g['TM']), float(g['NP']); s.cm, s.sc = g['cm'], float(g['sc']); s.scars()
    def fin(s, p): return ((np.asarray(p, float) - s.cm) * s.sc).astype(f4)

    # ---------- scars and old barnacle marks: sown once, stored in 3D coordinates ----------
    def on(s, d, t):
        """(d, t) on the body -> a 3D point"""
        g = s.g; a = np.clip(np.interp(d, g['Gd'], np.arange(len(g['Gd']))), 0, len(g['Gd']) - 1.001); b = np.clip(np.asarray(t, float), 0, 1) * (len(g['Gt']) - 1.001); i, j = np.floor(a).astype(int), np.floor(b).astype(int); u, v = (a - i)[..., None], (b - j)[..., None]; G = g['GP']; return (G[i, j] * (1 - v) + G[i, j + 1] * v) * (1 - u) + (G[i + 1, j] * (1 - v) + G[i + 1, j + 1] * v) * u
    def walk(s, d, t, an, L, cv, n=10):
        """Walks along the skin from (d, t) at the angle an (0 = towards the tail, 90 degrees = down to the belly)"""
        o = [s.on(d, t)]; e = L / n
        for _ in range(n):
            ed = np.linalg.norm(s.on(d + .02, t) - s.on(d - .02, t)) / .04 + 1e-6; et = np.linalg.norm(s.on(d, min(1, t + .01)) - s.on(d, max(0, t - .01))) / .02 + 1e-6; d = d + e * math.cos(an) / ed; t = min(1., t + e * math.sin(an) / et); an += cv * e
            if t < .015: break
            o.append(s.on(d, t))
        return np.array(o)
    def scars(s):
        r = np.random.default_rng(21); A, B, W, K, U0, U1 = ([] for _ in range(6)); lo_ = lambda p: s.TM + (1 - s.TM) * p; eye = s.fin(s.g['eye'][0])
        def add(P, w, k):
            n = len(P) - 1
            if n < 2: return
            if np.linalg.norm(P - eye, axis=1).min() < .26: return
            for j in range(n): A.append(P[j]); B.append(P[j + 1]); W.append(w); K.append(k * float(smo(.0, .30, P[j, 0]))); U0.append(j / n); U1.append((j + 1) / n)
        thin = lambda d: 1 - .45 * float(smo(8.2, 11, d)); str_ = lambda: .16 + .84 * r.beta(1.1, 2.1)                                                                                                                                     # most scars are faint, a few stand out
        for _ in range(54): d, t, k = r.uniform(2.7, 10.6), r.uniform(.13, .5), str_(); q = 1 - .7 * float(smo(5.2, 3.8, d) * smo(.36, .26, t)); add(s.walk(d, t, r.choice((0, math.pi)) + r.normal(0, .5), r.uniform(.3, 1.9) * thin(d) * q, r.normal(0, .5), 16), r.uniform(.0018, .0058) * thin(d), k * q)                 # long streaks
        for _ in range(26): d = r.uniform(1., 10.6); add(s.walk(d, r.uniform(.05, .95), r.uniform(0, 6.28), r.uniform(.12, .5) * thin(d), r.normal(0, 2.5), 9), r.uniform(.0016, .0046) * thin(d), str_())                                         # short streaks in any direction
        for _ in range(11):                                                                                                                                                                                                                 # tooth marks: 4 to 6 parallel streaks
            d, t, an, L, cv, n, gp = r.uniform(3.8, 10.8), r.uniform(.12, .46), r.uniform(-1.2, 1.2), r.uniform(.25, .6), r.normal(0, .8), int(r.integers(4, 7)), r.uniform(.024, .04)
            p0 = s.on(d, t); et = np.linalg.norm(s.on(d, t + .01) - s.on(d, t - .01)) / .02; k = .3 + .6 * r.random()
            for m in range(n): add(s.walk(d + m * gp * math.sin(an) + r.normal(0, .012), t - m * gp * math.cos(an) / et, an + r.normal(0, .03), L * r.uniform(.6, 1), cv, 9), r.uniform(.0018, .0034) * thin(d), k * r.uniform(.6, 1))
        for _ in range(34): add(s.walk(r.uniform(.4, 2.6), lo_(r.uniform(.02, .5)), r.uniform(0, 6.28), r.uniform(.06, .25), r.normal(0, 4), 6), r.uniform(.0016, .0036), str_())                                                             # chin and jaw: dense short scratches
        s.ln = [np.array(q, f4) for q in (A, B, W, K, U0, U1)]
        R = []                                                                                                                                                                                                                              # rings left by barnacles: centre, radius, line, strength, id
        def ring(p, a, b, k): R.append([*p, r.uniform(a, b), r.uniform(.0018, .0042), k * (.12 + .88 * r.beta(1.2, 1.9)), r.random() * 50])
        for _ in range(104): ring(s.on(r.uniform(.25, 2.7), lo_(r.beta(1.1, 2.6) * .6 + .015)), .011, .030, 1)
        for _ in range(34): ring(s.on(r.uniform(.12, 1.2), r.uniform(.8, 1)), .012, .03, 1)
        for _ in range(26): ring(s.on(r.uniform(.3, 2.4), r.uniform(.12, .37)), .012, .028, .9)
        for _ in range(30): ring(s.on(r.uniform(2.8, 11), r.uniform(.03, .95)), .014, .036, .8)
        for c in s.g['clus']:
            for _ in range(7): ring(s.fin(c[:3]) + r.normal(0, c[3] * .8, 3), .011, .026, 1)
        s.rg = np.array(R, f4); s.bite = np.array([[*s.on(r.uniform(2, 12), r.uniform(.06, .8)), r.uniform(.017, .032), r.uniform(.35, .8)] for _ in range(26)], f4)
        q = r.random; s.fin2 = {}                                                                                                                                                                                                           # streaks on the fins: in flat coordinates (u, v)
        for k, sp, n in ((PT, 'spP', 40), (PB, 'spP', 40), (UT, 'spU', 17), (UB, 'spU', 22)):
            L = s.g[sp][-1, 0]; S0 = s.g[sp][:-1]; c = 3 if k in (PB, UB) else 1; a_ = []
            for _ in range(n):
                u = r.uniform(.12, .97) * L; le, te = np.interp(u, S0[:, 0], S0[:, c]), np.interp(u, S0[:, 0], S0[:, c + 1]); v = lerp(te, le, r.uniform(.05, .95)); an = r.normal(0, .7) + r.choice((0, math.pi)); ln = r.uniform(.06, .7) * (1 - .5 * u / L); cv = r.normal(0, 1.5); w = r.uniform(.0016, .0040); m = 1 if r.random() < .75 else int(r.integers(3, 6)); kk = str_()
                for j in range(m):
                    p = np.array([u - j * .03 * math.sin(an), v + j * .03 * math.cos(an)]); x = an
                    for h in range(7): p2 = p + ln / 7 * np.array([math.cos(x), math.sin(x)]); a_.append([*p, *p2, w, kk, h / 7, (h + 1) / 7]); p = p2; x += cv * ln / 7
            s.fin2[k] = np.array(a_, f4)

    # ---------- ground colour shared by the body and the base of the fins ----------
    def base(s, P):
        x, y, z = P.T; q = lambda ax, az, sd: pn3(np.stack([x / ax, y / ax, z / az], -1), sd); st = P * f3(1, 1, .55)
        n1, n2, n3, n4, n5 = fb3(P, .5, 3, 1), fb3(P * f3(1, 1, .6), 1.7, 3, 2), fb3(st, 5.5, 3, 5), fb3(st, 21, 3, 7), fb3(P * f3(1, 1, .7), 78, 2, 8); li = q(.0135, .26, 11); li2 = q(.03, .7, 12)
        dark = mix(C['dark'], C['dark2'], np.clip(.5 + .55 * n1 + .45 * n2 + .35 * n3 + .2 * n4, 0, 1)); fm = smo(-.35, .5, .85 * n2 + .7 * n1 + .35 * n3); v = fm * .95 - .72 + .50 * n4 + .34 * n5 + .46 * n3 + .24 * li + .10 * li2; fr = smo(-.16, .52, v)
        alb = mix(dark, C['grey'], fr * .58); alb = mix(alb, C['mist'], smo(.20, .85, v + .20 * n5) * .34); alb = alb * (1 + .13 * n5 + .10 * li + .05 * li2)[:, None]
        # faint wrinkles: lengthwise, in patches
        w1 = smo(.78, 1, 1 - np.abs(q(.055, .75, 13) + .12 * n4) * 2.0) * smo(-.05, .4, fb3(P, .9, 2, 14)); w2 = smo(.8, 1, 1 - np.abs(q(.028, .30, 15) + .10 * n5) * 2.2) * smo(.0, .45, fb3(P, 1.3, 2, 16)); wr = np.clip(w1 + .6 * w2, 0, 1); alb = alb * (1 - .22 * wr)[:, None]
        h = .00035 * n4 + .00020 * n5 + .00026 * li + .0003 * li2 - .0011 * wr; ro = .60 + .07 * n4 + .05 * n5 + .12 * fr + .04 * li
        return alb, h.astype(f4), ro, (n1, n2, n3, n4, n5, li, fr)
    def marks(s, P, alb, h, ro, n4, n5, pale=0., lines=None, dens=1.):
        """Long scars, round barnacle marks, bites: the same formula for every piece. pale = mask of the white skin (scars on white skin are grey)"""
        cs = mix(np.broadcast_to(C['scar'], alb.shape), C['grey2'], pale); A, B, W, K, U0, U1 = s.ln; brk = smo(-.62, .10, pn3(P / .17, 31) + .22 * n5 + .15 * n4)
        d, k, u = seg3(P, A, B, .012) if lines is None else lines; w = W[k] if lines is None else s._w; kk = K[k] if lines is None else s._k; tp = np.sin(np.pi * np.clip(lerp(U0[k], U1[k], u) if lines is None else s._u, .02, .98)) ** .5
        d = d + .0012 * n5; m = (1 - smo(w * tp * .55, w * tp + .0028, d)) * kk * brk * (tp > .1); alb = mix(alb, cs, np.clip(m, 0, 1) * lerp(.72, .5, pale)); h = h + .0005 * m; ro = ro + .10 * m
        return s.rings(P, alb, h, ro, n5, cs)
    def rings(s, P, alb, h, ro, n5, cs):
        lo, hi = P.min(0) - .045, P.max(0) + .045; R = s.rg; k = np.nonzero(((R[:, :3] > lo) & (R[:, :3] < hi)).all(1))[0]; m = np.zeros(len(P), f4); f = m.copy()
        for i in k:
            c = R[i]; e = P - c[:3]; d = np.sqrt((e * e).sum(1)); q = np.nonzero(d < c[3] + .015)[0]
            if not len(q): continue
            g = pn3(P[q] / (c[3] * .9) + c[6], 33); g2 = pn3(P[q] / (c[3] * 1.7) + c[6] * 1.7, 34); dd = np.abs(d[q] * (1 + .16 * g) - c[3]) + .0009 * n5[q]; v = (1 - smo(c[4] * .5, c[4] + .0022, dd)) * smo(-.42, .22, g2 + .25 * g + .2) * c[5]; m[q] = np.maximum(m[q], v); f[q] = np.maximum(f[q], (d[q] < c[3]) * .16 * c[5])
        alb = mix(alb, cs, np.clip(m * .75 + f, 0, 1)); h = h + .0005 * m; ro = ro + .1 * m
        for c in s.bite:
            e = (P - c[:3]) * f3(1, 1, .7); d = np.sqrt((e * e).sum(1)) / c[3]; q = d < 1.7
            if q.any(): v = (1 - smo(.75, 1.05, d + .22 * n5)) * c[4]; alb = mix(alb, C['scar2'], v * .6); h = h - .0012 * (1 - smo(.6, 1.1, d)) * c[4]; alb = alb * (1 - .25 * np.exp(-((d - 1.1) / .16) ** 2) * c[4])[:, None]
        return alb, h, ro
    def dots(s, P, cell, sd, lo, hi):
        """Random round spots: returns (a function that picks by probability p -> mask)"""
        _, cd, rn = cell3(P / cell, sd, .8); rad = lo + (hi - lo) * rn[:, 1] ** 2.4; cd = cd * (1 + .5 * pn3(P / (cell * .33), sd + 1)); m = (1 - smo(rad * .6, rad * 1.3, cd)) * (.45 + .55 * rn[:, 2]); return lambda p: m * (rn[:, 0] < p)

    # ---------- body ----------
    def body(s, P, e, isl):
        g = s.g; d, t, mo = e.T; y = P[:, 1]; alb, h, ro, (n1, n2, n3, n4, n5, li, fr) = s.base(P); TM = s.TM; lat = np.where(t > TM, ((t - TM) / (1 - TM) - .1) / .9, -1).astype(f4); per = np.interp(d, g['dv'], g['per']).astype(f4); f = lat * s.NP
        # white skin on the throat and belly: a blotchy border that follows the pleats
        fl = pn2(f * 1.15 + 3, d * .55, 41); m = lat + .40 * n1 + .24 * n2 + .17 * n3 + .10 * n4 + .13 * fl; al = smo(.35, .85, d + .6 * n2 + .3 * n1 + .25 * n3) * (1 - smo(6.9, 7.4, d + .9 * n1 + .4 * n2 + .3 * n3)); wh = smo(.30, .40, m) * (lat > 0) * al; b2 = smo(.12, .24, n2 + .5 * n1 + .3 * n3 + .12 * n4) * smo(6.9, 7.3, d) * (1 - smo(8.8, 9.5, d + .4 * n3)) * smo(.42, .58, lat + .15 * n3); wh = np.maximum(wh, b2 * .92)
        lz = (lat > -.02) & (d > .15) & (d < 9.8)
        if lz.any():
            i = np.nonzero(lz)[0]; p = P[i]; a = al[i]; mm = m[i]; q = s.dots(p, .034, 51, .10, .42)(np.clip((mm - .02) / .3, 0, 1) * .75 * a); q2 = s.dots(p, .075, 52, .12, .40)(np.clip((mm - .05) / .3, 0, 1) * .6 * a); k = s.dots(p, .045, 53, .10, .40)(np.clip((.85 - mm) / .5, 0, 1) * .55 * (mm > .3)); w = np.maximum(wh[i], np.maximum(q, q2) * .9); wh[i] = w * (1 - k * .8)
        pale = mix(C['white2'], C['white'], np.clip(.62 + .7 * n3 + .45 * n4 + .2 * n5, 0, 1)); pale = mix(pale, C['film'], np.clip(.10 + .5 * n2 + .3 * n3, 0, .45)); pale = pale * (1 + .06 * n5 + .05 * li)[:, None]; alb = mix(alb, pale, wh * .96); ro = lerp(ro, .62 + .06 * n4, wh)
        # throat grooves
        k = np.clip(np.round(f), 0, 8).astype(int); gd = np.abs(f - k + .035 * n3) * per + .0010 * n5; G0, G1 = np.array(g['G0'], f4)[k], np.array(g['G1'], f4)[k]; ac = (lat > -.03) * smo(G0 - .05, G0 + .3, d) * (1 - smo(G1 - .75, G1 - .1, d)); gl = ac * (1 - smo(.0035, .0125, gd)); sh = ac * np.exp(-(gd / .034) ** 2)
        alb = alb * (1 - .30 * sh * (.6 + .4 * wh))[:, None]; alb = mix(alb, C['groove'], gl * .93); h = h - .0085 * ac * np.exp(-(gd / .0105) ** 2); ro = ro + .08 * gl; cr = smo(.72, 1, 1 - np.abs(pn2(f * 3.3, d * .8, 42)) * 2.4) * (lat > 0) * smo(.8, 1.6, d) * (1 - smo(6, 7, d)); h = h - .0013 * cr; alb = alb * (1 - .16 * cr)[:, None]
        # mouth line, lips
        am = smo(.03, .2, d) * (1 - smo(2.85, 3.15, d)); q = np.abs(mo + .003 * n4); ml = am * (1 - smo(.007, .021, q)); lp = am * np.exp(-((mo - .05) / .035) ** 2) * smo(-.1, .5, n3 + .4 * n4); alb = mix(alb, C['scar2'], lp * .38); alb = mix(alb, C['groove'], ml * .95); h = h - .008 * ml
        # bumps on the head: a paler top, a hair dot in the middle
        T_ = g['tub']; c = s.fin(T_[:, :3]); lo, hi = P.min(0) - .12, P.max(0) + .12
        for j in np.nonzero(((c > lo) & (c < hi)).all(1))[0]:
            r_ = T_[j, 3]; q = np.sqrt(((P - c[j]) ** 2).sum(1)) / r_
            if q.min() > 2: continue
            v = 1 - smo(.35, 1.4, q + .3 * n4); alb = mix(alb, C['bump'], v * .40); alb = alb * (1 - .16 * np.exp(-((q - 1.45) / .25) ** 2))[:, None]; pit = 1 - smo(.05, .13, q); alb = mix(alb, C['groove'], pit * .8); h = h - .002 * pit; sc_ = smo(.05, .5, n5 + .7 * n4) * np.exp(-((q - .55) / .35) ** 2) * (T_[j, 4] * 37 % 1); alb = mix(alb, C['scar2'], sc_ * .5)
        # eyes: wrinkles around the lids, dark skin around the eye
        E = g['eye']; c = s.fin(E[0]); r_ = P - c; xe, ye = r_ @ E[1].astype(f4) / s.sc, r_ @ E[2].astype(f4) / s.sc; near = (np.abs(xe) < .7) & (np.abs(ye) < .5) & (np.abs(d - 3.27) < .8)
        if near.any():
            i = np.nonzero(near)[0]; xx, yy = xe[i], ye[i] + .004; el = np.hypot(xx / .078, yy / .040); el2 = np.hypot(xx / (.078 * 1.25), yy / .062); a = np.arctan2(yy, xx); n = n4[i]; z_ = 1 - smo(1.6, 3.3, el2 + .4 * n3[i]); alb[i] = mix(alb[i], C['dark'], z_ * .72); v = el2 * 2.7 + .55 * n + .5 * pn2(np.cos(a) * 2 + 5, np.sin(a) * 2 + el2 * .7, 61); l = smo(.70, .98, 1 - np.abs(v - np.round(v)) * 2) * smo(.95, 1.2, el2) * (1 - smo(2.3, 3.4, el2)); alb[i] = alb[i] * (1 - .55 * l)[:, None]; h[i] -= .0035 * l; hi_ = np.exp(-((v % 1 - .5) / .16) ** 2) * (l < .1) * (1 - smo(1.4, 3., el2)) * smo(.95, 1.2, el2); alb[i] = mix(alb[i], C['grey'], hi_ * .20)
            cf = smo(.75, 1, 1 - np.abs(pn2(yy / .021 + .5 * n, xx / .22, 62)) * 2.2) * smo(1.6, 2.4, el) * np.exp(-(yy / .10) ** 2) * (1 - smo(.30, .55, np.abs(xx))); alb[i] = alb[i] * (1 - .35 * cf)[:, None]; h[i] -= .0022 * cf; rim = 1 - smo(1.02, 1.35, el); alb[i] = mix(alb[i], C['lid'], rim * .9); ro[i] = lerp(ro[i], .32, rim); wt = s.dots(P[i], .022, 63, .1, .42)(.10 * np.exp(-((el2 - 1.9) / .5) ** 2) * (yy > 0)); alb[i] = mix(alb[i], C['scar'], wt * .5)
        # blowhole
        c, fd = s.fin(g['blow'][:3]), g['blow'][3:].astype(f4); r_ = P - c
        if (np.abs(r_) < .45).all(1).any(): a = r_ @ fd; b = np.sqrt(np.maximum(0, (r_ ** 2).sum(1) - a * a)); q = np.hypot(a / .128, b / .021); v = 1 - smo(.75, 1.1, q + .1 * n4); alb = mix(alb, C['groove'], v); q2 = np.hypot(a / .2, b / .085); l = np.exp(-((q2 - 1) / .14) ** 2); alb = alb * (1 - .35 * l)[:, None]; alb = mix(alb, C['grey'], np.exp(-((q2 - .62) / .2) ** 2) * .3 * (1 - v)); h = h - .002 * l
        # crosswise folds at the tail stalk and behind the base of the flippers
        tw = smo(.8, 1, 1 - np.abs(pn3(P * f3(1.6, 1.6, 17), 17) + .1 * n4) * 2.1) * np.maximum(smo(10.2, 11.2, d) * .8, np.exp(-((d - 5.35) / .45) ** 2 - ((y + .72) / .55) ** 2)); alb = alb * (1 - .25 * tw)[:, None]; h = h - .0015 * tw
        return s.marks(P, alb, h, ro, n4, n5, wh)

    # ---------- fins ----------
    def limb(s, P, ab, e, isl):
        g = s.g; t, c, _ = e.T; u, v = ab.T; alb, h, ro, (n1, n2, n3, n4, n5, li, fr) = s.base(P); flip = (isl == PT) | (isl == PB); fluke = (isl == UT) | (isl == UB); und = (isl == PB) | (isl == UB); sp = g['spP'] if flip.any() else g['spU'] if fluke.any() else g['spD']; L = sp[-1, 0]; k = 3 if und.any() else 1; S0 = sp[:-1]; le, te = np.interp(u, S0[:, 0], S0[:, k]).astype(f4), np.interp(u, S0[:, 0], S0[:, k + 1]).astype(f4); el, et = np.maximum(le - v, 0), np.maximum(v - te, 0); w = np.zeros(len(P), f4); x = u / L; m = None
        nn = .55 * n2 + .42 * n3 + .24 * n4
        if flip.any():
            me = .62 * x + nn * .95 + .62 * smo(.12, .28, x + .10 * n3) - .12                                                                                                                                                                # right on the leading edge: shared by the upper and the lower side
            if und.any(): m = lerp(1.0 * smo(.03, .20, x + .05 * n3) + nn * .75 - .55 * smo(.085, .0, et) * smo(.95, .6, x), me, np.exp(-(el / .10) ** 2))
            else: m = me - .62 * smo(.12, .28, x + .10 * n3) * (1 - np.exp(-(el / .085) ** 2))
            w = smo(.40, .51, m)
        elif fluke.any():
            ed = np.maximum(smo(.10, .03, et), .8 * smo(.055, .01, el))
            if und.any(): st = pn2(v / .10 + 1.5 * x, x * 3, 71); m = .95 * smo(.10, .34, x) + nn * .8 + .28 * st - 1.05 * ed; w = smo(.36, .50, m)
            else: m = nn * .8 + .15; w = smo(.52, .62, m) * smo(.25, .5, x) * .55
        else: w = smo(.42, .80, nn + .30 * smo(.45, 1, x)) * .30; m = w * 0
        dn = .45 if fluke.any() else 1.; dk = s.dots(P, .030, 72, .10, .42)(np.clip((1.05 - m) / .7, 0, 1) * .42 * (m > .42)); dk2 = s.dots(P, .07, 73, .1, .36)(np.clip((1.0 - m) / .7, 0, 1) * .38 * (m > .42)); lt = s.dots(P, .032, 74, .10, .42)(np.clip((m - .0) / .42, 0, 1) * .50 * dn * smo(.05, .15, x)); w = np.maximum(w, lt * .8) * (1 - .82 * np.maximum(dk, dk2))
        pale = mix(C['white2'], C['white'], np.clip(.62 + .7 * n3 + .45 * n4 + .2 * n5, 0, 1)); pale = mix(pale, C['film'], np.clip(.02 + .4 * n2 + .3 * n3, 0, .32)); alb = mix(alb, pale * (1 + .06 * n5)[:, None], w * .96); ro = lerp(ro, .60 + .06 * n4, w)
        # ribs and folds along the fin, crosswise folds at the knobs of the leading edge
        r1 = smo(.76, 1, 1 - np.abs(pn2(v / .045 + .4 * n3, u / .75, 75)) * 2.2) * smo(-.2, .4, n2 + .5 * n1 + .2); h = h - .0012 * r1; alb = alb * (1 - .15 * r1)[:, None]
        if flip.any(): r2 = smo(.74, 1, 1 - np.abs(pn2(u / .05 + .3 * n4, v / .16, 76)) * 2.2) * np.exp(-(el / .11) ** 2) * smo(.15, .25, x); h = h - .0013 * r2; alb = alb * (1 - .16 * r2)[:, None]
        if fluke.any(): r2 = smo(.78, 1, 1 - np.abs(pn2((u + .35 * v) / .05 + .3 * n4, v / .5, 77)) * 2.2) * smo(.35, .0, et); h = h - .0007 * r2; alb = alb * (1 - .09 * r2)[:, None]
        k = int(isl[0]); q = s.fin2.get(k)
        if q is None: return s.marks(P, alb, h, ro, n4, n5, w)
        d, j, uu = seg_dist(u, v, q[:, :2], q[:, 2:4], .012); cs = mix(np.broadcast_to(C['scar'], alb.shape), C['grey2'], w); tp = np.sin(np.pi * np.clip(lerp(q[j, 6], q[j, 7], uu), .02, .98)) ** .5; brk = smo(-.62, .10, pn3(P / .17, 31) + .22 * n5 + .15 * n4); mk = (1 - smo(q[j, 4] * tp * .55, q[j, 4] * tp + .0028, d + .0012 * n5)) * q[j, 5] * brk; alb = mix(alb, cs, np.clip(mk, 0, 1) * lerp(.75, .55, w)); h = h + .0005 * mk; ro = ro + .1 * mk
        return s.rings(P, alb, h, ro, n5, cs)

    # ---------- eyes, barnacles ----------
    def eye(s, ab):
        x, y = ab.T; g = np.degrees(np.hypot(x, y) / .098); an = np.arctan2(y, x); px, py = x / .022, y / .015; pu = np.hypot(px, py); st = pn3(np.stack([np.cos(an) * 9, np.sin(an) * 9, g / 9], -1), 3); s2 = pn3(np.stack([np.cos(an) * 26, np.sin(an) * 26, g / 14], -1), 4)
        ir = mix(srgb('#150d09'), srgb('#4d3622'), np.clip(.40 + .5 * st + .45 * s2 + .3 * smo(22, 14, g), 0, 1)); c = mix(np.broadcast_to(srgb('#030304'), ir.shape), ir, smo(.95, 1.12, pu + .05 * st)); c = mix(c, srgb('#1a2630'), smo(20.5, 23, g) * .9); c = mix(c, srgb('#2f2825') * (1 + .15 * st)[:, None], smo(24.5, 28, g)); c = mix(c, srgb('#191413'), smo(36, 50, g) * .8); return c, np.zeros(len(x), f4), np.full(len(x), .1, f4)
    def barn(s, ab, su):
        a, b = ab.T; i, j = np.clip(np.round(a / 2.12), 0, 1), np.clip(np.round(b / 2.12), 0, 1); x, y = a - 2.12 * i, b - 2.12 * j; k = i + 2 * j; r = np.hypot(x, y); th = np.arctan2(y, x); th = th + .05 * pn2(x * 3 + k * 7, y * 3, 81); n = fb2(x * 4 + k * 9, y * 4, 3, 82); n2 = fb2(x * 14 + k * 9, y * 14, 2, 83); nr = 26 + 2 * k; rb = np.sin(th * nr / 2 + .35 * n); rb = np.abs(rb) ** .7; pl = np.abs(np.sin(th * 3 + k)); sut = smo(.16, .03, pl); w = smo(.42, .5, r)
        gr = np.sin(r * 58 + 2 * n); c = mix(srgb('#8f8570'), srgb('#e9e3d0'), np.clip(.18 + .75 * rb + .3 * n, 0, 1)); c = mix(c, srgb('#6d6a4c'), np.clip(smo(.72, 1.02, r + .16 * n) * .75, 0, 1)); c = c * (1 - .10 * (gr > .4) - .5 * sut + .12 * n2)[:, None]; inn = mix(srgb('#a58c68'), srgb('#3a2a1e'), smo(.44, .26, r + .06 * n2)); op = mix(srgb('#7a4c2c'), srgb('#1b120d'), np.clip(.5 + .8 * n - .8 * smo(.05, .015, np.abs(y * .8 + .1 * x)) + .2, 0, 1)); inn = mix(inn, op, smo(.30, .24, r)); c = mix(inn, c, w); c = mix(c, srgb('#f3eee0'), np.exp(-((r - .49) / .035) ** 2) * .55 * (.6 + .4 * rb))
        h = su * (1.7 * rb * w * smo(1.05, .8, r) + .5 * gr * w - 2.2 * sut * w + 3.5 * w + .8 * n2); return c, h.astype(f4), (.82 + .06 * n2).astype(f4)

    def paint(s):
        S = s.S; n = len(S.t); alb, H, ro = np.zeros((n, 3), f4), np.zeros(n, f4), np.full(n, .6, f4); ti = s.ib[S.t]
        def one(a):
            sl = slice(a, a + (1 << 14)); t = S.t[sl]; w = S.w[sl]; k = ti[sl]; ip = lambda A, i: np.einsum('nkc,nk->nc', A[t[i]], w[i]); o = [alb[sl], H[sl], ro[sl]]
            for grp in ((FT, FL, BACK), (PT,), (PB,), (UT,), (UB,), (DOR,), (EYE,), (BARN,)):
                i = np.nonzero(np.isin(k, grp))[0]
                if not len(i): continue
                if grp[0] == EYE: r = s.eye(ip(s.Ac, i))
                elif grp[0] == BARN: r = s.barn(ip(s.Ac, i), s.mu[t[i]])
                elif grp[0] == FT: r = s.body(ip(s.Pc, i), ip(s.Ec, i), k[i])
                else: r = s.limb(ip(s.Pc, i), ip(s.Ac, i), ip(s.Ec, i), k[i])
                for q, v in zip(o, r): q[i] = v
        with ThreadPoolExecutor(3) as ex: list(ex.map(one, range(0, n, 1 << 14)))
        np.clip(alb, .004, .9, out=alb); np.clip(ro, .05, 1, out=ro); nn = S.relief(H, s.mu[S.t], s.mv[S.t]); nn[ti == EYE] = (0, 0, 1); c = S.small(alb); nr = nrm(S.small(nn)); r = S.small(ro); return enc(c), np.concatenate([nr[..., :2] * .5 + .5, r], -1)

CAUS = .0
def views(G, tex, names, out, tag=''):
    """Checks it from the distance a diver sees it (3 m)"""
    VW = dict(eye=[((3.6, .25, 3.7), (.9, -.15, 2.5), 50)], flipper=[((3.7, 1.0, 2.4), (2.4, -.7, .2), 55)], side=[((4.3, .1, 1.4), (1.2, .05, -.6), 55)], jaw=[((2.6, -.5, 7.2), (.5, -.2, 4.8), 50)], belly=[((2.6, -3.3, 2.4), (.35, -1., 1.6), 55)], flipper2=[((3.6, -2.6, 1.6), (2.7, -1.1, -.6), 55)], tail=[((2.6, 1.8, -8.2), (.9, .4, -7.2), 55)], tail2=[((2.2, -1.6, -8.6), (.9, .4, -7.2), 55)], back=[((2.4, 3.0, -2.6), (.3, .9, -2.9), 55)],
              far=[((9.5, 1.5, 6.), (0, 0, -.6), 60)], front=[((1.6, .5, 9.6), (0, -.2, 5), 50)], close=[((2.1, -.05, 3.6), (1.2, -.2, 2.5), 45)], top=[((1.6, 3.4, 6.2), (.0, .4, 4.2), 50)])
    for nm in names:
        raw = None
        if ':' in nm: nm, raw = nm.split(':')
        board(f'{out}/whale_{nm}{raw or ""}{tag}.png', [shot(G, tex, e, t, f, (1400, 900), 1, -7., raw=raw, caus=CAUS) for e, t, f in VW[nm]], 1)
if __name__ == '__main__':
    import time; t0 = time.time(); g = dict(np.load(sys.argv[1], allow_pickle=True)); out = sys.argv[2]; a = sys.argv[3:]; q = 'fast' in a; a = [x for x in a if x != 'fast']; sk = Skin(g, 1 if q else 2); print('laid out', round(time.time() - t0, 1)); c, n = sk.paint(); print('painted', round(time.time() - t0, 1)); png(out + '/whale_c.png', c); png(out + '/whale_n.png', n)
    G = dict(V=g['V'], N=g['N'], T=g['T'], C=g['C'], M=g['M'], uvc=sk.uvc, spec=1.5); np.savez(out + '/whale_tex.npz', c=(c * 255).astype(np.uint8), n=(n * 255).astype(np.uint8)); views(G, (mips(dec(c).astype(f4)), mips(n)), a, out); print('done', round(time.time() - t0, 1))
