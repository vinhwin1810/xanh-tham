"""The diver (the main character) -> raw/models/diver.glb + diver.json
Run: Blender --background --factory-startup --python blender/diver.py   (about 40 seconds)

How it is built: the body is ONE signed distance field (SDF) joined from anatomical tubes with 4 radii (outer, inner, front, back) + muscle blocks;
extract a mesh, remesh into even triangles (density by area), cut the mesh exactly along the colour borders and only then paint it. The dive gear is lofted separately.
Game coordinates: +Y up, +Z towards the head, +X = the diver's LEFT. No bone is rotated in the rest pose (its own axes = the game's axes).
"""
import sys, os, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)
A3 = lambda *v: np.array(v, float)
def nrm(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# ============================================================ JOINTS (gliding pose, left side = +X)
HIP, KNEE, ANK = A3(.092, -.004, -.035), A3(.128, -.044, -.466), A3(.150, .022, -.886)
FDIR = nrm(A3(.055, -.25, -.967)); FSOLE = nrm(np.cross(FDIR, A3(1, 0, 0)) * -1)          # heel->toe direction, direction of the sole (facing up)
if FSOLE[1] < 0: FSOLE = -FSOLE
FINA = ANK + FDIR * .185 + FSOLE * .026; FINB = FINA + nrm(A3(.05, -.06, -1)) * .27
SHO = A3(.186, .026, .446)
UDL = nrm(A3(.36, -.88, .20)); ELB_L = SHO + UDL * .295; FDL = nrm(A3(-.17, -.33, .93)); WRI_L = ELB_L + FDL * .255
SHR = SHO * A3(-1, 1, 1); UDR = nrm(A3(-.44, -.85, .15)); ELB_R = SHR + UDR * .295; FDR = nrm(A3(.40, -.20, .89)); WRI_R = ELB_R + FDR * .255
SPINE, CHEST, NECK, HEAD = A3(0, .002, .115), A3(0, .014, .270), A3(0, .068, .505), A3(0, .122, .612)
HP = math.radians(18)                                                                       # the face looks straight ahead, bowed 18 degrees
HU, HF = A3(0, math.cos(HP), math.sin(HP)), A3(0, -math.sin(HP), math.cos(HP)); HC = A3(0, .163, .662)
HS = .96
def hl(x, u, f): return HC + HS * (np.asarray(x, float)[..., None] * A3(1, 0, 0) + np.asarray(u, float)[..., None] * HU + np.asarray(f, float)[..., None] * HF)   # head coordinates (sideways, to the crown, out of the face) -> game
def to_hl(P): q = (P - HC) / HS; return np.stack([q[:, 0], q @ HU, q @ HF], -1)

# ============================================================ SDF MATHS
def spline(xs, ys):
    """natural cubic spline, ys (K,) or (K,D)"""
    x = np.asarray(xs, float); y = np.asarray(ys, float); one = y.ndim == 1; y = y[:, None] if one else y; n = len(x); h = np.diff(x)
    if n > 2:
        A = np.zeros((n, n)); r = np.zeros((n, y.shape[1])); A[0, 0] = A[-1, -1] = 1
        for i in range(1, n - 1): A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; r[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
        c = np.linalg.solve(A, r)
    else: c = np.zeros_like(y)
    b = (y[1:] - y[:-1]) / h[:, None] - h[:, None] * (2 * c[:-1] + c[1:]) / 3; d = (c[1:] - c[:-1]) / (3 * h[:, None])
    def f(t):
        t = np.clip(np.asarray(t, float), x[0], x[-1]); i = np.clip(np.searchsorted(x, t, side='right') - 1, 0, n - 2); u = (t - x[i])[..., None]; o = y[i] + u * (b[i] + u * (c[i] + u * d[i])); return o[..., 0] if one else o
    return f
def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def ell(P, c, r, R=None):
    q = P - c; q = q @ np.asarray(R).T if R is not None else q; r = np.asarray(r, float); k0 = np.linalg.norm(q / r, axis=1) + 1e-9; k1 = np.linalg.norm(q / (r * r), axis=1) + 1e-9; return k0 * (k0 - 1) / k1
def cap(P, a, b, ra, rb):
    a = np.asarray(a, float); ab = np.asarray(b, float) - a; q = P - a; t = np.clip(q @ ab / (ab @ ab), 0, 1); return np.linalg.norm(q - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)
def bump(x, w): return np.exp(-(np.asarray(x, float) / w) ** 2)

class Tube:
    """An anatomical tube: a curved axis, each ring with 4 radii (outer, inner, front, back); prof: rows of (t, outer, inner, front, back)."""
    def __init__(s, pts, lat, ant, prof, ts=None, n=40, ex=2.0, cap=.8):
        pts = np.asarray(pts, float); ts = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]) if ts is None else np.asarray(ts, float)
        s.ax = spline(ts, pts); s.t = np.linspace(ts[0], ts[-1], n + 1); s.C = s.ax(s.t); s.T = nrm(np.gradient(s.C, axis=0)); lat = np.asarray(lat, float)
        s.L = nrm(lat - s.T * (s.T @ lat)[:, None]); s.A = np.cross(s.T, s.L); s.A *= np.sign(s.A @ np.asarray(ant, float))[:, None]
        p = np.asarray(prof, float); s.pr = spline(p[:, 0], p[:, 1:5]); s.ex, s.cap = ex, cap; m = p[:, 1:5].max() + .10; s.lo, s.hi = s.C.min(0) - m, s.C.max(0) + m
    def raw(s, P):
        n = len(P); best = np.full(n, 1e9); bt = np.zeros(n); bi = np.zeros(n, int); bk = np.zeros(n)
        for i in range(len(s.C) - 1):
            ab = s.C[i + 1] - s.C[i]; q = P - s.C[i]; k = np.clip(q @ ab / (ab @ ab), 0, 1); d = ((q - k[:, None] * ab) ** 2).sum(1); m = d < best; best[m] = d[m]; bi[m] = i; bk[m] = k[m]
        k = bk[:, None]; t = s.t[bi] + bk * (s.t[1] - s.t[0]); c = s.C[bi] * (1 - k) + s.C[bi + 1] * k; L = nrm(s.L[bi] * (1 - k) + s.L[bi + 1] * k); A = nrm(s.A[bi] * (1 - k) + s.A[bi + 1] * k); q = P - c
        u, v = (q * L).sum(1), (q * A).sum(1); w = np.sqrt(np.maximum(0, (q * q).sum(1) - u * u - v * v)); r = s.pr(t); ru = np.where(u > 0, r[:, 0], r[:, 1]); rv = np.where(v > 0, r[:, 2], r[:, 3]); return t, u, v, w, ru, rv
    def __call__(s, P, full=False):
        o = np.full(len(P), .2); m = ((P > s.lo) & (P < s.hi)).all(1); T = np.zeros((3, len(P)))
        if m.any():
            t, u, v, w, ru, rv = s.raw(P[m]); rw = np.minimum(ru, rv) * s.cap; e = s.ex; U, V, W = np.abs(u) / ru, np.abs(v) / rv, w / rw
            g = (U ** e + V ** e) ** (1 / e) + 1e-9; G = np.sqrt(g * g + W * W); gu = (U / g) ** (e - 1) * g / ru; gv = (V / g) ** (e - 1) * g / rv; gr = np.sqrt(gu * gu + gv * gv + (W / rw) ** 2) / G + 1e-9; o[m] = (G - 1) / gr; T[0, m], T[1, m], T[2, m] = t, u, v
        return (o, *T) if full else o
    def at(s, t, u=0, v=0):
        i = np.clip(int((t - s.t[0]) / (s.t[1] - s.t[0])), 0, len(s.C) - 1); return s.ax(t) + s.L[i] * u + s.A[i] * v
    def R(s, t): i = np.clip(int((t - s.t[0]) / (s.t[1] - s.t[0])), 0, len(s.C) - 1); return np.stack([s.L[i], s.A[i], s.T[i]])   # rows = own axes (sideways, front, along)

# ============================================================ THE BODY
X, Y, Z = np.eye(3)
TORSO = Tube([(0, 0, -.10), (0, .002, -.04), (0, 0, .03), (0, -.007, .10), (0, -.009, .16), (0, -.004, .22), (0, .005, .29), (0, .014, .36), (0, .026, .42), (0, .042, .47), (0, .058, .51), (0, .07, .545)], X, -Y,
    [(-.10, .150, .150, .082, .088), (-.04, .166, .166, .098, .100), (.03, .160, .160, .102, .098), (.10, .144, .144, .097, .088), (.16, .1345, .1345, .091, .084), (.22, .138, .138, .092, .090), (.29, .150, .150, .102, .102), (.36, .160, .160, .107, .110),
     (.42, .155, .155, .099, .106), (.47, .125, .125, .080, .090), (.51, .088, .088, .064, .072), (.545, .066, .066, .058, .060)], ts=[-.10, -.04, .03, .10, .16, .22, .29, .36, .42, .47, .51, .545], ex=2.25, n=44)
k0 = np.linalg.norm(KNEE - HIP); k1 = k0 + np.linalg.norm(ANK - KNEE); KN = nrm(KNEE - HIP); SN = nrm(ANK - KNEE)
LEG = Tube([HIP, HIP + KN * .20, KNEE - KN * .09, KNEE + (KN - SN) * -.004, KNEE + SN * .09, KNEE + SN * .26, ANK], X, -Y,
    [(0, .080, .072, .082, .080), (.08, .082, .078, .090, .087), (.15, .078, .076, .091, .083), (.22, .073, .071, .087, .077), (.30, .065, .062, .076, .069), (.37, .0565, .0565, .0655, .061), (k0, .0515, .0535, .063, .0580), (.49, .0500, .0515, .0535, .0590),
     (.55, .0525, .0535, .0480, .0655), (.60, .0515, .0520, .0455, .0655), (.68, .0445, .0440, .0415, .0540), (.75, .0385, .0375, .0390, .0440), (.805, .0365, .0355, .0390, .0415), (k1, .0385, .0375, .0400, .0430)], ts=[0, .20, k0 - .09, k0, k0 + .09, k0 + .26, k1], n=56)

def leg(P, side):
    P = P * A3(side, 1, 1); d, t, u, v = LEG(P, True)
    for (tt, uu, vv, r, k) in ((.550, .018, -.034, (.030, .031, .088), .035), (.572, -.020, -.034, (.031, .032, .100), .035),      # the two heads of the calf muscle
                               (.20, .030, .045, (.045, .044, .15), .05), (.372, -.029, .028, (.026, .028, .060), .035),             # front thigh muscle, the teardrop by the knee
                               (.23, .024, -.036, (.038, .038, .15), .05), (.23, -.026, -.036, (.038, .038, .15), .05),              # hamstring tendons
                               (k0 - .004, 0, .040, (.031, .024, .040), .025)):                                                      # kneecap
        d = smin(d, ell(P, LEG.at(tt, uu, vv), r, LEG.R(tt)), k)
    # the foot (in a dive boot), toes pointed
    h = ANK + FSOLE * .030
    foot = smin(ell(P, h - FDIR * .022 + FSOLE * .004, (.033, .036, .044), np.stack([nrm(np.cross(FSOLE, FDIR)), FSOLE, FDIR])), cap(P, h - FDIR * .005, h + FDIR * .10, .034, .034), .03); foot = smin(foot, cap(P, h + FDIR * .06 - FSOLE * .006, h + FDIR * .150 + FSOLE * .004, .038, .029), .02); foot = smin(foot, cap(P, ANK, h + FDIR * .045, .036, .034), .03)
    d = smin(d, foot, .035)
    # neoprene folds behind the knee + at the ankle
    th = np.arctan2(u, -v); m = (P[:, 2] < -.1); wob = .007 * np.sin(2 * th + 1.1) + .005 * np.sin(5 * th + .4)
    for (tt, a, w, sp) in ((k0 - .058, .0010, .0100, .9), (k0 - .027, .0019, .0090, 1.2), (k0 + .006, .0023, .0090, 1.1), (k0 + .038, .0015, .0095, 1.05), (k1 - .086, .0011, .0090, 2.4), (k1 - .058, .0014, .0090, 2.4)):
        d = d + np.where(m, a * bump(t - tt - wob * (1 + 20 * (tt - k0)), w) * np.exp(-(th / sp) ** 4), 0)
    d = d + .0032 * bump(t - .092 - .020 * np.cos(th - .5), .012) * np.exp(-((th - .15) / 1.05) ** 4) * smooth(.03, .06, t)                       # the fold under the buttocks
    d = d - np.where(m, .0024 * smooth(k1 - .118, k1 - .112, t), 0)                                                                   # the boot's collar is thicker than the trouser leg
    return d

def torso(P):
    d = TORSO(P); Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1)
    d = smin(d, ell(Q, A3(.077, .042, -.050), A3(.081, .072, .108)), .055)                                                             # buttocks
    d = smin(d, ell(Q, A3(.098, .036, .300), A3(.066, .078, .185)), .06)                                                              # latissimus
    d = smin(d, ell(Q, A3(.088, .088, .405), A3(.074, .046, .085)), .05)                                                              # shoulder blade
    d = smin(d, ell(Q, A3(.082, -.050, .388), A3(.088, .050, .068)), .045)                                                            # chest
    d = smin(d, cap(Q, A3(.04, .046, .462), A3(.176, .036, .448), .070, .056), .045)                                                  # shoulder girdle
    d = smin(d, cap(Q, A3(.030, .096, .532), A3(.150, .066, .464), .040, .035), .045)                                                  # trapezius
    d = d + .0045 * bump(P[:, 0], .022) * smooth(.02, .09, P[:, 1]) * smooth(-.02, .05, P[:, 2]) * (1 - smooth(.36, .44, P[:, 2]))     # the groove of the spine
    for zz, a, r in ((.118, .0010, 1), (.150, .0014, 2), (.184, .0011, 3)): d = d + a * bump(P[:, 2] - zz - .010 * np.sin(P[:, 1] * 24 + r * 2.1), .011) * smooth(.07, .13, np.abs(P[:, 0]))  # folds at the waist
    return d

def arm_tubes(S, E, W, side, tw):
    ud, fd = nrm(E - S), nrm(W - E); ant = nrm(fd - ud * (fd @ ud)); lat = np.cross(ud, ant); lat = lat * np.sign(lat[0] * side)
    U = Tube([S, (S + E) / 2, E], lat, ant, [(0, .052, .045, .052, .052), (.06, .052, .046, .054, .053), (.12, .0475, .0445, .0525, .0520), (.18, .0445, .0430, .0515, .0490), (.24, .0410, .0405, .0450, .0435), (.295, .0420, .0425, .0395, .0405)], n=16)
    F = Tube([E, E * .5 + W * .5, W], tw, np.cross(fd, tw), [(0, .0405, .0405, .0395, .0395), (.045, .0455, .0445, .0425, .0425), (.10, .0440, .0430, .0400, .0400), (.16, .0380, .0375, .0345, .0345), (.215, .0320, .0315, .0280, .0280), (.255, .0315, .0310, .0262, .0262)], n=16)
    return U, F, ud, fd, ant
AL = arm_tubes(SHO, ELB_L, WRI_L, 1, nrm(A3(-.9, -.15, -.2))); AR = arm_tubes(SHR, ELB_R, WRI_R, -1, nrm(A3(.55, .75, -.1)))
def arm(P, S, E, W, G, side):
    U, F, ud, fd, ant = G; d, t, u, v = U(P, True); out = nrm(A3(side, .15, 0) - ud * (side * ud[0] + .15 * ud[1]))
    d = smin(d, ell(P, S + ud * .032 + out * .014, (.056, .056, .088), np.stack([out, np.cross(ud, out), ud])), .03)                    # deltoid
    d = smin(d, ell(P, S + ud * .175 + ant * .016, (.030, .031, .072), np.stack([np.cross(ud, ant), ant, ud])), .025)                  # biceps
    d = smin(d, ell(P, S + ud * .150 - ant * .018, (.031, .031, .085), np.stack([np.cross(ud, ant), ant, ud])), .025)                  # triceps
    f, tf, uf, vf = F(P, True); bis = nrm(ud - fd); d2 = smin(d, f, .022); d2 = smin(d2, ell(P, E + bis * .020, (.026, .026, .026)), .02)  # elbow
    q = P - E; e = nrm(ant - bis * (ant @ bis)); s = q @ nrm(ud + fd); a = q @ -bis                                                     # folds inside the elbow
    r = np.linalg.norm(q, axis=1); m = bump(r, .085)
    for so, am in ((-.038, .0018), (-.013, .0030), (.012, .0030), (.038, .0017)): d2 = d2 + am * m * bump(s - so - .18 * a * np.sign(so), .0080) * smooth(-.012, .030, a)
    return d2

# ------------------------------------------------------------ hands (gloves), built separately on a fine grid
def chain(P, pts, rr, k=.006):
    d = None
    for i in range(len(pts) - 1): c = cap(P, pts[i], pts[i + 1], rr[i], rr[i + 1]); d = c if d is None else smin(d, c, k)
    return d
def cuff(P, W, fd, F, l=.050, th=.0032):
    """the glove cuff goes over the sleeve, with a sharp edge"""
    a = (P - W) @ fd; d = F(P) - th - .0012 * bump(a + l - .004, .0035); return smax(smax(d, -(a + l), .0015), a - .012, .004)
# the left hand: relaxed, palm down
LH_H = nrm(FDL + A3(0, .16, 0)); LH_C = A3(.34, .92, .1); LH_C = nrm(LH_C - LH_H * (LH_C @ LH_H)); LH_B = np.cross(LH_C, LH_H); LH_B = LH_B * np.sign(-LH_B[0])
def lh(a, b, c): return WRI_L + LH_H * a + LH_B * b + LH_C * c
LFING = []
for (a0, b0, spr, L, cu, r) in ((.090, .0285, 6, (.041, .026, .021), (14, 24, 14), (.0112, .0102, .0094, .0084)), (.095, .0095, 1, (.045, .030, .022), (20, 32, 18), (.0114, .0104, .0095, .0085)),
                                (.090, -.0100, -4, (.042, .028, .022), (27, 38, 20), (.0110, .0100, .0092, .0082)), (.081, -.0280, -11, (.033, .021, .019), (33, 40, 22), (.0100, .0092, .0084, .0076))):
    p = [lh(a0 - .030, b0 * .85, .001), lh(a0, b0, 0)]; an = 0
    for l, c in zip(L, cu): an += math.radians(c); s_ = math.radians(spr); p.append(p[-1] + (LH_H * math.cos(an) * math.cos(s_) + LH_B * math.sin(s_) * math.cos(an) - LH_C * math.sin(an)) * l)
    LFING.append((p, (.0125, *r)))
def hand_l(P):
    R = np.stack([LH_B, LH_C, LH_H]); d = ell(P, lh(.050, .001, 0), (.045, .0185, .060), R); d = smin(d, cap(P, lh(.0, 0, 0), lh(.045, 0, .001), .0255, .021), .02)
    d = smin(d, ell(P, lh(.040, .022, -.010), (.020, .017, .036), R), .015); d = smin(d, ell(P, lh(.045, -.026, -.008), (.015, .015, .038), R), .015)
    for p, r in LFING: d = smin(d, chain(P, p, r), .0055)
    t = [lh(.022, .024, -.008), lh(.056, .050, -.016), lh(.084, .061, -.024), lh(.108, .064, -.034)]; d = smin(d, chain(P, t, (.0155, .0135, .0118, .0098)), .010)
    return smin(d, cuff(P, WRI_L, FDL, AL[1]), .010)
# the right hand: holding the torch. The torch points straight ahead, the palm faces inwards, the fingers wrap from outside, under and up
TAX = nrm(A3(.02, -.06, 1)); RN = A3(1, .26, 0); RN = nrm(RN - TAX * (RN @ TAX)); RH = FDR * .8 + A3(0, -.55, 0); RH = nrm(RH - RN * (RH @ RN)); RR = nrm(TAX - RH * (TAX @ RH)); RT = .0165
PAL = WRI_R + RH * .052; TC = PAL + RN * (RT + .0155)                                          # centre of the palm, middle of the torch
def hand_r(P):
    R = np.stack([RR, RN, RH]); d = ell(P, PAL + RH * .002, (.043, .0175, .056), R); d = smin(d, cap(P, WRI_R, PAL, .0255, .020), .02); d = smin(d, ell(P, PAL - RH * .006 + RR * .020 + RN * .006, (.020, .017, .034), R), .015)
    si, co = np.linalg.norm(np.cross(TAX, RH)), TAX @ RR
    for sl, L, r in ((.0300, .083, (.0112, .0104, .0096, .0086)), (.0100, .092, (.0114, .0106, .0098, .0088)), (-.0105, .086, (.0110, .0102, .0094, .0084)), (-.0300, .068, (.0100, .0093, .0086, .0078))):
        c = TC + TAX * (sl / co); rf = RT + r[1] - .0012; ph = np.linspace(math.radians(38), math.radians(38) + L / (rf * 1.19), 12); pts = [c - RN * rf * math.cos(q) + RH * rf / si * math.sin(q) for q in ph]
        rr = np.interp(np.linspace(0, 1, 12), [0, .45, .75, 1], r); pts = [PAL + RR * sl * .9 - RN * .001] + pts; d = smin(d, chain(P, pts, (r[0], *rr), .004), .0050)
    up = nrm(np.cross(RN, TAX)); up = up * np.sign(up[1]); t = [WRI_R + RH * .012 + RR * .024 + RN * .004, TC + TAX * .002 + up * .022 - RN * .018, TC + TAX * .034 + up * (RT + .0095) + RN * .002, TC + TAX * .060 + up * (RT + .0060) + RN * .010]
    d = smin(d, chain(P, t, (.0155, .0140, .0118, .0098)), .009)
    return smin(d, cuff(P, WRI_R, FDR, AR[1]), .010)

HOOD = .0052
def face_open(P):
    """>0 outside the hood, <0 inside the opening for the face (in metres, roughly)"""
    q = to_hl(P); x, u, f = q[:, 0], q[:, 1], q[:, 2]; r = np.sqrt((x / .0575) ** 2 + ((u + .021) / .066) ** 2); return np.where(f > .01, (r - 1) * .060, .05)
def skull(P):
    q = to_hl(P); a = np.stack([np.abs(q[:, 0]), q[:, 1], q[:, 2]], -1)
    d = ell(q, A3(0, .026, -.014), A3(.0765, .0905, .0975)); d = smin(d, ell(q, A3(0, .010, .030), A3(.066, .078, .066)), .03)              # skull, forehead
    d = smin(d, ell(q, A3(0, -.040, .030), A3(.057, .066, .058)), .03); d = smin(d, cap(a, A3(.046, -.048, -.004), A3(.012, -.094, .056), .021, .017), .03)   # lower face, jaw
    d = smin(d, ell(q, A3(0, -.094, .062), A3(.021, .016, .018)), .02); d = smin(d, ell(a, A3(.036, -.018, .062), A3(.024, .024, .022)), .022)  # chin, cheekbones
    d = smin(d, cap(q, A3(0, .012, .086), A3(0, -.022, .104), .009, .0125), .014)                                                             # nose
    return HS * smin(d, ell(q, A3(0, -.058, .082), A3(.027, .015, .013)), .012)                                                                    # lips
NCK = Tube([(0, .050, .455), (0, .072, .520), (0, .100, .578), (0, .128, .622)], X, -Y, [(0, .066, .066, .060, .064), (.07, .0585, .0585, .056, .060), (.135, .0565, .0565, .055, .058), (.19, .058, .058, .055, .058)], ts=[0, .07, .135, .19], n=16)
def head(P):
    d = skull(P); fo = face_open(P); d = d - HOOD * smooth(-.0015, .0035, fo) - .0016 * bump(fo - .0075, .0040)
    return d
def neck(P):
    d, t, u, v = NCK(P, True); th = np.arctan2(u, -v)
    for tt, a in ((.075, .0024), (.105, .0030), (.135, .0024)): d = d + a * bump(t - tt - .004 * np.sin(2 * th), .0085) * np.exp(-(th / 1.7) ** 4)     # folds of the hood at the nape
    return d - HOOD * .6

def box(P, lo, hi, f, far=.15):
    o = np.full(len(P), far); m = ((P > np.asarray(lo)) & (P < np.asarray(hi))).all(1)
    if m.any(): o[m] = f(P[m])
    return o
def body(P):
    P = np.asarray(P, float); d = box(P, (-.40, -.30, -.32), (.40, .30, .70), torso)
    n = box(P, (-.20, -.12, .38), (.20, .30, .85), neck); hd = box(P, (-.20, -.12, .45), (.20, .40, .90), head)
    d = smin(d, smin(n, hd, .030), .045)
    for s in (1, -1): d = smin(d, box(P, (min(s * .42, -s * .10), -.30, -1.30), (max(s * .42, -s * .10), .30, .16), lambda Q: leg(Q, s)), .040)
    d = smin(d, box(P, (.02, -.60, .20), (.55, .25, .95), lambda Q: arm(Q, SHO, ELB_L, WRI_L, AL, 1)), .038)
    d = smin(d, box(P, (-.55, -.60, .20), (-.02, .25, .95), lambda Q: arm(Q, SHR, ELB_R, WRI_R, AR, -1)), .038)
    return d

def grad(f, P, e=.0012):
    g = np.zeros_like(P)
    for s in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)): s = np.array(s, float); g += s * f(P + s * e)[:, None]
    return g / (4 * e)
def project(f, P, it=3, e=.0012, lim=.02):
    for _ in range(it):
        g = grad(f, P, e); st = g * (f(P) / np.maximum(.25, (g * g).sum(1)))[:, None]; l = np.linalg.norm(st, axis=1, keepdims=True); P = P - st * np.minimum(1, lim / (l + 1e-9))
    return P

# ============================================================ EXTRACTING THE MESH + REMESHING
def nets(f, lo, hi, h):
    """surface nets: returns (vertices, quads) facing outwards"""
    lo, hi = np.array(lo, float), np.array(hi, float); n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[i] + np.arange(n[i]) * h for i in range(3)]; D = np.empty(n, np.float32)
    for k0_ in range(0, n[2], 24): zz = ax[2][k0_:k0_ + 24]; G = np.stack(np.meshgrid(ax[0], ax[1], zz, indexing='ij'), -1).reshape(-1, 3); D[:, :, k0_:k0_ + 24] = f(G).reshape(n[0], n[1], len(zz))
    s = D < 0; c = np.zeros(n - 1, np.int8); off = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]; sl = lambda A, o: A[o[0]:n[0] - 1 + o[0], o[1]:n[1] - 1 + o[1], o[2]:n[2] - 1 + o[2]]
    for o in off: c += sl(s, o)
    act = (c > 0) & (c < 8); idx = np.full(n - 1, -1, int); m = act.sum(); idx[act] = np.arange(m); cell = np.argwhere(act); val = {o: sl(D, o)[act] for o in off}; acc = np.zeros((m, 3)); cnt = np.zeros(m)
    for a in off:
        for d in range(3):
            if a[d] == 0:
                b = tuple(1 if i == d else a[i] for i in range(3)); va, vb = val[a], val[b]; x = (va < 0) != (vb < 0); t = np.where(x, va / np.where(x, va - vb, 1), 0); p = np.tile(np.array(a, float), (m, 1)); p[:, d] = t; acc[x] += p[x]; cnt += x
    V = lo + (cell + acc / cnt[:, None]) * h; F = []
    for d in range(3):
        e1, e2 = (d + 1) % 3, (d + 2) % 3; sa = np.take(s, np.arange(n[d] - 1), d); sb = np.take(s, np.arange(1, n[d]), d); E = np.argwhere(sa != sb); ok = (E[:, e1] > 0) & (E[:, e2] > 0) & (E[:, e1] < n[e1] - 1) & (E[:, e2] < n[e2] - 1); E = E[ok]; ins = sa[tuple(E.T)]
        q = []
        for (i, j) in ((0, 0), (1, 0), (1, 1), (0, 1)): C = E.copy(); C[:, e1] -= 1 - i; C[:, e2] -= 1 - j; q.append(idx[tuple(C.T)])
        q = np.stack(q, 1); q[~ins] = q[~ins][:, ::-1]; F.append(q)
    return V, np.concatenate(F)

def remesh(f, V, F, size, it=9, name='rm', keep=.0):
    """remesh into even triangles (Botsch-Kobbelt): split long edges, collapse short ones, flip edges, relax, then project back onto the SDF. size(P) = the wanted edge length."""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in V], [], [tuple(int(i) for i in q) for q in F]); me.update(); bm = bmesh.new(); bm.from_mesh(me); bpy.data.meshes.remove(me); bmesh.ops.triangulate(bm, faces=bm.faces[:])
    co = lambda: np.array([v.co for v in bm.verts], float)
    for k in range(it):
        # split
        for _ in range(3):
            bm.verts.index_update(); P = co(); L = size(P); E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges]); l = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); lg = l > 1.38 * (L[E[:, 0]] + L[E[:, 1]]) / 2
            if lg.sum() < 5: break
            es = [e for e, b in zip(bm.edges, lg) if b]; bmesh.ops.subdivide_edges(bm, edges=es, cuts=1); bmesh.ops.triangulate(bm, faces=[q for q in bm.faces if len(q.verts) > 3])
        # collapse (an independent set)
        for _ in range(4):
            bm.verts.index_update(); P = co(); L = size(P); E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges]); l = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); r = l / ((L[E[:, 0]] + L[E[:, 1]]) / 2); o = np.argsort(r); used = np.zeros(len(P), bool); bm.edges.ensure_lookup_table(); pick = []
            for i in o:
                if r[i] > .72: break
                a, b = E[i]
                if used[a] or used[b]: continue
                e = bm.edges[i]; va, vb = e.verts; na = {x.other_vert(va).index for x in va.link_edges}; nb = {x.other_vert(vb).index for x in vb.link_edges}
                if len(na & nb) != 2 or len(na) + len(nb) > 13: continue
                pick.append(e); used[list(na | nb)] = True
            if len(pick) < 3: break
            bmesh.ops.collapse(bm, edges=pick, uvs=False)
        # flip edges so that vertex valence is close to 6
        val = {v: len(v.link_edges) for v in bm.verts}
        for e in bm.edges[:]:
            if not e.is_valid or len(e.link_faces) != 2: continue
            a, b = e.verts; fa, fb = e.link_faces; c = next((v for v in fa.verts if v is not a and v is not b), None); d = next((v for v in fb.verts if v is not a and v is not b), None)
            if c is None or d is None or c is d: continue
            b0 = (val[a] - 6) ** 2 + (val[b] - 6) ** 2 + (val[c] - 6) ** 2 + (val[d] - 6) ** 2; b1 = (val[a] - 7) ** 2 + (val[b] - 7) ** 2 + (val[c] - 5) ** 2 + (val[d] - 5) ** 2
            if b1 >= b0 or fa.normal.dot(fb.normal) < .6 or any(x.other_vert(c) is d for x in c.link_edges): continue
            n1 = (a.co - c.co).cross(d.co - c.co); n2 = (d.co - c.co).cross(b.co - c.co)
            if n1.dot(n2) <= 0: continue
            ne = bmesh.utils.edge_rotate(e, True)
            if ne: val[a] -= 1; val[b] -= 1; val[c] += 1; val[d] += 1
        # tangential relaxation + projection
        for _ in range(2):
            bm.verts.index_update(); P = co(); L = size(P); E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges]); W = np.zeros(len(P)); S = np.zeros_like(P); w = 1 / (.5 * (L[E[:, 0]] + L[E[:, 1]]))
            for a, b in ((0, 1), (1, 0)): np.add.at(S, E[:, a], P[E[:, b]] * w[:, None]); np.add.at(W, E[:, a], w)
            N = nrm(grad(f, P)); dl = S / W[:, None] - P; dl -= N * (dl * N).sum(1)[:, None]; P = P + dl * .55
            if _ == 1: P = project(f, P, 2)
            for v, p in zip(bm.verts, P): v.co = p
    bm.verts.index_update(); bm.normal_update(); P = project(f, co(), 3); T = np.array([[v.index for v in q.verts] for q in bm.faces]); bm.free(); return P, T

# ============================================================ BONES + SKIN WEIGHTS
BN = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [f'{b}_{k}' for k in 'LR' for b in ('upperarm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'finA', 'finB')]
BI = {b: i for i, b in enumerate(BN)}; MX = A3(-1, 1, 1)
PAR = {'pelvis': None, 'spine': 'pelvis', 'chest': 'spine', 'neck': 'chest', 'head': 'neck'}
JNT = {'pelvis': A3(0, 0, 0), 'spine': SPINE, 'chest': CHEST, 'neck': NECK, 'head': HEAD, 'upperarm_L': SHO, 'forearm_L': ELB_L, 'hand_L': WRI_L, 'upperarm_R': SHR, 'forearm_R': ELB_R, 'hand_R': WRI_R}
for k, m in (('L', A3(1, 1, 1)), ('R', MX)):
    for b, j, q in (('thigh', HIP, 'pelvis'), ('shin', KNEE, 'thigh_' + k), ('foot', ANK, 'shin_' + k), ('finA', FINA, 'foot_' + k), ('finB', FINB, 'finA_' + k)): JNT[f'{b}_{k}'] = j * m; PAR[f'{b}_{k}'] = q
    PAR['upperarm_' + k], PAR['forearm_' + k], PAR['hand_' + k] = 'chest', 'upperarm_' + k, 'forearm_' + k
def seg_dist(P, a, b): ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1); return np.linalg.norm(P - a - t[:, None] * ab, axis=1)
def weights(P):
    """weights by position in the rest pose: the chain of the spine, then legs and arms take their share along slanted cuts at the hips/shoulders, soft around the joints"""
    P = np.asarray(P, float); W = np.zeros((len(P), len(BN))); z = P[:, 2]
    a = smooth(.010, .150, z); b = smooth(.150, .290, z); q = to_hl(P); dn = nrm(HEAD - NECK); ax = P - NECK; al = ax @ dn; rad = np.linalg.norm(ax - al[:, None] * dn, axis=1)
    n = smooth(-.030, .050, al) * (1 - smooth(.075, .125, rad) * (1 - smooth(.05, .09, al))); h = smooth(-.034, .012, (.366 * q[:, 2] + .93 * (q[:, 1] + .088)) * HS) * smooth(.53, .58, z)
    W[:, BI['pelvis']] = 1 - a; W[:, BI['spine']] = a * (1 - b); W[:, BI['chest']] = b; nk = np.maximum(n, h); W *= (1 - nk)[:, None]; W[:, BI['neck']] = nk * (1 - h); W[:, BI['head']] = nk * h
    for k, m, S, E, Wr, G in (('L', A3(1, 1, 1), SHO, ELB_L, WRI_L, AL), ('R', MX, SHR, ELB_R, WRI_R, AR)):
        sx = m[0]; Q = P * m                                                                                                                   # legs
        f = smooth(-.055, .070, (Q - HIP) @ nrm(A3(.62, 0, -.78))) * smooth(-.012, .055, Q[:, 0]) * (z < .12); sh = smooth(-.058, .058, (Q - KNEE) @ nrm(KN + SN)); r = Q - ANK; ft = smooth(-.030, .030, r @ SN + 1.6 * np.maximum(0, r @ FSOLE - .008)) * smooth(.30, .36, -Q[:, 2] - .4)
        W *= (1 - f)[:, None]; W[:, BI['thigh_' + k]] = f * (1 - sh); W[:, BI['shin_' + k]] = f * sh * (1 - ft); W[:, BI['foot_' + k]] = f * sh * ft
        ud, fd = G[2], G[3]; out = nrm(ud * .75 + A3(sx, 0, 0) * .65); da = np.minimum(seg_dist(P, S, E), seg_dist(P, E, Wr + fd * .25)); far = smooth(.10, .16, (P - S) @ ud)                                       # arms
        f = smooth(-.050, .050, (P - S) @ out) * (1 - smooth(.062, .110, da) * (1 - far)) * (P[:, 0] * sx > .06) * (z > .25); e = smooth(-.040, .040, (P - E) @ nrm(ud + fd)); w = smooth(-.022, .022, (P - Wr) @ fd)
        W *= (1 - f)[:, None]; W[:, BI['upperarm_' + k]] = f * (1 - e); W[:, BI['forearm_' + k]] = f * e * (1 - w); W[:, BI['hand_' + k]] = f * e * w
    return top4(W)
def top4(W):
    o = np.argsort(-W, axis=1)[:, 4:]; W = W.copy(); np.put_along_axis(W, o, 0, 1); W[W < .004] = 0; return W / W.sum(1, keepdims=True)

# ============================================================ CUTTING THE MESH ALONG COLOUR LINES
def cut(f, V, T, cls, fld, bit, lock, snap=.33):
    """cuts the mesh exactly at fld = 0 and then marks a bit on triangles with fld < 0. Vertices near the cut are pulled onto it so that no sliver triangles appear."""
    s = fld(V); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); l = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); el = np.zeros(len(V)); ct = np.zeros(len(V)); np.add.at(el, E[:, 0], l); np.add.at(ct, E[:, 0], 1); el /= np.maximum(ct, 1)
    near = np.where(np.abs(s) < 1.2 * el)[0]
    if len(near) == 0: return V, T, cls, lock
    def tg(P): g = grad(fld, P, .0008); N = nrm(grad(f, P)); g -= N * (g * N).sum(1)[:, None]; return g
    V = V.copy(); g = tg(V[near]); gl = np.linalg.norm(g, axis=1) + 1e-6; m = (np.abs(s[near]) / gl < snap * el[near]) & ~lock[near]; mv = near[m]
    for _ in range(3): g = tg(V[mv]); g2 = np.maximum((g * g).sum(1), .05); V[mv] = project(f, V[mv] - g * (fld(V[mv]) / g2)[:, None], 1)
    s = fld(V); s[mv] = 0; s[np.abs(s) < 2e-5] = 0; lock = lock | (s == 0); sg = np.sign(s).astype(int); NV = []; new = {}; nT, nC = [], []; n0 = len(V)
    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: t = s[a] / (s[a] - s[b]); new[k] = n0 + len(NV); NV.append((a, b, t))
        return new[k]
    st = sg[T]; mix_ = (st.min(1) < 0) & (st.max(1) > 0); keep = ~mix_; T0_, C0_ = T[keep], cls[keep].copy(); zz = st[keep].sum(1); zero = (st[keep] == 0).all(1)
    if zero.any(): zz[zero] = np.sign(fld(V[T0_[zero]].mean(1)))
    C0_[zz < 0] |= bit
    for t, c in zip(T[mix_], cls[mix_]):
        g_ = [sg[i] for i in t]
        if 0 in g_: i = g_.index(0); a, b, d = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; m_ = mid(b, d); nT += [(a, b, m_), (a, m_, d)]; nC += [c | (bit if sg[b] < 0 else 0), c | (bit if sg[d] < 0 else 0)]
        else:
            i = next(i for i in range(3) if g_[i] != g_[(i + 1) % 3] and g_[i] != g_[(i + 2) % 3]); a, b, d = t[i], t[(i + 1) % 3], t[(i + 2) % 3]; p_, q_ = mid(a, b), mid(a, d); ca, cb = c | (bit if sg[a] < 0 else 0), c | (bit if sg[b] < 0 else 0); nT.append((a, p_, q_)); nC.append(ca)
            if np.linalg.norm(V[b] - V[a] * .5 - V[d] * .5) < np.linalg.norm(V[d] - V[a] * .5 - V[b] * .5): nT += [(p_, b, q_), (b, d, q_)]
            else: nT += [(p_, b, d), (p_, d, q_)]
            nC += [cb, cb]
    if NV:
        A = np.array([x[0] for x in NV]); B = np.array([x[1] for x in NV]); t = np.array([x[2] for x in NV]); lo, hi = np.zeros(len(t)), np.ones(len(t)); sa = s[A]
        for _ in range(12):                                                                                                                    # bisect so that it lies right on the line
            M = V[A] * (1 - t)[:, None] + V[B] * t[:, None]; sm = fld(M); w = (sm < 0) == (sa < 0); lo = np.where(w, t, lo); hi = np.where(w, hi, t); t = (lo + hi) / 2
        V = np.concatenate([V, project(f, V[A] * (1 - t)[:, None] + V[B] * t[:, None], 2)]); lock = np.concatenate([lock, np.ones(len(NV), bool)])
    return V, np.concatenate([T0_, np.array(nT, int).reshape(-1, 3)]), np.concatenate([C0_, np.array(nC, int)]), lock

# ------------------------------------------------------------ colour lines on the suit
def ray(f, o, d, r0=.0, r1=.30, lv=0.0):
    """shoot from the inside out: the point with f = lv along d"""
    o, d = np.asarray(o, float), nrm(d); ts = np.linspace(r0, r1, 120); g = f((o[:, None, :] + d[:, None, :] * ts[None, :, None]).reshape(-1, 3)).reshape(len(o), -1) - lv
    up = (g[:, :-1] < 0) & (g[:, 1:] >= 0); i = np.where(up.any(1), up.argmax(1), 0); a = g[np.arange(len(o)), i]; b = g[np.arange(len(o)), i + 1]; t = ts[i] + (ts[1] - ts[0]) * np.clip(a / (a - b + 1e-12), 0, 1); return o + d * t[:, None]
class Stripe:
    """a band of colour along the skin: a centre line + a half width that changes along its length (0 = pointed)"""
    def __init__(s, C, w): s.C, s.w = np.asarray(C, float), np.asarray(w, float)
    def __call__(s, P):
        best = np.full(len(P), 9.); W = np.zeros(len(P))
        for i in range(len(s.C) - 1):
            ab = s.C[i + 1] - s.C[i]; q = P - s.C[i]; k = np.clip(q @ ab / (ab @ ab), 0, 1); d = np.linalg.norm(q - k[:, None] * ab, axis=1); m = d < best; best[m] = d[m]; W[m] = (s.w[i] * (1 - k) + s.w[i + 1] * k)[m]
        return best - W
def side_stripe():
    z = np.linspace(.345, -.742, 58); lz = LEG.C[:, 2][::-1]; ax = np.stack([np.interp(z, lz, LEG.C[::-1, 0]), np.interp(z, lz, LEG.C[::-1, 1]), z], 1); tx = np.stack([np.full(len(z), .055), np.interp(z, TORSO.t, TORSO.C[:, 1]), z], 1)
    k = smooth(-.12, .06, z)[:, None]; A = ax * (1 - k) + tx * k; ph = np.radians(np.interp(z, [-.80, -.62, -.46, -.25, -.08, .05, .16, .27, .345], [4, 10, 16, 14, 12, 14, 12, 10, 26])); d = np.stack([np.cos(ph), np.sin(ph), 0 * ph], 1)
    w = np.interp(z, [-.80, -.742, -.60, -.47, -.30, -.12, .0, .14, .25, .32, .345], [.0, .0070, .0125, .0105, .0170, .0225, .0205, .0130, .0165, .0105, .0]); return Stripe(ray(body_np, A, d, .02, .26), w)
def body_np(P): return body(P)
def leg_tu(P): Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1); _, t, u, v = LEG(Q, True); return t, u, v

# ============================================================ JOINING PARTS + NORMALS
C = {k: srgb(v) for k, v in dict(suit='#171b20', suit2='#2a323a', orange='#ff7a1f', boot='#101316', glove='#121518', skin='#b98566', lip='#9a5f4c', rub='#0d0f11', web='#2b333b', wing='#14181c', wing2='#20262c', tank='#f0a21c', tankd='#15181b', steel='#aeb6bb',
     chrome='#c9ced1', lens='#0a3b40', scr='#3fe0c8', fin='#14181b', fin2='#23292f', bulb='#fff4d8', knob='#0b0c0e', white='#e8e6df').items()}
MT = dict(suit=(.62, 0, 0, 0), rub=(.48, 0, 0, 0), web=(.72, 0, 0, 0), wing=(.70, 0, 0, 0), tank=(.25, 0, 1, 0), metal=(.22, 0, 1, 0), glass=(.05, 0, 1, 0), skin=(.55, 0, 0, 0), fin=(.45, 0, 0, 0), blade=(.45, .25, 0, 0), scr=(.12, 0, 0, .6), bulb=(.05, 0, 0, 1), plastic=(.38, 0, 0, 0))
def clean(V, F):
    """triangulate (short diagonal), drop degenerate faces"""
    T = []
    for f in F:
        if len(f) == 3: T.append(tuple(f))
        else:
            a, b, c, d = f
            if np.linalg.norm(V[a] - V[c]) <= np.linalg.norm(V[b] - V[d]): T += [(a, b, c), (a, c, d)]
            else: T += [(a, b, d), (b, c, d)]
    T = np.array(T, int); P = V[T]; n = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1); return T[n > 2e-9]
def corner_n(V, T, ang):
    P = V[T]; fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ar = np.linalg.norm(fn, axis=1, keepdims=True); fn = fn / (ar + 1e-15); _, pid = np.unique(np.round(V, 5), axis=0, return_inverse=True); c = pid.ravel()[T].ravel(); o = np.argsort(c, kind='stable'); st = np.concatenate([[0], np.where(np.diff(c[o]))[0] + 1, [len(o)]])
    e1 = nrm(np.roll(P, -1, 1) - P); e2 = nrm(np.roll(P, 1, 1) - P); an = np.arccos(np.clip((e1 * e2).sum(-1), -1, 1)).ravel(); out = np.zeros((len(T) * 3, 3)); ct = math.cos(math.radians(ang))
    for a, b in zip(st[:-1], st[1:]): i = o[a:b]; n = fn[i // 3]; out[i] = ((n @ n.T > ct) * an[i]) @ n
    return nrm(out).reshape(-1, 3, 3)
class Model:
    def __init__(s): s.V, s.T, s.C, s.M, s.W, s.N, s.n, s.log = [], [], [], [], [], [], 0, []
    def add(s, nm, V, F, col, mat, w, ang=40, N=None):
        V = np.asarray(V, float); n = len(V); T = clean(V, F); s.V.append(V); s.C.append(np.broadcast_to(np.asarray(col, float), (n, 3)).copy()); s.M.append(np.broadcast_to(np.asarray(mat, float), (n, 4)).copy())
        if isinstance(w, str): q = np.zeros((n, len(BN))); q[:, BI[w]] = 1; w = q
        s.W.append(np.asarray(w, float)); s.N.append(corner_n(V, T, ang) if N is None else np.asarray(N, float)[T]); s.T.append(T + s.n); s.n += n; s.log.append((nm, len(T)))
def lathe(prof, o, d, seg=16, ref=(.3, .9, .1), sq=None):
    """prof: [(r, h, colour, mat)...] from the centre of the base -> outside -> centre of the top. sq = (direction, factor) to flatten it."""
    o, d = np.asarray(o, float), nrm(d); e1 = np.asarray(ref, float); e1 = nrm(e1 - d * (e1 @ d)); e2 = np.cross(d, e1); a = np.arange(seg) / seg * 2 * np.pi; R = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
    if sq is not None: R = R - np.outer(R @ nrm(sq[0]), nrm(sq[0])) * (1 - sq[1])
    V, F, CC, M = [], [], [], []
    for i, (r, h, c, m) in enumerate(prof):
        V.append(o + d * h + R * r); CC.append(np.broadcast_to(c, (seg, 3))); M.append(np.broadcast_to(np.asarray(m, float), (seg, 4)))
        if i and (abs(r - prof[i - 1][0]) + abs(h - prof[i - 1][1]) > 1e-6): F += [((i - 1) * seg + j, (i - 1) * seg + (j + 1) % seg, i * seg + (j + 1) % seg, i * seg + j) for j in range(seg)]
    return np.concatenate(V), F, np.concatenate(CC), np.concatenate(M)
def grid(V3, closed_v=False, flip=False):
    """V3: (K rows, M columns, 3) -> vertices, faces"""
    K, M = V3.shape[:2]; F = []
    for i in range(K - 1):
        for j in range(M if closed_v else M - 1): a, b = i * M + j, i * M + (j + 1) % M; q = (a, b, b + M, a + M); F.append(q[::-1] if flip else q)
    return V3.reshape(-1, 3), F
def ribbon(P, N, w, h, e=.0025, cols=None):
    """a strap: top + two sides (the underside lies against the body and is left out)"""
    P, N = np.asarray(P, float), nrm(N); T = nrm(np.gradient(P, axis=0)); B = nrm(np.cross(T, N)); w = np.broadcast_to(np.asarray(w, float), (len(P),))[:, None] / 2; h = np.broadcast_to(np.asarray(h, float), (len(P),))[:, None]
    return grid(np.stack([P - B * w - N * .003, P - B * (w - e) + N * h, P + B * (w - e) + N * h, P + B * w - N * .003], 1))
def crv(pts, n): pts = np.asarray(pts, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); return spline(t, pts)(np.linspace(0, t[-1], n))
def onbody(P, off=0.0, f=None): f = f or body; P = project(lambda q: f(q) - off, np.asarray(P, float), 8, lim=.03); return P, nrm(grad(f, P))
def path_on(g, n, off=.001, it=4):
    """a line fitted to the skin: project onto the skin, space evenly along the length, repeat a few times"""
    P = crv(g, n)
    for _ in range(it):
        P, N = onbody(P, off); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); t = np.linspace(0, L[-1], n); P = np.stack([np.interp(t, L, P[:, i]) for i in range(3)], 1); Q = P.copy(); Q[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4; P = Q
    P, N = onbody(P, off); M_ = N.copy(); M_[1:-1] = N[:-2] + 2 * N[1:-1] + N[2:]; return P, nrm(M_)
def rod(P, r, seg=8, cap=True): P = np.asarray(P, float); return tube(P, np.broadcast_to(np.asarray(r, float), (len(P),)), seg, cap)
def blk(o, ax, ay, az, sx, sy, sz, b=.003):
    """a bevelled box: centre o, three axes, three half sizes"""
    ax, ay, az = nrm(ax), nrm(ay), nrm(az); V, F = [], []; prof = [(sx - b, sy - b, -sz), (sx, sy, -sz + b), (sx, sy, sz - b), (sx - b, sy - b, sz)]; r = []
    for x, y, z in prof:
        k = b * .9; r.append([o + ax * p + ay * q + az * z for p, q in ((x, -y + k), (x, y - k), (x - k, y), (-x + k, y), (-x, y - k), (-x, -y + k), (-x + k, -y), (x - k, -y))])
    return loft([np.array(q) for q in r]) if np.dot(np.cross(ax, ay), az) > 0 else (lambda v: (v[0], [f[::-1] for f in v[1]]))(loft([np.array(q) for q in r]))

# ============================================================ DIVE GEAR
TKY, TKR = .232, .0835                                                                       # height of the tank's axis, radius of the tank
def gear_back(M):
    Zd = nrm(A3(0, .012, 1)); o = A3(0, TKY, 0); t, k, mt, mr = C['tank'], C['tankd'], MT['tank'], MT['rub']; R = TKR; st = C['steel']
    prof = [(0, -.158, k, mr), (R * .62, -.158, k, mr), (R * .93, -.150, k, mr), (R + .003, -.132, k, mr), (R + .003, -.088, k, mr), (R + .0002, -.085, k, mr), (R, -.085, t, mt), (R, .10, t, mt), (R, .252, t, mt), (R, .252, k, mt), (R, .322, k, mt), (R, .322, t, mt), (R, .372, t, mt), *[(R * math.cos(math.radians(q)), .372 + .082 * math.sin(math.radians(q)), t, mt) for q in (15, 30, 44, 58, 72.5)], (R * .30, .452, t, mt), (R * .30, .452, st, mt), (R * .28, .466, st, mt), (0, .466, st, mt)]
    M.add('tank', *lathe(prof, o, Zd, 26, ref=(1, 0, 0)), 'chest', 50); ch, mm = C['chrome'], MT['metal']; kn, mk = C['knob'], MT['rub']
    vz = o + Zd * .462; M.add('valve', *lathe([(0, -.004, ch, mm), (.0165, -.004, ch, mm), (.0165, .036, ch, mm), (.0125, .043, ch, mm), (0, .043, ch, mm)], vz, Zd, 12), 'chest', 40)
    vk = vz + Zd * .018; M.add('valve knob', *lathe([(.0085, .012, ch, mm), (.0085, .030, ch, mm), (.0085, .030, kn, mk), (.0185, .031, kn, mk), (.0205, .036, kn, mk), (.0205, .052, kn, mk), (.0165, .058, kn, mk), (0, .058, kn, mk)], vk, -X, 12), 'chest', 40)
    fs = vk + A3(0, -.028, .002); M.add('first stage', *lathe([(0, .052, ch, mm)][::-1] + [(0, -.012, ch, mm), (.0150, -.012, ch, mm), (.0150, -.002, ch, mm), (.0205, .000, ch, mm), (.0205, .020, ch, mm), (.0205, .020, kn, mk), (.0215, .021, kn, mk), (.0215, .030, kn, mk), (.0205, .031, kn, mk), (.0205, .031, ch, mm), (.0190, .043, ch, mm), (.0120, .049, ch, mm), (0, .049, ch, mm)], fs + A3(0, .008, 0), -Y, 14), 'chest', 40)
    yo = crv([fs + A3(.020, .004, 0), fs + A3(.024, .030, 0), fs + A3(.019, .056, 0), fs + A3(0, .066, 0), fs + A3(-.019, .056, 0), fs + A3(-.024, .030, 0), fs + A3(-.020, .004, 0)], 13); M.add('yoke', *rod(yo, .0062, 6), ch, mm, 'chest', 60)
    M.add('yoke screw', *lathe([(.006, 0, ch, mm), (.006, .010, ch, mm), (.006, .010, kn, mk), (.0125, .011, kn, mk), (.0125, .023, kn, mk), (.009, .027, kn, mk), (0, .027, kn, mk)], fs + A3(0, .062, 0), Y, 10), 'chest', 40)
    # two tank straps + buckles
    for zc in (.330, .070):
        c = o + Zd * zc; pw, mw = C['web'], MT['web']; M.add('tank strap', *lathe([(R - .001, -.024, pw, mw), (R + .0032, -.0225, pw, mw), (R + .0032, .0225, pw, mw), (R - .001, .024, pw, mw)], c, Zd, 26, ref=(1, 0, 0)), 'chest', 50)
        an = math.radians(28); rd = A3(math.cos(an), math.sin(an), 0); M.add('tank buckle', *blk(c + rd * (R + .0065), np.cross(Zd, rd), Zd, rd, .023, .0265, .0055), C['knob'], MT['plastic'], 'chest', 30)
    # backplate
    zs = np.linspace(.405, -.030, 9); xs = np.array([-.074, -.069, -.030, .030, .069, .074]); hz = np.maximum(np.max([backy(0 * zs + q, zs) for q in (0, .03, .055)], 0) + .008, TKY - TKR - .003); hz = np.convolve(np.pad(hz, 1, 'edge'), [.25, .5, .25], 'valid'); rw = lambda z, y: [(x * (1 - .30 * smooth(.34, .41, z)), y if (y is not None and abs(x) < .072) else float(backy([abs(x) * .8], [z])[0]) - .012, z) for x in xs]
    P0 = np.array([rw(zs[0], None)] + [rw(z, y) for z, y in zip(zs, hz)] + [rw(zs[-1], None)]); M.add('backplate', *grid(P0), C['tankd'], MT['web'], 'chest', 40)
    # a ring-shaped buoyancy wing
    K, S = 46, 12; ph = np.arange(K) / K * 2 * np.pi; ex = 2 / 2.9; cx, cz = .1115 * np.sign(np.cos(ph)) * np.abs(np.cos(ph)) ** ex, .160 + .232 * np.sign(np.sin(ph)) * np.abs(np.sin(ph)) ** ex; ctr = np.stack([cx, 0 * cx, cz], 1); tg = nrm(np.roll(ctr, -1, 0) - np.roll(ctr, 1, 0)); outw = np.stack([tg[:, 2], 0 * cx, -tg[:, 0]], 1); outw *= np.sign((outw * (ctr - A3(0, 0, .16))).sum(1))[:, None]
    puff = 1 + .10 * np.abs(np.sin(ph * 6)) ** .7; aw = .043 * np.where(cz < -.02, 1.08, 1) * (1 - .28 * smooth(.30, .39, cz)); th = .0215 * puff * (1 - .25 * smooth(.30, .39, cz)); an = np.array([0, 9, 24, 48, 75, 105, 140, 180, 215, 270, 325, 351]) * np.pi / 180; rings = []
    def ywing(x, z): return .42 * backy(np.abs(x), z) + .58 * .128 + .020
    Yb = np.array([ywing((ctr[i] + outw[i] * (np.cos(an) * aw[i])[:, None])[:, 0], (ctr[i] + outw[i] * (np.cos(an) * aw[i])[:, None])[:, 2]) for i in range(K)])
    for _ in range(14): Yb = (np.roll(Yb, 1, 0) + 2 * Yb + np.roll(Yb, -1, 0)) / 4
    for i in range(K):
        q = ctr[i] + outw[i] * (np.cos(an) * aw[i])[:, None]; q[:, 1] = Yb[i] + np.sign(np.sin(an)) * np.abs(np.sin(an)) ** .8 * th[i]; rings.append(q)
    G = np.array(rings); G = np.concatenate([G, G[:1]]); nr = len(G); col = np.tile(C['wing'], (nr * S, 1)).reshape(nr, S, 3).copy(); mt = np.tile(MT['wing'], (nr * S, 1)).reshape(nr, S, 4)
    # orange piping at the outer edge: separate columns so that the colour stays crisp
    oi = outw[np.arange(nr) % K][:, None]; edge = G[:, [11, 11, 0, 1, 1]] + oi * np.array([-.004, .0014, .0014, .0014, -.004])[None, :, None]; V, F = grid(G, True); nv = np.cross(V[F[3][1]] - V[F[3][0]], V[F[3][3]] - V[F[3][0]]); fl = np.dot(nv, A3(0, 1, 0)) < 0
    M.add('wing', *grid(G, True, fl), col.reshape(-1, 3), mt.reshape(-1, 4), 'chest', 60); M.add('wing piping', *grid(edge, False, fl), C['orange'], MT['web'], 'chest', 60)
def backy(x, z):
    """height of the back (upper side) at (x, z)"""
    x, z = np.asarray(x, float), np.asarray(z, float); P = np.stack([x, np.full(len(x), .02), z], 1); f = lambda q: box(q, (-.4, -.3, -.32), (.4, .3, .70), torso, .1); r = ray(f, P, np.tile(A3(0, 1, 0), (len(x), 1)), 0, .16); return r[:, 1]

def gear_harness(M):
    wb, mw = C['web'], MT['web']; ch, mm = C['chrome'], MT['metal']
    for s in (1, -1):
        g = [(.050, .150, .385), (.066, .150, .440), (.082, .125, .490), (.098, .060, .520), (.108, -.020, .500), (.114, -.075, .445), (.118, -.105, .380), (.124, -.105, .300), (.130, -.095, .210), (.136, -.080, .120), (.138, -.075, .085)]
        P, N = path_on(np.array(g) * A3(s, 1, 1), 34, .0012); P[:3] += N[:3] * np.array([.012, .008, .003])[:, None]; V, F = ribbon(P, N, .046, np.interp(np.arange(34), [0, 29, 32, 33], [.0046, .0046, .0018, .0008])); M.add('shoulder strap', V, F, wb, mw, weights(V), 40)
        i = 21; T = nrm(P[i + 1] - P[i - 1]); B = np.cross(T, N[i]); c = P[i] + N[i] * .010 + T * .008; a = np.linspace(0, 2 * np.pi, 13); r = .021; ring = np.stack([c + B * (np.cos(q) * r * 1.1) + (T * .92 + N[i] * .35) * (max(-.35, np.sin(q)) * r) for q in a]); V, F = rod(ring, .0028, 5, False); M.add('D-ring', V, F, ch, mm, np.tile(weights(P[i:i + 1]), (len(V), 1)), 80)
        M.add('D-ring clip', *blk(P[i] + N[i] * .005, B, T, N[i], .0265, .006, .0035, .002), ch, mm, np.tile(weights(P[i:i + 1]), (32 + 2, 1)), 30)
    a = np.linspace(0, 2 * np.pi, 41); P, N = onbody(np.stack([.15 * np.sin(a), -.10 * np.cos(a) - .005, .082 + .012 * np.cos(a)], 1), .001); P[-1] = P[0]; N[-1] = N[0]; V, F = ribbon(P, N, .050, .0045); M.add('waist strap', V, F, wb, mw, weights(V), 40)
    M.add('waist buckle', *blk(P[0] + N[0] * .008, X, Z, N[0], .034, .030, .0045, .003), ch, mm, np.tile(weights(P[:1]), (34, 1)), 30)
    P, N = path_on([(0, -.115, .060), (0, -.108, -.02), (0, -.085, -.085), (0, -.03, -.135), (0, .04, -.125), (0, .085, -.07)], 15); V, F = ribbon(P, N, .036, .0035); M.add('crotch strap', V, F, wb, mw, weights(V), 40)

def blendw(a, b, k): W = np.zeros((len(k), len(BN))); W[:, BI[a]] = 1 - k; W[:, BI[b]] = k; return W
REG = (0., -.066, .141)
def bandtube(P, r, seg=8):
    """corrugated hose: each strip between two rings has its own normals -> sharp ridges along the length, smooth around the ring"""
    P = np.asarray(P, float); T = nrm(np.gradient(P, axis=0)); n = nrm(np.cross(T[0], A3(.13, 1, .21))); a = np.arange(seg) / seg * 2 * np.pi; D = []
    for t in T: n = nrm(n - t * (n @ t)); D.append(np.cos(a)[:, None] * n + np.sin(a)[:, None] * np.cross(t, n))
    V, N, F = [], [], []
    for i in range(len(P) - 1):
        ds = np.linalg.norm(P[i + 1] - P[i]) + 1e-9; sl = (r[i + 1] - r[i]) / ds; b = len(V) * seg
        for j in (i, i + 1): V.append(P[j] + D[j] * r[j]); N.append(nrm(D[j] - T[j] * sl))
        F += [(b + q, b + (q + 1) % seg, b + seg + (q + 1) % seg, b + seg + q) for q in range(seg)]
    return np.concatenate(V), F, np.concatenate(N)
def gear_hoses(M):
    rb, mr = C['rub'], MT['rub']; ch, mm = C['chrome'], MT['metal']; seg = 8; fs = A3(0, TKY - .026, .487)
    P = crv([fs + A3(-.021, -.012, 0), fs + A3(-.055, -.010, .004), (-.118, .196, .520), (-.166, .158, .580), (-.180, .105, .655), (-.158, .066, .730), (-.112, .054, .768), hl(-.058, -.066, .141)], 30); k = smooth(.22, .86, np.linspace(0, 1, 30)); V, F = rod(P, .0072, seg); w = np.concatenate([np.repeat(k, seg), k[:1], k[-1:]]); M.add('regulator hose', V, F, rb, mr, blendw('chest', 'head', w), 60)
    for i, j in ((0, 2), (-1, -3)): d = nrm(P[j] - P[i]); M.add('hose end', *lathe([(.0088, -.002, ch, mm), (.0088, .013, ch, mm), (.0088, .013, rb, mr), (.0098, .0135, rb, mr), (.0088, .036, rb, mr), (.0068, .037, rb, mr)], P[i], d, 8), 'chest' if i == 0 else 'head', 40)
    P = crv([fs + A3(.021, -.014, -.002), fs + A3(.052, -.010, -.010), (.112, .205, .432), (.168, .150, .372), (.197, .070, .290), (.196, -.015, .195), (.176, -.075, .110), (.160, -.098, .055)], 26); V, F = rod(P, .0064, 7); M.add('gauge hose', V, F, rb, mr, 'chest', 60); d = nrm(P[0] * -1 + P[2]); M.add('hose end 2', *lathe([(.0080, -.002, ch, mm), (.0080, .012, ch, mm), (.0080, .012, rb, mr), (.0088, .0125, rb, mr), (.0078, .032, rb, mr), (.0060, .033, rb, mr)], P[0], d, 8), 'chest', 40)
    e = nrm(P[-1] - P[-3]); n = nrm(A3(.80, -.42, -.05) - e * (A3(.80, -.42, -.05) @ e)); c = P[-1] + e * .030; wh, k, og = C['white'], C['knob'], C['orange']
    M.add('gauge', *lathe([(0, -.014, k, mr), (.026, -.014, k, mr), (.032, -.008, k, mr), (.033, .006, k, mr), (.0305, .011, k, mr), (.0275, .0115, k, mr), (.0265, .0085, k, mr), (.0265, .0085, wh, MT['glass']), (.012, .0088, wh, MT['glass']), (0, .009, wh, MT['glass'])], c, n, 16), 'chest', 40); M.add('needle', *blk(c + n * .0095 + e * .006, np.cross(n, e), e, n, .0012, .011, .0008, .0004), og, MT['plastic'], 'chest', 30)
    # corrugated inflator hose + inflator on the left shoulder
    f = lambda q: box(q, (-.4, -.3, -.32), (.4, .35, .85), body, .1); P, _ = onbody(crv([(.072, .165, .430), (.098, .150, .478), (.112, .085, .515), (.118, .000, .515), (.121, -.070, .455), (.124, -.105, .385)], 60), .0225); P[0] += A3(-.006, -.004, -.02); nr = 23; P = crv(P[::4], 2 * nr + 1); V, F, N = bandtube(P, np.where(np.arange(len(P)) % 2 == 0, .0118, .0146)); M.add('inflator hose', V, F, C['web'], mr, 'chest', N=N)
    e = nrm(P[-1] - P[-3]); n = nrm(A3(.15, -1, .05) - e * (A3(.15, -1, .05) @ e)); c = P[-1] + e * .030; M.add('inflator', *blk(c, np.cross(n, e), e, n, .0165, .033, .0155, .005), k, MT['plastic'], 'chest', 30); M.add('inflate button', *lathe([(.0085, 0, og, MT['plastic']), (.0085, .005, og, MT['plastic']), (.006, .0065, og, MT['plastic']), (0, .0065, og, MT['plastic'])], c + n * .0150 + e * .010, n, 10), 'chest', 40); M.add('deflate button', *lathe([(.0095, 0, ch, mm), (.0095, .006, ch, mm), (0, .007, ch, mm)], c + e * .032, e, 10), 'chest', 40)

def gear_head(M):
    k, mr, og, ch, mm = C['rub'], MT['rub'], C['orange'], C['chrome'], MT['metal']; pl = MT['plastic']
    # second stage (the regulator)
    ax = nrm(HF - HU * .10); c = hl(*REG); sq = (np.cross(ax, X), .93); s = HS
    M.add('second stage', *lathe([(0, -.030, k, mr), (.024 * s, -.030, k, mr), (.034 * s, -.022, k, mr), (.0385 * s, -.008, k, pl), (.0385 * s, .004, k, pl), (.0385 * s, .004, og, pl), (.0378 * s, .0085, og, pl), (.0378 * s, .0085, k, pl), (.0340 * s, .0135, k, pl), (.0300 * s, .0125, k, pl), (.0290 * s, .0105, k, pl), (.0240 * s, .0145, C['suit2'], pl), (.012 * s, .0178, C['suit2'], pl), (0, .0185, C['suit2'], pl)], c, ax, 20, ref=(1, 0, 0), sq=sq), 'head', 38)
    q = np.linspace(-1, 1, 9); R = []; a = np.arange(8) / 8 * 2 * np.pi
    for x in q: h, d = .0105 + .004 * abs(x), .0165 - .003 * abs(x); R.append(hl(np.full(8, x * .046), -.104 - .010 * abs(x) ** 1.5 + h * np.sin(a) * 1.0, .127 - .012 * x * x + d * np.cos(a)))
    V, F = loft(R); V, F = V, [f[::-1] for f in F] if volume(V, F) < 0 else F; M.add('exhaust tee', V, F, k, mr, 'head', 50)
    R = [hl(.0265 * np.cos(a), -.062 + .0125 * np.sin(a), np.full(8, f)) for f in (.086, .096, .113)]; V, F = loft(R); F = [f[::-1] for f in F] if volume(V, F) < 0 else F; M.add('mouthpiece', V, F, k, mr, 'head', 50)
    M.add('hose joint', *lathe([(.0115, 0, ch, mm), (.0115, .014, ch, mm), (.0095, .016, ch, mm), (.0095, .024, ch, mm)], hl(-.034, -.066, .141), -X, 10), 'head', 40); M.add('adjustment knob', *lathe([(.0115, 0, k, pl), (.0115, .012, k, pl), (.009, .015, k, pl), (0, .015, k, pl)], hl(.034, -.066, .141), X, 10), 'head', 40)
    # the mask: one single lens with a nose pocket
    n = 40; a = np.arange(n) / n * 2 * np.pi; co, si = np.cos(a), np.sin(a)
    def ol(sc, grow):
        x = (.0765 * sc + grow) * np.sign(co) * np.abs(co) ** (2 / 3.3); u = (.0360 * sc + grow) * np.sign(si) * np.abs(si) ** (2 / 2.5); lw = smooth(.0, -.6, si); u = u + lw * (.0235 * sc) * bump(x, .0200) - lw * .0055 * bump(np.abs(x) - .046, .024); return x, u + .007
    def fr(x, u, d=0): return .1210 - 3.0 * x * x - .10 * (u - .007) + d
    rg = [];
    for sc, gr, d in ((.38, 0, .0020), (.74, 0, .0012), (1, -.0030, 0)): x, u = ol(sc, gr); rg.append(hl(x, u, fr(x, u, d)))
    V = np.concatenate([hl([0.], [.016], [.1234]), *rg]); F = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)] + [(1 + i * n + j, 1 + (i + 1) * n + j, 1 + (i + 1) * n + (j + 1) % n, 1 + i * n + (j + 1) % n) for i in range(2) for j in range(n)]; M.add('lens', V, F, C['lens'], MT['glass'], 'head', 60)
    L = []; cc = [];
    x, u = ol(1, -.0030); L.append(hl(x, u, fr(x, u, 0))); x, u = ol(1, -.0022); L.append(hl(x, u, fr(x, u, .0030))); x, u = ol(1, .0010); L.append(hl(x, u, fr(x, u, .0040))); L.append(L[-1]); x, u = ol(1, .0046); L.append(hl(x, u, fr(x, u, .0022))); L.append(L[-1]); x, u = ol(1, .0066); L.append(hl(x, u, fr(x, u, -.0030))); L.append(hl(x, u, fr(x, u, -.0110)))
    x2, u2 = ol(1, .0010); o = hl(x2, u2, fr(x2, u2, -.030)); L.append(o); x3, u3 = ol(1, .0015); org = hl(x3 * .98, u3, fr(x3, u3, -.012)); d_ = np.tile(-HF, (n, 1)) - np.outer(x3 * 3.0, X) * 1.2; ft = march(lambda q: box(q, (-.2, -.12, .45), (.2, .4, .9), head, .1), org, nrm(d_), .085); L.append(ft + nrm(org - ft) * .001)
    cols = [k, k, k, og, og, k, k, k, k, k]; V, F = grid(np.array(L), True, True); M.add('mask frame', V, F, np.repeat(np.array(cols), n, 0), pl, 'head', 40)
    q = lathe([(0, -.012, k, mr), (.0165, -.010, k, mr), (.0190, .000, k, mr), (.0160, .010, k, mr), (.0085, .0165, k, mr), (0, .018, k, mr)], hl(0, -.0205, .112), nrm(HF - HU * .25), 10, ref=(1, 0, 0), sq=(HU, 1.1)); M.add('nose pocket', *q, 'head', 60)
    # the mask strap around the hood
    ps = np.radians(np.linspace(-34, 214, 33)); u = .009 + .020 * np.clip(np.sin(ps), 0, 1) ** 1.5; o = hl(0 * ps, u, 0 * ps - .008); d = hl(np.cos(ps), u, -np.sin(ps) - .008) - o; fh = lambda q: box(q, (-.2, -.12, .45), (.2, .4, .9), head, .1); P = ray(fh, o, d, .03, .16); N = nrm(grad(fh, P)); P[0], P[-1] = hl(.0805, .008, .094), hl(-.0805, .008, .094); P[1] = P[1] * .6 + P[0] * .4; P[-2] = P[-2] * .6 + P[-1] * .4; w = .019 + .017 * np.clip(np.sin(ps), 0, 1) ** 3
    V, F = ribbon(P, N, w, .0034); M.add('mask strap', V, F, k, mr, 'head', 40); V, F = ribbon(P[8:25] + N[8:25] * .0012, N[8:25], w[8:25] * .30, .0034, .001); M.add('strap stripe', V, F, og, mr, 'head', 40)
    for s_ in (1, -1): M.add('mask buckle', *blk(hl(.0825 * s_, .008, .0905), HF, HU, X * s_, .0095, .0120, .0045, .002), C['suit2'], pl, 'head', 30)
def march(f, o, d, mx):
    """march along a ray until it hits the surface (f <= 0)"""
    P = o.copy(); t = np.zeros(len(o))
    for _ in range(60): v = f(P); t += np.clip(v * .8, 0, .01); t = np.minimum(t, mx); P = o + d * t[:, None]
    return P
def volume(V, F): V = np.asarray(V, float); return sum(np.dot(V[f[0]], np.cross(V[f[i]], V[f[i + 1]])) for f in F for i in range(1, len(f) - 1))

def gear_hands(M):
    k, mr, og, ch, mm, pl = C['rub'], MT['rub'], C['orange'], C['chrome'], MT['metal'], MT['plastic']; r = RT - .0004; b = C['suit2']
    M.add('torch', *lathe([(0, -.074, k, mr), (.010, -.074, k, mr), (.0145, -.070, k, mr), (.0150, -.058, k, mr), (r, -.056, b, pl), (r, .046, b, pl), (r, .046, og, pl), (.0185, .049, og, pl), (.0185, .055, og, pl), (.0185, .055, b, pl), (.0245, .068, b, pl), (.0255, .073, b, pl), (.0255, .092, b, pl), (.0255, .092, ch, mm), (.0245, .097, ch, mm), (.0215, .097, ch, mm), (.0205, .0935, ch, mm), (.0205, .0935, C['bulb'], MT['bulb']), (.010, .0945, C['bulb'], MT['bulb']), (0, .095, C['bulb'], MT['bulb'])], TC, TAX, 18), 'hand_R', 40)
    P = crv([TC - TAX * .072, TC - TAX * .090 + A3(-.006, -.012, 0), TC - TAX * .078 + A3(-.022, -.040, 0), WRI_R + A3(.006, -.040, -.004), WRI_R + A3(-.004, -.034, -.010)], 11); M.add('torch lanyard', *rod(P, .0018, 4), og, mr, 'hand_R', 80)
    # a dive watch on the left wrist (face up)
    dn = A3(.34, .92, .1); dn = nrm(dn - FDL * (dn @ FDL)); sd = np.cross(FDL, dn); c0 = WRI_L - FDL * .068; F = AL[1]; a = np.linspace(0, 2 * np.pi, 17); o = np.tile(c0, (17, 1)); d = np.cos(a)[:, None] * dn + np.sin(a)[:, None] * sd; P = ray(F, o, d, .01, .08); N = d; V, Fc = ribbon(P + N * .0008, N, .024, .0032); M.add('watch strap', V, Fc, k, mr, 'forearm_L', 40)
    c = P[0] + dn * .0095; M.add('dive watch', *blk(c, sd, FDL, dn, .0265, .0225, .0080, .0035), C['suit2'], pl, 'forearm_L', 30); q = [c + dn * .0083 + sd * x + FDL * y for x, y in ((-.0205, -.0165), (.0205, -.0165), (.0205, .0165), (-.0205, .0165))]; fc = (0, 1, 2, 3) if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), dn) > 0 else (3, 2, 1, 0); M.add('watch screen', np.array(q), [fc], C['scr'], MT['scr'], 'forearm_L', 30)

def gear_fins(M):
    """fins: a pocket that holds the foot, a heel strap, a long ribbed blade, two orange grooves widening towards the edge"""
    bl, b2, og, mr = C['fin'], C['fin2'], C['orange'], MT['rub']; mb, mf = MT['blade'], MT['fin']; f = lambda q: box(q, (-.02, -.3, -1.3), (.42, .3, .16), lambda Q: leg(Q, 1), .1)
    # the centre line of the blade
    s0, L = -.055, .625; n = 60; ss = np.linspace(s0, .60, n); th = np.radians(np.interp(ss, [s0, .0, .10, .25, .45, .60], [-15, -13.5, -9, -4.5, -1.5, .5])); dr = nrm(np.stack([np.full(n, .055), np.sin(th), -np.cos(th)], 1)); pc = np.concatenate([[[0, 0, 0]], np.cumsum((dr[1:] + dr[:-1]) / 2 * np.diff(ss)[:, None], 0)]); i0 = np.argmin(np.abs(ss)); pc += FINA + FSOLE * .002 - pc[i0]
    cen, dirr = spline(ss, pc), spline(ss, dr); hw = spline([s0, 0, .07, .18, .33, .47, .55, .60], [.0480, .0545, .0640, .0775, .0905, .0975, .0975, .0950])
    q = np.array([0, .05, .10, .155, .21, .27, .335, .40, .47, .54, .61, .68, .75, .81, .865, .915, .915, .955, 1.0]); nq = len(q); tipi = 16                                # rows 15 and 16 coincide: where the colour of the blade edge changes
    ci = np.interp(q, [0, .10, .5, .9, 1], [.20, .20, .17, .15, .15]); co = np.interp(q, [0, .10, .5, .9, 1], [.26, .27, .40, .54, .56]); qc = np.clip((q - .05) / .1, 0, 1); co = ci + (co - ci) * (.15 + .85 * qc)
    def surf(top):
        us = [0 * q, 0 * q + .042, 0 * q + .070, ci, ci, (ci + co) / 2, co, co, 0 * q + .855, 0 * q + .905, 0 * q + .965, 0 * q + 1] if top else [0 * q, ci, ci, co, co, 0 * q + .86, 0 * q + .93, 0 * q + 1]
        U = np.stack(us, 1); fall = (1 - q) ** .8; ba = .0013 + .0022 * fall; rl = .0035 + .0100 * fall; rb = .0016 + .0085 * fall * (1 - smooth(.72, .915, q)); rl = np.where(q > .9, np.minimum(rl, .0040), rl); ch_ = .0010 + .0024 * np.sin(np.pi * np.clip(q, 0, 1)) ** .6
        H = [rb, rb * .94, ba, ba, ba, ba + ch_, ba, ba, ba, rl, rl * .95, 0 * q] if top else [ba, ba, ba, ba, ba, ba, rl, 0 * q]; H = np.stack(H, 1); H[-1] = 0
        co_ = [bl] * 3 + [bl, og, og, og, bl] + [bl] * 4 if top else [bl, bl, og, og, bl, bl, bl, bl]; return U, H, np.array(co_)
    P = []
    for top in (True, False):
        U, H, col = surf(top); U = np.concatenate([-U[:, ::-1][:, :-1], U], 1); H = np.concatenate([H[:, ::-1][:, :-1], H], 1); col = np.concatenate([col[::-1][:-1], col]); au = np.abs(U)
        end = L - .034 * (1 - au) ** 1.3 - .040 * smooth(.86, 1.0, au) ** 2; s = s0 + q[:, None] * end; w = hw(np.minimum(s, .60)); w = w * (1 - .10 * smooth(.93, 1, q)[:, None]); c, d = cen(s), nrm(dirr(s)); B = nrm(X - d * (d @ X)[..., None]); Nn = np.cross(d, B); Nn = Nn * np.sign(Nn[..., 1:2])
        cup = .010 * (1 - au ** 2) * smooth(.1, .9, q)[:, None]; G = c + B * (U * w)[..., None] + Nn * ((H if top else -H) + cup)[..., None]; V, F = grid(G); Fa = np.array(F); fnn = np.cross(V[Fa[:, 1]] - V[Fa[:, 0]], V[Fa[:, 2]] - V[Fa[:, 0]]).sum(0); fl = (fnn @ Nn[nq // 2, G.shape[1] // 2] > 0) != top; F = [t[::-1] for t in F] if fl else F
        CC = np.tile(col, (nq, 1, 1)).copy(); CC[tipi:] = og; mt = np.tile(mb, (nq, G.shape[1], 1)).astype(float); mt[..., 1] = np.where(np.abs(H - H.min()) > .006, .08, .25); sr = s.reshape(-1); W = np.zeros((len(V), len(BN))); a1, b1 = smooth(-.035, .075, sr), smooth(.12, .48, sr); W[:, BI['foot_L']] = 1 - a1; W[:, BI['finA_L']] = a1 * (1 - b1); W[:, BI['finB_L']] = a1 * b1; P.append(('fin blade', V, F, CC.reshape(-1, 3), mt.reshape(-1, 4), W, 38))
    # foot pocket
    m = 20; a = np.arange(m) / m * 2 * np.pi; ex = nrm(X - FDIR * (FDIR @ X)); e2 = nrm(np.cross(ex, FDIR)); e2 = e2 * np.sign(e2 @ FSOLE); sd = np.cos(a)[:, None] * ex + np.sin(a)[:, None] * e2; op = .048 - .050 * np.sin(a); R = []; cl = []
    for j, (qq, l) in enumerate(((0, .0006), (0, .0062), (.07, .0066), (.07, .0066), (.28, .0056), (.52, .0056), (.76, .0058), (1, .0062), (1.22, 0), (1.5, 0), (1.78, 0), (2, 0))):
        A = op + (.150 - op) * min(qq, 1) + .118 * max(0, qq - 1); o = ANK + FDIR * A[:, None] + FSOLE * .028
        if qq <= 1: r = ray(f, o, sd, .004, .09, l); r1, o1 = r, o
        k = smooth(1.0, 1.85, qq); u = .0565 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8; v = (.0175 - .0085 * smooth(1.4, 2, qq)) * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8; fl = o + ex * u[:, None] + e2 * (v - .0015)[:, None]; R.append(r if qq <= 1 else (r1 + (o - o1)) * (1 - k) + fl * k); cl.append(og if j < 3 else b2)
    V, F = grid(np.array(R), True); cc = V.mean(0); a_, b_, c_ = V[F[-1][0]], V[F[-1][1]], V[F[-1][2]]; F = [t[::-1] for t in F] if np.dot(np.cross(b_ - a_, c_ - a_), a_ - cc) < 0 else F; P.append(('foot pocket', V, F, np.repeat(np.array(cl), m, 0), mr, 'foot_L', 50))
    # heel strap + buckle
    ps = np.radians(np.linspace(-22, 202, 19)); o = np.tile(ANK + FDIR * .012 + FSOLE * .034, (19, 1)); d = np.cos(ps)[:, None] * ex - np.sin(ps)[:, None] * FDIR; Pp = ray(f, o, d, .01, .09, .0032); N = nrm(grad(f, Pp)); V, F = ribbon(Pp, N, .019, .0048); P.append(('heel strap', V, F, b2, mr, 'foot_L', 40))
    for i in (1, -2): t = nrm(Pp[min(i + 1, len(Pp) - 1) if i > 0 else -1] - Pp[0 if i > 0 else i - 1]); P.append(('heel buckle', *blk(Pp[i] + N[i] * .0055, t, np.cross(N[i], t), N[i], .016, .0125, .0055, .003), og, MT['plastic'], 'foot_L', 30))
    sw = {BI[b + '_L']: BI[b + '_R'] for b in ('foot', 'finA', 'finB')}
    for nm, V, F, c, mt, w, an in P:
        M.add(nm, V, F, c, mt, w, an); W = M.W[-1].copy(); W2 = np.zeros_like(W)
        for i_, j_ in sw.items(): W2[:, j_] = W[:, i_]
        M.add(nm + ' P', V * MX, [t[::-1] for t in F], c, mt, W2, an)

# ============================================================ SKIN (body + gloves)
B_STR, B_BAND, B_BOOT, B_FACE, B_KNEE, B_PIPE, B_HEM, B_HOOD, B_PATCH = 1, 2, 4, 8, 16, 32, 64, 128, 256
def skin_mesh(M, k=1.0):
    st = side_stripe(); Sx = lambda P: np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1); f_str = lambda P: np.where(np.abs(P[:, 0]) > .03, st(Sx(P)), .1)
    def size(P):
        P = np.asarray(P, float); Q = Sx(P); z = P[:, 2]; g = lambda c, r: np.clip(1.6 * (1 - np.linalg.norm(Q - c, axis=1) / r), 0, 1); L = np.full(len(P), .0255); hq = to_hl(P)
        L = np.where(z < -.48, .0205, L); L -= .0080 * g(KNEE, .115); kb = np.clip(1.8 * (1 - np.linalg.norm((Q - KNEE - A3(0, .05, 0)) / A3(.075, .055, .085), axis=1)), 0, 1); L -= .0055 * kb; L -= .0060 * g(A3(.10, 0, .15), .12); L = np.minimum(L, .0150 + .35 * np.maximum(0, np.abs(f_str(P) + .012) - .012)); L = np.where(z < -.80, np.minimum(L, .0165), L)
        an = z > .24; dl, dr = np.minimum(seg_dist(P, SHO, ELB_L), seg_dist(P, ELB_L, WRI_L)), np.minimum(seg_dist(P, SHR, ELB_R), seg_dist(P, ELB_R, WRI_R)); ar = an & (np.minimum(dl, dr) < .062); L = np.where(ar, np.minimum(L, .0185), L); el = np.minimum(np.linalg.norm(P - ELB_L, axis=1), np.linalg.norm(P - ELB_R, axis=1)); L = np.where(an, L - .0092 * np.clip(1.6 * (1 - el / .085), 0, 1), L)
        hd = (z > .53) & (np.abs(P[:, 0]) < .13); L = np.where(hd, np.minimum(L, .0142), L); fo = face_open(P); L = np.where(hd & (fo < .016), .0105, L); return L * k
    V, F = nets(body, (-.42, -.44, -1.14), (.42, .33, .82), .0115); V = project(body, V, 3); V, T = remesh(body, V, F, size, 8); log('body mesh', len(T)); cl = np.zeros(len(T), int); lk = np.zeros(len(V), bool)
    fL = lambda P: (P - ELB_L) @ AL[3]; fR = lambda P: (P - ELB_R) @ AR[3]
    def band(c, w):
        def f(P): l = np.where((seg_dist(P, ELB_L, WRI_L) < .07), np.abs(fL(P) - c) - w, .1); r = np.where((seg_dist(P, ELB_R, WRI_R) < .07), np.abs(fR(P) - c) - w, .1); return np.where(P[:, 0] > 0, l, r)
        return f
    def boot(P): t, u, v = leg_tu(P); return np.where(P[:, 2] < -.5, (k1 - .115) - t, .1)
    def kneepad(P): t, u, v = leg_tu(P); a = np.arctan2(u, v) * .058; return np.where((np.abs(P[:, 2] - KNEE[2]) < .2) & (v > -.01), (np.sqrt(((t - k0 + .006) / .082) ** 2 + (a / .050) ** 2) - 1) * .05, .1)
    def hoodp(P): q = to_hl(P); an = np.degrees(np.arctan2(q[:, 1], -q[:, 2])); w = np.interp(an, [-60, -50, -30, 0, 60, 120, 165, 172], [-.02, 0, .011, .0195, .0275, .0295, .0270, .02]); return np.where((P[:, 2] > .52) & (an > -60) & (an < 172), np.abs(q[:, 0]) - w, .05)
    def patch(P):
        o = np.full(len(P), .1)
        for S_, G, sx in ((SHO, AL, 1), (SHR, AR, -1)): ud = G[2]; out = nrm(A3(sx, .55, 0) - ud * (sx * ud[0] + .55 * ud[1])); m = (P[:, 0] * sx > .1) & (P[:, 2] > .3); o[m] = np.minimum(o[m], ell(P[m], S_ + out * .045 + ud * .030, (.055, .060, .092), np.stack([out, np.cross(ud, out), ud])))
        return o
    for fld, bit in ((f_str, B_STR), (lambda P: f_str(P) - .0065, B_PIPE), (band(.128, .0165), B_BAND), (band(.099, .0040), B_BAND), (boot, B_BOOT), (kneepad, B_KNEE), (lambda P: face_open(P) - .0040, B_HEM), (lambda P: face_open(P) + .0012, B_FACE), (hoodp, B_HOOD), (patch, B_PATCH)): V, T, cl, lk = cut(body, V, T, cl, fld, bit, lk)
    log('after cutting', len(T)); K, inv = np.unique(np.stack([T.ravel(), np.repeat(cl, 3)], 1), axis=0, return_inverse=True); T = inv.reshape(-1, 3); V, c = V[K[:, 0]], K[:, 1]
    nz = fbm(V, 9, 3, 1.0); col = np.tile(C['suit'], (len(V), 1)) * (1 + .22 * nz)[:, None]; mat = np.tile(MT['suit'], (len(V), 1)).astype(float); mat[:, 0] += .05 * nz
    h = lambda b: (c & b) > 0; g2 = h(B_PIPE) | h(B_HOOD) | h(B_PATCH); col[g2] = C['suit2'] * (1 + .15 * nz[g2])[:, None]; mat[h(B_PATCH) | h(B_HOOD), 0] = .72; col[h(B_BOOT)] = C['boot']; mat[h(B_BOOT), 0] = .52; col[h(B_KNEE)] = C['boot'] * .9; mat[h(B_KNEE), 0] = .45; o = h(B_STR) | h(B_BAND); col[o] = C['orange'] * (1 + .05 * nz[o])[:, None]
    fc = h(B_FACE); q = to_hl(V); col[h(B_HEM) & ~fc] = C['boot']; sk = C['skin'] * (1 + .06 * nz)[:, None]; lp = smooth(1.15, .85, np.sqrt((q[:, 0] / .026) ** 2 + ((q[:, 1] + .058) / .013) ** 2)); sk = mix(sk, C['lip'], lp[:, None]); col[fc] = sk[fc]; mat[fc] = MT['skin']
    W = weights(V); M.add('body', V, T, np.clip(col, 0, 1), mat, W, N=nrm(grad(body, V)))
    for nm, f, ce, wr, fd, b in (('glove L', hand_l, WRI_L + LH_H * .055, WRI_L, FDL, 'L'), ('glove R', hand_r, PAL, WRI_R, FDR, 'R')):
        tips = np.array([q[0][-1] for q in LFING] + [lh(.108, .064, -.034)]); sz = (lambda P: np.minimum(.0082 + .0052 * smooth(.080, .0, (P - WRI_L) @ LH_H), .0058 + .20 * np.min(np.linalg.norm(P[:, None] - tips[None], axis=2), 1)) * k) if b == 'L' else (lambda P: (.0085 + .0050 * smooth(.075, .0, (P - WRI_R) @ RH)) * k)
        V, F = nets(f, ce - .135, ce + .135, .0045); V, T = remesh(f, project(f, V, 3), F, sz, 8); w = smooth(-.020, .024, (V - wr) @ fd); nz = fbm(V, 14, 3, 2.0); W = np.zeros((len(V), len(BN))); W[:, BI['hand_' + b]] = w; W[:, BI['forearm_' + b]] = 1 - w
        N = nrm(grad(f, V, .0009)); M.add(nm, V, T, C['glove'] * (1 + .2 * nz)[:, None], (.66, 0, 0, 0), W, N=N)

# ============================================================ ASSEMBLY
def fk(pose):
    """pose: {bone: (rx, ry, rz) degrees, game axes} -> a 4x4 skin matrix for each bone (a quick check with numpy)"""
    G = {}; out = np.zeros((len(BN), 4, 4))
    for b in sorted(BN, key=lambda b: 0 if b in PAR and PAR[b] is None else 1 + sum(1 for _ in up_(b))):
        r = np.radians(np.array(pose.get(b, (0, 0, 0)), float)); cx, sx, cy, sy, cz, sz = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2]); R = np.array([[cy * cz, -cy * sz, sy], [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy], [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy]])   # XYZ order, as in three.js
        L = np.eye(4); L[:3, :3] = R; p = PAR[b]; L[:3, 3] = JNT[b] - (JNT[p] if p else 0); G[b] = (G[p] @ L) if p else L; I = np.eye(4); I[:3, 3] = -JNT[b]; out[BI[b]] = G[b] @ I
    return out
def up_(b):
    while PAR[b]: b = PAR[b]; yield b
def lbs(V, W, pose): S = fk(pose); A = np.einsum('ij,jkl->ikl', W, S); return np.einsum('ikl,il->ik', A[:, :3, :3], V) + A[:, :3, 3]
POSES = {'kick': dict(thigh_L=(25, 0, 0), thigh_R=(-25, 0, 0), shin_L=(40, 0, 0), shin_R=(12, 0, 0), foot_L=(-8, 0, 0), finA_L=(-14, 0, 0), finB_L=(-18, 0, 0), finA_R=(12, 0, 0), finB_R=(16, 0, 0), forearm_L=(-40, 0, 0), forearm_R=(30, 0, 0)),
         'bend': dict(spine=(0, 10, 0), chest=(0, 10, 0), neck=(0, 14, 0), head=(-10, 14, 0), thigh_L=(-22, 0, 0), thigh_R=(18, 0, 0), shin_R=(38, 0, 0), upperarm_L=(35, 0, 0), upperarm_R=(-30, 0, 0)),
         'arch': dict(spine=(-12, 0, 0), chest=(-10, 0, 0), neck=(18, 0, 0), head=(18, 0, 0), thigh_L=(25, 0, 0), thigh_R=(25, 0, 0), shin_L=(45, 0, 0), shin_R=(45, 0, 0), upperarm_L=(0, 0, 40), upperarm_R=(0, 0, -40), hand_L=(25, 0, 0), hand_R=(-20, 0, 0))}
def cull(V, T, W):
    """drop triangles that can never be seen (tested in the rest pose + 3 difficult poses)"""
    hid = np.ones(len(T), bool); rng = np.random.default_rng(5); D = nrm(rng.normal(size=(72, 3)))
    for ps in ({}, *POSES.values()):
        Q = lbs(V, W, ps); bvh = BVHTree.FromPolygons([tuple(p) for p in Q], [tuple(int(i) for i in t) for t in T]); P = Q[T]; n = nrm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); ce = P.mean(1)
        for i in np.where(hid)[0]:
            N = n[i]; dd = D[D @ N > .05]
            for w in ((1 / 3, 1 / 3, 1 / 3), (.94, .03, .03), (.03, .94, .03), (.03, .03, .94), (.48, .48, .04), (.04, .48, .48), (.48, .04, .48)):
                o = np.array(w) @ P[i] + N * .0006
                if any(bvh.ray_cast(Vector(o), Vector(d), 4)[0] is None for d in dd): hid[i] = False; break
    return ~hid
def armature():
    ad = bpy.data.armatures.new('rig'); ao = bpy.data.objects.new('rig', ad); bpy.context.scene.collection.objects.link(ao); bpy.context.view_layer.objects.active = ao; ao.select_set(True); bpy.ops.object.mode_set(mode='EDIT'); eb = {}
    for b in sorted(BN, key=lambda b: len(list(up_(b)))):
        e = ad.edit_bones.new(b); h = Vector(to_b(JNT[b])); e.head = h; e.tail = h + Vector((0, 0, .06)); e.roll = 0; eb[b] = e
        if PAR[b]: e.parent = eb[PAR[b]]; e.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT'); return ao
def set_pose(ao, pose):
    for pb in ao.pose.bones: pb.rotation_mode = 'XYZ'; pb.rotation_euler = [math.radians(a) for a in pose.get(pb.name, (0, 0, 0))]
    bpy.context.view_layer.update()
def build(parts='all', k=1.0, do_cull=True, ao_n=40):
    M = Model()
    if parts in ('all', 'skin'): skin_mesh(M, k)
    if parts in ('all', 'gear'): gear_back(M); gear_harness(M); gear_hoses(M); gear_head(M); gear_hands(M); gear_fins(M)
    V, T, Cc, Mt, W, N = np.concatenate(M.V), np.concatenate(M.T), np.concatenate(M.C), np.concatenate(M.M), np.concatenate(M.W), np.concatenate(M.N); log('joined', len(V), 'vertices', len(T), 'triangles'); print({n: sum(t for m, t in M.log if m == n) for n in dict(M.log)}); W = top4(W)
    if do_cull: ok = cull(V, T, W); log('hidden faces dropped', (~ok).sum()); T, N = T[ok], N[ok]
    u, inv = np.unique(T, return_inverse=True); V, Cc, Mt, W, T = V[u], Cc[u], Mt[u], W[u], inv.reshape(-1, 3)
    o = mesh_obj('diver', V, T, Cc, Mt); assert len(o.data.polygons) == len(T), 'validate dropped faces'
    for b in BN:
        g = o.vertex_groups.new(name=b); w = W[:, BI[b]]
        for i in np.where(w > 0)[0]: g.add([int(i)], float(w[i]), 'REPLACE')
    bake_ao(o, .25, ao_n); o.data.normals_split_custom_set([tuple(x) for x in to_b(N.reshape(-1, 3))]); ao = armature(); md = o.modifiers.new('Armature', 'ARMATURE'); md.object = ao; o.parent = ao; log('mesh done', tris(o)); return o, ao, (V, T, W)
def main():
    reset(); o, ao, _ = build(); export(os.path.join(MODELS, 'diver.glb'), [o, ao], skins=True); mouth = hl(0, -.118, .128); torch = TC + TAX * .097
    json.dump({'mouth': [round(float(x), 4) for x in mouth], 'torch': [round(float(x), 4) for x in torch], 'torchBone': 'hand_R', 'tris': tris(o)}, open(os.path.join(MODELS, 'diver.json'), 'w')); log('JSON')
    preview(os.path.join(DRAFT, 'diver.png'), [o], views=(('3qb', 150, 22), ('side', 90, 2), ('top', 180, 60), ('front', 25, 0)), size=(1400, 900), dist=4.6)
if __name__ == '__main__': main()
