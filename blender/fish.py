"""The reef fish -> raw/models/fish.glb (each species: <name>_lod0, <name>_lod1).
How they are shaped: the back/belly outline + the width are curves, the skin is unrolled into a 2D domain (d, s), patterns are polygons in that domain,
and a constrained triangulation (CDT) keeps every colour border exactly on mesh edges, with the vertices on it split in two -> colours as sharp as if cut.
Coordinates while drawing: d = distance from the tip of the nose (0) to the end of the tail (1), z = 0.5 - d; y up.
Run: Blender --background --factory-startup --python blender/fish.py -- [name,name2] [export] [sheet=file.png]
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from mathutils.geometry import delaunay_2d_cdt
PI2 = np.pi / 2
G = np.linspace(-PI2, PI2, 61)

# ---------------------------------------------------------------- curves
def nspline(t, P, q):
    """natural cubic spline (C2) through (t, P), evaluated at q"""
    t = np.asarray(t, float); P = np.asarray(P, float).reshape(len(t), -1); n = len(t); h = np.diff(t); A = np.eye(n); R = np.zeros_like(P)
    for i in range(1, n - 1): A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; R[i] = 6 * ((P[i + 1] - P[i]) / h[i] - (P[i] - P[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, R); q = np.atleast_1d(np.asarray(q, float)); i = np.clip(np.searchsorted(t, q) - 1, 0, n - 2); a = ((t[i + 1] - q) / h[i])[:, None]; b = 1 - a
    return a * P[i] + b * P[i + 1] + ((a ** 3 - a) * M[i] + (b ** 3 - b) * M[i + 1]) * (h[i] ** 2)[:, None] / 6
def curve(P, n):
    P = np.asarray(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.5)]; return nspline(t, P, np.linspace(0, t[-1], n))
def fair(P, lam):
    """smooths points measured by hand (a Reinsch smoothing spline), keeping both ends and the overall shape"""
    P = np.asarray(P, float); n = len(P); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** 0.5)]; h = np.diff(t * (n - 1) / t[-1]); Q = np.zeros((n, n - 2)); S = np.zeros((n - 2, n - 2))
    for j in range(n - 2):
        Q[j:j + 3, j] = 1 / h[j], -1 / h[j] - 1 / h[j + 1], 1 / h[j + 1]; S[j, j] = (h[j] + h[j + 1]) / 3
        if j < n - 3: S[j, j + 1] = S[j + 1, j] = h[j + 1] / 6
    return P - lam * Q @ np.linalg.solve(S + lam * Q.T @ Q, Q.T @ P)
def R1(K, R):
    """[(u, px, py), ...] -> [(u, d, y), ...] with the ruler R"""
    return [(k[0], *R(k[1:])[0]) for k in K]
def ucurve(K):
    """[(u, a, b), ...] -> a function u -> (a, b)"""
    K = np.asarray(K, float); return lambda u: nspline(K[:, 0], K[:, 1:], u)
def resample(P, step, closed=False):
    P = np.asarray(P, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(2 if not closed else 5, int(round(L[-1] / step)) + 1); q = np.linspace(0, L[-1], n)
    R = np.stack([np.interp(q, L, P[:, k]) for k in range(P.shape[1])], -1); return R[:-1] if closed else R
def inpoly(P, poly):
    x, y = P[:, 0][:, None], P[:, 1][:, None]; a, b = poly, np.roll(poly, -1, 0); c = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide='ignore', invalid='ignore'): xi = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
    return ((c & (x < xi)).sum(1) % 2) == 1
def segdist(P, A, B):
    """smallest distance from P to the segments AB, with the segment index, the parameter and the sign (left of the segment = positive)"""
    P = np.asarray(P, float); u = B - A; w = P[:, None] - A[None]; L = (u ** 2).sum(-1) + 1e-18; t = np.clip((w * u).sum(-1) / L, 0, 1); q = w - t[..., None] * u; D = np.sqrt((q ** 2).sum(-1)); i = D.argmin(1); r = np.arange(len(P))
    return D[r, i], i, t[r, i], np.sign(u[i, 0] * w[r, i, 1] - u[i, 1] * w[r, i, 0])

# ---------------------------------------------------------------- patterns (polygons in (d, y))
class Pat:
    def __init__(s, name, poly, lines, on='all', feat=False, raw=False): s.name, s.poly, s.lines, s.on, s.feat, s.raw = name, np.asarray(poly, float), [np.asarray(l, float) for l in lines], on, feat, raw  # raw: already in the flat skin domain (d, s)
def dy(K):
    """[(y, d), ...] from the bottom up -> a function d(y)"""
    K = np.asarray(K, float); K = K[K[:, 0].argsort()]; return lambda y: nspline(K[:, 0], K[:, 1], y)[:, 0]
def band(name, front, back, step, e=0.0, on='all'):
    """an upright band between two edges; e: widened on each side (black border)"""
    a, b = [np.asarray(sorted(k), float) for k in (front, back)]; L = []
    for K, sg in ((a, -1), (b, 1)): y = np.linspace(K[0, 0], K[-1, 0], max(3, int(round((K[-1, 0] - K[0, 0]) / step)) + 1)); L.append(np.stack([dy(K)(y) + sg * e, y], -1))
    return Pat(name, np.concatenate([L[0], L[1][::-1]]), L, on)
def zone(name, A, B, step, e=0.0, on='all'):
    """the area between two curves A (nose side) and B (tail side), both running from top to bottom; e: widens the border"""
    L = []
    for K, sg in ((A, 1), (B, -1)):
        C = resample(curve(K, 200), step); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([T[:, 1], -T[:, 0]], -1); L.append(C + N * e * sg)
    return Pat(name, np.concatenate([L[0], L[1][::-1]]), L, on)
def poly(name, P, on='all'): P = np.asarray(P, float); return Pat(name, P, [np.concatenate([P, P[:1]])], on)
def blob(name, P, step, on='all', smooth_=True):
    P = np.asarray(P, float); C = curve(np.concatenate([P[-3:], P, P[:4]]), 80 * len(P)) if smooth_ else np.concatenate([P, P[:1]])
    if smooth_:
        i = ((C - P[0]) ** 2).sum(1)[:len(C) // 2].argmin(); j = len(C) // 2 + ((C - P[0]) ** 2).sum(1)[len(C) // 2:].argmin(); C = C[i:j + 1]
    R = resample(C, step, True); return Pat(name, R, [np.concatenate([R, R[:1]])], on)
def stripe(name, P, w, step, on='all', feat=False, taper=(1, 1), smooth_=True):
    """a thin line along P, half width w; taper: how pointed both ends are"""
    C = resample(curve(P, 300) if smooth_ and len(P) > 2 else np.asarray(P, float), step); n = len(C); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([-T[:, 1], T[:, 0]], -1); t = np.linspace(0, 1, n)
    k = np.ones(n) * w; k *= np.where(t < 0.5, 1 - taper[0] * (1 - np.clip(t / 0.3, 0, 1)) ** 1.5, 1 - taper[1] * (1 - np.clip((1 - t) / 0.3, 0, 1)) ** 1.5)
    a, b = C + N * k[:, None], C - N * k[:, None]
    if k[0] < 1e-5: a, b = a, b[1:]
    if k[-1] < 1e-5: b = b[:-1]
    R = np.concatenate([a, b[::-1]]); return Pat(name, R, [np.concatenate([R, R[:1]])], on, feat)

def dot(name, c, r, n=8, on='body', rot=0.0):
    """a spot with n sides; r is one number or (rx, ry)"""
    rx, ry = r if np.ndim(r) else (r, r); a = (np.arange(n) + rot) / n * 2 * np.pi; return poly(name, np.stack([c[0] + rx * np.cos(a), c[1] + ry * np.sin(a)], -1), on)
def rawdot(name, b, d, ang, r, n=7, rot=0.0):
    """a spot on the top/bottom face: its centre is given as an angle around the body (degrees), 90 = spine"""
    s0 = b.to_s(np.array([d]), np.array([np.radians(ang)]))[0]; rx, ry = r if np.ndim(r) else (r, r); a = (np.arange(n) + rot) / n * 2 * np.pi; P = np.stack([d + rx * np.cos(a), s0 + ry * np.sin(a)], -1); return Pat(name, P, [np.concatenate([P, P[:1]])], 'body', raw=True)
def stripe2(name, P, w, e, step, on='body', taper=(1, 1)): return [stripe(name + 'k', P, w + e, step, on, taper=taper), stripe(name, P, w, step, on, taper=taper)]

# ---------------------------------------------------------------- body
class Body:
    def __init__(s, nose, top, bot, wid, mid=0.5, kt=1.1, kb=1.1, lam=0.0):
        o = list(top)[::-1] + [(0, nose)] + list(bot); o = curve(fair(o, lam) if lam else o, 4000); i = o[:, 0].argmin(); d0 = o[i, 0]; t, b = o[:i + 1][::-1], o[i:]
        s.td, s.ty = np.maximum.accumulate(t[:, 0] - d0), t[:, 1]; s.bd, s.by = np.maximum.accumulate(b[:, 0] - d0), b[:, 1]; s.nose = o[i, 1]
        w = curve([(a, -c) for a, c in list(wid)[::-1]] + [(0, 0)] + list(wid), 4001)[2000:]; s.wd, s.wy = np.maximum.accumulate(w[:, 0] - w[0, 0]), np.maximum(w[:, 1], 0)
        s.D = min(s.td[-1], s.bd[-1], s.wd[-1]) - 1e-5; s.mid, s.kt, s.kb = mid, kt, kb; s.disp = lambda d, y: np.zeros(np.broadcast(d, y).shape)
    def prof(s, d): d = np.clip(d, 0, s.D); return np.interp(d, s.td, s.ty), np.interp(d, s.bd, s.by), np.interp(d, s.wd, s.wy)
    def base(s, d, ph):
        T, B, W = s.prof(d); c = B + (T - B) * s.mid; sn, cs = np.sin(ph), np.cos(ph); y = c + np.where(sn > 0, T - c, c - B) * sn
        x = W * np.sign(cs) * np.abs(cs) ** np.where(sn > 0, s.kt, s.kb); x, y, z = np.broadcast_arrays(x, y, 0.5 - np.clip(d, 0, s.D)); return np.stack([x, y, z], -1)
    def _n(s, f, d, ph, e=0.0016, g=0.025):
        a = f(np.clip(d + e, 0, s.D), ph) - f(np.clip(d - e, 0, s.D), ph); b = f(d, ph + g) - f(d, ph - g); n = np.cross(a, b); l = np.linalg.norm(n, axis=-1, keepdims=True); return np.where(l > 1e-10, n / np.maximum(l, 1e-12), np.array([0, 0, 1.0]))
    def surf(s, d, ph): p = s.base(d, ph); return p + s._n(s.base, d, ph) * s.disp(0.5 - p[..., 2], p[..., 1])[..., None]
    def nrm(s, d, ph): return s._n(s.surf, d, ph)
    def y2ph(s, d, y):
        T, B, _ = s.prof(d); c = B + (T - B) * s.mid; q = np.where(y > c, (y - c) / np.maximum(T - c, 1e-6), (y - c) / np.maximum(c - B, 1e-6)); return np.arcsin(np.clip(q, -1, 1)), y - np.clip(y, B, T)
    def table(s, d): P = s.base(np.asarray(d)[:, None], G[None]); L = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1); return L - L[:, 30:31]
    def to_s(s, d, ph): return np.array([np.interp(p, G, t) for p, t in zip(ph, s.table(d))])
    def to_ph(s, d, v): return np.array([np.interp(q, t, G) if t[-1] - t[0] > 1e-9 else 0.0 for q, t in zip(v, s.table(d))])
    def flat(s, P): P = np.asarray(P, float); ph, ex = s.y2ph(P[:, 0], P[:, 1]); return np.stack([P[:, 0], s.to_s(P[:, 0], ph) + ex], -1)
    def at(s, d, y): d = np.atleast_1d(np.asarray(d, float)); ph, _ = s.y2ph(d, np.atleast_1d(np.asarray(y, float))); return s.surf(d, ph), s.nrm(d, ph)

class Box(Body):
    """a box-shaped body (boxfish): a superellipse section in polar coordinates, nk = (the d values, exponents), the top narrower than the bottom by tp, raised ridges on the box edges by rg"""
    def __init__(s, *a, nk=((0, 1), (5, 5)), tp=((0, 1), (.15, .15)), rg=0.05, **k): super().__init__(*a, **k); s.nk, s.tp, s.rg = nk, tp, rg
    def base(s, d, ph):
        T, B, W = s.prof(d); c = B + (T - B) * s.mid; n = np.interp(d, *s.nk); sn, cs = np.sin(ph), np.cos(ph); q = (np.abs(cs) ** n + np.abs(sn) ** n) ** (-1 / n); q = q * (1 + s.rg * np.clip((n - 2) / 3, 0, 1) * np.exp(-((np.abs(ph) - np.pi / 4) / 0.16) ** 2)); y = c + np.where(sn > 0, T - c, c - B) * sn * q
        x, y, z = np.broadcast_arrays(W * cs * q * (1 - np.interp(d, *s.tp) * sn * q), y, 0.5 - np.clip(d, 0, s.D)); return np.stack([x, y, z], -1)
    def y2ph(s, d, y):
        T, B, _ = s.prof(d); c = B + (T - B) * s.mid; n = np.interp(d, *s.nk); t = np.clip(np.where(y > c, (y - c) / np.maximum(T - c, 1e-6), (y - c) / np.maximum(c - B, 1e-6)), -1, 1); return np.arctan2(t, (1 - np.abs(t) ** n) ** (1 / n)), y - np.clip(y, B, T)

def chain(b, n, bend=0.055):
    """n positions d shared by the back and belly outlines, closer together where it bends sharply (nose, forehead, tail stalk)"""
    q = np.concatenate([[0], np.geomspace(2e-4, 0.02, 60), np.linspace(0.02, b.D, 900)[1:]]); c = np.zeros(len(q))
    for y in b.prof(q)[:2]: s = np.hypot(np.diff(q), np.diff(y)); a = np.unwrap(np.arctan2(np.diff(y), np.diff(q))); c += np.r_[0, np.cumsum(s + bend * np.abs(np.r_[0, np.diff(a)]))]
    r = np.interp(np.linspace(0, c[-1], n), c, q); r[0], r[-1] = 0, b.D; return r

def ruler(nose, tail, ky=1.0, y0=0.0, kx=1.0):
    """a ruler on a real photograph: tip of the nose + midpoint between the two tail tips (pixels) -> a function from pixels to (d, y)"""
    n = np.array(nose, float); a = np.array(tail, float) - n; L = np.linalg.norm(a); a /= L; up = np.array([a[1], -a[0]]); up = up if up[1] < 0 else -up
    return lambda *P: [(float((np.array(p) - n) @ a / L * kx), float((np.array(p) - n) @ up / L * ky + y0)) for p in P]

def tri2d(bound, fills, frad, lines, hole=None):
    """constrained triangulation. Returns 2D vertices and faces."""
    P, E = [], []
    def add(L, close):
        o = len(P); P.extend(L.tolist()); n = len(L); E.extend([(o + i, o + i + 1) for i in range(n - 1)] + ([(o + n - 1, o)] if close else []))
    add(bound, True)
    if hole is not None: add(hole, True)
    for L in lines: add(L, False)
    A, B = np.array([P[a] for a, _ in E]), np.array([P[b] for _, b in E]); ok = np.ones(len(fills), bool)
    if len(fills): ok = (segdist(fills, A, B)[0] > frad) & inpoly(fills, bound)
    if hole is not None and len(fills): ok &= ~inpoly(fills, hole)
    P += np.asarray(fills)[ok].tolist() if len(fills) else []
    v, _, f, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-6); V = np.array([(q.x, q.y) for q in v]); F = np.array([t for t in f if len(t) == 3]); c = V[F].mean(1); k = inpoly(c, bound)
    if hole is not None: k &= ~inpoly(c, hole)
    a = V[F]; ar = np.abs(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])) if False else np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])); k &= ar > 1e-8
    return V, F[k]

def split(F, key, base=1000):
    """splits vertices by area: one copy for each (vertex, area). Returns (index of the original vertex, area, new faces)"""
    K = F * base + key[:, None]; u, inv = np.unique(K, return_inverse=True); return u // base, u % base, inv.reshape(F.shape)
def vnormals(V, F): n = np.zeros_like(V); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); [np.add.at(n, F[:, k], g) for k in range(3)]; return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

class Acc:
    def __init__(s): s.V, s.N, s.C, s.M, s.F, s.n, s.cnt = [], [], [], [], [], 0, {}
    def add(s, V, N, C, M, F, tag=''):
        assert np.isfinite(V).all() and np.isfinite(N).all(), ('bad vertices or normals', tag)
        F = np.array(F); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); k = np.linalg.norm(g, axis=1) > 1e-10; F, g = F[k], g[k]; fl = (g * N[F].sum(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]
        n = len(V); s.V.append(V); s.N.append(N); s.C.append(np.broadcast_to(C, (n, 3))); s.M.append(np.broadcast_to(M, (n, 4))); s.F.append(F + s.n); s.n += n; s.cnt[tag] = s.cnt.get(tag, 0) + len(F)
    def both(s, V, N, C, M, F, tag=''):
        X = np.array([-1, 1, 1.0]); s.add(V, N, C, M, F, tag); M2 = np.array(np.broadcast_to(M, (len(V), 4))); M2[:, 2] *= -1; s.add(V * X, N * X, C, M2, F, tag)
    def obj(s, name):
        V, N, C, M, F = [np.concatenate(a) for a in (s.V, s.N, s.C, s.M, s.F)]; used = np.unique(F); mp = -np.ones(len(V), int); mp[used] = np.arange(len(used)); V, N, C, M, F = V[used], N[used], C[used], M[used], mp[F]
        ob = mesh_obj(name, V, F, np.clip(C, 0, 1), M); assert len(ob.data.polygons) == len(F), (name, len(ob.data.polygons), len(F)); ob.data.normals_split_custom_set_from_vertices([tuple(q) for q in to_b(N)]); return ob

# ---------------------------------------------------------------- colours
def H(h): return srgb(h) if isinstance(h, str) else np.asarray(h, float)
def grad(x, stops):
    x = np.asarray(x, float); X = [a for a, _ in stops]; Cc = np.array([H(c) for _, c in stops]); return np.stack([np.interp(x, X, Cc[:, k]) for k in range(3)], -1)
def put(c, m, h, k=1.0): m = np.asarray(m, float) * k; c[:] = c * (1 - m[:, None]) + H(h) * m[:, None]; return c
def hash1(a, b): return np.modf(np.abs(np.sin(np.round(a, 4) * 127.1 + np.round(b, 4) * 311.7) * 43758.5453))[0]

# ---------------------------------------------------------------- building the body + eyes
def build_body(acc, sp, lod):
    b = sp['body']; q = sp.get('mesh', {}); nb, step, mmax = q.get(lod, (26, 0.040, 6) if lod == 0 else (9, 0.2, 2))
    dt = db = chain(b, nb); nt = 3 if lod == 0 else 0
    top = np.stack([dt, b.to_s(dt, np.full(nb, PI2))], -1); bot = np.stack([db, b.to_s(db, np.full(nb, -PI2))], -1); pt = np.linspace(PI2, -PI2, nt + 2)[1:-1]; end = np.stack([np.full(nt, b.D), b.to_s(np.full(nt, b.D), pt)], -1) if nt else np.zeros((0, 2))
    bound = np.concatenate([top, end, bot[1:][::-1]])
    # details of the head: mouth, gill cover -> real grooves + dark lines
    st = 0.03 if lod == 0 else 0.1; gill = np.asarray(sp['gill'], float); mouth = np.asarray(sp['mouth'], float); er = sp['eye'][2]; ed, ey = sp['eye'][:2]
    gc = curve(gill, 60); mc = curve(mouth, 40) if len(mouth) > 2 else resample(mouth, 0.004); gh, mh = sp.get('gillh', 0.0032), sp.get('mouthh', 0.0045)
    if lod == 0:
        def disp(d, y):
            sh = np.broadcast(d, y).shape; P = np.stack([np.broadcast_to(d, sh).ravel(), np.broadcast_to(y, sh).ravel()], -1)
            D, i, t, sg = segdist(P, gc[:-1], gc[1:]); a = (i + t) / (len(gc) - 1); f = smooth(0, 0.18, a) * smooth(1, 0.82, a); k = D * sg * sp.get('gsign', 1)
            o = gh * f * np.where(k < 0, np.exp(k / 0.05), np.where(k < 0.007, 1 - 1.6 * smooth(0, 0.007, k), -0.6 * np.exp(-(k - 0.007) / 0.022)))
            D, i, t, _ = segdist(P, mc[:-1], mc[1:]); a = (i + t) / (len(mc) - 1); f = smooth(1, 0.75, a) if mh else 0; o = o + mh * f * (-np.exp(-(D / 0.0045) ** 2) + sp.get('lip', 0.22) * np.exp(-((D - 0.011) / 0.006) ** 2))
            r = np.hypot(P[:, 0] - ed, P[:, 1] - ey) / er; o = o + (sp['bump'](P) if 'bump' in sp else 0) + er * sp.get('orbit', 0.12) * np.exp(-(r / 1.5) ** 4); return o.reshape(sh)
        b.disp = disp
    pats = [p for p in sp['pats'](lod) if p.on in ('all', 'body')]
    if lod == 0: pats += [stripe('gill', gc[3:-3] + np.array([0.0035, 0]), sp.get('gillw', 0.0028), 0.03, feat=True, smooth_=False), stripe('mouth', np.concatenate([[mouth[0] + (-0.012, 0)], mc]), sp.get('mouthw', 0.0026), 0.014, feat=True, taper=(0, 1), smooth_=False)]
    # eye hole
    hole = None; P0, n0 = b.at(ed, ey); P0, n0 = P0[0], n0[0]; ax = n0 * 0.55 + np.array([1, 0.06, 0.12]) * 0.45; ax /= np.linalg.norm(ax); bv = np.array([0, 1, 0.0]) - ax * ax[1]; bv /= np.linalg.norm(bv); av = np.cross(bv, ax)
    if lod == 0:
        ne = sp.get('neye', 12); th = (np.arange(ne) + 0.5) / ne * 2 * np.pi; ring = P0 + er * (np.cos(th)[:, None] * av + np.sin(th)[:, None] * bv); hy = np.stack([0.5 - ring[:, 2], ring[:, 1]], -1); hole = b.flat(hy)
    lines = [L if p.raw else b.flat(L) for p in pats for L in p.lines]; polys = [p.poly if p.raw else b.flat(p.poly) for p in pats]
    # filler points: rows run along the body at fixed angles so that the border between light and dark is straight, not jagged
    fl, fr = [], []
    for i, d in enumerate(dt[1:-1]):
        t = b.table([d])[0]; Lt = t[-1] - t[0]
        if lod and mmax < 0: continue
        if lod: ph = np.radians([-34, 40] if mmax > 1 else [4]) if Lt > 0.13 else np.radians([0]); fl += [(d, x) for x in np.interp(ph, G, t)]; fr += [min(0.035, 0.14 * Lt)] * len(ph); continue
        if 'rowsph' in sp and Lt > 0.13: ph = np.radians(sp['rowsph']); fl += [(d, x) for x in np.interp(ph, G, t)]; fr += [sp.get('rowr', 0.012)] * len(ph); continue
        m = mmax if Lt > 0.15 else max(1, int(round(mmax * Lt / 0.16))); lo, hi = np.interp([-1.13, 1.13], G, t); u = np.arange(m + 1) / m if Lt > 0.04 else np.array([0.5]); ph = 0.6 * (-1.13 + 2.26 * u) + 0.4 * np.interp(lo + (hi - lo) * u, t, G); k = int(d < 0.30 and Lt > 0.07 and mmax > 3); ph = np.r_[ph, 1.34] if k else ph; fl += [(d, x) for x in np.interp(ph, G, t)]; fr += [0.30 * min(step, (hi - lo) / m)] * (len(ph) - k) + [0.0035] * k
    if 'addfill' in sp and lod == 0: e = b.flat(sp['addfill']); fl += e.tolist(); fr += [0.012] * len(e)
    if 'fills' in sp and lod == 0: e = b.flat(sp['fills']); fl, fr = e.tolist(), [0.006] * len(e)
    V, F = tri2d(bound, np.array(fl).reshape(-1, 2), np.array(fr), lines, hole); c = V[F].mean(1); names = ['base'] + [p.name for p in pats if not p.feat]; feats = ['', 'gill', 'mouth']; kr, kf = np.zeros(len(F), int), np.zeros(len(F), int); j = 1
    for p, g in zip(pats, polys):
        m = inpoly(c, g)
        if p.feat: kf[m] = feats.index(p.name)
        else: kr[m] = j; j += 1
    iv, key, F2 = split(F, kr * 3 + kf); W = V[iv]; ph = b.to_ph(W[:, 0], W[:, 1]); on_t, on_b = segdist(W, top[:-1], top[1:])[0] < 2e-5, segdist(W, bot[:-1], bot[1:])[0] < 2e-5; ph = np.where(on_t, PI2, np.where(on_b, -PI2, ph)); d = np.clip(W[:, 0], 0, b.D)
    pos, nr_ = b.surf(d, ph), b.nrm(d, ph); pos[on_t | on_b, 0] = 0; nr_[on_t | on_b, 0] = sp.get('keel', 0.18) + 0.25 * lod; nr_ /= np.linalg.norm(nr_, axis=1, keepdims=True); y = b.base(d, ph)[:, 1]; R = np.array(names)[key // 3]; Ft = np.array(feats)[key % 3]
    col = np.array(sp['paint'](d, y, np.sin(ph), R)); k = 1 + sp.get('grain', 0.05) * (hash1(d, y) * 2 - 1); col = col * k[:, None]; col[Ft == 'gill'] *= sp.get('gilld', 0.58); col[Ft == 'mouth'] = col[Ft == 'mouth'] * 0.10 + 0.002
    sil = sp.get('silver', 0.25); sil = sil(d, y, np.sin(ph), R) if callable(sil) else np.full(len(d), sil); mat = np.stack([np.full(len(d), sp.get('rough', 0.3)), 0 * d, 0 * d, np.where(Ft == 'mouth', 0, sil)], -1); acc.both(pos, nr_, col, mat, F2, 'body')
    # eye
    I = sp['iris']; mt = np.array([0.05, 0, 0, 0])
    if lod == 0:
        rh = b.surf(hy[:, 0], b.y2ph(hy[:, 0], hy[:, 1])[0]); nh = b.nrm(hy[:, 0], b.y2ph(hy[:, 0], hy[:, 1])[0]); C0 = rh.mean(0) + ax * er * sp.get('lift', 0.10); rad = np.cos(th)[:, None] * av + np.sin(th)[:, None] * bv
        sh = I.get('shade', 0.3); shd = (1 - sh * (0.5 + 0.5 * np.sin(th)))[:, None]
        def rg(r, c, nx=0.8): return C0 + ax * er * sp.get('dome', 0.34) * (1 - r * r) + rad * er * r, ax + rad * r * nx, H(c) * shd
        pr = sp.get('pupil', 0.55); lid = sp['paint'](hy[:, 0], hy[:, 1], np.zeros(ne), np.array(['base'] * ne)) if I.get('lid') is None else np.broadcast_to(H(I['lid']), (ne, 3)); RG = [(rh, nh, lid * I.get('lidk', 0.82))] + [rg(0.88, I['rim']), rg(0.88, I['out']), rg((0.88 + pr) / 2, I.get('mid', I['out'])), rg(pr, I['in']), rg(pr, (0.004, 0.004, 0.006))]
        V = np.concatenate([r[0] for r in RG] + [(C0 + ax * er * sp.get('dome', 0.34))[None]]); N = np.concatenate([r[1] / np.linalg.norm(r[1], axis=1, keepdims=True) for r in RG] + [ax[None]]); C = np.concatenate([r[2] for r in RG] + [np.array([[0.004, 0.004, 0.006]])]); F = []
        for a, c in ((0, 1), (2, 3), (3, 4)): F += [(a * ne + i, a * ne + (i + 1) % ne, c * ne + (i + 1) % ne) for i in range(ne)] + [(a * ne + i, c * ne + (i + 1) % ne, c * ne + i) for i in range(ne)]
        F += [(5 * ne + i, 5 * ne + (i + 1) % ne, 6 * ne) for i in range(ne)]; M = np.tile(mt, (len(V), 1)); M[:ne, 0] = 0.3; acc.both(V, N, C, M, F, 'eye')
    else:
        r = er * 0.95; V = P0 + ax * 0.004 + np.array([av * r, bv * r, -av * r, -bv * r]); acc.both(V, np.tile(ax, (4, 1)), H(I.get('far', '#0a0a0c')), mt, [(0, 1, 2), (0, 2, 3)], 'eye')

# ---------------------------------------------------------------- fins
def build_fin(acc, sp, f, lod):
    """root: ('top'|'bot', start d, end d, sink) or [(u, a, b)..]; tip: [(u, a, b)..] absolute, or rel: [(u, back, height)..] from the base of the fin.
    cells: columns within one ray, the first being the ray itself (dark, opaque), the rest the membrane (light, clear)."""
    b = sp['body']; n = f['n'] if lod == 0 else f.get('n1', 3); cl = f.get('cells', (0, .32)); us = np.r_[(np.arange(n)[:, None] + np.array(cl)[None]).ravel() / n, 1] if lod == 0 else np.asarray(f.get('u1', np.linspace(0, 1, n + 1)), float)
    mg = f.get('margin') if lod == 0 else f.get('margin1'); ct = list(f.get('cuts', ())) if lod == 0 else list(f.get('cuts1', ())); rows = list(f.get('rows', (0, 0.5, 1))) if lod == 0 else list(f.get('rows1', (0, 1))); rows = sorted(set(rows + ([mg] if mg else []) + ct))
    root = f['root']
    if root[0] in ('top', 'bot'):
        k, d0, d1, ins = root; Rf = lambda u: np.stack([d0 + (d1 - d0) * u, b.prof(d0 + (d1 - d0) * u)[0] - ins if k == 'top' else b.prof(d0 + (d1 - d0) * u)[1] + ins], -1)
    elif len(root) > 2: Rf = ucurve(root)
    else: Rf = lambda u: np.array(root[0][1:]) + (np.array(root[1][1:]) - np.array(root[0][1:])) * np.asarray(u, float)[:, None]
    if 'rel' in f: g = ucurve(f['rel']); sg = np.array([1, 1.0 if root[0] == 'top' else -1.0]); Ef = lambda u: Rf(u) + np.array([0, (ins if k == 'top' else -ins)]) + g(u) * sg
    else: Ef = ucurve(f['tip'])
    nt = f.get('notch', 0.0); nt = nt if callable(nt) else (lambda u, c=nt: np.full(len(u), c)); bd = f.get('bend', 0); bd = bd if callable(bd) else (lambda u, c=bd: np.full(len(u), c)); fc = lambda u: np.modf(np.asarray(u) * n + 1e-7)[0]
    def pt(u, r, cut=0): a, e = Rf(u), Ef(u); q = (e - a) * (1 - cut)[:, None] if np.ndim(cut) else e - a; return a + q * r[:, None] + np.stack([-q[:, 1], q[:, 0]], -1) * (bd(u) * 4 * r * (1 - r))[:, None]
    nc, nr = len(us), len(rows); U = np.stack(np.meshgrid(us, rows, indexing='ij'), -1).reshape(-1, 2); mid = (np.abs(fc(U[:, 0]) - cl[2]) < 1e-3) if len(cl) > 2 and lod == 0 else np.zeros(len(U)); P = pt(U[:, 0], U[:, 1], nt(U[:, 0]) * mid); F = []
    for i in range(nc - 1):
        for j in range(nr - 1):
            q = (i * nr + j, (i + 1) * nr + j, (i + 1) * nr + j + 1, i * nr + j + 1); a, c = np.linalg.norm(P[q[0]] - P[q[2]]), np.linalg.norm(P[q[1]] - P[q[3]]); F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if a < c else [(q[0], q[1], q[3]), (q[1], q[2], q[3])]
    F = np.array(F); pats = [p for p in sp['pats'](lod) if p.on in ('all', 'fin', f['name']) and not p.feat] if f.get('pats') else []
    if pats:
        idx = np.arange(nc * nr).reshape(nc, nr); bi = np.r_[idx[:, 0], idx[-1, 1:], idx[::-1, -1][1:], idx[0, ::-1][1:-1]]; bound = P[bi]; lines = [L for p in pats for L in p.lines] + ([P[idx[i]] for i in range(1, nc - 1)] if lod == 0 else [])
        if mg: lines.append(P[idx[:, rows.index(mg)]])
        fi = idx[1:-1, 1:-1].ravel(); V2, F2 = tri2d(bound, P[fi] if len(fi) else np.zeros((0, 2)), np.full(len(fi), 0.003), lines); best = np.full(len(V2), -9.0); U2 = np.zeros((len(V2), 2))
        for t, q in zip(P[F], F):
            m = np.array([t[1] - t[0], t[2] - t[0]]).T
            if abs(np.linalg.det(m)) < 1e-11: continue
            w = np.linalg.solve(m, (V2 - t[0]).T).T; w = np.concatenate([1 - w.sum(1, keepdims=True), w], 1); e = w.min(1); h = e > best; best[h] = e[h]; w = np.clip(w[h], 0, 1); U2[h] = (w / w.sum(1, keepdims=True)) @ U[q]
        P, U, F = V2, U2, F2
    c, cu = P[F].mean(1), U[F].mean(1); names = ['base'] + [p.name for p in pats]; kr = np.zeros(len(F), int)
    for j, p in enumerate(pats): kr[inpoly(c, p.poly)] = j + 1
    km = np.searchsorted(ct, cu[:, 1]) if ct else (cu[:, 1] > mg).astype(int) if mg else np.zeros(len(F), int); kk = (fc(cu[:, 0]) < cl[1]).astype(int) if lod == 0 and len(cl) > 1 else np.zeros(len(F), int); iv, key, F = split(F, kr * 32 + km * 2 + kk, 100000); P, U = P[iv], U[iv]; u, r = U[:, 0], U[:, 1]; R = np.array(names)[key // 32]; mk, ray = (key // 2) % 16, key % 2 == 1; mk = mk if ct else mk == 1
    A, fq, ph = f.get('wave', (0.006, 1.2, 0.0)); wv = A * np.sin((u * fq + ph) * 2 * np.pi) * r ** 1.4; t0, t1 = f.get('th', (0.0030, 0.0006)); th = t0 * (1 - r) ** 2 + t1; tr = f.get('trans', (0.70, 0.90)); T = tr[0] + (tr[1] - tr[0]) * r
    col = np.array(f['paint'](u, r, ray, P[:, 0], P[:, 1], R, mk)); dk = f.get('dark', 0.74)
    if lod == 0: col = col * np.where(ray, dk, 1.06)[:, None]; T = np.clip(np.where(ray, T - 0.18, T), 0.05, 0.95)
    mat = np.stack([np.full(len(u), 0.5), np.where((mk != 0) & (col.max(1) < 0.05), T * 0.6, T), 0 * u, 0 * u], -1); tag = f['name']
    # normals: rays bulge out, the membrane sinks in
    e = 0.004; X = pt(np.clip(u + e, 0, 1), r) - pt(np.clip(u - e, 0, 1), r); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; w = cl[1] if len(cl) > 1 else 1.0; q = fc(u); tl = np.where(ray, np.where(q > 0.95, 0, q) / w * 2 - 1, -0.55 * ((np.where(q < w - 0.02, 1, q) - w) / (1 - w) * 2 - 1)) * f.get('cor', 0.27) * np.clip(r * 6, 0, 1) * (lod == 0) if len(cl) > 1 else np.zeros(len(u))  # with one column per ray there is no membrane to ripple
    if 'frame' not in f:
        V = np.stack([wv, P[:, 1], 0.5 - P[:, 0]], -1); N = vn_by_pos(V, F); N *= np.sign(N[:, :1] + 1e-9); o = np.stack([th, 0 * th, 0 * th], -1); Q = np.stack([0 * tl, X[:, 1] * tl, -X[:, 0] * tl], -1)
        for sg in (1, -1): M_ = N * np.array([sg, 1, 1]) if sg > 0 else N * np.array([-1, 1, 1]); M_ = M_ * np.array([1, sg, sg]) + Q; acc.add(V + o * sg, M_ / np.linalg.norm(M_, axis=1, keepdims=True), col, mat, F, tag)
    else:
        d0, y0, al, be, tw, cam = f['frame']; O, no = b.at(d0, y0); O = O[0] - no[0] * f.get('sink', 0.005); al, be, tw = np.radians([al, be, tw]); A_ = np.array([np.sin(al), -np.cos(al) * np.sin(be), -np.cos(al) * np.cos(be)]); B_ = np.array([0, 1, 0.0]) - A_ * A_[1]; B_ /= np.linalg.norm(B_); N_ = np.cross(A_, B_); N_ *= np.sign(N_[0]); B_, N_ = B_ * np.cos(tw) + N_ * np.sin(tw), N_ * np.cos(tw) - B_ * np.sin(tw)
        L = np.abs(P[:, 0]).max(); V = O + P[:, :1] * A_ + P[:, 1:] * B_ + N_ * ((cam * L * (P[:, 0] / L) ** 2 + wv)[:, None]); N = vn_by_pos(V, F); N *= np.sign((N * N_).sum(1, keepdims=True)); Q = (A_ * X[:, :1] + B_ * X[:, 1:]) * tl[:, None]
        if f.get('mask'): mat[:, 2] = r
        o = N_ * th[:, None]
        for sg in (1, -1): M_ = N * sg + Q; acc.both(V + o * sg, M_ / np.linalg.norm(M_, axis=1, keepdims=True), col, mat, F, tag)

def vn_by_pos(V, F):
    k, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True); inv = inv.ravel(); return vnormals(k, inv[F] if True else F)[inv]

def ribbon(acc, P, w, col, lod, tag='ribbon', th=0.35):
    """a long thread (dorsal streamer): a flat four-sided tube along P in the plane (d, y)"""
    n = 14 if lod == 0 else 3; C = curve(P, 200); C = resample(C, 1e-9 + np.linalg.norm(np.diff(C, axis=0), axis=1).sum() / n); n = len(C); t = np.linspace(0, 1, n); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); Np = np.stack([-T[:, 1], T[:, 0]], -1); W = np.array([w(x) for x in t]); V, N = [], []
    if lod:
        for sx in (1, -1): V.append(np.concatenate([np.stack([np.full(n, sx * 3e-4), C[:, 1] + e * Np[:, 1] * W, 0.5 - C[:, 0] - e * Np[:, 0] * W], -1) for e in (1, -1)])); N.append(np.tile([sx * 1.0, 0, 0], (2 * n, 1)))
        for q, m in zip(V, N): acc.add(q, m, np.tile(H(col), (2 * n, 1)), np.array([0.5, 0.8, 0, 0]), [(i, i + 1, n + i + 1) for i in range(n - 1)] + [(i, n + i + 1, n + i) for i in range(n - 1)], tag)
        return
    for sx, sn in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        V.append(np.stack([sx * W * th, C[:, 1] + sn * Np[:, 1] * W, 0.5 - C[:, 0] - sn * Np[:, 0] * W], -1)); N.append(np.stack([np.full(n, sx * 1.0), sn * Np[:, 1], -sn * Np[:, 0]], -1))
    V, N = np.concatenate(V), np.concatenate(N); F = []
    for k in range(4):
        a, c = k * n, ((k + 1) % 4) * n; F += [(a + i, a + i + 1, c + i + 1) for i in range(n - 1)] + [(a + i, c + i + 1, c + i) for i in range(n - 1)]
    acc.add(V, N, np.array([H(col)] * len(V)) if not callable(col) else col(np.tile(t, 4)), np.array([0.5, 0.8, 0, 0]), F, tag)

def blade(put_, P, S, wf, wr, th, cols, mask, tag='tua', trans=0.72, prism=True):
    """separate fin rays: a strip along the points P (m, 3); S = direction of its width; wf / wr = width to the front / back; one colour per segment (sharp colour borders).
    prism: the front edge has a thickness th (the ray shows even face on). put_ = acc.add or acc.both"""
    P = np.asarray(P, float); m = len(P); un = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12); T = un(np.gradient(P, axis=0)); S = np.broadcast_to(np.asarray(S, float), (m, 3)); S = un(S - T * (S * T).sum(1, keepdims=True)); N = np.cross(T, S)
    wf, wr, th, mask = [np.broadcast_to(np.asarray(a, float), (m,)) for a in (wf, wr, th, mask)]; A, B = P - S * wf[:, None], P + S * wr[:, None]
    for i in range(m - 1):
        j = np.array([i, i + 1]); c = np.tile(H(cols[i % len(cols)]), (4, 1)); M = np.stack([np.full(4, .5), np.full(4, trans), np.r_[mask[j], mask[j]], np.zeros(4)], -1)
        for sg in (1, -1): put_(np.concatenate([A[j] + N[j] * (sg * th[j, None]), B[j] + N[j] * (sg * .0004)]), un(np.concatenate([N[j] * sg - S[j] * (.45 * prism), N[j] * sg])), c, M, [(0, 1, 3), (0, 3, 2)], tag)
        if prism: put_(np.concatenate([A[j] + N[j] * th[j, None], A[j] - N[j] * th[j, None]]), np.concatenate([-S[j], -S[j]]), c, M, [(0, 1, 3), (0, 3, 2)], tag)

def build(name, lod):
    sp = SPECIES[name](lod); acc = Acc(); build_body(acc, sp, lod)
    for f in sp['fins']: build_fin(acc, sp, f, lod)
    z = np.concatenate([v[:, 2] for v in acc.V]); k = 1 / (z.max() - z.min()); o = 0.5 - z.max() * k; acc.V = [v * np.array([1, 1, k]) + np.array([0, 0, o]) for v in acc.V]  # nose = +0.5, end of the tail = -0.5 exactly
    if 'extra' in sp: n = len(acc.V); sp['extra'](acc, sp, lod); acc.V[n:] = [v * np.array([1, 1, k]) + np.array([0, 0, o]) for v in acc.V[n:]]
    ob = acc.obj(f'{name}_lod{lod}'); a = bake_ao(ob, 0.2, 36 if lod == 0 else 24); v = np.round(verts(ob), 4); _, inv = np.unique(v, axis=0, return_inverse=True); inv = inv.ravel(); m = np.bincount(inv, a) / np.bincount(inv); c = get_attr(ob, 'Col'); c[:, 3] = np.clip(0.18 + 0.86 * m[inv], 0.35, 1); put_attr(ob, 'Col', c)
    v = verts(ob); print(f'{name}_lod{lod}: {tris(ob)} triangles', acc.cnt, 'z %.3f..%.3f' % (v[:, 2].min(), v[:, 2].max()), 'y %.3f..%.3f' % (v[:, 1].min(), v[:, 1].max())); return ob

SPECIES = {}
def species(f): SPECIES[f.__name__] = f; return f
def sym(K): return K + [(1 - u, d, -y) for u, d, y in K[::-1] if u < 0.4999]

# ================================================================ the species (shapes measured from real photographs with ruler: pixel coordinates)
C3 = (0, .26, .63)  # spines: ray, membrane before it, membrane after it (notched)
def lobes(k=.06): return lambda u: k * (2 * u - 1) ** 3
def fork(tip, half, mid, w=.34, m=0.0, up=1.0):
    """trailing edge of a forked tail: tip = d of the lobe tips, half = half the span, mid = d at the bottom of the fork"""
    q = tip - mid; K = [(0, tip, half), (.09, mid + q * .70, half * .755), (.27, mid + q * .26, half * w), (.5, mid, m), (.73, mid + q * .26, -half * w), (.91, mid + q * .70, -half * .755), (1, tip, -half)]; return [(u, d, y * (up if y > 0 else 1)) for u, d, y in K]

@species
def anthias(lod):
    R = ruler((424, 220), (55, 186), .90)
    body = Body(0.0, R((419, 209), (411, 195), (396, 176), (371, 155), (341, 137), (308, 127), (270, 124), (235, 131), (200, 147), (172, 163), (152, 172), (138, 175)), R((418, 230), (408, 239), (392, 248), (365, 256), (330, 259), (280, 254), (235, 243), (195, 227), (165, 215), (140, 209)),
                [(.010, .017), (.05, .036), (.12, .052), (.22, .063), (.33, .063), (.46, .053), (.58, .035), (.68, .018), (.74, .010), (.78, .003)], 0.50, 1.12, 1.05, lam=.25)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#ffcf7c'), (-.55, '#ffb23a'), (-.05, '#ff9616'), (.5, '#fc7f0e'), (1, '#ee680a')]); put(c, smooth(.20, .02, d), '#ffa030', .5); put(c, smooth(.55, .78, d), '#ffb024', .6)
        put(c, R == 'vio', '#9238f0'); put(c, R == 'core', '#ff5a1e'); return c
    def pats(l):
        K = R((372, 225), (350, 231), (330, 235), (311, 238)); return [] if l else [stripe('vio', K, .0100, .03, taper=(.45, .7)), stripe('core', K, .0038, .03, taper=(.5, 1))]
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#fc8a18'), (.35, '#ffac26'), (1, '#ffd44a')])
    def dors(u, r, k, d, y, R, mk): c = fin(u, r, k, d, y, R, mk); return put(c, smooth(.75, 1, r), '#ffe27a', .6)
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffa01e'), (.5, '#ffb62c'), (1, '#ffd850')]); return put(c, smooth(.72, 1, np.abs(2 * u - 1)), '#ff8f3a', .65)
    def pel(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffa030'), (.6, '#ffc654'), (1, '#ffe0a0')]); return put(c, smooth(.30, 0, u), '#a86cf4', .75)
    fins = [dict(name='dorsal', root=('top', .275, .735, .010), rel=[(0, .010, .030), (.08, .026, .062), (.17, .032, .068), (.42, .038, .056), (.68, .052, .062), (.86, .076, .058), (1, .078, .028)], n=11, u1=(0, .12, .5, 1), cells=C3, notch=lambda u: .20 * (1 - u) ** 1.3, paint=dors, bend=-.03, wave=(.006, 1.4, 0)),
            dict(name='anal', root=('bot', .51, .715, .010), rel=[(0, .018, .030), (.2, .045, .074), (.5, .074, .086), (.8, .088, .064), (1, .074, .022)], n=6, n1=2, paint=fin, bend=.03, wave=(.005, 1.0, .2)),
            dict(name='tail', root=[(0, .742, .046), (1, .742, -.034)], tip=fork(1.0, .185, .855, .32), n=11, u1=(0, .14, .5, .86, 1), rows=(0, .42, .76, 1), paint=tail, bend=lobes(.085), wave=(.005, 1.0, .1)),
            dict(name='pelvic', frame=(.265, -.100, 12, 26, 14, .08), root=[(0, 0, .012), (1, 0, -.012)], tip=[(0, .205, -.004), (.25, .165, -.028), (.6, .110, -.046), (1, .045, -.036)], n=4, n1=1, rows=(0, .5, 1), paint=pel, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.275, -.052, 30, 10, 20, .10), root=[(0, 0, .018), (1, 0, -.020)], tip=[(0, .165, .040), (.2, .205, .024), (.45, .212, -.010), (.75, .165, -.048), (1, .095, -.052)], n=6, n1=1, rows=(0, .5, 1), paint=fin, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.113, .022, .034), iris=dict(rim='#ffb040', out='#4a25e0', mid='#6a3cff', shade=.35, **{'in': '#b48cff'}), pupil=.58, mouth=[(0, -.002), (.022, -.009), (.046, -.022)], gill=R((338, 184), (321, 200), (314, 218), (320, 238), (344, 254)), silver=.25)

@species
def fusilier(lod):
    st = 0.035 if lod == 0 else 0.2; R = ruler((1044, 378), (141, 544), .82, 0, .95); yb = R((770, 262), (738, 282), (640, 330), (540, 385), (450, 440), (385, 488), (335, 520), (296, 545), (270, 580))
    body = Body(0.0, R((1034, 358), (1000, 336), (965, 319), (925, 303), (880, 292), (810, 285), (740, 285), (660, 294), (580, 314), (500, 344), (430, 379), (370, 416), (322, 448), (285, 469), (255, 481)), R((1036, 392), (1010, 420), (980, 448), (940, 477), (900, 500), (830, 535), (760, 558), (690, 573), (610, 582), (520, 585), (450, 577), (390, 562), (335, 548), (290, 545), (262, 547)),
                [(.010, .014), (.05, .031), (.12, .049), (.22, .062), (.34, .066), (.48, .057), (.62, .037), (.74, .016), (.80, .008), (.825, .003)], 0.52, 1.0, 1.0, lam=.5)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#f4f8ff'), (-.68, '#e2efff'), (-.40, '#a6d2ff'), (-.12, '#3f9dff'), (.35, '#1a78f4'), (1, '#0f59dc')]); put(c, smooth(.17, .03, d) * smooth(.7, -.3, v), '#d6ecff', .7); put(c, smooth(.40, .82, d) * smooth(-.95, -.4, v), '#2a86ff', .35)
        put(c, R == 'yel', '#ffdd10'); put(c, R == 'yel2', '#8fcf4a'); put(c, R == 'spot', '#050608'); return c
    def pats(l):
        L = resample(curve(yb, 200), st); e = [(1.2, -.12), (1.2, .4), (yb[0][0], .4)]; P = [Pat('yel', np.concatenate([L, e]), [L])]
        if l == 0: L2 = L + np.array([-.004, -.0095]); P = [Pat('yel2', np.concatenate([L2, e]), [L2])] + P + [blob('spot', [(.262, -.016), (.270, -.006), (.282, -.014), (.272, -.026)], .012)]
        return P
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#ffd90f'), (1, '#ffe95a')])
    def anal(u, r, k, d, y, R, mk): return grad(r, [(0, '#dcebff'), (1, '#f4f2ff')])
    def pec(u, r, k, d, y, R, mk): return grad(r, [(0, '#a8ccff'), (.4, '#dfe6ff'), (1, '#ffeaf4')])
    fins = [dict(name='dorsal', root=('top', .29, .755, .008), rel=[(0, .012, .022), (.12, .034, .046), (.35, .044, .038), (.7, .048, .030), (.92, .050, .026), (1, .040, .012)], n=10, u1=(0, .12, 1), cells=C3, notch=lambda u: .22 * (1 - u), paint=fin, bend=-.03, wave=(.004, 1.3, 0)),
            dict(name='anal', root=('bot', .56, .755, .008), rel=[(0, .016, .024), (.2, .040, .036), (.6, .050, .024), (1, .036, .010)], n=5, n1=2, paint=anal, bend=.03, wave=(.004, 1, .2)),
            dict(name='tail', root=[(0, .795, .036), (1, .795, -.022)], tip=[(u, d, y + .006) for u, d, y in fork(1.0, .176, .876, .36)], n=11, u1=(0, .14, .5, .86, 1), rows=(0, .42, .76, 1), paint=fin, bend=lobes(.05), wave=(.004, 1, .1)),
            dict(name='pelvic', frame=(.300, -.106, 10, 24, 10, .08), root=[(0, 0, .010), (1, 0, -.010)], tip=[(0, .120, .002), (.35, .100, -.018), (.7, .070, -.030), (1, .032, -.024)], n=3, n1=1, rows=(0, 1), paint=anal, wave=(.003, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.262, -.030, 22, 6, 16, .08), root=[(0, 0, .013), (1, 0, -.014)], tip=[(0, .225, -.004), (.25, .185, -.020), (.6, .115, -.036), (1, .052, -.032)], n=5, n1=1, rows=(0, .5, 1), paint=pec, bend=lambda u: .05 * (1 - u), wave=(.003, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.103, .018, .029), iris=dict(rim='#12346e', out='#7fa9d4', mid='#d3e4f2', shade=.5, **{'in': '#fdfbe8'}), pupil=.64, mouth=[(0, -.001), (.024, -.007), (.050, -.021)], gill=R((845, 352), (826, 384), (820, 415), (826, 447), (848, 478), (884, 497)), silver=lambda d, y, v, R: np.where(np.isin(R, ['yel', 'yel2']), .35, .45 + .4 * smooth(.5, -.4, v)), rough=.28, orbit=.08)

@species
def clown(lod):
    st = 0.036 if lod == 0 else 0.25
    top = [(.006, .034), (.022, .066), (.055, .100), (.11, .136), (.19, .166), (.29, .182), (.39, .180), (.50, .160), (.61, .124), (.70, .092), (.77, .078), (.81, .076)]; bot = [(.006, -.026), (.025, -.054), (.065, -.086), (.12, -.114), (.20, -.142), (.30, -.160), (.40, -.162), (.51, -.147), (.61, -.114), (.70, -.083), (.77, -.070), (.81, -.068)]
    body = Body(0.004, top, bot, [(.008, .030), (.03, .053), (.08, .074), (.16, .090), (.27, .096), (.38, .088), (.50, .070), (.63, .045), (.73, .024), (.79, .010), (.815, .003)], 0.52, 0.98, 0.98)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#ff9d3c'), (-.5, '#ff7f18'), (.1, '#fc660c'), (.7, '#ee5506'), (1, '#d94a04')]); put(c, smooth(.14, 0, d), '#ff8a26', .55); put(c, np.isin(R, ['w1', 'w2', 'w3']), '#f6f8f8'); put(c, np.isin(R, ['k1', 'k2', 'k3']), '#080708'); return c
    B = [([(-.30, .150), (-.10, .160), (.02, .166), (.11, .170), (.19, .160), (.30, .140)], [(-.30, .200), (-.12, .232), (.01, .258), (.10, .258), (.17, .238), (.30, .205)], 'body'),
         ([(-.32, .470), (-.17, .450), (-.08, .412), (-.010, .366), (.06, .390), (.15, .424), (.32, .452)], [(-.32, .520), (-.17, .520), (0, .516), (.10, .520), (.18, .532), (.32, .552)], 'all'),
         ([(-.16, .716), (0, .706), (.16, .720)], [(-.16, .772), (0, .784), (.16, .774)], 'body')]
    def pats(l):
        P = []
        for i, (a, b, on) in enumerate(B, 1):
            if l == 0: P.append(band(f'k{i}', a, b, st, .0080, on))
            P.append(band(f'w{i}', a, b, st, .004 if l else 0, on))
        return P
    def fin(u, r, k, d, y, R, mk): c = grad(r, [(0, '#f2620a'), (.5, '#ff7d18'), (1, '#ff9430')]); put(c, R == 'w2', '#f2f5f6'); put(c, R == 'k2', '#080708'); return put(c, mk if lod == 0 else (r > .9) & (R != 'w2'), '#070607', 1 if lod == 0 else .45)
    fins = [dict(name='dorsal', pats=True, root=('top', .245, .735, .012), rel=[(0, .016, .040), (.12, .040, .080), (.26, .048, .076), (.40, .046, .052), (.52, .040, .048), (.66, .050, .086), (.82, .072, .098), (.94, .086, .068), (1, .066, .024)], n=10, u1=(0, .14, .45, .72, 1), margin=.88, rows=(0, .5, 1), notch=0, paint=fin, bend=-.03, wave=(.006, 1.4, 0)),
            dict(name='anal', root=('bot', .54, .735, .012), rel=[(0, .016, .040), (.3, .050, .086), (.65, .082, .090), (.88, .090, .062), (1, .062, .022)], n=6, n1=2, margin=.86, rows=(0, .5, 1), paint=fin, bend=.03, wave=(.005, 1, .2)),
            dict(name='tail', root=[(0, .782, .070), (1, .782, -.062)], tip=[(0, .915, .128), (.14, .965, .114), (.32, .992, .070), (.5, 1.0, .003), (.68, .992, -.064), (.86, .965, -.108), (1, .915, -.120)], n=9, u1=(0, .3, .7, 1), margin=.86, rows=(0, .45, 1), paint=fin, bend=lambda u: .05 * (2 * u - 1), wave=(.005, 1, .1)),
            dict(name='pelvic', frame=(.290, -.150, 16, 34, 14, .10), root=[(0, 0, .016), (1, 0, -.016)], tip=[(0, .125, .024), (.25, .162, .002), (.55, .152, -.034), (.8, .110, -.054), (1, .060, -.046)], n=4, n1=1, margin=.80, rows=(0, .45, 1), paint=fin, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.285, -.034, 34, 6, 24, .12), root=[(0, 0, .026), (1, 0, -.028)], tip=[(0, .110, .074), (.18, .160, .068), (.42, .192, .026), (.66, .184, -.026), (.85, .140, -.066), (1, .085, -.068)], n=6, u1=(0, .5, 1), margin=.87, rows=(0, .5, 1), paint=fin, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.090, .050, .027), iris=dict(rim='#1a0c06', out='#e8570a', mid='#ff8a2a', **{'in': '#ffb060'}), pupil=.64, mouth=[(0, -.010), (.024, -.020), (.056, -.024)], gill=[(.146, .055), (.156, .030), (.158, -.005), (.150, -.045), (.130, -.085), (.105, -.106)], gillh=.0022, gillw=.0022, silver=.22, mouthh=.0035, mouthw=.0024, mesh={0: (23, .048, 5), 1: (7, .3, 1)})

@species
def jack(lod):
    R = ruler((158, 252), (440, 238), 1.0, -.036)
    body = Body(-.036, R((160, 246), (165, 237), (175, 223), (190, 208), (210, 197), (232, 191), (260, 190), (288, 194), (320, 203), (350, 214), (372, 223), (386, 228), (396, 229.5)), R((160, 257), (167, 262), (182, 267), (205, 270), (232, 270), (262, 266), (290, 259), (320, 251), (350, 243), (372, 238), (386, 236), (396, 236)),
                [(.010, .016), (.05, .036), (.12, .054), (.22, .067), (.34, .069), (.47, .056), (.60, .036), (.70, .020), (.78, .012), (.83, .008), (.848, .003)], 0.50, 1.12, 1.15, lam=.35)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#f6f8f8'), (-.5, '#e4ebee'), (0, '#cbd7dc'), (.38, '#a9bcc4'), (.70, '#64868f'), (1, '#325560')]); put(c, smooth(.16, .02, d) * smooth(-.2, .8, v), '#5d777f', .5); put(c, smooth(.70, .84, d), '#6f7f80', .45)
        put(c, R == 'spot', '#0a0c0e'); put(c, R == 'scute', '#46565d'); return c
    def pats(l):
        P = [stripe('scute', R((292, 224.5), (315, 226.5), (340, 228.5), (365, 230.8), (396, 232.8)), .0050 if l == 0 else .007, .026 if l == 0 else .18, taper=(1, .2))]
        if l == 0: P += [blob('spot', [(.224, .052), (.234, .060), (.245, .052), (.236, .043)], .012)]
        return P
    def fin(u, r, k, d, y, R, mk): c = grad(r, [(0, '#5d757c'), (1, '#3b4b52')]); return put(c, smooth(.30, .1, u) * smooth(.80, .95, r), '#f4f6f4')
    def anal(u, r, k, d, y, R, mk): return grad(r, [(0, '#c4d0d2'), (.6, '#a3b4b6'), (1, '#929f95')])
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#7d8d84'), (.5, '#5f6f64'), (1, '#33403f')]); return put(c, smooth(.55, 1, np.abs(2 * u - 1)), '#22292c', .6)
    def pec(u, r, k, d, y, R, mk): return grad(r, [(0, '#aebcc0'), (1, '#e3e9e4')])
    fins = [dict(name='dorsal1', root=('top', .325, .455, .008), rel=[(0, .014, .022), (.2, .036, .048), (.55, .040, .036), (1, .024, .008)], n=5, n1=1, cells=C3, notch=.20, paint=fin, bend=-.03, wave=(.003, 1, 0)),
            dict(name='dorsal2', root=('top', .465, .81, .008), rel=[(0, .112, .066), (.10, .078, .040), (.22, .056, .030), (.45, .040, .022), (.75, .030, .014), (1, .018, .006)], n=9, u1=(0, .2, .5, 1), paint=fin, bend=lambda u: -.07 * (1 - u), wave=(.003, 1, .1)),
            dict(name='anal', root=('bot', .505, .81, .008), rel=[(0, .108, .068), (.10, .076, .040), (.22, .054, .028), (.45, .038, .020), (.75, .028, .012), (1, .018, .006)], n=9, u1=(0, .2, .5, 1), paint=anal, bend=lambda u: .07 * (1 - u), wave=(.003, 1, .3)),
            dict(name='tail', root=[(0, .828, .002), (1, .828, -.021)], tip=[(u, d, y - .008) for u, d, y in fork(1.0, .192, .880, .30)], n=10, u1=(0, .15, .5, .85, 1), rows=(0, .42, .76, 1), paint=tail, bend=lobes(.11), wave=(.004, 1, .1)),
            dict(name='pelvic', frame=(.265, -.116, 9, 18, 8, .06), root=[(0, 0, .010), (1, 0, -.010)], tip=[(0, .105, .002), (.4, .086, -.018), (1, .030, -.020)], n=3, n1=1, rows=(0, 1), paint=anal, wave=(.003, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.276, -.022, 15, 4, 12, .05), root=[(0, 0, .015), (1, 0, -.016)], tip=[(0, .275, -.030), (.18, .225, -.028), (.45, .155, -.032), (.75, .095, -.034), (1, .050, -.030)], n=5, u1=(0, .4, 1), rows=(0, .4, .75, 1), paint=pec, bend=lambda u: .09 * (1 - u), wave=(.003, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.108, -.002, .031), iris=dict(rim='#2a3438', out='#8f9a98', mid='#dfe3d8', shade=.45, **{'in': '#f7e9b8'}), pupil=.62, mouth=[(0, -.036), (.036, -.048), (.082, -.063)], gill=R((224, 218), (233, 228), (236, 240), (229, 254), (208, 267)), silver=lambda d, y, v, R: np.where(R == 'scute', .3, np.where(R == 'spot', 0, .35 + .6 * smooth(.95, .3, v))), rough=.25, gillh=.0036, neye=13, bump=lambda P: .0045 * np.exp(-((P[:, 1] - np.interp(P[:, 0], [.50, .84], [.036, -.010])) / .0065) ** 2) * smooth(.50, .62, P[:, 0]))

@species
def bluetang(lod):
    st = 0.030 if lod == 0 else 0.13; R = ruler((545, 290), (13, 165), .95, -.02)
    body = Body(-.022, R((543, 277), (538, 260), (530, 243), (518, 220), (503, 196), (486, 174), (466, 155), (441, 139), (400, 124), (350, 116), (290, 113), (230, 119), (185, 132), (152, 149), (130, 159), (116, 163)), R((539, 299), (520, 316), (490, 332), (450, 344), (400, 350), (360, 347), (320, 337), (280, 317), (240, 291), (200, 260), (165, 230), (140, 208), (126, 198), (114, 195)),
                [(.010, .015), (.05, .033), (.12, .052), (.24, .066), (.38, .066), (.54, .050), (.68, .028), (.77, .013), (.80, .009), (.812, .003)], 0.50, 1.35, 1.35, lam=.35)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#3a78ff'), (-.4, '#2560fb'), (.3, '#1a4cf2'), (1, '#143ee0')]); put(c, smooth(.16, .02, d), '#3f74f0', .4); put(c, R == 'blk', '#05060a'); put(c, R == 'oval', '#1f55f8'); put(c, R == 'yel', '#ffd812'); return c
    blk = [(497, 214), (492, 198), (478, 184), (468, 168), (448, 154), (420, 145), (380, 133), (330, 125), (280, 123), (230, 128), (190, 139), (155, 150), (120, 146), (60, 130), (60, 230), (118, 205), (150, 205), (180, 209), (225, 217), (270, 226), (315, 231), (352, 229), (380, 219), (398, 204), (406, 188), (405, 176), (418, 171), (434, 174), (450, 186), (460, 200), (468, 216), (476, 229), (490, 231)]
    oval = [(258, 186), (270, 172), (302, 163), (350, 161), (386, 165), (397, 176), (391, 192), (366, 206), (330, 211), (290, 208), (266, 199)]
    def pats(l):
        W = poly('yel', R(*([(167, 187), (158, 179), (140, 168), (115, 157), (70, 142), (15, 126), (-60, 110), (-60, 215), (14, 206), (70, 200), (115, 196), (145, 194), (160, 192)] if l == 0 else [(165, 187), (80, 143), (-60, 105), (-60, 215), (80, 200)])))
        if l: return [poly('blk', R((497, 205), (450, 152), (350, 125), (230, 126), (120, 146), (60, 130), (60, 230), (150, 205), (310, 231), (395, 205), (404, 172), (440, 178), (480, 230)), 'body'), poly('oval', R((262, 186), (330, 160), (394, 172), (340, 211)), 'body'), W]
        P = np.array(blk, float); k = 9; A, B = P[:k + 5], P[k + 5:]; C = np.concatenate([curve(P[:12], 160), P[12:15], curve(P[15:], 200)]); C = resample(np.concatenate([C, C[:1]]), 11.5, True); return [poly('blk', R(*C), 'body'), poly('oval', R(*resample(curve(np.array(oval + oval[:4], float), 300)[20:-52], 12, False)[:-1]), 'body'), W]
    def fin(u, r, k, d, y, R, mk): c = grad(r, [(0, '#1c50f4'), (1, '#3f78ff')]); return put(c, mk, '#05060a')
    def tail(u, r, k, d, y, R, mk): c = np.tile(H('#06070b'), (len(u), 1)); return put(c, R == 'yel', '#ffdd1a')
    def pec(u, r, k, d, y, R, mk): c = grad(r, [(0, '#1c4ce8'), (.45, '#2a62f8'), (.62, '#ffd414'), (1, '#ffe040')]); return put(c, (u < .12) & (r > .3), '#05060a')
    fins = [dict(name='dorsal', root=('top', .205, .775, .008), rel=[(0, .016, .016), (.08, .028, .034), (.4, .030, .040), (.8, .036, .044), (.94, .040, .040), (1, .030, .014)], n=14, n1=3, margin=.84, rows=(0, 1), th=(.0055, .0006), paint=fin, bend=-.03, wave=(.004, 1.6, 0)),
            dict(name='anal', root=('bot', .43, .775, .008), rel=[(0, .014, .014), (.12, .028, .032), (.5, .032, .038), (.9, .038, .036), (1, .028, .012)], n=9, n1=2, margin=.84, rows=(0, 1), th=(.0055, .0006), paint=fin, bend=.03, wave=(.004, 1.2, .2)),
            dict(name='tail', pats=True, root=[(0, .795, .026), (1, .795, -.030)], tip=[(0, 1.0, .126), (.12, .985, .098), (.3, .972, .055), (.5, .968, .002), (.7, .972, -.052), (.88, .985, -.096), (1, 1.0, -.124)], n=9, u1=(0, .5, 1), rows=(0, .5, 1), paint=tail, bend=lambda u: .05 * (2 * u - 1), wave=(.005, 1, .1)),
            dict(name='pelvic', frame=(.250, -.170, 8, 20, 8, .06), root=[(0, 0, .009), (1, 0, -.009)], tip=[(0, .110, .000), (.4, .092, -.014), (1, .030, -.016)], n=3, n1=1, rows=(0, 1), paint=fin, wave=(.003, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.225, -.022, 30, 10, 20, .10), root=[(0, 0, .017), (1, 0, -.018)], tip=[(0, .165, .030), (.2, .178, .010), (.5, .165, -.024), (.8, .115, -.046), (1, .070, -.042)], n=6, u1=(0, .5, 1), rows=(0, .62, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.138, .080, .027), iris=dict(rim='#8a7a20', out='#0c0e10', mid='#14161a', far='#050506', lid='#05060a', **{'in': '#4a4418'}), pupil=.62, mouth=[(0, -.022), (.018, -.028), (.034, -.036)], mouthw=.0026, gill=[(.236, .060), (.226, .020), (.206, -.018), (.176, -.050), (.146, -.068)], keel=.40, gillh=.0025, gillw=.0022, silver=.2, grain=.03, mesh={0: (26, .04, 6), 1: (7, .3, 1)})

@species
def butterfly(lod):
    st = 0.034 if lod == 0 else 0.2; R = ruler((1000, 270), (245, 625), 1.25)
    body = Body(0.0, [(.008, .026), (.035, .052), (.07, .078), (.105, .112), (.145, .165), (.20, .228), (.28, .280), (.38, .304), (.49, .300), (.60, .268), (.70, .213), (.78, .148), (.835, .088), (.87, .056)], [(.008, -.018), (.04, -.040), (.09, -.074), (.145, -.120), (.21, -.172), (.30, -.218), (.41, -.240), (.52, -.238), (.63, -.212), (.72, -.166), (.79, -.110), (.84, -.068), (.87, -.052)],
                [(.008, .012), (.04, .022), (.09, .036), (.16, .054), (.27, .069), (.40, .071), (.55, .058), (.70, .036), (.80, .017), (.85, .008), (.87, .003)], 0.48, 1.55, 1.55, lam=.12)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#ffe22a'), (-.3, '#ffd60c'), (.35, '#ffc606'), (1, '#f0a004')]); put(c, smooth(.05, .32, v) * smooth(.36, .50, d) * smooth(.84, .66, d), '#b8660a', .55); put(c, smooth(.10, .02, d), '#ffcf30', .6)
        put(c, R == 'ln', '#a03c08'); put(c, np.isin(R, ['k', 'k2', 'sp']), '#0b0908'); put(c, R == 'w', '#f8fafa'); put(c, R == 'rim', '#fff04a'); return c
    eF = [(.055, .16), (.078, .100), (.092, .050), (.098, .000), (.110, -.050), (.140, -.100), (.150, -.125)]; eR = [(.120, .20), (.138, .130), (.160, .065), (.172, .005), (.174, -.050), (.160, -.100), (.150, -.125)]; wR = [(.150, .24), (.172, .165), (.204, .090), (.226, .030), (.230, -.030), (.206, -.075), (.170, -.120)]
    wd = [(.236, .030), (.300, .095), (.352, .175), (.392, .262), (.430, .345), (.505, .345), (.480, .250), (.440, .150), (.392, .055), (.335, -.020), (.270, -.062), (.236, -.040)]
    def pats(l):
        P = []
        if l == 0:
            for i in range(7): a = np.array([.315 + .066 * i, -.232 + .018 * i]); ln = (1.30, 1.42, 1.44, 1.32, 1.08, .80, .52)[i]; P.append(stripe('ln', [tuple(a), tuple(a + np.array([.105, .10]) * ln), tuple(a + np.array([.20, .225]) * ln)], .0036, .055, on='body', taper=(1, 1)))
            P.append(blob('rim', [(x + (.012 if x > .33 else -.004), y - .010) for x, y in wd], .045, 'body'))
        P.append(blob('k2', wd, st if l == 0 else .16)); P += [zone('k', eF, eR, st, 0, 'body'), zone('w', eR, wR, st, 0, 'body')]
        sp = [(.800, .004), (.822, .046), (.858, .050), (.880, .010), (.868, -.036), (.828, -.040)]; P.append(blob('sp', sp, .028, 'body') if l == 0 else poly('sp', [(.80, 0), (.84, .08), (.90, 0), (.84, -.08)], 'body')); return P
    def fin(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffcc08'), (1, '#ffe432')]); put(c, R == 'k2', '#0b0908'); return put(c, mk, '#1a0f08')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffd010'), (.55, '#ffdc24'), (.58, '#ffdc24'), (.66, '#7a2c0a'), (.74, '#7a2c0a')] if lod == 0 else [(0, '#ffd010'), (1, '#ffe45a')]); return put(c, mk, '#e8f0f2')
    pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#ffd010'), (.5, '#ffe45a'), (1, '#fff6c0')])
    fins = [dict(name='dorsal', pats=True, root=('top', .205, .845, .012), tip=[(0, .222, .262), (.10, .275, .318), (.25, .375, .352), (.42, .490, .356), (.60, .620, .334), (.76, .745, .300), (.87, .850, .252), (.95, .912, .182), (1, .905, .110)], n=12, u1=(0, .25, .6, .85, 1), margin=.90, rows=(0, 1), paint=fin, trans=(.10, .75), th=(.0075, .0006), bend=-.02, wave=(.005, 1.5, 0), dark=.86),
            dict(name='anal', root=('bot', .46, .845, .012), tip=[(0, .490, -.262), (.2, .585, -.284), (.45, .700, -.284), (.68, .815, -.246), (.87, .895, -.176), (1, .895, -.100)], n=8, n1=3, margin=.90, rows=(0, 1), paint=fin, trans=(.10, .75), th=(.0075, .0006), bend=.02, wave=(.005, 1.2, .2), dark=.86),
            dict(name='tail', root=[(0, .848, .056), (1, .848, -.052)], tip=[(0, .955, .100), (.25, .988, .062), (.5, 1.0, .002), (.75, .988, -.058), (1, .955, -.096)], n=7, u1=(0, .5, 1), rows=(0, .58, .68, 1), margin=.76, paint=tail, bend=lambda u: .04 * (2 * u - 1), wave=(.005, 1, .1)),
            dict(name='pelvic', frame=(.300, -.218, 10, 34, 10, .08), root=[(0, 0, .012), (1, 0, -.012)], tip=[(0, .135, .004), (.35, .125, -.020), (.7, .085, -.034), (1, .040, -.028)], n=4, n1=1, rows=(0, 1), paint=fin, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.300, -.080, 30, 4, 22, .10), root=[(0, 0, .018), (1, 0, -.020)], tip=[(0, .135, .044), (.25, .158, .022), (.5, .150, -.012), (.8, .110, -.042), (1, .065, -.044)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.134, .034, .026), iris=dict(rim='#1a1410', out='#15100c', mid='#2a1c10', far='#050506', lid='#0b0908', **{'in': '#6a4a18'}), pupil=.64, mouth=[(0, 0), (.014, -.005), (.028, -.012)], mouthw=.0026, mouthh=.004, gill=[(.232, .070), (.246, .020), (.244, -.040), (.222, -.092), (.185, -.128)], keel=.40, gillh=.003, gillw=.0026, silver=.22, mesh={0: (24, .05, 6), 1: (7, .3, 1)})

@species
def idol(lod):
    st = 0.036 if lod == 0 else 0.34; R = ruler((1073, 556), (405, 467), .98)
    body = Body(0.0, R((1064, 543), (1035, 531), (1004, 522), (986, 508), (977, 488), (972, 465), (964, 437), (948, 405), (924, 376), (893, 351), (860, 334), (820, 326), (770, 330), (720, 345), (670, 368), (625, 394), (590, 418), (562, 436), (540, 443), (528, 445)), R((1064, 571), (1035, 578), (1004, 579), (970, 578), (945, 587), (925, 606), (895, 632), (855, 650), (810, 657), (760, 652), (710, 640), (660, 620), (615, 590), (582, 556), (558, 522), (540, 503), (528, 499)),
                [(.008, .010), (.05, .018), (.10, .022), (.14, .029), (.19, .043), (.27, .058), (.38, .066), (.52, .058), (.66, .038), (.76, .016), (.80, .008), (.82, .003)], 0.50, 1.6, 1.6, lam=.05)
    k1F = R((930, 290), (952, 365), (966, 415), (973, 448), (968, 474), (952, 492), (945, 520), (942, 560), (930, 605), (905, 660)); k1R = R((835, 285), (856, 320), (866, 355), (863, 400), (850, 450), (830, 505), (800, 570), (770, 625), (730, 675)); yF = R((805, 270), (832, 310), (840, 352), (830, 420), (805, 490), (780, 560), (750, 620), (690, 680))
    k2F = R((735, 250), (752, 290), (755, 325), (745, 365), (720, 420), (690, 480), (655, 540), (625, 595), (590, 670)); k2R = R((672, 235), (700, 275), (707, 308), (692, 345), (655, 387), (615, 430), (580, 490), (550, 560), (518, 612), (470, 665)); yFa = np.array(curve(yF, 60)); yG = [(d + .058, y) for d, y in yF]
    def paint(d, y, v, R):
        c = np.tile(H('#f4f5ee'), (len(d), 1)); t = np.clip(segdist(np.stack([d, y], -1), yFa[:-1], yFa[1:])[0] / .050, 0, 1); m = R == 'yel'; c[m] = mix(H('#fbf6c4'), H('#ffe11c'), t[m][:, None]); put(c, R == 'y2', '#ffd812')
        put(c, np.isin(R, ['k1', 'k2', 'sadk', 'jaw']), '#0a090b'); put(c, R == 'sad', '#ff9a14'); return c
    def pats(l):
        w = np.array([.012, 0]); P = [zone('y2', [tuple(np.array(p) + w) for p in k2R], R((560, 200), (520, 330), (500, 440), (490, 520), (440, 650)), st)]; q = zone('yel', yF, k2F, st); q.lines += [zone('', yG, k2F, st).lines[0]] if l == 0 else []; P += [q, zone('k1', k1F, k1R, st, 0, 'body'), zone('k2', k2F, k2R, st)]
        if l == 0: P += [poly('sadk', R((983, 498), (1003, 512), (1030, 522), (1090, 536), (1090, 551), (1050, 546), (1027, 552), (1006, 569), (985, 582), (975, 572), (971, 545), (974, 518)), 'body'), poly('sad', R((985, 516), (1000, 523), (1019, 540), (1003, 560), (986, 571), (980, 546)), 'body'), poly('jaw', R((1090, 572), (1050, 571), (1036, 577), (1050, 586), (1090, 586)), 'body')]
        else: P += [poly('sad', R((985, 500), (1035, 530), (990, 575)), 'body')]
        return P
    def fin(u, r, k, d, y, R, mk): c = paint(d, y, 0 * d, R); return put(c, mk & (u > .5) & (R != 'k2'), '#15130f')
    def anal(u, r, k, d, y, R, mk): return paint(d, y, 0 * d, R)
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffe020'), (.10, '#f6f4e0'), (.18, '#f0f4f4'), (.22, '#0b0a0d'), (1, '#0b0a0d')] if lod == 0 else [(0, '#0b0a0d'), (1, '#0b0a0d')]); return put(c, mk, '#dfeaf2')
    pel = lambda u, r, k, d, y, R, mk: put(np.tile(H('#0c0b0e'), (len(u), 1)), u < .02, '#c8d4dc'); pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#1a181a'), (.5, '#6a6a70'), (1, '#b8bcc4')])
    fins = [dict(name='dorsal', pats=True, root=('top', .285, .795, .012), tip=R1([(0, 868, 322), (.10, 830, 299), (.22, 775, 279), (.33, 712, 263), (.40, 650, 254), (.45, 660, 274), (.52, 697, 297), (.62, 690, 328), (.74, 655, 358), (.86, 612, 390), (1, 556, 434)], R), n=11, u1=(0, .40, .55, 1), margin=.90, rows=(0, .5, 1), paint=fin, trans=(.10, .75), th=(.0075, .0006), wave=(.004, 1.2, 0), dark=.88, cor=.25),
            dict(name='anal', pats=True, root=('bot', .455, .795, .012), tip=R1([(0, 742, 659), (.18, 660, 655), (.32, 570, 654), (.44, 483, 649), (.54, 508, 625), (.68, 527, 603), (.82, 523, 565), (1, 527, 512)], R), n=8, u1=(0, .44, 1), rows=(0, .5, 1), paint=anal, trans=(.10, .7), th=(.0075, .0006), wave=(.004, 1, .2), dark=.88, cor=.25),
            dict(name='tail', root=[(0, .802, .062), (1, .802, -.022)], tip=[(0, 1.012, .128), (.12, .980, .100), (.3, .954, .055), (.5, .944, .002), (.7, .952, -.052), (.88, .970, -.096), (1, .996, -.124)], n=8, u1=(0, .5, 1), rows=(0, .22, .6, 1), margin=.88, paint=tail, bend=lambda u: .06 * (2 * u - 1), wave=(.005, 1, .1), dark=.88),
            dict(name='pelvic', frame=(.330, -.176, 5, 13, 5, .03), root=[(0, 0, -.018), (1, 0, .018)], tip=[(0, .245, -.030), (.3, .190, -.008), (.7, .110, .016), (1, .045, .022)], n=4, n1=1, rows=(0, 1), paint=pel, trans=(.1, .5), wave=(.003, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.270, -.040, 26, 8, 18, .08), root=[(0, 0, .016), (1, 0, -.017)], tip=[(0, .130, .022), (.3, .134, -.006), (.7, .100, -.034), (1, .052, -.036)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    def extra(acc, sp, l): ribbon(acc, R((705, 268), (650, 254), (592, 246), (540, 240), (480, 232), (420, 228), (350, 228), (270, 234), (195, 240), (118, 254)), lambda t: .0016 + .0115 * (1 - t) ** 1.6, '#f6f7f2', l)
    return dict(body=body, paint=paint, pats=pats, fins=fins, extra=extra, eye=(.226, .080, .021), iris=dict(rim='#c8d0d8', out='#171316', mid='#241c1c', far='#3a3436', lid='#0a090b', **{'in': '#5a4030'}), pupil=.62, mouth=[(0, 0), (.020, -.004), (.042, -.010)], mouthw=.0026, mouthh=.004, lip=.15, gill=R((905, 420), (893, 460), (888, 520), (900, 575), (920, 600)), keel=.40, gillh=.0028, gillw=.0024, silver=.18, grain=.02, mesh={0: (25, .055, 5), 1: (5, .5, 1)})

@species
def parrot(lod):
    R = ruler((968, 452), (227, 432), .98, 0, .905)
    body = Body(0.0, R((966, 438), (959, 418), (944, 387), (915, 356), (870, 331), (820, 315), (760, 306), (700, 303), (620, 306), (540, 317), (470, 335), (410, 355), (355, 372), (310, 381), (282, 384)), R((964, 468), (938, 498), (900, 520), (850, 535), (780, 547), (700, 554), (620, 556), (540, 549), (460, 532), (395, 509), (345, 490), (310, 481), (282, 479)),
                [(.006, .017), (.03, .041), (.08, .063), (.17, .083), (.30, .089), (.45, .081), (.60, .059), (.72, .035), (.80, .018), (.825, .010), (.835, .004)], 0.52, 1.0, 1.0, lam=.5)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#a5dcc4'), (-.55, '#4fc4a4'), (0, '#1fae92'), (.55, '#16957f'), (1, '#0f7c70')]); put(c, smooth(.66, .80, d), '#3fd6cf', .7)
        h = smooth(.27, .20, d); put(c, h, '#1a9c94', .6); put(c, h * np.exp(-(((d - .150) / .050) ** 2 + ((y + .020) / .026) ** 2)), '#ffb84a', .95); put(c, h * smooth(-.030, -.085, y) * smooth(.02, .06, d), '#ff9aa6', .75)
        put(c, R == 'sc', '#ff7f9e'); put(c, R == 'beak', '#e6fbf4'); put(c, np.isin(R, ['lip', 'l1', 'l2']), '#12cfe0'); return c
    def pats(l):
        if l: return [poly('beak', R((980, 428), (944, 445), (944, 470), (980, 492)), 'body')]
        P = []; b = body
        for i in range(10):
            d = .295 + .050 * i; T, B, _ = b.prof(d); n = 5 if d < .58 else 4 if d < .69 else 3; hs = 1.62 / n
            for j in range(n):
                v = -.80 + hs * (j + (.5 if i % 2 else .25)); y = (T + B) / 2 + (T - B) / 2 * np.sin(np.radians(80 * v)); h = (T - B) / 2 * hs * .56 * max(.55, np.cos(np.radians(70 * v)))
                P.append(poly('sc', [(d - .006, y + h), (d + .0070, y + h * .42), (d + .0070, y - h * .42), (d - .006, y - h), (d + .0022, y)], 'body'))
        P += [poly('lip', R((985, 420), (957, 424), (930, 446), (926, 462), (930, 478), (950, 498), (985, 505)), 'body'), poly('beak', R((990, 430), (962, 434), (941, 450), (939, 461), (943, 474), (960, 488), (990, 498)), 'body')]
        P += [stripe('l1', R((932, 450), (905, 440), (878, 428), (856, 414)), .0042, .035, on='body', taper=(0, .6)), stripe('l2', R((812, 398), (795, 388), (772, 384)), .0042, .03, on='body', taper=(0, 1))]; return P
    def dors(u, r, k, d, y, R, mk): c = grad(r, [(0, '#17a08c'), (.32, '#1fae9c'), (.45, '#ff8f8a'), (.66, '#ff9e86'), (.80, '#20b49c')]); return put(c, mk, '#1690ee')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#38cfc8'), (.45, '#1fa8c8'), (1, '#1a78d8')]); return put(c, smooth(.68, .80, np.abs(2 * u - 1)), '#ff8a98', .85 * 1)
    def pec(u, r, k, d, y, R, mk): c = grad(u, [(0, '#1590e8'), (.14, '#18b8d8'), (.35, '#58c890'), (.7, '#7fd6b0'), (1, '#38c4c8')]); return c
    fins = [dict(name='dorsal', root=('top', .270, .800, .010), rel=[(0, .014, .030), (.07, .024, .046), (.45, .032, .050), (.8, .044, .054), (.95, .060, .048), (1, .044, .018)], n=10, n1=3, margin=.82, rows=(0, .40, .66, 1), paint=dors, bend=-.03, wave=(.005, 1.5, 0), dark=.84),
            dict(name='anal', root=('bot', .53, .800, .010), rel=[(0, .014, .024), (.12, .026, .038), (.5, .036, .044), (.88, .052, .040), (1, .042, .014)], n=6, n1=2, margin=.80, rows=(0, .45, 1), paint=dors, bend=.03, wave=(.004, 1.2, .2), dark=.84),
            dict(name='tail', root=[(0, .805, .066), (1, .805, -.060)], tip=[(0, 1.0, .112), (.12, .984, .092), (.3, .972, .054), (.5, .968, .003), (.7, .972, -.048), (.88, .984, -.086), (1, 1.0, -.106)], n=8, u1=(0, .33, .67, 1), rows=(0, .5, 1), paint=tail, bend=lambda u: .04 * (2 * u - 1), wave=(.005, 1, .1), dark=.82),
            dict(name='pelvic', frame=(.300, -.138, 12, 26, 12, .08), root=[(0, 0, .012), (1, 0, -.012)], tip=[(0, .130, .002), (.35, .112, -.022), (.7, .078, -.036), (1, .036, -.028)], n=3, n1=1, rows=(0, 1), paint=dors, wave=(.003, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.272, -.048, 32, -4, 22, .10), root=[(0, 0, .020), (1, 0, -.022)], tip=[(0, .185, .028), (.2, .180, .002), (.5, .150, -.036), (.8, .105, -.054), (1, .064, -.048)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.150, .056, .021), iris=dict(rim='#12cfe0', out='#ff8a2a', mid='#ffb050', lid='#12cfe0', lidk=1.0, **{'in': '#ffd27a'}), pupil=.50, mouth=R((968, 456), (950, 460), (938, 463)), mouthh=.006, mouthw=.0032, lip=.4, gill=R((728, 392), (714, 420), (712, 448), (724, 482), (752, 518)), gillh=.0035, silver=.28, mesh={0: (24, .058, 4), 1: (8, .3, 2)})

@species
def banner(lod):
    st = 0.036 if lod == 0 else 0.30; R = ruler((962, 592), (360, 503), .86)
    body = Body(0.0, R((960, 582), (945, 568), (930, 552), (916, 530), (904, 503), (895, 475), (890, 440), (884, 402), (870, 354), (846, 306), (815, 270), (780, 251), (740, 245), (700, 252), (650, 282), (600, 317), (545, 360), (495, 414), (458, 460), (440, 477), (424, 484)), R((957, 602), (938, 622), (900, 641), (860, 663), (820, 681), (780, 691), (735, 693), (680, 690), (620, 679), (560, 659), (510, 630), (470, 597), (442, 562), (426, 540), (412, 530)),
                [(.008, .011), (.04, .022), (.09, .036), (.16, .052), (.27, .066), (.42, .070), (.58, .058), (.72, .037), (.83, .016), (.88, .008), (.905, .003)], 0.46, 1.55, 1.55, lam=.12)
    k1F = R((800, 190), (835, 265), (861, 330), (858, 385), (836, 450), (813, 520), (798, 572), (768, 620), (725, 740)); k1R = R((740, 180), (768, 230), (788, 280), (784, 330), (750, 400), (700, 480), (650, 550), (600, 620), (535, 730)); k2F = R((690, 180), (716, 235), (735, 278), (725, 322), (690, 380), (640, 430), (580, 500), (520, 560), (460, 610), (400, 642), (320, 690)); k2R = R((640, 190), (668, 240), (664, 275), (630, 315), (590, 347), (530, 400), (470, 470), (430, 522), (398, 568), (360, 635), (320, 690))
    def paint(d, y, v, R): c = grad(v, [(-1, '#eef0f0'), (0, '#f8f9f6'), (1, '#f2f2ee')]); put(c, np.isin(R, ['k1', 'k2', 'k3', 'sad']), '#0c0a0b'); return c
    def pats(l):
        P = [zone('k1', k1F, k1R, st, 0, 'body'), zone('k2', k2F, k2R, st)]
        if l == 0: P += [poly('sad', R((858, 512), (873, 493), (897, 478), (940, 500), (985, 560), (990, 592), (965, 594), (948, 583), (932, 571), (916, 549), (903, 524), (886, 508)), 'body')]
        return P
    def dors(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffd20c'), (1, '#ffe63a')]); return put(c, smooth(.16, .02, u), '#fbf6dc')
    def anal(u, r, k, d, y, R, mk): c = paint(d, y, 0 * d, R); return put(c, mk & (u < .62), '#0c0a0b')
    def tail(u, r, k, d, y, R, mk): return grad(r, [(0, '#fff2b0'), (.18, '#ffd814'), (1, '#ffe440')])
    pel = lambda u, r, k, d, y, R, mk: np.tile(H('#0d0b0d'), (len(u), 1)); pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#1a1406'), (.25, '#e8b80c'), (1, '#ffe34a')])
    fins = [dict(name='dorsal', root=('top', .475, .868, .012), tip=R1([(0, 708, 232), (.12, 662, 244), (.28, 605, 252), (.42, 552, 262), (.56, 508, 292), (.70, 474, 342), (.84, 450, 400), (.94, 443, 440), (1, 447, 464)], R), n=11, u1=(0, .28, .6, .85, 1), rows=(0, .5, 1), paint=dors, trans=(.30, .85), th=(.0075, .0006), wave=(.005, 1.3, 0)),
            dict(name='anal', pats=True, root=('bot', .560, .872, .012), tip=R1([(0, 598, 688), (.16, 540, 698), (.34, 462, 712), (.52, 385, 712), (.62, 342, 690), (.72, 350, 645), (.86, 385, 592), (1, 424, 544)], R), n=8, u1=(0, .3, .62, 1), margin=.88, rows=(0, .5, 1), paint=anal, trans=(.10, .7), th=(.0075, .0006), wave=(.004, 1, .2), dark=.90, cor=.25),
            dict(name='tail', root=[(0, .872, .058), (1, .872, -.024)], tip=[(0, .990, .134), (.2, .985, .080), (.5, .990, .004), (.8, 1.0, -.078), (1, 1.012, -.132)], n=8, u1=(0, .5, 1), rows=(0, .5, 1), paint=tail, bend=lambda u: .05 * (2 * u - 1), wave=(.005, 1, .1)),
            dict(name='pelvic', frame=(.345, -.176, 10, 38, 10, .06), root=[(0, 0, .024), (1, 0, -.024)], tip=[(0, .170, .036), (.25, .205, .004), (.55, .178, -.040), (.8, .110, -.058), (1, .050, -.044)], n=4, n1=1, rows=(0, .5, 1), paint=pel, trans=(.1, .55), wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.345, .020, 28, -22, 22, .10), root=[(0, 0, .020), (1, 0, -.022)], tip=[(0, .170, .036), (.25, .188, .010), (.5, .168, -.026), (.8, .115, -.050), (1, .065, -.046)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    def extra(acc, sp, l): ribbon(acc, R((742, 268), (722, 212), (682, 174), (640, 148), (590, 128), (540, 117), (475, 114), (400, 118), (330, 126), (270, 141), (210, 166), (148, 191)), lambda t: .0016 + .040 * (1 - t) ** 3.2 + .0085 * (1 - t), '#f8f8f4', l, th=.16)
    return dict(body=body, paint=paint, pats=pats, fins=fins, extra=extra, eye=(.148, .062, .030), iris=dict(rim='#1a1210', out='#3a2018', mid='#8a4a28', far='#0a0808', **{'in': '#e08a50'}), pupil=.56, mouth=[(0, 0), (.012, -.004), (.026, -.012)], mouthw=.0026, mouthh=.004, lip=.2, gill=R((806, 535), (797, 562), (794, 592), (803, 632), (825, 664)), keel=.40, gillh=.0025, gillw=.0022, silver=.22, grain=.02, mesh={0: (28, .048, 6), 1: (7, .4, 1)})

@species
def sardine(lod):
    R = ruler((459, 459), (748, 452))
    body = Body(0.0, [(.008, .012), (.035, .030), (.09, .052), (.16, .072), (.25, .083), (.36, .085), (.49, .074), (.63, .054), (.75, .036), (.835, .028)], [(.008, -.012), (.03, -.028), (.08, -.054), (.16, -.073), (.28, -.085), (.42, -.083), (.56, -.067), (.69, -.043), (.78, -.025), (.835, -.020)],
                [(.008, .010), (.04, .022), (.10, .036), (.20, .045), (.33, .046), (.50, .038), (.66, .022), (.78, .009), (.83, .004), (.84, .002)], 0.54, 1.0, 1.15)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#ffffff'), (-.4, '#f0f5f6'), (.18, '#d5e2e6'), (.42, '#86b0bc'), (.62, '#2f7288'), (1, '#174f66')]); put(c, smooth(.14, .02, d) * smooth(-.6, .4, v), '#8fa8a8', .4); return put(c, R == 'dot', '#1c4454')
    def pats(l): return [] if l else [poly('dot', [(d - .008, y), (d, y + .007), (d + .008, y), (d, y - .007)], 'body') for d, y in ((.270, .024), (.325, .024), (.380, .023), (.435, .021), (.490, .019))]
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#7a98a0'), (1, '#b8c4b8')])
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#8aa2a4'), (1, '#9aa690')]); return put(c, smooth(.6, 1, r), '#4a5a58', .5)
    def low(u, r, k, d, y, R, mk): return grad(r, [(0, '#e4ecec'), (1, '#f2f4ee')])
    fins = [dict(name='dorsal', root=('top', .355, .485, .008), rel=[(0, .060, .094), (.3, .062, .066), (.7, .052, .036), (1, .040, .018)], n=4, n1=1, rows=(0, 1), paint=fin, wave=(.003, 1, 0)),
            dict(name='anal', root=('bot', .60, .735, .008), rel=[(0, .022, .030), (.4, .030, .024), (1, .024, .010)], n=2, n1=1, rows=(0, 1), paint=low, wave=(.002, 1, 0)),
            dict(name='tail', root=[(0, .815, .026), (1, .815, -.018)], tip=[(u, d, y + .003) for u, d, y in fork(1.0, .135, .885, .36)], n=6, u1=(0, .5, 1), rows=(0, .55, 1), paint=tail, bend=lobes(.05), wave=(.003, 1, .1)),
            dict(name='pelvic', frame=(.385, -.080, 8, 40, 8, .06), root=[(0, 0, .008), (1, 0, -.008)], tip=[(0, .075, .004), (.5, .062, -.014), (1, .026, -.016)], n=2, n1=1, rows=(0, 1), paint=low, wave=(.002, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.215, -.046, 18, 14, 12, .06), root=[(0, 0, .009), (1, 0, -.009)], tip=[(0, .120, .004), (.4, .100, -.016), (1, .040, -.022)], n=3, n1=1, rows=(0, 1), paint=low, wave=(.002, .9, .1))]
    if lod: fins = [f for f in fins if f['name'] in ('dorsal', 'tail')]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.084, .018, .024), iris=dict(rim='#5a6a6c', out='#c8d0c4', mid='#e8eadc', shade=.35, **{'in': '#f0e8c0'}), pupil=.56, neye=8, mouth=[(0, 0), (.022, -.006), (.050, -.024)], gill=[(.150, .050), (.176, .024), (.184, -.010), (.170, -.044), (.136, -.062)], gillh=.003, silver=lambda d, y, v, R: np.where(R == 'dot', .3, .30 + .70 * smooth(.62, .2, v)), rough=.22, mesh={0: (15, .06, 3), 1: (7, .3, 2)})

# ================================================================ SECOND BATCH: ten new species
def KH(y0=0.0): return ruler((56.6, 447.9 - y0), (1169.4, 447.9 - y0))  # measuring frame: the photograph is already rotated so that the nose and the end of the tail lie on the d axis

@species
def snapper(lod):
    st = .058 if lod == 0 else .30
    body = Body(-.002, [(.012, .018), (.039, .043), (.066, .066), (.093, .082), (.129, .104), (.165, .120), (.201, .131), (.246, .144), (.291, .152), (.336, .156), (.371, .156), (.416, .150), (.50, .130), (.554, .112), (.608, .092), (.653, .074), (.689, .061), (.725, .049), (.76, .041), (.797, .037), (.825, .038)], [(.008, -.018), (.021, -.031), (.039, -.042), (.075, -.056), (.111, -.068), (.147, -.078), (.192, -.088), (.255, -.101), (.309, -.110), (.38, -.117), (.4525, -.116), (.50, -.110), (.581, -.096), (.635, -.082), (.68, -.068), (.725, -.057), (.761, -.051), (.797, -.050), (.825, -.052)],
                [(.008, .013), (.04, .030), (.10, .050), (.20, .066), (.32, .070), (.46, .060), (.60, .041), (.72, .022), (.80, .011), (.835, .004)], .50, 1.02, 1.05, lam=.2)
    S = [[(.142, .085), (.174, .094), (.219, .105), (.264, .115), (.30, .120), (.40, .119), (.49, .114)], [(.150, .052), (.21, .056), (.30, .066), (.434, .072), (.50, .0755), (.56, .082), (.620, .078)], [(.172, .014), (.246, .016), (.3715, .017), (.46, .018), (.545, .0165), (.635, .023), (.735, .020)], [(.052, -.021), (.10, -.026), (.19, -.027), (.31, -.031), (.50, -.030), (.68, -.027), (.795, -.019)]]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#fff2ee'), (-.68, '#ffefe0'), (-.46, '#ffe070'), (-.2, '#ffd01c'), (.45, '#ffc20a'), (1, '#f0aa04')]); h = smooth(.15, .04, d); put(c, h * smooth(-.9, -.3, v), '#d9b0a4', .85); put(c, h * smooth(-.4, -.8, v), '#fde4e0', .8)
        put(c, R == 'sk', '#1a4fd0'); return put(c, R == 's', '#93e4ff')
    def pats(l):
        if l: return [stripe('s', P, .0125, st, 'body') for P in S]
        return [p for P in S for p in stripe2('s', P, .0058, .0048, st, taper=(.7, .9))]
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#ffca12'), (.6, '#ffd832'), (1, '#ffe88a')])
    def dors(u, r, k, d, y, R, mk): return put(fin(u, r, k, d, y, R, mk), mk, '#fff3c4')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffc60e'), (.6, '#ffce16'), (1, '#f6b40a')]); return c
    def pec(u, r, k, d, y, R, mk): return grad(r, [(0, '#ffd23a'), (.5, '#ffe08a'), (1, '#fff0d0')])
    fins = [dict(name='dorsal', root=('top', .292, .745, .010), rel=[(0, .010, .036), (.07, .026, .070), (.16, .036, .080), (.30, .040, .070), (.50, .044, .046), (.60, .046, .044), (.74, .054, .054), (.90, .066, .050), (1, .058, .018)], n=11, u1=(0, .14, .55, .85, 1), cells=C3, notch=lambda u: .24 * smooth(.62, .5, u) * (1 - .4 * u), margin=.84, rows=(0, 1), paint=dors, bend=-.03, wave=(.005, 1.4, 0)),
            dict(name='anal', root=('bot', .575, .745, .010), rel=[(0, .020, .030), (.2, .045, .062), (.5, .062, .058), (.85, .062, .040), (1, .050, .014)], n=6, n1=2, paint=fin, bend=.03, wave=(.004, 1.0, .2)),
            dict(name='tail', root=[(0, .795, .036), (1, .795, -.049)], tip=[(u, d, y - .004) for u, d, y in fork(1.0, .140, .945, .33)], n=10, u1=(0, .16, .5, .84, 1), rows=(0, .45, 1), paint=tail, bend=lobes(.05), wave=(.005, 1.0, .1)),
            dict(name='pelvic', frame=(.320, -.108, 12, 26, 12, .08), root=[(0, 0, .012), (1, 0, -.012)], tip=[(0, .160, .002), (.3, .140, -.022), (.65, .096, -.038), (1, .040, -.030)], n=4, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.272, -.044, 28, 8, 18, .10), root=[(0, 0, .015), (1, 0, -.017)], tip=[(0, .215, .014), (.25, .205, -.010), (.6, .140, -.036), (1, .070, -.040)], n=6, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.120, .022, .0385), iris=dict(rim='#c8b4a0', out='#d8ccb0', mid='#fff4da', shade=.25, lidk=.9, **{'in': '#e8d29a'}), pupil=.64, mouth=[(0, -.003), (.022, -.012), (.046, -.022), (.066, -.032)], gill=[(.232, .078), (.258, .045), (.268, .008), (.258, -.036), (.232, -.074), (.200, -.094)], silver=.28)

@species
def chromis(lod):
    R0 = ruler((92, 328), (661.5, 284.5)); R = lambda *P: [(d, y - .030 * float(smooth(.30, .78, d))) for d, y in R0(*P)]
    body = Body(-.002, R((94, 315), (100, 300), (115, 278), (140, 254), (170, 234), (200, 221), (235, 212), (270, 207), (300, 206), (350, 211), (400, 221), (440, 234), (480, 247), (515, 252), (528, 252)), R((96, 338), (110, 350), (135, 363), (165, 376), (200, 384), (240, 387), (280, 385), (330, 378), (370, 368), (400, 358), (440, 340), (480, 321), (515, 303), (528, 300)),
                [(.008, .014), (.04, .034), (.10, .054), (.20, .070), (.32, .072), (.46, .060), (.60, .037), (.70, .018), (.75, .009), (.775, .003)], .50, 1.12, 1.12, lam=.25)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#eefaf6'), (-.62, '#c9f3e6'), (-.28, '#86e8c8'), (.12, '#4adcae'), (.55, '#27bfb4'), (1, '#1c93b4')]); put(c, smooth(.24, .05, d) * smooth(-.8, .3, v), '#2fa9bc', .65); put(c, smooth(.60, .78, d), '#5fd6d2', .5)
        if lod: return c
        j = np.round((v - v0) / dv); i = np.round((d - d0 - (j % 2) * da / 2) / da); on = (np.abs(v - v0 - j * dv) < .01) & (np.abs(d - d0 - (j % 2) * da / 2 - i * da) < .002) & (d > .19) & (d < .67); q = (i - j // 2 - j) % 3; w = smooth(.19, .27, d) * smooth(.68, .58, d) * smooth(-.85, -.45, v) * smooth(1.0, .75, v)
        put(c, on & (q == 0), '#a6ff9a', .55 * w); return put(c, on & (q != 0), '#17a0a2', .30 * w)
    v0, dv, d0, da = -.80, .20, .200, .0225
    LAT = [(d0 + (j % 2) * da / 2 + i * da, v0 + j * dv) for j in range(9) for i in range(21)] + [(d, v) for d in (.045, .095, .150) for v in (-.62, -.2, .3, .72)] + [(d, v) for d in (.695, .735) for v in (-.5, .1, .65)]
    def lift_(P): d, v = np.array(P).T; T, B, _ = body.prof(d); m = B + (T - B) * body.mid; return np.stack([d, m + np.where(v > 0, T - m, m - B) * v], -1)
    def pats(l): return []
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#4fc6c4'), (.5, '#8fd8dc'), (1, '#c4e8f0')])
    def dors(u, r, k, d, y, R, mk): return put(fin(u, r, k, d, y, R, mk), mk, '#58a8e8')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#5cd2ca'), (.6, '#a2e0e4'), (1, '#d4eef4')]); return put(c, smooth(.66, 1, np.abs(2 * u - 1)), '#3fa8e0', .85)
    def pel(u, r, k, d, y, R, mk): return put(grad(r, [(0, '#a8dce0'), (1, '#dcf2f6')]), smooth(.25, 0, u), '#4fa8ee', .8)
    fins = [dict(name='dorsal', root=('top', .255, .715, .010), rel=[(0, .012, .016), (.10, .022, .032), (.35, .030, .038), (.60, .038, .044), (.76, .052, .064), (.88, .068, .066), (1, .046, .018)], n=11, u1=(0, .12, .6, .86, 1), cells=C3, notch=lambda u: .30 * smooth(.72, .6, u), margin=.84, rows=(0, 1), paint=dors, bend=-.03, wave=(.005, 1.4, 0)),
            dict(name='anal', root=('bot', .475, .715, .010), rel=[(0, .018, .020), (.3, .044, .044), (.65, .068, .058), (.88, .078, .050), (1, .050, .014)], n=6, n1=2, paint=fin, bend=.03, wave=(.004, 1.0, .2)),
            dict(name='tail', root=[(0, .738, .044), (1, .738, -.044)], tip=fork(1.0, .122, .838, .33), n=11, u1=(0, .14, .5, .86, 1), rows=(0, .42, .76, 1), paint=tail, bend=lobes(.08), wave=(.005, 1.0, .1)),
            dict(name='pelvic', frame=(.300, -.112, 10, 20, 12, .08), root=[(0, 0, .010), (1, 0, -.010)], tip=[(0, .200, .000), (.25, .150, -.020), (.6, .095, -.034), (1, .040, -.026)], n=4, n1=1, rows=(0, .5, 1), paint=pel, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.232, -.018, 32, -6, 20, .10), root=[(0, 0, .015), (1, 0, -.016)], tip=[(0, .165, .034), (.25, .176, .006), (.55, .148, -.028), (1, .070, -.040)], n=6, n1=1, rows=(0, .5, 1), paint=fin, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.084, .018, .0315), iris=dict(rim='#2a7c8c', out='#5fc0c4', mid='#d8f6ee', shade=.3, **{'in': '#f2fbf0'}), pupil=.52, mouth=[(0, -.002), (.012, -.008), (.028, -.018)], gill=[(.158, .082), (.188, .050), (.200, .008), (.188, -.038), (.156, -.078)], silver=.36, grain=.04, fills=lift_(LAT))

@species
def sergeant(lod):
    st = .055 if lod == 0 else .30; R0 = KH(180); R = lambda *P: [(d, y - .018 * float(smooth(.35, .72, d))) for d, y in R0(*P)]
    body = Body(-.002, R((62, 248), (75, 225), (95, 190), (125, 150), (160, 117), (200, 85), (240, 59), (280, 41), (340, 27), (400, 24), (460, 29), (520, 42), (580, 62), (640, 87), (700, 120), (750, 152), (790, 175), (830, 184), (880, 185), (905, 184)), R((62, 278), (75, 291), (105, 320), (150, 355), (200, 385), (250, 408), (300, 425), (350, 434), (400, 436), (460, 434), (520, 430), (580, 422), (640, 408), (700, 385), (750, 352), (785, 326), (815, 312), (855, 308), (905, 314)),
                [(.008, .016), (.04, .038), (.10, .058), (.20, .074), (.32, .076), (.46, .064), (.58, .041), (.68, .020), (.74, .009), (.765, .003)], .50, 1.14, 1.12, lam=.25)
    K = [(((272, 20), (260, 70), (256, 130), (262, 185), (274, 245), (287, 300), (308, 352)), ((302, 20), (299, 80), (301, 130), (307, 185), (316, 250), (322, 295), (312, 352))), (((388, 0), (388, 80), (390, 140), (394, 200), (402, 260), (416, 320), (458, 404)), ((450, 0), (455, 60), (463, 110), (471, 160), (477, 220), (481, 290), (482, 340), (464, 404))), (((554, 20), (558, 90), (562, 140), (566, 190), (571, 250), (581, 310), (612, 396)), ((616, 20), (626, 90), (634, 150), (638, 220), (639, 280), (636, 330), (618, 396))), (((694, 80), (692, 140), (694, 200), (696, 260), (704, 305), (734, 372)), ((742, 80), (750, 140), (753, 200), (751, 260), (747, 310), (740, 372))), (((788, 170), (784, 215), (783, 260), (788, 325)), ((834, 170), (834, 215), (833, 260), (830, 325)))]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#f4f7fb'), (-.5, '#dfe7f6'), (.05, '#c3d0ee'), (.5, '#b4c6e6'), (1, '#a8bcd8')]); put(c, smooth(.24, .12, d) * smooth(-.75, .2, v), '#86aaa6', .8); put(c, smooth(.15, .24, d) * smooth(.30, .22, d) * smooth(.25, .7, v), '#c8cc50', .8)
        put(c, R == 'yel', '#ffdc14'); put(c, R == 'k', '#10142a'); return c
    def pats(l):
        Y = [(236, -20), (244, 100), (262, 150), (330, 154), (392, 142), (470, 158), (520, 172), (560, 150), (640, 164), (696, 150), (724, 60), (724, -20)]
        return [poly('yel', R(*(Y if l == 0 else [(262, -20), (262, 152), (640, 160), (690, 30)])), 'body')] + [zone('k', R(*a), R(*b), st, 0, 'body') for a, b in (K if l == 0 else K[:4])]
    def dors(u, r, k, d, y, R, mk): c = grad(r, [(0, '#33457a'), (.6, '#4a62a0'), (1, '#7d92b8')]); put(c, smooth(.60, .80, u), '#a2b2c4', .8); return put(c, mk * smooth(.9, .6, u), '#2a6cf0', .9)
    def fin(u, r, k, d, y, R, mk): return grad(r, [(0, '#93a5bc'), (1, '#c3cfdc')])
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#8fa3b8'), (.5, '#aebccb'), (1, '#ccd6e0')]); return put(c, smooth(.8, 1, np.abs(2 * u - 1)), '#5d7088', .7)
    pel = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#8c9ab4'), (1, '#c8d2de')])
    fins = [dict(name='dorsal', root=('top', .235, .690, .010), rel=[(0, .010, .018), (.10, .020, .034), (.40, .028, .036), (.62, .040, .050), (.78, .072, .078), (.90, .088, .072), (1, .050, .018)], n=11, u1=(0, .12, .6, .84, 1), cells=C3, notch=lambda u: .28 * smooth(.70, .55, u), margin=.86, rows=(0, .5, 1), paint=dors, bend=-.03, wave=(.005, 1.4, 0)),
            dict(name='anal', root=('bot', .500, .690, .010), rel=[(0, .020, .022), (.3, .050, .056), (.62, .080, .066), (.85, .088, .050), (1, .052, .014)], n=6, n1=2, paint=fin, bend=.03, wave=(.004, 1.0, .2)),
            dict(name='tail', root=[(0, .742, .056), (1, .742, -.058)], tip=fork(1.0, .100, .872, .36), n=10, u1=(0, .15, .5, .85, 1), rows=(0, .45, 1), paint=tail, bend=lobes(.06), wave=(.005, 1.0, .1)),
            dict(name='pelvic', frame=(.275, -.138, 10, 22, 12, .08), root=[(0, 0, .012), (1, 0, -.012)], tip=[(0, .190, -.002), (.25, .155, -.024), (.6, .100, -.040), (1, .042, -.030)], n=4, n1=1, rows=(0, .5, 1), paint=pel, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.222, -.040, 32, -8, 20, .10), root=[(0, 0, .018), (1, 0, -.020)], tip=[(0, .170, .044), (.25, .188, .010), (.55, .160, -.030), (1, .075, -.044)], n=6, n1=1, rows=(0, .5, 1), paint=pel, trans=(.75, .92), wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.071, .013, .0275), iris=dict(rim='#3c5564', out='#6f96a4', mid='#dce8e8', shade=.3, **{'in': '#f6f4e0'}), pupil=.54, mouth=[(0, -.002), (.010, -.008), (.024, -.017)], gill=[(.158, .098), (.188, .055), (.196, .004), (.182, -.050), (.146, -.092)], silver=.26, mesh={0: (26, .040, 6), 1: (7, .6, 0)})

@species
def barracuda(lod):
    R = KH(260); dn = R((985, 148))[0]
    body = Body(-.0060, R((58, 189.5), (62, 185), (78, 180), (110, 171), (150, 161.5), (200, 150), (250, 140), (300, 133), (350, 128), (400, 124.5), (450, 122.5), (520, 121.5), (600, 122), (680, 123.5), (740, 127), (800, 133), (850, 140), (900, 147), (950, 151), (985, 151)), R((58, 197), (90, 204), (130, 213), (175, 224), (220, 233), (270, 239), (330, 242.5), (400, 244), (480, 243.5), (560, 241), (640, 238), (700, 236.5), (760, 233), (820, 226), (880, 218), (940, 212.5), (985, 212)),
                [(.004, .005), (.03, .012), (.08, .022), (.14, .032), (.22, .041), (.34, .046), (.48, .046), (.62, .038), (.74, .023), (.81, .012), (.835, .006)], .52, 1.0, 1.0, lam=.3)
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#ffffff'), (-.45, '#f4f8f8'), (0, '#dce8ea'), (.38, '#a9c0c8'), (.68, '#5f8796'), (1, '#3b6274')]); put(c, smooth(.12, .02, d) * smooth(-.5, .3, v), '#5d7c84', .55); put(c, smooth(.74, .84, d), '#5a737e', .6)
        k = R == 'k'; c[k] *= np.array([.50, .60, .66]); return c
    def pats(l):
        if l: return []
        P = []
        for i in range(19):
            d = .236 + .0297 * i; T, B, _ = body.prof(d + .012); m = .006 * (1 - d); P.append(poly('k', [(d + .024, T * .82), (d, m), (d + .013, B * .66), (d + .020, B * .64), (d + .0145, m), (d + .036, T * .80)], 'body'))
        return P
    def dk(u, r, k, d, y, R, mk): c = grad(r, [(0, '#5c7078'), (.5, '#3a474e'), (1, '#2a3238')]); return c
    def df(u, r, k, d, y, R, mk): return put(dk(u, r, k, d, y, R, mk), smooth(.75, 1, r) * smooth(.2, .0, u), '#e6eeee', .9)
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#55686f'), (.35, '#2c363c'), (1, '#1a2024')]); return put(c, mk, '#566a72')
    def pec(u, r, k, d, y, R, mk): return grad(r, [(0, '#7f959c'), (1, '#a9bac0')])
    fins = [dict(name='dorsal1', root=('top', .385, .455, .006), rel=[(0, .022, .038), (.3, .030, .040), (.65, .032, .028), (1, .026, .008)], n=4, n1=1, rows=(0, 1), cells=C3, notch=.35, paint=dk, wave=(.002, 1, 0)),
            dict(name='dorsal2', root=('top', .585, .668, .008), rel=[(0, .040, .046), (.18, .062, .058), (.40, .050, .034), (.7, .038, .020), (1, .034, .007)], n=7, u1=(0, .2, 1), rows=(0, .5, 1), paint=df, bend=-.04, wave=(.003, 1, 0)),
            dict(name='anal', root=('bot', .592, .670, .008), rel=[(0, .040, .044), (.18, .062, .055), (.40, .050, .032), (.7, .038, .019), (1, .034, .007)], n=7, u1=(0, .2, 1), rows=(0, .5, 1), paint=df, bend=.04, wave=(.003, 1, .2)),
            dict(name='tail', root=[(0, .812, .031), (1, .812, -.026)], tip=[(u, d, y + .001) for u, d, y in fork(1.0, .079, .898, .34)], n=11, u1=(0, .14, .5, .86, 1), rows=(0, .42, .76, 1), margin=.93, paint=tail, bend=lobes(.05), trans=(.4, .75), wave=(.004, 1, .1)),
            dict(name='pelvic', frame=(.345, -.044, 8, 14, 10, .06), root=[(0, 0, .008), (1, 0, -.008)], tip=[(0, .075, .000), (.4, .066, -.016), (1, .026, -.018)], n=4, n1=1, rows=(0, 1), paint=pec, wave=(.002, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.248, -.010, 20, 8, 14, .08), root=[(0, 0, .010), (1, 0, -.011)], tip=[(0, .100, .006), (.35, .090, -.012), (.7, .058, -.024), (1, .028, -.020)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.003, .9, .1))]
    def bump(P): return .0022 * np.exp(-((P[:, 0] - .035) / .03) ** 2) * np.exp(-((P[:, 1] + .013) / .006) ** 2)
    return dict(body=body, paint=paint, pats=pats, fins=fins, bump=bump, eye=(.1325, .0045, .0150), iris=dict(rim='#38505a', out='#b8c8c8', mid='#f0f2dc', shade=.35, **{'in': '#f2e2a0'}), pupil=.62, mouth=[(.001, -.0020), (.030, -.0040), (.060, -.0085), (.092, -.0175)], mouthw=.0022, mouthh=.0040, lip=.35, gill=[(.196, .036), (.214, .016), (.217, -.008), (.204, -.030), (.178, -.043)], gillh=.0026, gillw=.0022, silver=lambda d, y, v, R: np.where(R == 'k', .62, .62 + .22 * smooth(.95, .3, v)), rough=.24, grain=.03, mesh={0: (30, .040, 5), 1: (9, .3, 2)})

@species
def batfish(lod):
    st = .060 if lod == 0 else .30; R = ruler((113.2, 443.2), (924.2, 443.2))
    body = Body(-.004, R((117, 428), (128, 414), (140, 398), (150, 350), (160, 300), (175, 265), (195, 236), (232, 210), (285, 191), (350, 180), (430, 180), (510, 200), (590, 240), (660, 290), (715, 335), (752, 362), (790, 372), (822, 372)), R((117, 458), (128, 482), (150, 517), (190, 565), (240, 594), (290, 606), (350, 612), (430, 610), (510, 598), (590, 572), (650, 540), (700, 508), (740, 482), (765, 471), (795, 468), (822, 470)),
                [(.006, .014), (.03, .030), (.08, .050), (.16, .068), (.28, .076), (.42, .070), (.56, .052), (.70, .029), (.80, .012), (.85, .006), (.878, .002)], .47, 1.45, 1.45, lam=.12)
    eF = R((214, 190), (186, 262), (168, 320), (161, 372), (158, 430), (164, 505), (190, 600)); eR = R((262, 190), (232, 240), (217, 290), (211, 350), (207, 420), (212, 490), (240, 600))
    bF = R((420, 60), (352, 140), (312, 195), (293, 255), (283, 325), (285, 385), (298, 440), (314, 495), (330, 540), (344, 590)); bR = R((490, 40), (428, 120), (396, 195), (379, 275), (374, 350), (382, 405), (398, 450), (412, 505), (420, 548), (400, 592))
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#f0dcb0'), (-.75, '#ece4d2'), (-.4, '#f2f2ec'), (.3, '#eceae2'), (1, '#dcd6c6')]); g = smooth(.43, .54, d); put(c, g, '#5a5049', .92); put(c, smooth(.62, .82, d), '#a0937c', .7)
        put(c, R == 'e', '#4a382e'); put(c, R == 'b', '#35261f'); put(c, (R == 'b') * smooth(-.020, -.165, y), '#8a6a3c', .60); return put(c, R == 'spot', '#0b0909')
    def pats(l):
        P = [zone('e', eF, eR, st, 0, 'body'), zone('b', bF, bR, st)]
        return P + ([blob('spot', R((372, 560), (398, 540), (432, 546), (446, 566), (424, 586), (388, 584)), .030, 'body')] if l == 0 else [])
    def dors(u, r, k, d, y, R, mk): c = paint(d, y, 0 * d, R); put(c, (R == 'base') * smooth(.1, .7, r), '#8f867c', .6); return put(c, mk & (u > .42), '#0d0b0c')
    def anal(u, r, k, d, y, R, mk): c = paint(d, y, 0 * d, R); put(c, smooth(.45, .0, u), '#e8b85a', .7); put(c, (R == 'base') * smooth(.2, .7, r), '#8f8374', .55); return put(c, mk & (u > .22), '#0d0b0c')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#a89c86'), (.12, '#8a7c66'), (.3, '#d2c8a0'), (1, '#b8ae84')]); return put(c, mk, '#0c0a0b')
    pel = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#f2c23a'), (.4, '#ffd914'), (1, '#ffe23a')]); pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#4a3e36'), (.5, '#6d6252'), (1, '#b8a878')])
    fins = [dict(name='dorsal', pats=True, root=('top', .205, .812, .014), tip=R1([(0, 288, 188), (.10, 366, 130), (.22, 460, 74), (.34, 545, 24), (.44, 620, -4), (.53, 676, 14), (.62, 732, 66), (.71, 773, 134), (.80, 794, 210), (.88, 794, 282), (.95, 779, 338), (1, 764, 368)], R), n=12, u1=(0, .44, .72, 1), margin=.88, margin1=.84, rows=(0, .5, 1), paint=dors, trans=(.10, .70), th=(.0075, .0006), wave=(.005, 1.2, 0), dark=.86, cor=.25),
            dict(name='anal', pats=True, root=('bot', .345, .812, .014), tip=R1([(0, 404, 624), (.13, 480, 655), (.26, 552, 694), (.38, 620, 748), (.48, 678, 782), (.57, 730, 784), (.66, 768, 756), (.75, 787, 696), (.84, 791, 612), (.92, 782, 536), (1, 764, 480)], R), n=10, u1=(0, .48, .75, 1), margin=.86, margin1=.82, rows=(0, .5, 1), paint=anal, trans=(.10, .70), th=(.0075, .0006), wave=(.005, 1, .2), dark=.86, cor=.25),
            dict(name='tail', root=[(0, .852, .084), (1, .852, -.030)], tip=[(0, 1.008, .225), (.10, 1.004, .180), (.28, .996, .098), (.5, .992, .010), (.72, .994, -.082), (.90, 1.0, -.168), (1, 1.004, -.212)], n=9, u1=(0, .5, 1), rows=(0, .45, 1), margin=.76, margin1=.76, paint=tail, bend=lambda u: .05 * (2 * u - 1), wave=(.006, 1, .1), dark=.84),
            dict(name='pelvic', frame=(.232, -.196, 8, 46, 8, .06), root=[(0, 0, .022), (1, 0, -.022)], tip=[(0, .240, .020), (.25, .218, -.004), (.6, .150, -.034), (1, .056, -.036)], n=5, n1=1, rows=(0, .5, 1), paint=pel, trans=(.5, .85), wave=(.005, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.232, -.036, 34, -8, 20, .10), root=[(0, 0, .022), (1, 0, -.024)], tip=[(0, .125, .046), (.25, .150, .018), (.55, .140, -.020), (1, .070, -.046)], n=6, n1=1, rows=(0, .5, 1), paint=pec, trans=(.4, .8), wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.099, .055, .0235), iris=dict(rim='#2a201c', out='#3a2a20', mid='#d8a84a', shade=.25, far='#0c0908', lid='#4a382e', lidk=1.0, **{'in': '#ffd98a'}), pupil=.60, mouth=[(0, -.004), (.014, -.010), (.034, -.022)], mouthh=.005, mouthw=.003, lip=.35, gill=R((283, 352), (298, 395), (300, 445), (282, 495), (246, 535), (212, 545)), gillh=.0030, gillw=.0026, keel=1.1, silver=.36, grain=.03, mesh={0: (25, .058, 5), 1: (6, .5, 1)})

@species
def angel(lod):
    R = KH(); st = .060 if lod == 0 else .30
    body = Body(-.003, R((62, 434), (78, 417), (105, 404), (135, 385), (157, 356), (182, 327), (208, 297), (238, 268), (275, 246), (320, 231), (380, 219), (450, 210), (530, 204), (620, 203), (710, 208), (790, 222), (855, 246), (905, 280), (945, 322), (972, 358), (992, 376), (1012, 379)), R((62, 470), (72, 494), (88, 517), (112, 543), (160, 560), (205, 574), (240, 598), (285, 622), (340, 638), (410, 646), (500, 650), (600, 650), (700, 645), (790, 630), (855, 604), (905, 570), (945, 530), (972, 503), (992, 491), (1012, 489)),
                [(.008, .015), (.04, .033), (.09, .052), (.16, .068), (.28, .078), (.42, .074), (.56, .058), (.70, .036), (.80, .016), (.845, .008), (.862, .003)], .48, 1.40, 1.40, lam=.12)
    A = R((118, 384), (152, 407), (187, 425), (208, 449), (219, 480), (219, 512), (212, 542), (196, 590)); B = R((186, 316), (209, 346), (234, 380), (251, 416), (255, 458), (249, 500), (235, 540), (214, 590))
    mk = R((128, 366), (160, 395), (196, 413), (219, 438), (231, 468), (238, 500), (244, 466), (239, 424), (221, 391), (197, 358), (172, 322)); SF = R((352, 314), (322, 323), (300, 344), (288, 378), (286, 420), (286, 460), (282, 497), (266, 536), (240, 572), (205, 610)); SR = R((352, 314), (376, 331), (390, 358), (393, 420), (396, 480), (405, 530), (420, 575), (430, 625), (428, 700))
    L = [((408, 232), (500, 200), (620, 180), (760, 180), (900, 199), (1000, 230)), ((398, 282), (440, 256), (540, 221), (660, 202), (800, 203), (930, 224), (1016, 254)), ((388, 328), (480, 277), (590, 240), (710, 224), (840, 226), (955, 247)), ((391, 356), (500, 303), (620, 262), (745, 243), (865, 247), (975, 272)), ((392, 384), (520, 334), (650, 290), (780, 265), (900, 268), (998, 300)), ((393, 411), (540, 365), (680, 319), (810, 288), (920, 288)), ((394, 438), (560, 395), (700, 348), (830, 311), (935, 308)),
         ((396, 464), (570, 425), (720, 378), (850, 338), (950, 332)), ((398, 490), (580, 455), (735, 410), (865, 368), (968, 354)), ((404, 516), (590, 486), (745, 444), (875, 400), (988, 374)), ((412, 542), (600, 516), (755, 478), (885, 434), (1002, 389)), ((421, 568), (610, 546), (765, 512), (890, 470), (1006, 407)), ((428, 594), (620, 576), (775, 546), (892, 508), (985, 448)), ((431, 620), (620, 605), (780, 582), (895, 548), (962, 508)), ((431, 645), (620, 633), (780, 616), (905, 584))]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#141d78'), (-.6, '#1b34b4'), (0, '#2450dc'), (.6, '#2a62ea'), (1, '#3a70e4')]); put(c, d > .25, '#ffd616', .10 if lod else 0); put(c, R == 'ped', '#ffae14'); put(c, R == 'nape', '#cdb93c'); put(c, R == 'face', '#dfe0f2'); put(c, R == 'bl', '#1f66ff'); put(c, np.isin(R, ['mk', 'sh']), '#07070f'); return put(c, R == 'y', '#ffd616')
    def pats(l):
        if l: return [stripe('y', R(*L[i]), .0180, .60, 'body', taper=(0, 1)) for i in (3, 7, 11)] + [poly('nape', R((160, 340), (300, 180), (392, 200), (340, 330), (245, 560)), 'body'), poly('face', R((20, 380), (128, 388), (222, 490), (205, 610), (20, 610)), 'body'), poly('sh', R((345, 316), (393, 380), (428, 680), (215, 610), (288, 420)), 'body'), poly('mk', R((128, 388), (178, 325), (246, 430), (222, 490)), 'body')]
        F = resample(curve(SF, 200), st); W = F + np.array([-.0115, .003]) * np.sin(np.linspace(.12, 1, len(F)) * np.pi)[:, None] ** .6
        return [Pat('nape', np.concatenate([R((150, 120)), resample(curve(B, 200), st), resample(curve(SF[::-1], 200), st), R((388, 320), (440, 246), (470, 205), (470, 120))]), [np.array(R((352, 314), (388, 320), (440, 246), (470, 205), (478, 150)))]), Pat('face', np.concatenate([R((0, 384)), resample(curve(A, 200), st), R((0, 620))]), [], 'body'), zone('bl', A, B, st, 0, 'body'), poly('mk', mk, 'body')] + [poly('ped', R((986, 330), (1040, 330), (1040, 520), (988, 520), (972, 430)), 'body')] + [stripe('y', R(*P), .0045, .120, taper=(0, .7)) for P in L] + [Pat('bl', np.concatenate([W, F[::-1]]), [W], 'body'), zone('sh', SF, SR, st, 0, 'body')]
    def dors(u, r, k, d, y, R, mk):
        c = paint(d, y, 0 * d + .6, R); b = R == 'base'; put(c, b * smooth(.30, .02, u), '#e9dca0', .9); put(c, b * smooth(.66, .82, u), '#ff9c14'); return put(c, mk, '#dff0ff') if lod == 0 else c
    def anal(u, r, k, d, y, R, mk): c = np.tile(H('#101a66'), (len(u), 1)); put(c, k, '#2f62e8', .75); return put(c, mk, '#3f8cff')
    tail = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#ffb216'), (.5, '#ffa50e'), (1, '#ffc42a')]); pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#3a4288'), (.35, '#b8bce0'), (1, '#eceaf6')]); pel = lambda u, r, k, d, y, R, mk: put(np.tile(H('#1a1c5c'), (len(u), 1)), k, '#ff9a2a', .7)
    fins = [dict(name='dorsal', pats=True, root=('top', .205, .826, .012), tip=R1([(0, 292, 230), (.09, 370, 200), (.19, 455, 181), (.31, 570, 165), (.43, 690, 160), (.54, 800, 163), (.63, 882, 173), (.71, 958, 194), (.78, 1014, 219), (.85, 1040, 252), (.92, 1040, 292), (1, 1006, 348)], R), n=9, cells=(0,), u1=(0, .45, .85, 1), margin=.93, rows=(0, 1), paint=dors, trans=(.10, .70), th=(.0075, .0006), wave=(.004, 1.2, 0), dark=.92, cor=.15),
            dict(name='anal', root=('bot', .335, .826, .012), tip=R1([(0, 432, 672), (.2, 555, 686), (.4, 690, 690), (.55, 800, 689), (.68, 902, 681), (.78, 972, 667), (.86, 1026, 636), (.92, 1050, 590), (.96, 1045, 548), (1, 1008, 497)], R), n=8, u1=(0, .55, 1), margin=.93, rows=(0, .5, 1), paint=anal, trans=(.10, .6), th=(.0075, .0006), wave=(.004, 1, .2), dark=1.0, cor=.2),
            dict(name='tail', root=[(0, .842, .062), (1, .842, -.037)], tip=[(0, .962, .118), (.15, .984, .094), (.35, .998, .042), (.5, 1.0, .006), (.65, .998, -.030), (.85, .984, -.080), (1, .960, -.104)], n=9, u1=(0, .5, 1), rows=(0, .5, 1), paint=tail, bend=lambda u: .04 * (2 * u - 1), wave=(.005, 1, .1), dark=.84),
            dict(name='pelvic', frame=(.245, -.166, 6, 24, 6, .04), root=[(0, 0, .014), (1, 0, -.014)], tip=[(0, .275, .010), (.3, .200, -.012), (.7, .110, -.026), (1, .045, -.024)], n=4, n1=1, rows=(0, 1), paint=pel, trans=(.2, .6), wave=(.004, .8, 0), dark=1.0),
            dict(name='pectoral', mask=1, frame=(.268, -.052, 32, 6, 20, .10), root=[(0, 0, .020), (1, 0, -.022)], tip=[(0, .135, .032), (.25, .150, .008), (.55, .138, -.026), (1, .066, -.046)], n=6, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.1245, .0445, .0185), iris=dict(rim='#2f7cff', out='#b5611c', mid='#e09030', far='#05050a', lid='#07070f', **{'in': '#ffc25a'}), pupil=.58, mouth=[(0, -.003), (.014, -.009), (.034, -.020)], mouthh=.006, mouthw=.003, lip=.45, gill=R((262, 372), (268, 410), (268, 455), (258, 500), (236, 545)), gillh=.0018, gillw=.0005, gilld=.85, keel=1.0, silver=.20, grain=.02, mesh={0: (25, .075, 3), 1: (6, .6, -1)})

@species
def trigger(lod):
    R = KH(); r1 = 1 / 1112.8
    body = Body(-.001, R((62, 426), (75, 412), (95, 396), (130, 370), (180, 337), (230, 301), (280, 271), (340, 249), (400, 238), (450, 234), (540, 232), (620, 236), (680, 245), (720, 255), (790, 287), (850, 324), (900, 356), (940, 381), (970, 391), (1000, 392)), R((62, 466), (72, 486), (85, 502), (105, 520), (140, 552), (190, 590), (250, 626), (310, 655), (380, 676), (440, 687), (500, 696), (555, 701), (600, 696), (650, 673), (700, 648), (760, 620), (820, 585), (870, 545), (910, 508), (945, 484), (970, 475), (1000, 474)),
                [(.008, .017), (.04, .035), (.10, .054), (.20, .074), (.34, .084), (.48, .076), (.62, .054), (.72, .034), (.80, .020), (.84, .012), (.856, .004)], .50, 1.18, 1.18, lam=.08)
    sad = R((352, 236), (360, 285), (372, 325), (392, 362), (440, 379), (505, 380), (560, 385), (612, 379), (656, 363), (688, 338), (705, 300), (704, 255), (694, 215), (352, 200))
    W = [(366, 511, 34, 36), (452, 512, 44, 34), (602, 518, 56, 36), (754, 521, 49, 42), (873, 489, 37, 29), (240, 551, 34, 26), (303, 583, 27, 38), (396, 581, 47, 36), (522, 605, 50, 32), (655, 597, 47, 29), (822, 570, 31, 20), (178, 571, 33, 17), (238, 607, 33, 20), (355, 636, 39, 23), (453, 654, 42, 21), (571, 662, 43, 16), (739, 612, 36, 17), (825, 401, 28, 17), (912, 421, 17, 22), (684, 428, 36, 19), ]
    D = [(x + (24 if j % 2 else 0), yy) for j, yy in enumerate((263, 293, 324, 354)) for x in range(384, 700, 48)]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#16100c'), (0, '#120e10'), (1, '#1a1512')]); put(c, (d > .12) * smooth(.12, -.25, v), '#f4f8fa', .13 if lod else 0); put(c, R == 'w', '#f4f8fa'); put(c, R == 'wb', '#a9d3e6'); put(c, np.isin(R, ['sad', 'ped']), '#ffdc1e'); put(c, R == 'dk', '#0e0b0a'); put(c, R == 'lip', '#f0a21c'); return put(c, R == 'ln', '#dff2f2')
    def pats(l):
        ip = lambda x, yy, q: inpoly(np.array(R((x, yy + q), (x - q, yy), (x + q, yy))), np.array(sad)).all()
        if l: return [poly('sad', R((350, 200), (392, 370), (650, 375), (706, 200)), 'body'), poly('lip', R((20, 380), (108, 385), (100, 500), (20, 520)), 'body')] + [dot('w', R((x, yy))[0], (a * r1, b * r1), 4) for x, yy, a, b in ((440, 512, 74, 47), (600, 518, 77, 49), (762, 512, 72, 47), (520, 610, 77, 40))]
        P = [poly('ln', R((100, 384), (121, 410), (136, 440), (133, 470), (112, 498), (88, 524), (60, 540), (20, 440), (60, 370)), 'body'), poly('lip', R((90, 384), (110, 410), (121, 442), (118, 468), (100, 490), (78, 512), (50, 520), (20, 440), (60, 370)), 'body'), stripe('ln', R((182, 346), (240, 378), (289, 407)), .0098, .06, 'body', taper=(.5, .5)), poly('sad', sad, 'body'), poly('ped', R((934, 370), (1001, 370), (1001, 447), (930, 450)), 'body')]
        P += [dot('dk', R((x + 5 * math.sin(x * 1.7), yy + 4 * math.cos(x * 2.3 + yy)))[0], (10.5 * r1, 11.5 * r1), 5, rot=.3 * (x % 7)) for x, yy in D if ip(x, yy, 15)] + [dot('dk', R((x, yy))[0], .0052, 4) for x, yy in ((948, 434), (968, 420), (986, 436))]
        return P + [dot('wb' if i == 19 else 'w', R((x, yy))[0], (a * r1, b * r1), 8 if a > 35 else 7 if a > 26 else 6, rot=.4 + .13 * i) for i, (x, yy, a, b) in enumerate(W)]
    def soft(u, r, k, d, y, R, mk): c = grad(r, [(0, '#8f98a4'), (.4, '#b4bcc6'), (1, '#dfe5ea')]); return put(c, mk == 0, '#ffc81e') if lod == 0 else c
    def tail(u, r, k, d, y, R, mk): return np.array([H('#0f0c0c'), H('#b4d2e4'), H('#0f0c0c'), H('#d8ecf6')])[np.asarray(mk, int)]
    blk = lambda u, r, k, d, y, R, mk: np.tile(H('#14100e'), (len(u), 1)); pec = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#d8b428'), (.35, '#c8ccd2'), (1, '#e8ecf0')])
    fins = [dict(name='dorsal1', root=('top', .335, .515, .006), rel=[(0, .070, .060), (.25, .072, .050), (.6, .055, .030), (1, .030, .007)], n=3, n1=1, rows=(0, 1), cells=C3, notch=.30, paint=blk, trans=(.05, .2), wave=(.001, 1, 0), th=(.006, .0008)),
            dict(name='dorsal2', root=('top', .598, .812, .008), tip=R1([(0, 736, 222), (.13, 764, 186), (.30, 806, 166), (.48, 850, 180), (.64, 888, 230), (.80, 926, 296), (.92, 956, 344), (1, 968, 372)], R), n=9, u1=(0, .4, 1), cuts=(.10,), rows=(0, 1), paint=soft, wave=(.005, 1.6, 0)),
            dict(name='anal', root=('bot', .628, .806, .008), tip=R1([(0, 762, 650), (.16, 786, 684), (.36, 830, 696), (.56, 876, 664), (.74, 912, 606), (.90, 944, 540), (1, 960, 500)], R), n=8, u1=(0, .5, 1), cuts=(.10,), rows=(0, 1), paint=soft, wave=(.005, 1.6, .2)),
            dict(name='tail', root=[(0, .834, .050), (1, .834, -.023)], tip=[(0, .955, .136), (.14, .982, .098), (.34, .998, .042), (.5, 1.0, .008), (.66, .998, -.026), (.86, .980, -.084), (1, .948, -.122)], n=8, u1=(0, 1), cuts=(.32, .74, .95), cuts1=(.32, .74), rows=(0, 1), paint=tail, bend=lambda u: .06 * (2 * u - 1), trans=(.15, .5), wave=(.005, 1, .1), dark=.88),
            dict(name='pectoral', mask=1, frame=(.292, -.058, 34, -4, 20, .10), root=[(0, 0, .018), (1, 0, -.020)], tip=[(0, .070, .044), (.25, .098, .022), (.55, .098, -.012), (1, .054, -.038)], n=5, n1=1, rows=(0, .5, 1), paint=pec, wave=(.004, .9, .1))]
    return dict(body=body, paint=paint, pats=pats, fins=fins, eye=(.2445, .0905, .0235), iris=dict(rim='#3a2c22', out='#5a4632', mid='#a8854a', far='#6a6a6c', lid='#1c1614', lidk=1.0, **{'in': '#e8d8a0'}), pupil=.60, mouth=[(0, -.001), (.012, -.003), (.024, -.009)], mouthh=.007, mouthw=.0034, lip=.5, gill=R((318, 432), (322, 450), (322, 468), (316, 486), (310, 498)), gillh=.0018, gillw=.0016, silver=.16, orbit=.16, grain=.04, mesh={0: (26, .070, 3), 1: (7, .6, 0)})

@species
def boxfish(lod):
    R = KH(); r1 = 1 / 1112.8
    body = Box(-.012, R((57, 442), (62, 424), (76, 408), (92, 384), (118, 362), (150, 345), (178, 326), (196, 298), (205, 262), (216, 226), (243, 200), (286, 186), (340, 180), (410, 178), (480, 182), (580, 197), (660, 220), (750, 262), (820, 306), (862, 339), (895, 364), (930, 377), (985, 379)), R((58, 474), (72, 490), (100, 503), (145, 524), (200, 548), (250, 567), (300, 584), (400, 613), (500, 624), (600, 617), (700, 592), (780, 556), (840, 520), (880, 495), (915, 482), (950, 479), (985, 478)),
               [(.006, .018), (.03, .030), (.055, .055), (.10, .104), (.15, .146), (.22, .170), (.32, .179), (.45, .173), (.56, .150), (.65, .112), (.72, .066), (.765, .034), (.80, .021), (.83, .016), (.842, .006)], mid=.46, nk=((0, .04, .11, .20, .56, .70, .77, .85), (2, 2.1, 2.9, 4.4, 4.4, 3.4, 2.3, 2)), tp=((0, .10, .22, .55, .75, .85), (0, .08, .17, .17, .05, 0)), rg=.03, lam=.06)
    S = [(405, 268, 21, 21), (541, 283, 24, 24), (663, 298, 23, 22), (217, 340, 17, 18), (156, 402, 18, 18), (240, 398, 18, 18), (340, 378, 25, 24), (447, 396, 24, 25), (558, 406, 27, 27), (672, 412, 26, 26), (790, 393, 21, 21), (921, 422, 14, 13), (129, 466, 11, 11), (186, 474, 18, 18), (250, 490, 21, 21), (330, 516, 21, 22), (447, 536, 28, 27), (561, 531, 28, 28), (694, 516, 24, 24), (800, 470, 17, 17), (88, 432, 9, 9)]
    def paint(d, y, v, R): c = grad(v, [(-1, '#fff06a'), (-.4, '#ffe52a'), (.3, '#ffdc0c'), (1, '#ffd200')]); put(c, smooth(.05, .0, d), '#ffb648', .5); return put(c, R == 'k', '#0c0a08')
    def pats(l):
        if l: return [dot('k', R((x, yy))[0], a * r1 * 1.15, 4) for x, yy, a, b in (S[1], S[4], S[7], S[9], S[16], S[18])]
        P = [dot('k', R((x, yy))[0], (a * r1, b * r1), 8 if a > 20 else 6, rot=.3 * i) for i, (x, yy, a, b) in enumerate(S)]
        return P + [rawdot('k', body, d, a, r, 7, .2) for d, a, r in ((.175, 72, .013), (.245, 60, .016), (.335, 74, .018), (.420, 60, .018), (.515, 73, .018), (.600, 58, .015), (.160, -66, .014), (.270, -70, .018), (.385, -60, .020), (.500, -72, .020), (.610, -60, .016))]
    def fan(u, r, k, d, y, R, mk): c = grad(r, [(0, '#ffd81a'), (.4, '#ffe660'), (1, '#fff3a8')]); return put(c, k, '#ffb800', .75)
    fins = [dict(name='dorsal', root=('top', .618, .712, .010), tip=R1([(0, 744, 190), (.18, 768, 158), (.40, 822, 146), (.62, 880, 168), (.82, 930, 216), (1, 944, 276)], R), n=7, n1=2, rows=(0, .5, 1), paint=fan, wave=(.006, .9, 0)),
            dict(name='anal', root=('bot', .622, .715, .010), tip=R1([(0, 742, 654), (.2, 768, 692), (.45, 818, 704), (.68, 868, 676), (.86, 904, 622), (1, 916, 566)], R), n=6, n1=2, rows=(0, .5, 1), paint=fan, wave=(.006, .9, .2)),
            dict(name='tail', root=[(0, .826, .060), (1, .826, -.025)], tip=[(0, .935, .126), (.18, .975, .094), (.36, .995, .052), (.5, 1.0, .018), (.64, .995, -.018), (.82, .975, -.060), (1, .935, -.092)], n=9, u1=(0, .33, .67, 1), rows=(0, .5, 1), paint=fan, wave=(.006, 1, .1)),
            dict(name='pectoral', mask=1, frame=(.252, -.024, 34, -14, 14, .10), root=[(0, 0, .026), (1, 0, -.028)], tip=[(0, .098, .076), (.25, .132, .044), (.55, .136, -.006), (.8, .110, -.046), (1, .074, -.062)], n=7, n1=1, rows=(0, .5, 1), paint=fan, wave=(.005, .9, .1))]
    def bump(P): return .008 * np.exp(-((P[:, 0] - .012) / .018) ** 2)
    return dict(body=body, paint=paint, pats=pats, fins=fins, bump=bump, eye=(.2165, .1560, .0330), iris=dict(rim='#d89a10', out='#ffc81a', mid='#ffe15a', far='#0a0a10', shade=.2, **{'in': '#fff0a0'}), pupil=.60, mouth=[(-.002, -.010), (.010, -.012), (.022, -.015)], mouthh=.006, mouthw=.004, lip=.3, gill=[(.206, .036), (.214, .014), (.216, -.012), (.211, -.034)], gillh=.003, gillw=.0020, gilld=.8, orbit=.10, dome=.30, keel=.0, silver=.10, grain=.03, rowsph=[-68, -45, -22, 8, 45, 68], mesh={0: (24, .07, 5), 1: (8, .6, 1)})

@species
def napoleon(lod):
    q = .035; U = lambda *P: [(d, y - q) for d, y in P]
    body = Body(-.006 - q, U((.004, .012), (.015, .028), (.039, .050), (.066, .075), (.093, .101), (.116, .127), (.131, .156), (.139, .190), (.152, .223), (.178, .250), (.218, .266), (.270, .273), (.34, .272), (.42, .268), (.49, .262), (.56, .252), (.63, .235), (.69, .210), (.745, .177), (.79, .147), (.825, .129), (.865, .122)), U((.004, -.022), (.012, -.047), (.025, -.072), (.048, -.092), (.10, -.108), (.174, -.119), (.25, -.128), (.33, -.130), (.41, -.126), (.50, -.112), (.58, -.093), (.66, -.068), (.73, -.044), (.78, -.032), (.825, -.030), (.865, -.034)),
                [(.006, .022), (.03, .040), (.08, .057), (.15, .072), (.25, .083), (.38, .083), (.52, .069), (.66, .046), (.77, .025), (.84, .012), (.872, .004)], .50, 1.06, 1.08, lam=.06)
    Z = [((.132, .124), (.146, .110), (.148, .094), (.136, .084), (.120, .086), (.110, .076)), ((.170, .112), (.186, .098), (.208, .094), (.231, .101), (.246, .118)), ((.158, .084), (.176, .072), (.202, .068), (.228, .073), (.252, .088), (.262, .110)), ((.050, .050), (.070, .058), (.090, .050), (.106, .057), (.114, .042), (.098, .030)), ((.130, .055), (.144, .040), (.140, .022), (.122, .013), (.104, .008), (.094, -.006)),
         ((.164, .048), (.182, .040), (.186, .022), (.172, .008), (.158, -.004), (.164, -.022)), ((.212, .046), (.228, .034), (.224, .014), (.208, .002), (.214, -.016), (.232, -.022)), ((.250, .062), (.266, .046), (.262, .024), (.248, .010), (.256, -.010), (.274, -.018)), ((.112, -.028), (.136, -.044), (.162, -.053), (.190, -.049), (.214, -.041), (.240, -.044), (.264, -.054), (.288, -.053)), ((.158, .138), (.168, .162), (.190, .177), (.217, .176), (.239, .161)), ((.150, .190), (.177, .208), (.210, .212), (.242, .202), (.264, .184))]; ZS = [.0185, .0215, .0235, .0185, .0185, .0185, .0185, .0185, .0225, .0235, .0250]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#dff0c8'), (-.55, '#a8dcae'), (-.05, '#5cb898'), (.45, '#3d9a84'), (1, '#3a8568')]); h = smooth(.34, .22, d); put(c, h * smooth(.95, .2, v), '#3aa9c0', .85); put(c, h * smooth(-.35, -.9, v), '#a4dce0', .7); put(c, smooth(.09, .03, d), '#7fcdd2', .6); put(c, R == 'lipz', '#9adfe0')
        put(c, R == 'sp', '#1a4a48'); put(c, R == 'mz', '#ffc879'); return put(c, R == 'ln', '#0a1a22')
    def pats(l):
        if l: return [stripe('sp', [(d, B + (T - B) * .30), (d + .004, (T + B) / 2), (d, B + (T - B) * .84)], .0085, .3, 'body') for d in (.40, .50, .60, .70) for T, B in [[float(x) for x in body.prof(d)[:2]]]] + [stripe('mz', U((.08, .02), (.15, .03), (.24, .015)), .011, .3, 'body')]
        P = [Pat('lipz', LZ, [LZ[:-2]], 'body')] + [stripe('mz', U(*z), .0040, e, 'body', taper=(.6, .6)) for z, e in zip(Z, ZS)] + [stripe('ln', U((.224, .139), (.250, .146), (.278, .148)), .0028, .03, 'body', taper=(0, 1)), stripe('ln', U((.222, .124), (.248, .127), (.274, .124)), .0028, .03, 'body', taper=(0, 1))]
        for i in range(9):
            d = .350 + .0535 * i; T, B, _ = body.prof(d); n = 5 if d < .60 else 4 if d < .70 else 3
            for j in range(n):
                f = (j + (.72 if i % 2 else .28)) / n; y = B + (T - B) * (.17 + .78 * f); h = (T - B) * .78 / n * .47; w = .0082 * (1 - .25 * smooth(.5, .8, d)); P += [] if (i, j) in ((0, 1), (1, 1), (1, 2), (2, 2)) else [poly('sp', [(d + .005, y + h), (d + w, y - h * .05), (d - .003, y - h), (d - w, y + h * .05)], 'body')]
        return P
    def fin(u, r, k, d, y, R, mk): c = grad(r, [(0, '#2f9488'), (.6, '#3fa89c'), (1, '#6cc8b8')]); put(c, k, '#1c5f66', .6); return put(c, mk, '#8fe4e8')
    def tail(u, r, k, d, y, R, mk): c = grad(r, [(0, '#3aa294'), (1, '#1f6a70')]); put(c, k, '#164e58', .5); return put(c, mk, '#f2f03a')
    pal = lambda u, r, k, d, y, R, mk: grad(r, [(0, '#7cc8ac'), (1, '#d8ecc8')])
    fins = [dict(name='dorsal', root=('top', .275, .825, .012), rel=[(0, .010, .014), (.12, .022, .030), (.45, .030, .036), (.68, .044, .050), (.86, .072, .062), (.95, .078, .050), (1, .058, .020)], n=10, u1=(0, .12, .6, .88, 1), margin=.88, rows=(0, 1), paint=fin, bend=-.03, wave=(.005, 1.4, 0), dark=1.0),
            dict(name='anal', root=('bot', .575, .825, .012), rel=[(0, .020, .026), (.3, .042, .050), (.7, .072, .064), (.92, .080, .050), (1, .056, .018)], n=7, n1=2, margin=.88, rows=(0, 1), paint=fin, bend=.03, wave=(.005, 1.1, .2), dark=1.0),
            dict(name='tail', root=[(0, .850, .085), (1, .850, -.066)], tip=[(0, .950, .112), (.15, .980, .084), (.33, .996, .046), (.5, 1.0, .009), (.67, .996, -.028), (.85, .980, -.066), (1, .950, -.094)], n=8, u1=(0, .33, .67, 1), margin=.80, margin1=.80, rows=(0, 1), paint=tail, bend=lambda u: .03 * (2 * u - 1), wave=(.005, 1, .1), dark=1.0),
            dict(name='pelvic', frame=(.440, -.150, 10, 14, 12, .08), root=[(0, 0, .014), (1, 0, -.014)], tip=[(0, .160, .002), (.3, .140, -.022), (.65, .096, -.036), (1, .044, -.030)], n=4, n1=1, rows=(0, 1), paint=pal, wave=(.004, .8, 0)),
            dict(name='pectoral', mask=1, frame=(.365, -.030, 34, -14, 22, .10), root=[(0, 0, .024), (1, 0, -.026)], tip=[(0, .170, .052), (.25, .190, .016), (.55, .165, -.030), (1, .080, -.056)], n=5, n1=1, rows=(0, .5, 1), paint=pal, wave=(.005, .9, .1))]
    ML = np.array(U((-.004, -.018), (.030, -.030), (.062, -.045), (.092, -.060))); mc = curve(ML, 40)
    def bump(P): D, i, t, _ = segdist(P, mc[:-1], mc[1:]); a = (i + t) / 39; return (.0150 * np.exp(-((D - .017) / .011) ** 2) - .0040 * np.exp(-((D - .040) / .008) ** 2)) * smooth(1.0, .72, a) * (.45 + .55 * smooth(.0, .028, P[:, 0]))
    LZ = np.array(U((-.03, .030), (.012, .022), (.036, .012), (.066, -.006), (.094, -.024), (.112, -.046), (.112, -.066), (.098, -.084), (.070, -.086), (.040, -.076), (.016, -.062), (-.03, -.060)))
    return dict(body=body, paint=paint, pats=pats, fins=fins, bump=bump, eye=(.2030, .0985, .0195), iris=dict(rim='#2a7c88', out='#e8c24a', mid='#ffe07a', shade=.3, far='#0c1a20', **{'in': '#fff2b0'}), pupil=.48, mouth=[tuple(p) for p in ML], mouthh=.006, mouthw=.0032, lip=.2, gill=U((.300, .140), (.322, .092), (.330, .030), (.318, -.036), (.285, -.090)), gillh=.0030, gillw=.0024, silver=.24, grain=.04, addfill=U((.125, -.082), (.165, -.094), (.205, -.098), (.245, -.100), (.290, -.096), (.205, -.078), (.255, -.074), (.330, -.070)), mesh={0: (26, .075, 3), 1: (8, .5, 1)})

@species
def lionfish(lod):
    st = .075 if lod == 0 else .30; BR, WH = '#74260f', '#f8ece0'
    body = Body(0.004, [(.012, .035), (.035, .066), (.060, .093), (.078, .118), (.100, .134), (.125, .146), (.155, .167), (.195, .191), (.245, .209), (.31, .216), (.38, .211), (.45, .195), (.52, .168), (.585, .138), (.65, .107), (.71, .083), (.752, .076)], [(.010, -.016), (.035, -.034), (.070, -.050), (.115, -.065), (.165, -.080), (.22, -.093), (.29, -.102), (.37, -.103), (.45, -.093), (.53, -.077), (.60, -.060), (.66, -.047), (.71, -.040), (.752, -.040)],
                [(.008, .020), (.035, .044), (.08, .064), (.14, .078), (.22, .084), (.32, .076), (.45, .057), (.57, .037), (.67, .021), (.73, .011), (.758, .004)], .50, 1.02, 1.02, lam=.15)
    LW = [((.196, .200), (.222, .150), (.246, .090), (.258, .030)), ((.236, .215), (.270, .150), (.290, .070), (.292, -.010), (.276, -.080)), ((.278, .222), (.312, .140), (.328, .050), (.322, -.040), (.306, -.110)), ((.326, .222), (.354, .140), (.364, .050), (.358, -.040), (.346, -.110)), ((.374, .220), (.396, .130), (.402, .040), (.394, -.050), (.384, -.110)), ((.424, .210), (.438, .120), (.440, .040), (.432, -.050), (.424, -.105)), ((.474, .195), (.482, .110), (.480, .030), (.472, -.050), (.466, -.100)), ((.522, .176), (.526, .100), (.522, .020), (.512, -.090)), ((.570, .152), (.570, .080), (.564, .010), (.556, -.080)), ((.618, .130), (.616, .060), (.610, -.070)), ((.664, .108), (.660, .040), (.656, -.060)), ((.708, .092), (.704, .020), (.702, -.050))]
    HW = [((.118, .152), (.136, .110), (.160, .068), (.182, .020), (.186, -.030)), ((.158, .176), (.180, .128), (.206, .078), (.222, .030), (.222, -.020)), ((.098, .078), (.118, .044), (.138, .000), (.142, -.040), (.134, -.080)), ((.072, .086), (.082, .044), (.096, .004), (.098, -.030), (.090, -.070)), ((.044, .078), (.056, .040), (.064, .004)), ((.022, .050), (.034, .018))]
    def paint(d, y, v, R):
        c = grad(v, [(-1, '#c98a72'), (-.6, '#94432a'), (0, BR), (1, '#601c0c')]); put(c, smooth(.19, .06, d), '#9c4226', .7)
        if lod: put(c, d >= 0, WH, .23)
        return put(c, R == 'w', WH)
    def pats(l):
        if l: return []
        return [stripe('w', P, .0062 if i % 2 else .0050, st, 'body', taper=(0, .5)) for i, P in enumerate(LW)] + [stripe('w', P, .0050, .055, 'body', taper=(.3, .9)) for P in HW]
    def ray(u, r, k, d, y, R, mk):
        if lod: return grad(r, [(0, '#986654'), (1, '#c8a898')])
        c = np.tile(H('#8a6352'), (len(u), 1)); m = np.asarray(mk, int) % 2 == 1; put(c, k & ~m, '#fff4ea'); return put(c, k & m, '#4a1a10')
    def pel(u, r, k, d, y, R, mk): c = grad(r, [(0, '#8a3a22'), (.5, '#5a2214'), (1, '#6e3424')]); return put(c, k & (np.asarray(mk, int) % 2 == 1), '#f2dccc', .8) if lod == 0 else c
    fins = [dict(name='soft dorsal', root=('top', .528, .712, .010), tip=[(0, .592, .245), (.2, .648, .282), (.4, .708, .302), (.58, .752, .282), (.76, .776, .232), (.9, .772, .176), (1, .742, .120)], n=5, u1=(0, .4, .8, 1), cuts=(.28, .46, .64, .82), rows=(0, 1), paint=ray, trans=(.6, .92), wave=(.006, 1.2, 0), dark=1.0, cor=.2),
            dict(name='anal', root=('bot', .508, .700, .010), tip=[(0, .528, -.150), (.2, .572, -.214), (.42, .626, -.246), (.62, .682, -.234), (.8, .722, -.186), (.92, .732, -.130), (1, .722, -.082)], n=4, u1=(0, .45, 1), cuts=(.30, .52, .76), rows=(0, 1), paint=ray, trans=(.6, .92), wave=(.006, 1.0, .2), dark=1.0, cor=.2),
            dict(name='tail', root=[(0, .736, .070), (1, .736, -.034)], tip=[(0, .918, .158), (.14, .962, .128), (.32, .992, .076), (.5, 1.0, .018), (.68, .992, -.040), (.86, .962, -.092), (1, .918, -.122)], n=6, u1=(0, .33, .67, 1), cuts=(.22, .40, .58, .78), rows=(0, 1), paint=ray, trans=(.6, .92), wave=(.006, 1, .1), dark=1.0, cor=.2),
            dict(name='pelvic', frame=(.268, -.092, 16, 44, 10, .06), root=[(0, 0, .016), (1, 0, -.016)], tip=[(0, .240, .034), (.25, .262, .008), (.55, .226, -.040), (.8, .150, -.062), (1, .070, -.050)], n=3, n1=1, cuts=(.62,), rows=(0, 1), paint=pel, trans=(.4, .7), wave=(.006, .8, 0), dark=1.0)]
    B0 = [(.168, -.020, .105, -.2), (.194, .008, .150, .4), (.224, .046, .190, -.6), (.257, .078, .222, .7), (.292, .108, .240, -.8), (.327, .132, .248, .9), (.362, .150, .244, -.9), (.397, .160, .230, .8), (.432, .164, .208, -.7), (.466, .160, .178, .6), (.498, .146, .142, -.5)]  # d of the ray's base, how far back, height, sideways tilt
    def extra(acc, sp, l):
        b = sp['body']; un = lambda a: a / np.linalg.norm(a)
        for i, (d, bk, h, lean) in enumerate(B0):
            if l and i in (0, 3, 6): continue
            y0 = float(b.prof(d)[0]) - .012; t = np.array([0, 1.0]) if l else np.array([0, .16, .33, .50, .67, .84, 1.0]) if 0 < i < 10 else np.array([0, .22, .46, .72, 1.0]); X = lean * .055 * t ** 1.5; D = d + bk * (.55 * t + .45 * t ** 2); Y = y0 + (h + .012) * (t + .10 * t * (1 - t)); P = np.stack([X, Y, .5 - D], -1); s = un(np.array([0, -bk - .02, -h])); m = np.sign(lean) * np.clip(t, 0, 1) ** 1.5 * (.78 + .22 * abs(lean))
            if l: blade(acc.add, P, s, .003, [.010, .012], .0015, ['#c79a88' if i % 2 else '#8f4430'], m, prism=False)
            else: blade(acc.add, P, s, np.interp(t, [0, 1], [.0045, .0030]), np.interp(t, [0, .16, .5, .84, 1], [.013, .010, .013, .017, .006]), np.interp(t, [0, 1], [.0048, .0022]), [BR, WH] if i % 2 else [BR, WH, '#8a3820'], m)
        # pectoral fins: nine rays spread like a fan, with membrane in the inner half, separate in the outer half
        nr = 8 if l == 0 else 5; f = np.linspace(0, 1, nr); O, _ = b.at(.205 + .030 * np.sin(f * np.pi), .058 - .140 * f); O[:, 0] -= .006; fi = np.radians(28 - 106 * f); al = np.radians(np.interp(f, [0, .5, 1], [50, 58, 52])); L = np.interp(f, [0, .15, .4, .7, 1], [.44, .47, .42, .32, .20])
        dr = np.stack([np.cos(fi) * np.sin(al), np.sin(fi) * np.sin(al), -np.cos(al)], -1); tg = np.gradient(dr, axis=0); tg = np.array([un(a - q * (a @ q)) for a, q in zip(tg, dr)]); rs = np.array([0, .22, .42, .62, .82, 1.0]) if l == 0 else np.array([0, .5, 1.0])
        C = O[:, None] + L[:, None, None] * (dr[:, None] * rs[None, :, None] + np.array([0, -.05, -.16]) * (rs ** 2)[None, :, None]); w = np.interp(rs, [0, .22, .5, .8, 1], [.0065, .0085, .0125, .0145, .0040]); mz = rs ** 1.4 * .95
        if l == 0:
            for i in range(nr): blade(acc.both, C[i], tg[i], w, w, .0022, [WH, BR, WH, BR, WH] if i % 2 else [BR, WH, BR, WH, BR], mz, tag='pectoral', prism=False)
            for i in range(nr - 1):  # the membrane reaches 62% of the rays, its outer edge curving in
                a, c = C[i, [0, 2, 3]], C[i + 1, [0, 2, 3]]; n = np.cross(C[i, 2] - C[i, 0], tg[i]); n = un(n) * (1 if n[2] > 0 else -1); e = (a[2] + c[2]) / 2 * .62 + (a[1] + c[1]) / 2 * .38; V = np.array([a[0], a[1], a[2], e, c[2], c[1], c[0]]); cl = np.array([H('#5a1a0c'), H('#94533c'), H('#c99a84'), H('#c99a84'), H('#c99a84'), H('#94533c'), H('#5a1a0c')]); q = np.array([0, .42, .62, .55, .62, .42, 0]) ** 1.4 * .95
                for sg in (1, -1): acc.both(V + n * sg * .0008, np.tile(n * sg, (7, 1)), cl, np.stack([np.full(7, .5), np.full(7, .85), q, np.zeros(7)], -1), [(0, 1, 5), (0, 5, 6), (1, 2, 3), (1, 3, 5), (3, 4, 5)], 'pectoral')
        else:
            for i in range(nr):
                n = un(np.cross(C[i, 1] - C[i, 0], tg[i])); g = (L[i] * .5) * .30; V = np.array([C[i, 0], C[i, 1] - tg[i] * g, C[i, 2], C[i, 1] + tg[i] * g])
                for sg in (1, -1): acc.both(V + n * sg * .0008, np.tile(n * sg, (4, 1)), H('#dcc2b2' if i % 2 else '#9c5c48'), np.stack([np.full(4, .5), np.full(4, .8), np.array([0, .4, .95, .4]), np.zeros(4)], -1), [(0, 1, 2), (0, 2, 3)], 'pectoral')
        if l == 0:  # tentacles above the eyes, barbels around the mouth
            E, n = b.at(.096, .126); blade(acc.both, E[0] + np.array([[0, -.004, 0], [.012, .026, -.004], [.018, .054, -.012], [.020, .074, -.024]]), np.array([0, 0, -1.0]), .003, [.004, .006, .010, .004], .0014, [BR, WH, BR], 0, tag='barbels', prism=False)
    return dict(body=body, paint=paint, pats=pats, fins=fins, extra=extra, eye=(.0935, .1020, .0235), iris=dict(rim='#4a180e', out='#9c5a40', mid='#e2c4b0', shade=.2, far='#120a08', lid='#8a3a24', **{'in': '#8a4a34'}), pupil=.60, neye=10, orbit=.26, lift=.16, mouth=[(0, .004), (.022, .000), (.046, -.010), (.066, -.022)], mouthh=.005, mouthw=.0034, lip=.35, gill=[(.168, .062), (.200, .034), (.208, -.008), (.194, -.048), (.164, -.072)], gillh=.0030, gillw=.0020, silver=.14, grain=.06, mesh={0: (22, .080, 2), 1: (8, .6, 1)})

# ---------------------------------------------------------------- test pictures
def sheet(path, obs, cols, yaw=0, el=0, size=(1400, 900), cell=(1.12, 0.62), fov=16, roll=0):
    cp = []
    for i, o in enumerate(obs):
        q = o.copy(); bpy.context.scene.collection.objects.link(q); q.location = Vector(to_b(np.array([0, -(i // cols) * cell[1], -(i % cols) * cell[0]]))); q.rotation_euler = (0, math.radians(roll), math.radians(yaw)); cp.append(q)
    bpy.context.view_layer.update(); v = np.concatenate([to_g(np.array([q.matrix_world @ p.co for p in q.data.vertices])) for q in cp]); lo, hi = v.min(0), v.max(0); W, H_ = hi[2] - lo[2], hi[1] - lo[1]; asp = size[0] / size[1]; t = math.tan(math.radians(fov) / 2); D = max(W / 2 / t * 1.04 + 0.3, H_ / 2 / (t / asp) * 1.06 + 0.3)
    preview(path, cp, views=(('side', 90, el),), size=size, cols=1, fov=fov, dist=D, target=(lo + hi) / 2)
    for q in cp: bpy.data.objects.remove(q)

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []; kv = dict(x.split('=', 1) for x in a if '=' in x); fl = [x for x in a if '=' not in x]; names = [n for x in fl for n in x.split(',') if n in SPECIES] or list(SPECIES)
    reset(); lods = [int(c) for c in kv.get('lod', '01')]; O = {(n, l): build(n, l) for n in names for l in lods}
    if 'export' in kv: export(kv['export'], list(O.values()))
    if 'export' in fl: assert len(O) == 2 * len(SPECIES), 'exporting into the game needs every species at both levels'; export(os.path.join(MODELS, 'fish.glb'), list(O.values()))
    c = int(kv.get('cols', 2)); cell = tuple(float(x) for x in kv.get('cell', '1.12,.62').split(','))
    if 'side' in kv: sheet(kv['side'], [O[n, lods[0]] for n in names], c, 0, float(kv.get('el', 0)), cell=cell)
    if 'q' in kv: sheet(kv['q'], [O[n, lods[0]] for n in names], c, float(kv.get('yaw', 42)), float(kv.get('el', 12)), cell=cell)
    if 'one' in kv: [preview(f"{kv['one']}{n}.png", [O[n, lods[0]]], views=(('side', 90, 0), ('angled', float(kv.get('yaw1', 38)), 14), ('front', 0, 4), ('top', 90, 89.5)), size=(1400, 900), dist=float(kv['dist']) if 'dist' in kv else None) for n in names]
    if 'head' in kv: [preview(f"{kv['head']}{n}.png", [O[n, lods[0]]], views=(('side', 90, 0), ('angled', 42, 10)), size=(1400, 700), dist=float(kv.get('hd', 1.05)), target=(0, float(kv.get('hy', 0)), float(kv.get('hz', .27)))) for n in names]
    if 'front' in kv: sheet(kv['front'], [O[n, lods[0]] for n in names], int(kv.get('fcols', c)), 90, float(kv.get('fel', 4)), cell=tuple(float(x) for x in kv.get('fcell', '.62,.62').split(',')))
    if 'top' in kv: sheet(kv['top'], [O[n, lods[0]] for n in names], c, 0, 0, cell=tuple(float(x) for x in kv.get('tcell', '1.12,.40').split(',')), roll=90)
    if 'far' in kv: sheet(kv['far'], [O[n, 1] for n in names], c, float(kv.get('yaw', 0)), float(kv.get('el', 0)), cell=cell)
