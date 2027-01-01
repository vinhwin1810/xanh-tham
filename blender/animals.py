"""Shared tools for the large animals (whale, turtle, manta, shark, dolphin, ray, moray). One file per animal, run:
  Blender --background --factory-startup --python blender/whale.py -- [view|export] [view names...]
How they are sculpted: the body is a grid of RINGS x COLUMNS (columns follow the line of the mouth and the folds); holes are cut in the body and the fins are pulled out from the rim of each hole (one skin, rounded roots);
eyes / bumps / barnacles / scars are "patches" projected onto the body, and the normals at their edge are taken from the body so that no seam shows.
Coordinates: the game's (+Y up, +Z nose). d = distance from the nose towards the tail."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

SHOT = DRAFT
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

# ---------- maths ----------
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def dot(a, b): return (np.asarray(a) * np.asarray(b)).sum(-1, keepdims=True)
def lerp(a, b, t): return a + (b - a) * t
def bump(x): x = np.clip(np.abs(np.asarray(x, float)), 0, 1); return (1 - x * x) ** 2          # a round bump, 1 in the middle, 0 at |x|=1

def spline(xs, ys, warp=None):
    """A smooth cubic curve (C2) through the given points. warp=np.sqrt for the outline of a blunt nose."""
    w = warp or (lambda v: v); X = w(np.asarray(xs, float)); Y = np.asarray(ys, float); n = len(X); h = np.diff(X); A = np.eye(n); r = np.zeros(n)
    for i in range(1, n - 1): A[i, i - 1] = h[i - 1]; A[i, i] = 2 * (h[i - 1] + h[i]); A[i, i + 1] = h[i]; r[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    m = np.linalg.solve(A, r)
    def f(x):
        x = np.clip(w(np.maximum(np.asarray(x, float), xs[0])), X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, n - 2); a = (X[i + 1] - x) / h[i]; b = 1 - a
        return a * Y[i] + b * Y[i + 1] + ((a ** 3 - a) * m[i] + (b ** 3 - b) * m[i + 1]) * h[i] ** 2 / 6
    return f

def mono(xs, ys, warp=None):
    """Like spline but it never overshoots (pchip): for lines with a sharp bend."""
    w = warp or (lambda v: v); X = w(np.asarray(xs, float)); Y = np.asarray(ys, float); h = np.diff(X); s = np.diff(Y) / h; m = np.zeros(len(X)); m[0], m[-1] = s[0], s[-1]
    for i in range(1, len(X) - 1):
        if s[i - 1] * s[i] > 0: a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = (a + b) / (a / s[i - 1] + b / s[i])
    def f(x):
        x = np.clip(w(np.maximum(np.asarray(x, float), xs[0])), X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); t = (x - X[i]) / h[i]
        return (1 + 2 * t) * (1 - t) ** 2 * Y[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * Y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1]
    return f

def quarter(a, b, n, k=300):
    """a quarter superellipse from (0,b) to (a,0): n=2 is an ellipse, n>2 is squarer, n<2 is more pointed"""
    t = np.linspace(0, np.pi / 2, k); return np.stack([a * np.sin(t) ** (2 / n), b * np.cos(t) ** (2 / n)], -1)
def by_arc(P, g):
    """Resamples the polyline P at the length fractions g (0..1)"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s /= s[-1]; return np.stack([np.interp(g, s, P[:, k]) for k in range(P.shape[1])], -1)

# ---------- meshes ----------
class Skin:
    """Collects vertices, quads and triangles. The diagonal of each quad is chosen later, to be as flat as possible."""
    def __init__(s): s.V = np.zeros((0, 3)); s.Q = []; s.T = []
    def add(s, P): i = len(s.V); s.V = np.vstack([s.V, np.asarray(P, float)]); return np.arange(i, i + len(P))
    def grid(s, rings, ts, skip=()):
        """rings: closed loops (arrays of indices) from nose to tail; ts: column parameter 0..2 (0 = top of the back, 1 = middle of the belly). skip: cells (i, j) left empty"""
        skip = set(skip)
        for i in range(len(rings) - 1):
            A, B, ta, tb = rings[i], rings[i + 1], ts[i], ts[i + 1]
            if len(A) == len(B) and np.allclose(ta, tb):
                n = len(A); s.Q += [(A[j], A[(j + 1) % n], B[(j + 1) % n], B[j]) for j in range(n) if (i, j) not in skip]
            else: s.T += stitch(A, ta, B, tb)
    def fan(s, ring, tip, flip=False):
        n = len(ring); s.T += [((tip, ring[j], ring[(j + 1) % n]) if flip else (tip, ring[(j + 1) % n], ring[j])) for j in range(n)]
    def tris(s):
        T = [np.asarray(s.T, int).reshape(-1, 3)]
        if s.Q:
            Q = np.asarray(s.Q, int); a, b, c, d = (s.V[Q[:, k]] for k in range(4)); N = lambda p, q, r: unit(np.cross(q - p, r - p))
            f1 = (N(a, b, c) * N(a, c, d)).sum(1); f2 = (N(a, b, d) * N(b, c, d)).sum(1); l1 = np.linalg.norm(c - a, axis=1); l2 = np.linalg.norm(d - b, axis=1); u = (f1 - f2 + 0.04 * (l2 - l1) / (l1 + l2 + 1e-9)) > 0
            T += [Q[u][:, [0, 1, 2]], Q[u][:, [0, 2, 3]], Q[~u][:, [0, 1, 3]], Q[~u][:, [1, 2, 3]]]
        return np.concatenate(T)

def stitch(A, ta, B, tb):
    """Stitches two closed loops with different numbers of columns"""
    na, nb = len(A), len(B); ta = np.r_[ta, ta[0] + 2]; tb = np.r_[tb, tb[0] + 2]; i = j = 0; out = []
    while i < na or j < nb:
        if j >= nb or (i < na and ta[i + 1] <= tb[j + 1] + 1e-9): out.append((A[i % na], A[(i + 1) % na], B[j % nb])); i += 1
        else: out.append((A[i % na], B[(j + 1) % nb], B[j % nb])); j += 1
    return out

def hole(rings, i0, i1, j0, j1):
    """A hole cut in the body grid: rings i0..i1, columns j0..j1 (negative j = the -X half). Returns the rim of the hole (along j0 from front to back, down, along j1 from back to front, up) and the cells to leave out."""
    n = len(rings[i0]); g = lambda i, j: rings[i][j % n]
    L = [g(i, j0) for i in range(i0, i1)] + [g(i1, j) for j in range(j0, j1)] + [g(i, j1) for i in range(i1, i0, -1)] + [g(i0, j) for j in range(j1, j0, -1)]
    return np.array(L), [(i, j % n) for i in range(i0, i1) for j in range(j0, j1)]

def foil_map(n1, n2, ca=0.07, cb=0.94, p=1.3):
    """Fits the rim of the hole (n1 segments along, n2 across) to a wing section: each point has (c = position from the leading edge 0 to the trailing edge 1, sd = +1 upper side, -1 lower side)"""
    c = ca + (cb - ca) * (np.arange(n1 + 1) / n1) ** p; f = np.linspace(1, -1, n2 + 1)[1:-1]; te = 1 - (1 - cb) * f ** 2; le = ca * f ** 2
    return np.r_[c, te, c[::-1], le], np.r_[np.ones(n1 + 1), np.sign(np.round(f, 6)), -np.ones(n1 + 1), -np.sign(np.round(f, 6))]
def foil(le, te, up, th, c, sd, camber=0.0, edge=0.0):
    """Wing section: round leading edge, thin trailing edge. th = greatest thickness, edge = thickness at the trailing edge"""
    h = 5 * (0.2969 * np.sqrt(c) - 0.1260 * c - 0.3516 * c ** 2 + 0.2843 * c ** 3 - 0.1036 * c ** 4); le, te, up = (np.asarray(v, float) for v in (le, te, up))
    return le + (te - le) * c[:, None] + up * (sd * (h * th + edge * 0.5 * c) + camber * 4 * c * (1 - c))[:, None]

def limb(P0, N0, secs, fil=4, k0=1.0, k1=1.0, tip=None):
    """Pulls a fin out of the rim P0 (body normals N0): fil rounded loops tangent to the skin, then the sections secs, then the tip.
    Returns (new vertices, faces; indices 0..M-1 are the rim, and which loop each new vertex belongs to)"""
    M = len(P0); P1 = secs[0]; D = np.linalg.norm(P1 - P0, axis=1, keepdims=True); T0 = P1 - P0; T0 = unit(T0 - N0 * dot(T0, N0)) * D * k0; T1 = unit(unit(P1 - P1.mean(0)) * 0 + (secs[1] - secs[0])) * D * k1; R = []
    for q in range(1, fil + 1):
        t = q / (fil + 1); R.append((1 + 2 * t) * (1 - t) ** 2 * P0 + t * (1 - t) ** 2 * T0 + t * t * (3 - 2 * t) * P1 + t * t * (t - 1) * T1)
    R += list(secs); V = np.concatenate(R + [np.asarray([secs[-1].mean(0) if tip is None else tip], float)]); F = []
    for r in range(len(R)):
        for k in range(M): k2 = (k + 1) % M; F.append((r * M + k, (r + 1) * M + k, (r + 1) * M + k2, r * M + k2))
    e = len(R) * M; T = [(e + k, e + M, e + (k + 1) % M) for k in range(M)]
    return V, F, T, np.r_[np.repeat(np.arange(len(R)), M), len(R)]

def plug(sk, loop, new, F, T, flip=False):
    """Attaches a fin (the result of limb) to the body mesh. flip = the mirrored copy for the -X side"""
    M = len(loop); ids = sk.add(new); m = np.r_[loop, ids]
    sk.Q += [tuple(m[list(f[::-1] if flip else f)]) for f in F]; sk.T += [tuple(m[list(t[::-1] if flip else t)]) for t in T]; return ids

def vnormals(V, T):
    """Vertex normals, weighted by angle"""
    P = [V[T[:, k]] for k in range(3)]; fn = np.cross(P[1] - P[0], P[2] - P[0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20; N = np.zeros_like(V)
    for k in range(3):
        a, b = unit(P[(k + 1) % 3] - P[k]), unit(P[(k + 2) % 3] - P[k]); np.add.at(N, T[:, k], fn * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return unit(N)
def centroid(V, T): a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; v = (a * np.cross(b, c)).sum(1) / 6; return (v[:, None] * (a + b + c) / 4).sum(0) / v.sum(), v.sum()

# ---------- patches ----------
class Surf:
    """The body surface that patches are projected onto: returns position, normal, colour and _MAT interpolated right where it is hit"""
    def __init__(s, V, T, N, C, M): s.V, s.T, s.N, s.C, s.M = V, T, N, C, M; s.b = BVHTree.FromPolygons([Vector(p) for p in V], [tuple(int(i) for i in t) for t in T], all_triangles=True)
    def _at(s, h):
        if h[0] is None: return None
        p, t = np.array(h[0]), s.T[h[2]]; a, b, c = s.V[t]; n = np.cross(b - a, c - a); A = n @ n + 1e-30; w = np.array([n @ np.cross(c - b, p - b), n @ np.cross(a - c, p - c), n @ np.cross(b - a, p - a)]) / A; w = np.clip(w, 0, 1); w /= w.sum()
        return p, unit(w @ s.N[t]), w @ s.C[t], w @ s.M[t]
    def near(s, p): return s._at(s.b.find_nearest(Vector(p)))
    def ray(s, o, d, dist=50): return s._at(s.b.ray_cast(Vector(o), Vector(unit(d)), dist))

def patch(sf, p, n, fwd, rings, seg=8, sink=0.002, lift=0.5, phase=0.0, flush=1):
    """A concentric patch around p on the surface sf. rings: from outside to inside, each loop is (off (seg,2) or (a, b), height). The last loop can be ((0,0), height) = a single point.
    off is measured along (fwd, the perpendicular to fwd on the skin, whichever side has more +Y). flush = how many outer loops keep the skin's normals + AO (so that the edge does not show)."""
    n = unit(n); fwd = unit(np.asarray(fwd, float) - n * np.dot(fwd, n)); up = np.cross(fwd, n); up = -up if up[1] < -1e-6 else up; sg = np.dot(np.cross(fwd, up), n) > 0; a = np.arange(seg) / seg * 2 * np.pi + phase; V, C, M, N, R, O = [], [], [], [], [], []; idx = []
    for r, (off, h) in enumerate(rings):
        off = np.asarray(off, float); pt = off.ndim == 1 and abs(off).max() < 1e-9
        if off.ndim == 1: off = np.stack([np.cos(a) * off[0], np.sin(a) * off[1]], -1)
        if pt: off = np.zeros((1, 2))
        h = np.broadcast_to(np.asarray(h, float), (len(off),)); i0 = len(V); idx.append(np.arange(i0, i0 + len(off)))
        for o, hh in zip(off, h):
            q = p + fwd * o[0] + up * o[1]; hit = sf.ray(q + n * lift, -n, lift * 2.2) or (q, n, *sf.near(q)[2:])
            V.append(hit[0] + hit[1] * (hh - (sink if r == 0 else 0))); C.append(hit[2]); M.append(hit[3]); N.append(hit[1] if r < flush else (np.nan,) * 3); R.append(r); O.append(o)
    T = []
    for r in range(len(idx) - 1):
        A, B = idx[r], idx[r + 1]
        for j in range(seg):
            k = (j + 1) % seg; f = [(A[j], A[k], B[0])] if len(B) == 1 else [(A[j], A[k], B[k]), (A[j], B[k], B[j])]; T += f if sg else [t[::-1] for t in f]
    return dict(V=np.array(V), T=np.array(T), C=np.array(C), M=np.array(M), N=np.array(N), R=np.array(R), O=np.array(O), K=np.array(R) < flush)

def strip(sf, pts, nrm, wid, h=0.005, col=None, k=0.6):
    """A scar: a thin strip pointed at both ends, lying flat on the skin. pts (K,3) points near the skin, nrm pointing outwards"""
    P, N, C, M = [], [], [], []
    for p, n in zip(pts, nrm):
        r = sf.ray(p + n * 0.4, -n, 0.9) or sf.near(p); P.append(r[0]); N.append(r[1]); C.append(r[2]); M.append(r[3])
    P, N, C, M = map(np.array, (P, N, C, M)); t = unit(np.gradient(P, axis=0)); s = unit(np.cross(N, t)); K = len(P); w = wid * np.sin(np.linspace(0.06, np.pi - 0.06, K)) ** 0.7; V = np.concatenate([P + s * w[:, None] + N * h, P - s * w[:, None] + N * h])
    T = [q for i in range(K - 1) for q in ((i, i + K, i + K + 1), (i, i + K + 1, i + 1))]; C = np.concatenate([C, C]); M = np.concatenate([M, M]); N = np.concatenate([N, N])
    T = np.array(T); a, b, c = V[T[0]]; T = T if np.dot(np.cross(b - a, c - a), N[0]) > 0 else T[:, ::-1]
    if col is not None: C[:, :3] = mix(C[:, :3], col, k)
    return dict(V=V, T=T, C=C, M=M, N=N, K=np.ones(len(V), bool))

def ball(c, r, axis, up, rings, seg=16):
    """The pupil: a spherical cap seen along axis. rings: [(angle in degrees, radius across x along, colour, roughness)] from the centre outwards"""
    axis = unit(axis); up = unit(np.asarray(up, float) - axis * np.dot(up, axis)); sd = np.cross(up, axis); a = np.arange(seg) / seg * 2 * np.pi; V, C, M = [c + axis * r], [(*rings[0][1], 1)], [(rings[0][2], 0, 0, 0)]
    for g, col, ro, *ov in rings[1:]:
        o = ov[0] if ov else 1.0; g = math.radians(g)
        for t in a: q = g * (1 / math.sqrt((math.cos(t) / o) ** 2 + (math.sin(t)) ** 2)) if o != 1 else g; V.append(c + r * (axis * math.cos(q) + (sd * math.cos(t) + up * math.sin(t)) * math.sin(q))); C.append((*col, 1)); M.append((ro, 0, 0, 0))
    T = [(0, 1 + j, 1 + (j + 1) % seg) for j in range(seg)]
    for i in range(len(rings) - 2):
        A, B = 1 + i * seg, 1 + (i + 1) * seg
        for j in range(seg): k = (j + 1) % seg; T += [(A + j, B + j, B + k), (A + j, B + k, A + k)]
    V = np.array(V); T = np.array(T); q = V[T[0]]; T = T if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), axis) > 0 else T[:, ::-1]
    return dict(V=V, T=T, C=np.array(C, float), M=np.array(M, float), N=unit(V - c))

def socket(sk, loops, on, at, fwd, lids, seg):
    """An eye socket in one piece with the skin: joins the rim of the hole to the eyelid loops. loops = (rim on the +X side, on the -X side); on(p) -> (point on the smooth skin near p, normal) on the +X side; at = centre of the eye;
    lids = [(off (seg,2) along (forward, up), height[, k]), ...] from outside to inside; k = 0 measures the height from the skin, 1 from the tangent plane at the centre of the eye. Returns (centre, normal, forward, up, [vertices on +X, on -X])"""
    at, n = on(np.asarray(at, float)); f = unit(np.asarray(fwd, float) - n * np.dot(fwd, n)); u = unit(np.cross(f, n)); u = u * np.sign(u[1]); L = sk.V[loops[0]] - at; x, y = L @ f, L @ u; aL = np.arctan2(y, x); k = np.argsort(aL); o0 = lids[0][0]
    a0 = np.arctan2(o0[:, 1], o0[:, 0]); r0 = np.hypot(*o0.T); rl = np.interp(a0, aL[k], np.hypot(x, y)[k], period=2 * np.pi); lids = [(o0 * (lerp(r0, rl, .42) / r0)[:, None], 0)] + list(lids); P = []
    for lid in lids:
        off, h, k = (*lid, 0)[:3]
        for o, hh in zip(off, np.broadcast_to(h, (seg,))): pl = at + f * o[0] + u * o[1]; q, m = on(pl); P.append(lerp(q, pl, k) + unit(lerp(m, n, k)) * hh)
    P = np.array(P); out = []
    for s, lp in zip((1, -1), loops):
        M = np.array([s, 1, 1]); ids = sk.add(P * M); kr = np.argsort(a0 % (2 * np.pi)); kl = np.argsort(aL % (2 * np.pi)); F = stitch(lp[kl], aL[kl] / np.pi % 2, ids[:seg][kr], a0[kr] / np.pi % 2)
        for r in range(len(lids) - 1):
            for j in range(seg): A, B, j2 = r * seg, (r + 1) * seg, (j + 1) % seg; F += [(ids[A + j], ids[A + j2], ids[B + j2]), (ids[A + j], ids[B + j2], ids[B + j])]
        q = sk.V[list(F[-seg])]; w = np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n * M) > 0; sk.T += [t if w else t[::-1] for t in F]; out.append(ids)
    return at, n, f, u, out

def oval(A, B, seg, q=1.0, dy=0.0):
    """An oval (q > 1: pointed at both corners, like the slit of an eye)"""
    a = np.arange(seg) / seg * 2 * np.pi; return np.stack([A * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** q, B * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** q + dy], -1)
def updown(seg, u, d): a = np.arange(seg) / seg * 2 * np.pi; return d + (u - d) * smooth(-.45, .45, np.sin(a))   # height of the upper lid u and the lower lid d, changing smoothly at the corners

def voronoi(P, lo, hi):
    """Voronoi cells (clipped to a rectangle) of the seeds P (n,2): returns a list of counterclockwise polygons"""
    P = np.asarray(P, float); out = []
    for i, p in enumerate(P):
        poly = [np.array(q, float) for q in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        for j in np.argsort(((P - p) ** 2).sum(1))[1:28]:
            m, d = (p + P[j]) / 2, P[j] - p; new = []
            for a, b in zip(poly, poly[1:] + poly[:1]):
                sa, sb = np.dot(a - m, d), np.dot(b - m, d)
                if sa <= 0: new.append(a)
                if sa * sb < 0: new.append(a + (b - a) * sa / (sa - sb))
            poly = new
            if len(poly) < 3: break
        out.append(np.array(poly) if len(poly) >= 3 else None)
    return out

def scale_plate(poly, to3d, gap, h, c_out, c_in, mat, inner=.55, minr=.004, rim=.55):
    """One scale: a 2D polygon shrunk by gap and projected onto the skin by to3d(uv) -> (point, normal, the skin's _MAT, AO). Edge colour c_out, centre colour c_in."""
    c = poly.mean(0); e = np.roll(poly, -1, 0) - poly; ln = np.linalg.norm(e, axis=1); keep = ln > gap * .8; poly = poly[keep]
    if len(poly) < 3: return None
    c = poly.mean(0); r = np.linalg.norm(poly - c, axis=1)
    if r.mean() < minr: return None
    q = np.concatenate([c + (poly - c) * (1 - gap / r)[:, None]] + ([c + (poly - c) * inner * (1 - gap / r)[:, None]] if inner else []) + [c[None]]); n = len(poly); H = [to3d(x) for x in q]
    if any(x is None for x in H): return None
    m_ = len(q) - n; hh = np.r_[np.full(n, h * rim), np.full(m_, h)]; V = np.array([x[0] + x[1] * k for x, k in zip(H, hh)]); N = np.array([x[1] for x in H]); M = np.array([x[2] for x in H]); M[:, 0] = mat; C = np.concatenate([np.tile(c_out, (n, 1)), np.tile(c_in, (m_, 1))]); C = np.concatenate([C, np.array([[x[3]] for x in H])], 1); T = []
    for j in range(n): k = (j + 1) % n; T += [(j, k, n + k), (j, n + k, n + j), (n + j, n + k, 2 * n)] if inner else [(j, k, n)]
    T = np.array(T); w = np.cross(V[T[0][1]] - V[T[0][0]], V[T[0][2]] - V[T[0][0]]); T = T if np.dot(w, N[0]) > 0 else T[:, ::-1]
    return dict(V=V, T=T, C=C, M=M, N=N, K=np.ones(len(V), bool))

def merge_parts(ps):
    V, T, C, M, N, K, o = [], [], [], [], [], [], 0
    for p in ps:
        n = len(p['V']); K.append(p.get('K', np.zeros(n, bool))); V.append(p['V']); T.append(np.asarray(p['T']) + o); C.append(p['C']); M.append(p['M']); q = vnormals(p['V'], np.asarray(p['T'])); k = p.get('N'); N.append(q if k is None else np.where(np.isnan(k), q, k)); o += n
    return dict(V=np.concatenate(V), T=np.concatenate(T), C=np.concatenate(C), M=np.concatenate(M), N=np.concatenate(N), K=np.concatenate(K))

# ---------- finishing ----------
def ao(part, others=(), dist=0.5, samples=40, power=1.0):
    """Computes AO for one part (which other parts may cover) and writes it into C[:,3]"""
    a = mesh_obj('ao_a', part['V'], part['T']); b = [mesh_obj('ao_b', o['V'], o['T']) for o in others]; k = bake_ao(a, dist, samples, others=b, power=power)
    for o in (a, *b): m = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    q = part.get('K'); k = k if q is None else np.where(q, part['C'][:, 3], k); part['C'][:, 3] = k; return k   # K: vertices lying flat on the skin (edges of patches, scars) keep the AO of the body

def solid(name, part):
    """Creates the final object with its own normals"""
    ob = mesh_obj(name, part['V'], part['T'], part['C'], part['M']); ob.data.normals_split_custom_set_from_vertices([tuple(v) for v in to_b(part['N'])]); return ob

def ship(name, ob, info):
    """Exports the GLB and writes the measurements into animals.json"""
    export(os.path.join(MODELS, name + '.glb'), [ob]); f = os.path.join(MODELS, 'animals.json'); j = json.load(open(f)) if os.path.exists(f) else {}
    j[name] = {k: ([round(float(x), 4) for x in v] if hasattr(v, '__len__') else v) for k, v in info.items()}; json.dump(j, open(f, 'w'), indent=1, ensure_ascii=False); print('MEASURED', name, j[name])

def dress(ob, T, uv, n):
    """Attaches UVs (T,3,2), measured in pixels of an n x n image (y down), to the mesh; checks that the corner order still matches"""
    me = ob.data; k = len(me.loops); a = np.zeros(k, np.int32); me.loops.foreach_get('vertex_index', a); assert k == len(T) * 3 and (a.reshape(-1, 3) == np.asarray(T)).all(), 'Blender changed the order of the mesh'
    q = np.asarray(uv, float).reshape(-1, 2) / n; q[:, 1] = 1 - q[:, 1]; L = me.uv_layers.new(name='UVMap'); L.data.foreach_set('uv', q.astype(np.float32).ravel())
def vertex_paint(W, T, uv, colour, rough, lod=3):
    """Takes approximate colour and roughness for each vertex from the baked image (used while the image has not loaded yet)"""
    import paint; m1, m2 = paint.mips(colour), paint.mips(rough); u = np.asarray(uv).reshape(-1, 2); i = np.asarray(T).ravel(); l = np.full(len(u), float(lod)); c, r = paint.sample(m1, u[:, 0], u[:, 1], l), paint.sample(m2, u[:, 0], u[:, 1], l); n = np.bincount(i, minlength=len(W['V'])).clip(1)
    for k in range(3): W['C'][:, k] = np.bincount(i, weights=c[:, k], minlength=len(W['V'])) / n
    W['M'][:, 0] = np.bincount(i, weights=r[:, 0], minlength=len(W['V'])) / n
def export_uv(path, ob):
    """Like lib.export but with TEXCOORD_0"""
    bpy.ops.object.select_all(action='DESELECT'); ob.hide_set(False); ob.select_set(True); os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=True, export_attributes=True, export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True, export_normals=True, export_tangents=False, export_texcoords=True, export_materials='NONE', export_animations=False, export_skins=False, export_morph=False, export_extras=True); print('EXPORTED', path, os.path.getsize(path) // 1024, 'KB')
def note(name, info, folder=MODELS):
    """Writes one animal's measurements into animals.json and leaves the others untouched"""
    f = os.path.join(folder, 'animals.json'); j = json.load(open(f)) if os.path.exists(f) else {}; j[name] = {k: ([round(float(x), 4) for x in v] if hasattr(v, '__len__') else v) for k, v in info.items()}; json.dump(j, open(f, 'w'), indent=1, ensure_ascii=False); print('MEASURED', name, j[name])
