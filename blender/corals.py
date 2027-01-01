"""Corals, anemones, sponges, seaweed, rocks... of the reef -> raw/models/corals.glb
Run:  Blender --background --factory-startup --python blender/corals.py -- [kind ...] [--sheet DIR] [--far DIR] [--collage DIR] [--export [--out FILE]]
  no kind given = all of them.  --sheet: a picture of each kind.  --far: lod1 next to lod2, up close and at the real size of 25 pixels.  --collage: a picture of the whole reef.  --export: write the GLB (always with every kind), --out: write to another file.
Meshes are named <kind>_<variant>_lod0 / _lod1 / _lod2 (lod2: at most 90 triangles, for corals less than ~25 pixels tall). COLOR_0.rgb = a neutral light-and-dark map (the game multiplies in each coral's own colour), a = AO.
_MAT: x roughness, y translucency, z how much it sways (hard corals = 0), w = branch tips / growing edges (where the game mixes in the second colour).
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from mathutils.kdtree import KDTree
import openvdb as vdb

UP = np.array([0.0, 1.0, 0.0]); GOLD = np.pi * (3 - np.sqrt(5))

# ---------------------------------------------------------------- tools
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def perp(d, rng=None):
    """a unit vector perpendicular to d (random if rng is given)"""
    a = rng.normal(size=3) if rng is not None else (np.array([0.3, 0.1, 0.95]) if abs(d[1]) > 0.8 else UP)
    a = a - d * np.dot(a, d); return unit(a)
def tilt(d, ang, rng): return unit(d * np.cos(ang) + perp(d, rng) * np.sin(ang))
def resample(P, s):
    """points on the polyline P at the lengths s"""
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); return np.stack([np.interp(s, L, P[:, i]) for i in range(P.shape[1])], -1)
def plen(P): return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
def lerp(a, b, t): return a + (b - a) * t
def waves(rng, ks, amp):
    """a periodic function of angle: a sum of a few waves with different phases, amplitude falling with frequency"""
    ph = rng.random(len(ks)) * 2 * np.pi; am = np.array([amp * rng.uniform(0.6, 1.3) / (1 + 0.35 * i) for i in range(len(ks))])
    return lambda a: sum(am[i] * np.sin(k * np.asarray(a) + ph[i]) for i, k in enumerate(ks))

class Mesh:
    """collects pieces; each vertex carries: grey (light and dark), tip, sway, tr (translucency), rough"""
    KEYS = ('grey', 'tip', 'sway', 'tr', 'rough'); DEF = dict(grey=0.8, tip=0.0, sway=0.0, tr=0.0, rough=0.8)
    def __init__(s): s.V, s.F, s.A, s.N, s.n, s.info = [], [], [], [], 0, []
    def add(s, V, F, nrm=None, **kw):
        n = len(V); A = np.empty((n, 5))
        for i, k in enumerate(s.KEYS): A[:, i] = kw.get(k, s.DEF[k])
        s.V.append(np.asarray(V, float)); s.A.append(A); s.N.append(np.full((n, 3), np.nan) if nrm is None else np.asarray(nrm, float)); o = s.n; s.F += [tuple(i + o for i in f) for f in F]; s.n += n
    def tube(s, P, R, seg, apex=None, ell=None, side=None, bend=0.0, phase=0.0, jit=0.0, rng=None, **kw):
        """a tube along P with radius R; apex = an extra raised tip (metres) or None; ell = how flat it is; attributes are numbers or arrays per ring (plus one value for the tip)"""
        P = np.asarray(P, float); K = len(P); R = np.broadcast_to(np.asarray(R, float), (K,)); T = unit(np.gradient(P, axis=0))
        n = np.asarray(side, float) if side is not None else perp(T[0]); a = phase + np.arange(seg) / seg * 2 * np.pi; V = np.empty((K, seg, 3))
        ell = np.broadcast_to(np.asarray(1.0 if ell is None else ell, float), (K,)); ca, sa = np.cos(a), np.sin(a)
        for i in range(K):
            n = unit(n - T[i] * np.dot(n, T[i])); b = np.cross(T[i], n); r = R[i] * (1 + (rng.normal(size=seg) * jit if jit else 0))
            V[i] = P[i] + (r * ca * ell[i])[:, None] * n + (r * (sa + bend * (ca * ca - 0.5)))[:, None] * b
        V = V.reshape(-1, 3); F = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(K - 1) for j in range(seg)]
        if apex is not None: c = len(V); V = np.vstack([V, P[-1] + T[-1] * apex]); k = (K - 1) * seg; F += [(k + j, k + (j + 1) % seg, c) for j in range(seg)]
        at = {}
        for k_, v in kw.items():
            if np.ndim(v): v = np.asarray(v, float); e = np.repeat(v[:K], seg); at[k_] = np.append(e, v[-1]) if apex is not None else e
            else: at[k_] = v
        s.add(V, F, **at)
    def cone(s, p, d, h, r, seg=3, phase=0.0, **kw):
        """a small spike / nub: a base of seg sides + a tip, attributes (base, tip)"""
        n = perp(d); b = np.cross(d, n); a = phase + np.arange(seg) / seg * 2 * np.pi
        V = np.vstack([p + r * (np.cos(a)[:, None] * n + np.sin(a)[:, None] * b), p + d * h]); F = [(j, (j + 1) % seg, seg) for j in range(seg)]
        s.add(V, F, **{k: (np.append(np.full(seg, v[0]), v[1]) if np.ndim(v) else v) for k, v in kw.items()})
    def nub(s, p, d, h, r, w=0.45, seg=0, phase=0.0, **kw):
        """a stubby finger of 5 triangles: a 3-sided base, its top a short ridge (not pointed like cone); attributes (base, top)"""
        n0 = perp(d); b0 = np.cross(d, n0); n = np.cos(phase) * n0 + np.sin(phase) * b0; b = np.cross(d, n); c, q = 0.866 * r, 0.5 * r
        V = np.array([p - n * c - b * q, p + n * c - b * q, p + b * r, p + d * h - n * r * w, p + d * h * 0.96 + n * r * w]); s.add(V, [(0, 1, 4, 3), (1, 2, 4), (2, 0, 3), (2, 3, 4)], **{k: ([v[0]] * 3 + [v[1]] * 2 if np.ndim(v) else v) for k, v in kw.items()})
    def blade(s, P, W, side, **kw):
        """a thin blade with two real sides: along P, half width W, sideways direction side; attributes per node"""
        P = np.asarray(P, float); K = len(P); L, R = P - side * np.asarray(W)[:, None], P + side * np.asarray(W)[:, None]; V = np.concatenate([L, R, L, R]); F = []
        for i in range(K - 1): F += [(i, K + i, K + i + 1, i + 1), (3 * K + i, 2 * K + i, 2 * K + i + 1, 3 * K + i + 1)]
        s.add(V, F, **{k: np.tile(v, 4) if np.ndim(v) else v for k, v in kw.items()})
    def shell(s, G, th, close_u=False, rim_v=True, rim_u=True, attr=None):
        """a thin two-sided sheet from the grid G (Nu,Nv,3) (upper side = direction du x dv), thickness th (Nu,Nv). attr: dict of arrays (Nu,Nv)"""
        Nu, Nv = G.shape[:2]
        du = np.gradient(G, axis=0) if not close_u else (np.roll(G, -1, 0) - np.roll(G, 1, 0)) / 2
        N = unit(np.cross(np.gradient(G, axis=1), du)); B = G - N * np.asarray(th)[..., None]; V = np.concatenate([G.reshape(-1, 3), B.reshape(-1, 3)]); o = Nu * Nv; F = []; U = Nu if close_u else Nu - 1
        for i in range(U):
            i2 = (i + 1) % Nu
            for j in range(Nv - 1):
                a, b, c, d = i * Nv + j, i2 * Nv + j, i2 * Nv + j + 1, i * Nv + j + 1; F.append((a, d, c, b)); F.append((o + a, o + b, o + c, o + d))
            if rim_v: a, b = i * Nv + Nv - 1, i2 * Nv + Nv - 1; F.append((a, o + a, o + b, b))
        if rim_u and not close_u:
            for j in range(Nv - 1): F.append((j, o + j, o + j + 1, j + 1)); a = (Nu - 1) * Nv + j; F.append((a, a + 1, o + a + 1, o + a))
        s.add(V, F, **{k: np.concatenate([np.ravel(v), np.ravel(v)]) if np.ndim(v) else v for k, v in (attr or {}).items()})
    def arrays(s): return np.concatenate(s.V), s.F, np.concatenate(s.A)
    def tris(s): return sum(len(f) - 2 for f in s.F)

def make(name, m, seed=0, noise=0.07, freq=9.0):
    """Mesh -> object, painted with the neutral light-and-dark map"""
    V, F, A = m.arrays(); n1 = fbm(V, freq, 3, seed); n2 = fbm(V, freq * 0.35, 2, seed + 4)
    g = np.clip(A[:, 0] * (1 + noise * 1.6 * n1), 0.3, 1.0); C = np.clip(g[:, None] * (1 + np.outer(n2, [0.07, 0.0, -0.08])), 0, 1)
    M = np.stack([A[:, 4], A[:, 3], A[:, 2], A[:, 1]], -1); ob = mesh_obj(name, V, F, C, np.clip(M, 0, 1)); N = np.concatenate(m.N); ok = ~np.isnan(N[:, 0])
    if ok.any(): b = np.array(normals(ob), float); b[ok] = unit(N[ok]); ob.data.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.asarray(to_b(b), np.float32).ravel()); ob.data.update()
    return ob

def crevice(ob, k=0.22):
    """a little darker in the gaps (by AO) in the colour channel, kept within about 0.5..1"""
    c = get_attr(ob, 'Col'); c[:, :3] *= (1 - k + k * smooth(0.08, 0.7, c[:, 3]))[:, None]; put_attr(ob, 'Col', c)

def transfer(src, dst, near=10):
    """colour + AO of the distant version come from the near version (mean of the 10 nearest vertices), so that changing LOD does not flicker"""
    a, b = verts(src), verts(dst); c = get_attr(src, 'Col'); kd = KDTree(len(a)); [kd.insert(p, i) for i, p in enumerate(a)]; kd.balance(); out = np.zeros((len(b), 4))
    for i, p in enumerate(b): h = kd.find_n(p, near); w = np.array([1 / (x[2] + 0.012) for x in h]); out[i] = (c[[x[1] for x in h]] * w[:, None]).sum(0) / w.sum()
    put_attr(dst, 'Col', out)

def borrow(src, dst, k=1.0, near=2):
    """the distant version borrows the near version's normal at the nearest vertex -> its shading is as bumpy as the near one"""
    a, b, na, nb = verts(src), verts(dst), normals(src), np.array(normals(dst), float); kd = KDTree(len(a)); [kd.insert(p, i) for i, p in enumerate(a)]; kd.balance(); t = np.array([na[[x[1] for x in kd.find_n(p, near)]].mean(0) for p in b]); N = unit(nb * (1 - k) + unit(t) * k); bad = (N * nb).sum(1) < 0.25; N[bad] = nb[bad]
    at = dst.data.attributes.get('custom_normal') or dst.data.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT'); at.data.foreach_set('vector', np.asarray(to_b(N), np.float32).ravel()); dst.data.update()

def seen(ob):
    """mean colour.AO.tip over the part the EYE SEES (parallel rays from 6 directions, 7 and 24 degrees up as when swimming) -> (rgb x AO x sun, AO, tip, AO x sun)"""
    me = ob.data; me.calc_loop_triangles(); LN = np.zeros((len(me.vertices), 3)); [LN.__setitem__(l.vertex_index, n.vector) for l, n in zip(me.loops, me.corner_normals)]; sun = to_b(unit(np.array([0.30, 0.90, 0.32]))); co = [v.co.copy() for v in me.vertices]; tr = [tuple(t.vertices) for t in me.loop_triangles]; bv = BVHTree.FromPolygons(co, tr); c = get_attr(ob, 'Col'); w = get_attr(ob, '_MAT')[:, 3]; A = np.array(co); ctr = Vector((A.min(0) + A.max(0)) / 2); R = np.linalg.norm(np.ptp(A, 0)) / 2; out = []
    for k in range(6):
        d = Vector((math.cos(k * 1.047), math.sin(k * 1.047), (0.12, 0.45)[k % 2])).normalized(); u = d.orthogonal().normalized(); v = d.cross(u)
        for x in np.linspace(-1, 1, 41):
            for y in np.linspace(-1, 1, 41):
                h = bv.ray_cast(ctr + d * R * 2 + u * float(x * R) + v * float(y * R), -d)
                if h[2] is None: continue
                i = tr[h[2]]; q = 1 / (np.linalg.norm(A[list(i)] - np.array(h[0]), axis=1) + 1e-4); q /= q.sum(); e = (c[list(i)] * q[:, None]).sum(0); lit = (0.15 + 0.85 * e[3]) * (0.38 + 0.62 * max(0.0, float(np.dot(unit((LN[list(i)] * q[:, None]).sum(0)), sun)))); out.append((e[:3].mean() * lit, e[3], (w[list(i)] * q).sum(), lit))
    return np.mean(out, 0), len(out)
def match(a, b):
    """adjusts colour, AO and tip of the distant version b to equal the near version a as really seen (changing LOD does not flicker)"""
    for _ in range(3):
        (la, aa, ta, _), na = seen(a); (lb, ab, tb, _), nb = seen(b); c = get_attr(b, 'Col'); mt = get_attr(b, '_MAT'); c[:, 3] = np.clip(c[:, 3] * np.clip(aa / ab, 0.6, 1.7), 0, 1); g = np.clip(la / lb * (0.15 + 0.85 * ab) / (0.15 + 0.85 * aa), 0.7, 1.5); c[:, :3] = np.clip(c[:, :3] * g, 0, 1); put_attr(b, 'Col', c)
        if ta > 0.02 and tb > 1e-3: mt[:, 3] = np.clip(mt[:, 3] * np.clip(ta / tb, 0.5, 2.0), 0, 1); put_attr(b, '_MAT', mt)
    return nb / na

def fib(n, ymin=-1.0, rng=None, jit=0.0):
    """n directions spread evenly over the part of the sphere with y>=ymin"""
    i = np.arange(n) + 0.5; y = 1 - i / n * (1 - ymin); a = i * GOLD; r = np.sqrt(np.maximum(0, 1 - y * y)); D = np.stack([r * np.cos(a), y, r * np.sin(a)], -1)
    if rng is not None and jit: D = unit(D + rng.normal(size=D.shape) * jit * np.sqrt(2 * np.pi * (1 - ymin) / n))
    return D

def dome(n, ymin):
    """an even triangle mesh on the unit sphere without the part below ymin -> (directions, faces)"""
    D = fib(int(n * 2 / (1 - ymin)), -1.0); bm = bmesh.new(); [bm.verts.new(p) for p in D]; bm.verts.ensure_lookup_table(); r = bmesh.ops.convex_hull(bm, input=bm.verts[:]); bm.verts.index_update()
    F = []
    for f in bm.faces:
        i = [v.index for v in f.verts]
        if max(D[i, 1]) < ymin: continue
        a, b, c = D[i]; F.append(tuple(i) if np.dot(np.cross(b - a, c - a), a + b + c) > 0 else tuple(i[::-1]))
    bm.free(); used = sorted({k for f in F for k in f}); mp = {k: j for j, k in enumerate(used)}; Q = D[used].copy(); lo = Q[:, 1] < ymin; r = np.sqrt(1 - ymin * ymin); Q[lo, 0] *= r / np.hypot(Q[lo, 0], Q[lo, 2]); Q[lo, 2] = np.sign(Q[lo, 2]) * np.sqrt(np.maximum(0, r * r - Q[lo, 0] ** 2)); Q[lo, 1] = ymin; return Q, [tuple(mp[k] for k in f) for f in F]

def sdf_mesh(fn, lo, hi, vox, target):
    """a solid from the distance function fn(P)->(N,) (negative = inside) -> a compact triangle mesh (openvdb + decimate)"""
    lo, hi = np.array(lo, float), np.array(hi, float); n = np.ceil((hi - lo) / vox).astype(int) + 1; ax = [lo[i] + np.arange(n[i]) * vox for i in range(3)]; P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); g = vdb.FloatGrid(1.0); g.copyFromArray(fn(P).reshape(n).astype(np.float32)); V, T, Q = g.convertToPolygons(0.0, 0.0); V = V * vox + lo
    F = [tuple(t) for t in T] + [tuple(q) for q in Q]; o = mesh_obj('sdf', V, F); c = to_g(np.array([f.center for f in o.data.polygons])); nn = to_g(np.array([f.normal for f in o.data.polygons]))
    if (fn(c + nn * vox * 0.5) - fn(c - nn * vox * 0.5)).mean() < 0: o.data.flip_normals()
    t = tris(o); modifier(o, 'DECIMATE', ratio=min(1, target / t), use_collapse_triangulate=True); V = verts(o).astype(float); F = [tuple(f.vertices) for f in o.data.polygons]; bpy.data.objects.remove(o); return V, F
def smin(a, b, k): h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def capsule(P, a, b, ra, rb): a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip((P - a) @ d / (d @ d), 0, 1); return np.linalg.norm(P - a - t[:, None] * d, axis=1) - (ra + (rb - ra) * t)
def ellip(P, c, r): q = (P - np.asarray(c)) / np.asarray(r); k = np.linalg.norm(q, axis=1); return (k - 1) * np.min(r) * 0.9

# ---------------------------------------------------------------- 1. staghorn coral
def staghorn(v, lod):
    rng = np.random.default_rng(100 + v); m = Mesh()
    W, H, n0, r_root, up, gap = [(0.49, 0.58, 10, 0.12, 0.13, 0.046), (0.54, 0.44, 11, 0.17, 0.07, 0.047), (0.42, 0.66, 9, 0.10, 0.20, 0.046)][v]
    wob = waves(rng, (2, 3, 5, 7), 0.10); occ = [np.zeros(3)]; axes = []
    def env(p): a = np.arctan2(p[2], p[0]); w = W * (1 + wob(a)); return (p[0] ** 2 + p[2] ** 2) / w ** 2 + (max(p[1], 0) / (H * (1 + 0.8 * wob(a * 1.7 + 2)))) ** 2
    def grow(p, d, lev, Lmax):
        P = [p]; stp = 0.02; L = 0; cut = rng.uniform(0.74, 1.0)
        while L < Lmax and env(P[-1]) < cut: d = unit(d + UP * up * stp / 0.055 + rng.normal(size=3) * 0.06); P.append(P[-1] + d * stp); L += stp
        if len(P) < 3: return None
        P = np.array(P); axes.append([P, L, lev]); occ.extend(P[1::2]); return P
    todo = []
    for i in range(n0):
        a = i * GOLD + rng.normal() * 0.2; q = np.sqrt((i + 0.3) / n0); lean = 0.10 + 1.55 * q; p = np.array([r_root * q * np.cos(a), -0.03, r_root * q * np.sin(a)]); todo.append((p, unit([np.cos(a) * lean, 1.0, np.sin(a) * lean]), 0, 0.9))
    while todo:
        p, d, lev, Lm = todo.pop(0); P = grow(p, d, lev, Lm)
        if P is None or lev >= 2: continue
        L = plen(P); s = [0.09, 0.040][lev] + rng.uniform(0, 0.03)
        while s < L - 0.035:
            i = int(s / 0.02); t = unit(P[min(i + 1, len(P) - 1)] - P[i]); O = np.array(occ); best, bs = None, -9; reach = [0.12, 0.075][lev]
            for _ in range(12):
                c = unit(tilt(t, rng.uniform(0.6, 1.15), rng) + UP * 0.10); e = P[i] + c * reach; sc = np.sqrt(((O - e) ** 2).sum(1)).min() - 0.10 * max(0, env(e) - 1) + 0.015 * c[1] - (0.1 if e[1] < 0.03 else 0)
                if sc > bs: best, bs = c, sc
            if bs > gap * [1.0, 0.78][lev]: todo.append((P[i], best, lev + 1, [0.34, 0.095][lev] * rng.uniform(0.55, 1.15)))
            s += [0.055, 0.045][lev] * rng.uniform(0.75, 1.3)
    big = [a for a in axes if a[2] < 2]; small = sorted([a for a in axes if a[2] == 2], key=lambda a: -a[1]); rad = lambda L, lev: 0.0195 if lev == 0 else (0.0088 + 0.0165 * min(1, L / 0.6) if lev == 1 else 0.0092)
    D, F = dome(20 if lod else 60, -0.1); m.add(D * [r_root, 0.05, r_root] * (1 + 0.35 * fbm(D, 1.9, 2, v))[:, None] - [0, 0.022, 0], F, grey=0.52, rough=0.9)
    small = small[:30 if lod else 118]; m.info = [a[0] for a in sorted(big, key=lambda a: (a[2], -a[1])) + small]
    for P, L, lev in big + small:
        r0 = rad(L, lev) * rng.uniform(0.92, 1.12); re = 0.0074
        if lev == 2: s = np.array([0, L * 0.80]); seg = 4; ap = L * 0.20; r = np.array([r0, r0 * 0.78])
        else: k = max(1, round((L - 0.03) / (0.10 if lev == 0 else 0.085))); s = np.append(np.linspace(0, L - 0.032, k + 1), L - 0.007); seg = 6 if lev == 0 else 5; ap = 0.007; r = lerp(r0, re, (s / L) ** 1.2); r[-1] *= 0.72
        if lod: s = np.array([0, L * 0.80]); seg = 3; r = np.array([r0 * 1.30, max(r0 * 0.75, 0.0095)]); ap = L * 0.2
        q = resample(P, s); tip = np.append(smooth(0.034, 0.002, L - s), 1.0); y = np.append(q[:, 1], P[-1, 1]); tip[-2] = max(tip[-2], 0.25)
        m.tube(q, r, seg, apex=ap, phase=rng.random() * 6, jit=0 if lod else 0.06, rng=rng, tip=tip, grey=(0.60 + 0.24 * smooth(0.0, 0.34, y)) * (1 - tip) + 1.0 * tip, tr=0.05 + 0.25 * tip, rough=0.85)
    if not lod:  # small coral cups spiralling around the branch: they break up the smooth tube
        cand = []
        for P, L, lev in big:
            s = 0.03 if lev else 0.10; k = int(rng.integers(0, 9))
            while s < L - 0.010: cand.append((P, L, lev, s, k)); s += 0.0125; k += 1
        cand.sort(key=lambda c: c[1] - c[3] + rng.uniform(0, 0.25))
        for P, L, lev, s, k in cand[:max(0, 5900 - m.tris()) // 3]:
            q = resample(P, np.array([s, min(L, s + 0.01)])); t = unit(q[1] - q[0]); n = perp(t); b = np.cross(t, n); a = k * GOLD; o = np.cos(a) * n + np.sin(a) * b; r = lerp(rad(L, lev), 0.0074, (s / L) ** 1.2); d = unit(o * 0.8 + t * 0.8)
            tp = float(smooth(0.05, 0.0, L - s)); g = float(0.68 + 0.18 * smooth(0, 0.35, q[0, 1])); m.cone(q[0] + o * r * 0.5, d, r * 0.5 + rng.uniform(0.011, 0.021), rng.uniform(0.0062, 0.0085), phase=rng.random() * 6, tip=(tp * 0.6, 0.25 + 0.65 * tp), grey=(g, 1.0), tr=0.15, rough=0.85)
    return m

# ---------------------------------------------------------------- 2. table coral
def table(v, lod):
    rng = np.random.default_rng(200 + v); m = Mesh()
    def deck(c, R, h, tl, notch, nf, nr, cols):
        """one table: stalk + underside + top (one continuous tube), then covered with small upright fingers; the edge is fringed like lace"""
        w = waves(rng, (2, 3, 5, 7, 11), 0.055); un = waves(rng, (2, 3, 4), 0.032); q_ = (R / 0.8) ** 0.5
        def out(a):
            r = R * (1 + w(a))
            for na, wd, dp in notch: r = r * (1 - dp * np.exp(-((np.angle(np.exp(1j * (a - na))) / wd) ** 2)))
            return r
        def top(x, z): rr = np.hypot(x, z) / R; a = np.arctan2(z, x); return h + tl[0] * x + tl[1] * z + 0.075 * R * rr ** 2 + un(a) * rr ** 1.5 * R * 1.4 + 0.012 * np.sin(9 * x + 2) * np.sin(8 * z)
        m.info.append((np.asarray(c, float), R, h, out, top, q_)); a = np.arange(cols) / cols * 2 * np.pi; ro = out(a); rib = 1 + 0.07 * np.sin(a * (cols // 4) + 1.3); rings, at = [], []; ox, oz = rng.normal(size=2) * 0.03
        for t, r in ((-0.04, 0.24), (0.10, 0.175), (0.45, 0.115), (0.74, 0.150)): rr = r * rib * q_ * (1 + waves(rng, (1, 2, 3, 5), 0.13)(a)); k = 1 - max(t, 0); rings.append(np.stack([rr * np.cos(a) + ox * k * 2, np.full(cols, max(t, 0) * h + (t if t < 0 else 0)) + 0.012 * np.sin(3 * a + t * 9) * (t > 0), rr * np.sin(a) + oz * k * 2], -1)); at.append((0.55 + 0.06 * max(t, 0), 0, 0))
        for f, th in ((0.36, 0.070), (0.66, 0.042), (0.92, 0.024)): rr = ro * f * (rib if f < 0.9 else 1); x, z = rr * np.cos(a), rr * np.sin(a); rings.append(np.stack([x, top(x, z) - th * q_, z], -1)); at.append((0.62 + 0.1 * f, 0, 0.05))
        for f, g, tp, tr in ((1.0, 0.95, 0.75, 0.3), (0.95, 0.50, 0.10 + 0.25 * lod, 0.1), (0.66, 0.40, 0.16 * lod, 0), (0.30, 0.38, 0.14 * lod, 0)): x, z = ro * f * np.cos(a), ro * f * np.sin(a); rings.append(np.stack([x, top(x, z) - (0.007 if f == 1.0 else 0), z], -1)); at.append((g, tp, tr))
        M = cols; V = np.vstack([np.concatenate(rings), [[0, top(0, 0), 0]]]) + c; F = [(i * M + (j + 1) % M, i * M + j, (i + 1) * M + j, (i + 1) * M + (j + 1) % M) for i in range(len(rings) - 1) for j in range(M)]; k = (len(rings) - 1) * M; F += [(k + (j + 1) % M, k + j, len(V) - 1) for j in range(M)]
        A = np.array(at, float); A = np.vstack([np.repeat(A, M, 0), A[-1]]); m.add(V, F, grey=A[:, 0], tip=A[:, 1], tr=A[:, 2], rough=0.88); k = 1.55 if lod else 1.0
        i = np.arange(nr); ar = (i + rng.uniform(-0.4, 0.4, nr)) / nr * 2 * np.pi; rr = out(ar)
        for q in range(nr):
            f = rng.uniform(0.95, 1.0); x, z = rr[q] * f * np.cos(ar[q]), rr[q] * f * np.sin(ar[q]); e = np.array([np.cos(ar[q]), 0, np.sin(ar[q])]); d = unit(e * rng.uniform(0.7, 1.4) + UP * rng.uniform(0.05, 0.9) + rng.normal(size=3) * 0.22); (m.cone if lod else m.nub)(c + np.array([x, top(x, z) - 0.008, z]) - e * 0.012, d, rng.uniform(0.042, 0.078) * q_ * (1.1 if lod else 1), 0.0125 * k, tip=(0.45, 1.0), grey=(0.82, 1.0), tr=0.28, rough=0.88, phase=rng.random() * 6)
        i = np.arange(nf) + 0.5; a_ = i * GOLD + rng.normal(size=nf) * 0.04; f = np.sqrt(i / nf) * 0.975 + rng.normal(size=nf) * 0.008; ra = out(a_)
        for q in range(nf):
            x, z = ra[q] * f[q] * np.cos(a_[q]), ra[q] * f[q] * np.sin(a_[q]); e = np.array([np.cos(a_[q]), 0, np.sin(a_[q])]); d = unit(UP + e * (0.08 + 0.55 * max(0, f[q]) ** 2.5) + rng.normal(size=3) * 0.15); w_ = float(smooth(0.80, 1.0, f[q])); m.cone(c + np.array([x, top(x, z) - 0.007, z]), d, rng.uniform(0.030, 0.050), rng.uniform(0.0160, 0.0195) * k, tip=(0.10 * lod, 0.30 + 0.6 * w_ - 0.08 * lod), grey=(0.46, 1.0), tr=0.12, rough=0.88, phase=rng.random() * 6)
    if v == 0: deck(np.zeros(3), 0.80, 0.32, (0.07, -0.05), [(0.9, 0.22, 0.42)], *((165, 44, 20) if lod else (1740, 190, 36)))
    else: deck(np.array([0.10, 0, 0.0]), 0.62, 0.26, (-0.06, 0.07), [(2.6, 0.3, 0.35)], *((84, 28, 14) if lod else (1010, 130, 28))); deck(np.array([-0.30, 0.0, 0.10]), 0.44, 0.45, (0.10, 0.04), [], *((46, 20, 10) if lod else (520, 90, 20)))
    return m

# ---------------------------------------------------------------- 3. brain coral
def lobes(D, O, L, k):
    """a ray from O along D meets the outer surface of the group of spheres L [(centre, radius)], softly joined by the factor k (large = sharp gaps)"""
    T = []
    for c, r in L: q = np.asarray(c, float) - O; b = D @ q; d = b * b - q @ q + r * r; T.append(np.where(d > 0, b + np.sqrt(np.maximum(d, 0)), 0.0))
    T = np.array(T); mx = T.max(0); return mx + np.log(np.exp(k * (T - mx)).sum(0)) / k

def brain(v, lod):
    rng = np.random.default_rng(300 + v); m = Mesh(); D, F = dome(1250 if not lod else 200, -0.52); O = np.array([0, 0.17, 0])
    if v == 0: L = [((0, 0.17, 0), 0.40)] + [((0.17 * np.cos(a), 0.20 + 0.03 * np.sin(3 * a), 0.17 * np.sin(a)), 0.27) for a in np.arange(5) * 1.2566 + 0.4] + [((0.03, 0.31, -0.02), 0.27)]; k = 26
    elif v == 1:
        L = [((0.01, 0.30, 0.02), 0.27)]; n = 9
        for i in range(n): a = i * GOLD + 0.5; q = lerp(0.13, 0.31, (i + 0.5) / n); L.append(((q * np.cos(a), 0.36 - 0.85 * q + rng.normal() * 0.03, q * np.sin(a)), lerp(0.215, 0.145, (i + 0.5) / n) * rng.uniform(0.9, 1.12)))
        k = 48
    else: L = [((-0.13, 0.26, 0.03), 0.30), ((0.19, 0.15, -0.05), 0.26), ((0.02, 0.10, 0.20), 0.24), ((-0.06, 0.12, -0.20), 0.24), ((0.05, 0.36, -0.05), 0.20)]; k = 42
    r = lobes(D, O, L, k); P = O + D * r[:, None]; n1 = fbm(P, 3.2, 3, v + 1); n2 = fbm(P, 9.0, 2, v + 7); P = P + D * ([0.030, 0.042, 0.036][v] * n1 + 0.010 * n2)[:, None]; P[:, 1] = np.where(D[:, 1] < -0.515, -0.04, np.maximum(P[:, 1], -0.03))
    h = P[:, 1]; m.add(P, F, grey=0.60 + 0.30 * smooth(0.02, 0.30, h) + 0.05 * n2, tip=0.45 * smooth(-0.22, 0.32, fbm(P, 2.2, 2, v + 11)) * smooth(0.04, 0.40, h), tr=0.0, rough=0.85); return m

# ---------------------------------------------------------------- 4. cauliflower coral
def segdist(X, A, B): d = B - A; t = np.clip(((X - A) * d).sum(-1) / ((d * d).sum(-1) + 1e-12), 0, 1); return np.linalg.norm(X - A - t[..., None] * d, axis=-1)
def finger(v, lod):
    """large blunt knobs packed over a dome. The seeds are short segments: a segment of 0 -> a round finger, a long one -> a winding ridge like Meandrina"""
    rng = np.random.default_rng(400 + v); m = Mesh(); N, R, hy, hl, K, gap, wmax, deep = [(122, 0.225, 0.93, (0.0, 0.016), 7, 0.0070, 0.0255, 0.62), (156, 0.212, 1.12, (0.0, 0.004), 6, 0.0085, 0.0200, 0.50), (88, 0.230, 0.90, (0.012, 0.036), 9, 0.0075, 0.0230, 0.62)][v]
    U = fib(N, -0.14, rng, [0.18, 0.12, 0.18][v]); wob = fbm(U, 1.5, 2, v + 3); t = np.array([perp(u, rng) for u in U]); h = rng.uniform(*hl, N); P = U * R; A, B = P - t * h[:, None], P + t * h[:, None]; O = np.array([0, 0.012, 0]); D, F = dome(46 if lod else 80, -0.24)
    m.add(D * R * (0.90 if lod else 0.76) * (1 + 0.15 * fbm(D, 1.5, 2, v + 3) * lod)[:, None], F, grey=0.40 if lod else 0.31, rough=0.9); a = np.arange(28) / 28 * 2 * np.pi; T = np.linspace(0.003, 0.075, 37)
    for i, u in enumerate(U):
        e1, e2 = t[i], np.cross(u, t[i]); dr = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2; X = P[i] + dr[:, None] * T[None, :, None]; X = unit(X) * R; own = segdist(X, A[i], B[i]); near = [k for k in np.argsort(((P - P[i]) ** 2).sum(1))[1:15]]; oth = np.min([segdist(X, A[k], B[k]) for k in near], 0); bad = (own + gap > oth) | (own > wmax); q = np.where(bad.any(1), T[np.argmax(bad, 1)], T[-1])
        if q.mean() < 0.0085 or (lod and v == 0 and u[1] < -0.055): continue
        for _ in range(2): q = 0.25 * np.roll(q, 1) + 0.5 * q + 0.25 * np.roll(q, -1)
        Q = dr * q[:, None]; per = np.append(np.linalg.norm(Q - np.roll(Q, -1, 0), axis=1), 0); cu = np.concatenate([[0], np.cumsum(per[:-1])]); KK = K if not lod else 4; ss = (np.arange(KK) + rng.random()) / KK * cu[-1] % cu[-1]; ss.sort(); C = np.vstack([Q, Q[:1]]); Q = np.stack([np.interp(ss, cu, C[:, k]) for k in range(3)], -1)
        L = R * (1 + (0.17 if v < 2 else 0.12) * wob[i] + rng.normal() * [0.020, 0.040, 0.016][v]); rd = q.mean() / R; ln = rng.normal(size=3) * 0.030 * L; ln -= u * np.dot(ln, u)
        if lod:
            z = 0.90 * (1 + 0.15 * wob[i]) * R / L - 0.06; b = u * L * z + Q * 1.08 + ln * (z - 0.9) * 3; top = u * L * (1 + 0.05 * rd) + ln * 0.3; mid = (b + np.roll(b, -1, 0)) / 2 - b.mean(0); j = int(np.linalg.norm(mid[1] - mid[3]) < np.linalg.norm(mid[0] - mid[2])); b = np.roll(b, -j, 0); mid = np.roll(mid, -j, 0)
            if v == 1: m.add(np.vstack([b, u * L * 1.03 + ln * 0.3]), [(k, (k + 1) % 4, 4) for k in range(4)], grey=[0.70] * 4 + [1.0], tip=[0.1] * 4 + [1.0], tr=0.1, rough=0.85)
            else: m.add(np.vstack([b, top + mid[3] * 0.62, top + mid[1] * 0.62]), [(3, 0, 4), (1, 2, 5), (0, 1, 5, 4), (2, 3, 4, 5)], grey=[0.70] * 4 + [1.0] * 2, tip=[0.1] * 4 + [0.9] * 2, tr=0.1, rough=0.85)
            continue
        lv = ((deep, 0.84, 0.46, 0.0, 0.03), (1 - 0.72 * rd, 1.0, 0.82, 0.10, 0.10), (1 - 0.14 * rd, 0.72, 1.0, 0.70, 0.12))
        V = [u * L * z + Q * (z * f) * rng.uniform(0.96, 1.04, KK)[:, None] + ln * (z - 0.9) * 3 for z, f, *_ in lv]; V = np.vstack(V + [u * L * (1 + 0.10 * rd) + ln * 0.3]); nr = len(lv); F = [(r * KK + k, r * KK + (k + 1) % KK, (r + 1) * KK + (k + 1) % KK, (r + 1) * KK + k) for r in range(nr - 1) for k in range(KK)] + [((nr - 1) * KK + k, (nr - 1) * KK + (k + 1) % KK, nr * KK) for k in range(KK)]
        at = np.vstack([np.repeat(np.array([[g, tp, tr] for _, _, g, tp, tr in lv]), KK, 0), [[1.0, 1.0, 0.12]]]); m.add(V, F, grey=at[:, 0], tip=at[:, 1], tr=at[:, 2], rough=0.85)
    for k in range(len(m.V)): m.V[k] = m.V[k] * [1, hy, 1] + O; m.V[k][:, 1] = np.maximum(m.V[k][:, 1], -0.025)
    return m

# ---------------------------------------------------------------- 5. sea fan
def colonize(rng, A, root, d0, D, di, dk, trunk):
    """branches grow by claiming space (2D). A: attraction points. Returns (nodes, parents)"""
    N = [np.array(root, float)]; par = [-1]
    for _ in range(trunk): N.append(N[-1] + unit(np.array(d0)) * D); par.append(len(N) - 2)
    X = np.array(N); near = np.argmin(((A[:, None] - X[None]) ** 2).sum(-1), 1); dist = np.sqrt(((A - X[near]) ** 2).sum(1)); alive = np.ones(len(A), bool)
    for it in range(500):
        ok = alive & (dist < (di if it > 25 else 0.6))
        if not ok.any(): break
        X = np.array(N); v = unit(A[ok] - X[near[ok]]); S = np.zeros_like(X); C = np.zeros(len(X)); np.add.at(S, near[ok], v); np.add.at(C, near[ok], 1); idx = np.nonzero(C)[0]; new = []
        for i in idx:
            q = X[i] + unit(S[i] / C[i] + rng.normal(size=2) * 0.16) * D
            if np.min(((X - q) ** 2).sum(1)) > (D * 0.45) ** 2: new.append(q); par.append(int(i))
        if not new: break
        o = len(N); N += new; Y = np.array(new); d2 = np.sqrt(((A[:, None] - Y[None]) ** 2).sum(-1)); j = d2.argmin(1); dm = d2[np.arange(len(A)), j]; up = dm < dist; near = np.where(up, o + j, near); dist = np.where(up, dm, dist); alive &= dist > dk
    return np.array(N), np.array(par)

def fan_part(m, rng, outline, box, root, d0, spacing, budget, lod, place, H, tip_r, trunk=4):
    """one fan: scatter attraction points inside outline, grow the network of branches, build 3-sided tubes"""
    m.info.append((outline, root, place)); fat = 1.75; spacing *= 1.38 if lod else 1.0; nx, ny = int((box[1] - box[0]) / spacing), int((box[3] - box[2]) / spacing); gx, gy = np.meshgrid(np.arange(nx), np.arange(ny)); A = np.stack([box[0] + (gx.ravel() + 0.5 * (gy.ravel() % 2)) * spacing, box[2] + gy.ravel() * spacing], -1) + rng.normal(size=(nx * ny, 2)) * spacing * 0.30; A = A[outline(A)]
    N, par = colonize(rng, A, root, d0, spacing * 0.62, spacing * 7, spacing * 0.80, max(trunk, round(0.10 / (spacing * 0.62)))); n = len(N); ch = [[] for _ in range(n)]
    for i in range(1, n): ch[par[i]].append(i)
    leaf = np.zeros(n); deep = np.zeros(n)
    for i in range(n - 1, -1, -1): leaf[i] = max(1, sum(leaf[c] for c in ch[i])); deep[i] = 1 + max([deep[c] for c in ch[i]], default=0)
    r = np.minimum(tip_r * leaf ** 0.36, 0.021); chains = []
    st = [(0, ch[0][0])]
    while st:
        a, b = st.pop(); c = [a, b]
        while ch[c[-1]]: k = ch[c[-1]]; h = max(k, key=lambda q: (leaf[q], deep[q])); st += [(c[-1], q) for q in k if q != h]; c.append(h)
        chains.append(c)
    own = {0}; keep = []
    for c in chains:
        if c[0] in own and len(c) > (3 if lod else 4): keep.append(c); own.update(c)
    fork = {c[0] for c in keep}; chains = []
    for c in keep:  # thick stems have 5 sides, thin parts 3, with their ends overlapping
        k = next((i for i in range(1, len(c)) if r[c[i]] < 0.0100), len(c))
        if lod or r[c[1]] < 0.0125 or k < 3 or len(c) - k < 5: chains.append(c)
        else: chains += [c[:k + 1], c[k - 1:]]
    dz = rng.normal(size=n) * 0.004 * (leaf < 30); t0 = m.tris(); S2 = N.copy()
    for c in chains:
        Q = N[c]; Q[0] = S2[c[0]]; L = plen(Q); end = not ch[c[-1]]; gap = 0.052 if not lod else 0.21; at = np.linspace(0, L, len(c)); J = [0.0] + [at[i] for i in range(1, len(c) - 1) if c[i] in fork] + [L]; J = [J[0]] + [b for a, b in zip(J, J[1:]) if b - a > gap * 0.35 or b == L]; s = np.unique(np.concatenate([np.linspace(a, b, max(1, round((b - a) / gap)) + 1) for a, b in zip(J, J[1:])])); s = s if lod or s[-1] - s[-2] < 0.034 else np.insert(s, -1, L - 0.024); k = len(s); q = resample(Q, s); S2[c[1:]] = np.stack([np.interp(at[1:], s, q[:, e]) for e in (0, 1)], -1); rr = np.interp(s, np.linspace(0, L, len(c)), np.append(r[c[1]], r[c[1:]])) * (fat if lod else 1.0); P = place(q[:, 0], q[:, 1], np.interp(s, np.linspace(0, L, len(c)), dz[c]))
        if c[0] == 0: rr = np.array(rr); rr[0] *= 1.9
        fine = smooth(0.0085, 0.003, rr / (fat if lod else 1)); sw = np.clip(P[:, 1] / H, 0, 1) ** 1.35; seg = 3 if rr.max() < 0.0125 * (fat if lod else 1) or lod else 5
        if end:
            tp = 0.55 * fine; tp[-1] = 1.0; apex = np.linalg.norm(P[-1] - P[-2]); K = len(P) - 1; T = lambda x: list(x[:K]) + [x[-1]]
            if K == 1: m.cone(P[0], unit(P[1] - P[0]), apex, rr[0], phase=0.5, tip=(tp[0], 1.0), grey=(0.80, 1.0), sway=(sw[0], sw[1]), tr=(0.35, 0.6), rough=0.8)
            else: m.tube(P[:K], rr[:K], seg, apex=apex, phase=0.5, tip=T(tp), grey=T(0.70 + 0.22 * fine + 0.08 * tp), sway=T(sw), tr=T(0.15 + 0.4 * fine), rough=0.8)
        else: m.tube(P, rr, seg, phase=0.5, tip=0.35 * fine, grey=0.72 + 0.18 * fine, sway=sw, tr=0.10 + 0.4 * fine, rough=0.8)
    if not lod:  # short bridges between neighbouring branches -> the mesh of the fan
        cid = np.full(n, -1)
        for i, c in enumerate(chains): cid[c[1:]] = i
        thin = np.nonzero((leaf < 14) & (cid >= 0) & (deep > 4))[0]; N = S2; pick = rng.permutation(thin); used = np.zeros(n, bool)
        for i in pick:
            if m.tris() - t0 > budget: break
            d = np.sqrt(((N[thin] - N[i]) ** 2).sum(1)); ok = (d > spacing * 1.0) & (d < spacing * 2.5) & (cid[thin] != cid[i]) & ~used[thin]
            if used[i] or not ok.any(): continue
            j = thin[ok][np.argmin(d[ok])]; near = np.sqrt(((N - (N[i] + N[j]) / 2) ** 2).sum(1)) < spacing * 2.0; used |= near; P = place(N[[i, j], 0], N[[i, j], 1], dz[[i, j]]); sw = np.clip(P[:, 1] / H, 0, 1) ** 1.35; L = np.linalg.norm(P[1] - P[0]); m.cone(P[0], unit(P[1] - P[0]), L, tip_r * 0.95, phase=0.5, tip=0.3, grey=0.88, sway=(sw[0], sw[1]), tr=0.5, rough=0.8)

def fan(v, lod):
    rng = np.random.default_rng(500 + v); m = Mesh(); w1 = waves(rng, (2, 3, 5, 8), 0.055)
    if v == 0:  # a full round fan
        H = 1.08; C = np.array([0.02, 0.60]); f = lambda A: np.hypot((A[:, 0] - C[0]) / 0.60, (A[:, 1] - C[1]) / 0.50) < 1 + w1(np.arctan2(A[:, 1] - C[1], A[:, 0] - C[0]))
        pl = lambda x, y, dz: np.stack([x, y, 0.16 * x * x - 0.07 * smooth(0.2, 1.1, y) + 0.025 * np.sin(5 * x + 3 * y) + dz], -1); fan_part(m, rng, f, (-0.68, 0.70, 0.08, 1.16), (0.0, -0.05), (0.02, 1), 0.0113, 7800, lod, pl, H, 0.0027)
    elif v == 1:  # two lobes, uneven
        H = 0.98; f = lambda A: ((np.hypot((A[:, 0] + 0.27) / 0.36, (A[:, 1] - 0.52) / 0.42) < 1 + w1(np.arctan2(A[:, 1] - 0.52, A[:, 0] + 0.27))) | (np.hypot((A[:, 0] - 0.28) / 0.34, (A[:, 1] - 0.47) / 0.36) < 1 + w1(1.7 + np.arctan2(A[:, 1] - 0.47, A[:, 0] - 0.28)))) & (np.abs(A[:, 0] - 0.02 - 0.05 * np.sin(6 * A[:, 1])) > 0.028 * smooth(0.22, 0.6, A[:, 1]))
        pl = lambda x, y, dz: np.stack([x, y, 0.13 * np.abs(x) ** 1.5 * np.sign(x) + 0.05 * np.sin(3 * y + 1) + 0.02 * np.sin(7 * x) + dz], -1); fan_part(m, rng, f, (-0.68, 0.66, 0.08, 1.02), (0.0, -0.05), (0.0, 1), 0.0103, 7800, lod, pl, H, 0.0029)
    else:  # tall and more open, with a smaller fan behind
        H = 1.15; f = lambda A: np.hypot((A[:, 0] + 0.04) / 0.44, (A[:, 1] - 0.62) / 0.53) < 1 + 1.35 * w1(np.arctan2(A[:, 1] - 0.62, A[:, 0] + 0.04)); pl = lambda x, y, dz: np.stack([x + 0.05 * y * y, y, 0.20 * x * x + 0.06 * np.sin(2.4 * y) + 0.02 * np.sin(6 * x + 1) + dz], -1); fan_part(m, rng, f, (-0.56, 0.50, 0.08, 1.22), (0.0, -0.05), (-0.03, 1), 0.0114, 5900, lod, pl, H, 0.0029)
        w2 = waves(rng, (2, 3, 5), 0.06); g = lambda A: np.hypot((A[:, 0] - 0.20) / 0.30, (A[:, 1] - 0.36) / 0.30) < 1 + w2(np.arctan2(A[:, 1] - 0.36, A[:, 0] - 0.2)); c, s = np.cos(0.55), np.sin(0.55); pl2 = lambda x, y, dz: np.stack([x * c + 0.06, y, -x * s - 0.05 + 0.15 * x * x + dz], -1); fan_part(m, rng, g, (-0.14, 0.54, 0.05, 0.70), (0.0, -0.05), (0.35, 1), 0.0122, 2000, lod, pl2, H, 0.0028, trunk=3)
    return m

# ---------------------------------------------------------------- 6. leaf / lettuce coral
def plate(v, lod):
    rng = np.random.default_rng(600 + v); m = Mesh()
    def leaf_attr(vv, Nu, lo=0.62): e = smooth(0.90, 1.0, vv); return dict(tip=np.tile(e, (Nu, 1)), grey=np.tile(lo + 0.22 * smooth(0, 0.9, vv) + 0.14 * e, (Nu, 1)), tr=np.tile(0.05 + 0.5 * smooth(0.6, 1, vv), (Nu, 1)), rough=0.82)
    def shelf(c, a0, span, r0, r1, y0, y1, Nu, Nv, amp, kf, curl):
        """one sheet spreading around the centre c: angle a0 +- span/2, radius r0..r1, height y0..y1, wavy edge"""
        u = np.linspace(-1, 1, Nu); vv = np.append(np.linspace(0, 0.90, Nv - 1), 1.0); a = a0 + u * span / 2; w = waves(rng, (kf * 0.8, kf * 1.5, kf * 2.2), 1.0); prof = (1 - np.abs(u) ** 3.2) ** 0.55; G = np.zeros((Nu, Nv, 3)); out = 1 + 0.10 * w(a * 1.3 + 2)
        for j, t in enumerate(vv):
            R = r0 + (r1 - r0) * t * (0.35 + 0.65 * prof) * lerp(1, out, t); y = y0 + (y1 - y0) * t ** curl + amp * w(a) * t ** 2 + 0.02 * np.sin(3 * a + 9 * t) * t; da = 0.10 * w(a + 1.5) * t * t; G[:, j] = np.stack([c[0] + R * np.cos(a + da), np.full(Nu, 0.0) + y + c[1], c[2] + R * np.sin(a + da)], -1)
        th = np.tile(lerp(0.024, 0.0075, vv ** 0.7), (Nu, 1)); m.info.append(('shelf', G)); m.shell(G, th, attr=leaf_attr(vv, Nu))
    def whorl(c, R, h, turns, Nu, Nv, a0, amp):
        """a sheet rolled in a spiral around c: upright inside, spread outside, with a rippled edge"""
        u = np.linspace(0, 1, Nu); th = a0 + u ** 0.62 * turns * 2 * np.pi; vv = np.append(np.linspace(0, 0.90, Nv - 1), 1.0); w = waves(rng, (3.3, 5.3, 7.7), 1.0); w2 = waves(rng, (1.3, 2.9), 1.0); Re = R * lerp(0.30, 1.0, u ** 1.05) * (1 + 0.10 * w2(th + 1)); He = h * lerp(1.0, 0.42, u ** 1.3) + 0.06 * h * w2(th); Rb = R * lerp(0.06, 0.40, u); Hb = lerp(0.12 * h, -0.03, u); G = np.zeros((Nu, Nv, 3)); am = amp * lerp(0.45, 1.0, u)
        for j, t in enumerate(vv): q = t ** 1.9; r = lerp(Rb, Re, lerp(q, t, u)) + am * 0.75 * w(th + 0.8) * t ** 2; y = lerp(Hb, He, lerp(t, 1 - (1 - t) ** 1.7, u)) + am * w(th) * t ** 2.2 - 0.08 * R * u * t ** 6; G[:, j] = np.stack([c[0] + r * np.cos(th), c[1] + y, c[2] + r * np.sin(th)], -1)
        m.info.append(('whorl', G)); m.shell(G, np.tile(lerp(0.020, 0.0075, vv ** 0.7), (Nu, 1)), attr=leaf_attr(vv, Nu))
    if v == 0:  # a cluster of three whorls + a few sheets spreading near the ground
        L = lod; whorl((-0.06, 0, -0.04), 0.40, 0.37, 2.4, 90 if not L else 30, 6 if not L else 3, 0.4, 0.034); whorl((0.27, 0.0, 0.16), 0.24, 0.23, 1.7, 48 if not L else 15, 5 if not L else 3, 2.2, 0.024); whorl((-0.22, 0.0, 0.28), 0.23, 0.18, 1.6, 44 if not L else 14, 5 if not L else 3, 4.0, 0.024); k = 6
        for i in range(k): a = i * 2 * np.pi / k + 0.5 + rng.normal() * 0.15; shelf((0, 0, 0), a, rng.uniform(1.0, 1.45), 0.13, rng.uniform(0.44, 0.57), -0.03, rng.uniform(0.07, 0.15), 20 if not L else 6, 5 if not L else 3, 0.024, 6, 1.25)
        D, F = dome(60 if not L else 20, -0.1); m.add(D * [0.22, 0.14, 0.22] - [0, 0.02, 0], F, grey=0.5)
    else:  # terraces: many spreading sheets stacked around a mound
        D, F = dome(150 if not lod else 30, -0.15); n = fbm(D, 1.7, 2, 3); m.add(D * [0.25, 0.36, 0.23] * (1 + 0.16 * n)[:, None] - [0, 0.02, 0], F, grey=0.55, rough=0.88); k = 12
        for i in range(k):
            t = i / (k - 1); a = i * 2.15 + rng.normal() * 0.25; y = lerp(0.03, 0.36, t ** 0.9); r1 = lerp(0.56, 0.24, t ** 1.1) * rng.uniform(0.9, 1.1); shelf((0.0, 0, 0.0), a, lerp(1.75, 2.9, t), lerp(0.15, 0.02, t), r1, y - 0.015, y + rng.uniform(0.045, 0.10), 24 if not lod else 7, 5 if not lod else 3, 0.021, 5, 1.6)
    return m

# ---------------------------------------------------------------- 7. tube sponge
def tube(v, lod):
    rng = np.random.default_rng(700 + v); m = Mesh(); n = 9 if v == 0 else 7; seg = (14 if v == 0 else 16) if not lod else 5
    for i in range(n):
        q = np.sqrt((i + 0.2) / n); a = i * GOLD + 0.7 * v; L = (lerp(0.80, 0.27, q ** 1.2) if v == 0 else lerp(0.62, 0.30, (i * 0.37) % 1)) * rng.uniform(0.9, 1.1); R = (0.047 if v == 0 else 0.066) * rng.uniform(0.85, 1.12) * (0.75 + 0.35 * L / 0.8); br = 0.115 * q * (1 if v == 0 else 1.25); p = np.array([br * np.cos(a), -0.03, br * np.sin(a)]); lean = (0.10 + 0.55 * q) if v == 0 else (0.15 + 0.7 * q); d = unit([np.cos(a) * lean, 1, np.sin(a) * lean]); P = [p]; side = perp(d, rng) * 0.05
        for _ in range(24): d = unit(d + UP * 0.022 + side * 0.25 + rng.normal(size=3) * 0.012); P.append(P[-1] + d * L / 24)
        P = np.array(P); s = np.array([0, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 0.955, 1.0]) * L if not lod else np.array([0, 0.3, 0.68, 1.0]) * L; pr = np.interp(s / L, [0, 0.12, 0.45, 0.85, 1], [0.66, 0.74, 0.93, 1.05, 1.12]) * R; Q = resample(P, s); m.info.append((Q, pr)); T = unit(np.gradient(Q, axis=0)); u = perp(T[0]); ang = np.arange(seg) / seg * 2 * np.pi; rings, at = [], []
        def ring(c, t, r, bump):
            nonlocal u
            u = unit(u - t * np.dot(u, t)); b = np.cross(t, u); X = c + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * b)
            if bump: e = unit(X - c); X = X + e * (fbm(X, 17.0, 2, v * 5 + i) * bump * r + 0.045 * r * np.sin(ang * 3 + 9 * c[1]) + 0.04 * r * np.sin(41 * c[1] + i))[:, None]
            return X
        for j in range(len(s)): h = s[j] / L; rings.append(ring(Q[j], T[j], pr[j], 0.0 if lod else 0.24)); at.append((0.62 + 0.24 * h, smooth(0.86, 1, h) * 0.85, 0.15 * h * h, 0.10 + 0.25 * h ** 4))
        t = T[-1]; e = Q[-1]; rl = pr[-1]
        for dr, dh, g, tp in ((0.93, 0.13, 1.0, 1.0), (0.74, 0.16, 0.95, 0.85), (0.60, 0.02, 0.72, 0.2), (0.54, -1.3, 0.55, 0.0), (0.44, -3.4, 0.42, 0.0)) if not lod else ((0.76, 0.14, 1.0, 1.0), (0.56, -0.9, 0.6, 0.0)): rings.append(ring(e + t * dh * rl, t, dr * rl, 0)); at.append((g, tp, 0.15, 0.3 if dh > 0 else 0.0))
        V, F = loft(rings, False, True); A = np.array(at); A = np.vstack([np.repeat(A, seg, 0), A[-1]]); A[-1, 0] = 0.35; m.add(V, F, grey=A[:, 0], tip=A[:, 1], sway=A[:, 2], tr=A[:, 3], rough=0.9)
    D, F = dome(70 if not lod else 16, -0.1); m.add(D * [0.17, 0.075, 0.17] * (1 + 0.25 * fbm(D, 2.0, 2, v))[:, None] - [0, 0.02, 0], F, grey=0.6, rough=0.9); return m

# ---------------------------------------------------------------- 8. soft coral Dendronephthya
OCT = np.array([[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, 1, 0], [0, -1, 0]], float); OCTF = [(1, 0, 4), (2, 1, 4), (3, 2, 4), (0, 3, 4), (0, 1, 5), (1, 2, 5), (2, 3, 5), (3, 0, 5)]
def bez(a, b, c, n): t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * np.asarray(a) + 2 * t * (1 - t) * np.asarray(b) + t * t * np.asarray(c)
def turn(X, d): q = Vector((0, 1, 0)).rotation_difference(Vector(d)); return np.array([q @ Vector(x) for x in X])
def cells(n, ymin, rng, jit=0.22):
    """divides a sphere into n cells like an offset honeycomb -> [(direction of the cell centre, directions of the cell corners)] for the part y > ymin"""
    D = fib(n, -1.0, rng, jit); bm = bmesh.new(); vv = [bm.verts.new(p) for p in D]; bmesh.ops.convex_hull(bm, input=vv); out = []; bm.verts.ensure_lookup_table(); bm.verts.index_update()
    for q in bm.verts:
        d = np.array(q.co)
        if d[1] < ymin or len(q.link_faces) < 3: continue
        C = unit(np.array([np.mean([x.co for x in f.verts], 0) for f in q.link_faces])); e = perp(d); g = np.cross(d, e); out.append((d, C[np.argsort(np.arctan2(C @ g, C @ e))]))
    bm.free(); return out
def soft(v, lod):
    """a fleshy stem -> main branches -> on each a flower head like a cauliflower, covered with round lobes, pale on top and dark in the gaps"""
    rng = np.random.default_rng(800 + v); m = Mesh(); H = 0.60; sway = lambda y: np.clip(np.asarray(y) / H, 0, 1) ** 1.25
    ctr, rad, nm, gr, tr_top = [(np.array([0.0, 0.29, 0.0]), np.array([0.180, 0.200, 0.180]), 15, 0.078, np.array([0.01, 0.24, 0.0])), (np.array([0.02, 0.26, 0.0]), np.array([0.235, 0.185, 0.100]), 14, 0.074, np.array([0.04, 0.20, 0.01]))][v]
    M = fib(nm, -0.70, rng, 0.16); k = 5 if not lod else 3; T = bez([0, -0.035, 0], [rng.normal() * 0.03, 0.10, 0.02], tr_top, k); r = np.interp(np.linspace(0, 1, k), [0, 0.25, 0.7, 1], [0.066, 0.052, 0.048, 0.036]); y = T[:, 1]
    m.tube(T, r, 10 if not lod else 5, apex=0.02, jit=0 if lod else 0.05, rng=rng, grey=np.append(0.72 + 0.12 * smooth(0, 0.25, y), 0.85), sway=np.append(sway(y), sway(y[-1])), tr=0.55, rough=0.5); heads = []
    for i in range(nm):
        g = ctr + M[i] * rad * rng.uniform(0.84, 1.14); od = unit(M[i] * [1, 0.8, 1] + UP * 0.35); z = rng.uniform(0.72, 1.25); t = np.clip(0.34 + 0.44 * (M[i, 1] + 0.5), 0.24, 0.97); q = resample(T, np.array([t * plen(T)]))[0]; g[1] = max(g[1], 0.09); B = bez(q, lerp(q, g, 0.45) + UP * 0.025, g, 4 if not lod else 2); K = len(B); heads.append((g, od, z))
        m.tube(B, np.linspace(0.029, 0.026, K), 6 if not lod else 3, jit=0 if lod else 0.05, rng=rng, grey=0.84, sway=sway(B[:, 1]), tr=0.6, rough=0.5)
    m.info = [T, r, heads]; left = (6100 if not lod else 880) - m.tris(); tot = sum(z * z for _, _, z in heads)
    for h, (g, od, z) in enumerate(heads):
        n = max(9, round(left / 5.9 * z * z / tot / 0.80)); C = cells(n, -0.62, rng); R = gr * z; hh = (0.25 if not lod else 0.12) * np.sqrt(4 * np.pi / n)
        for d, P in C:
            lump = lambda x: R * (1 + 0.24 * fbm(np.atleast_2d(x) + h * 3.1, 1.4, 2, v)); lo = P * (lump(P) * (0.94 if not lod else 1.05))[:, None]; hi = d * lump(d)[0] * (1 + hh * rng.uniform(0.75, 1.2)); X = turn(np.vstack([lo * [1, 0.88, 1], hi * [1, 0.88, 1]]), od) + g; k = len(P); tg = unit(P - np.outer(P @ d, d)); nr = turn(np.vstack([d * 0.50 + tg * (0.87 if not lod else 0.35), d]), od); q = rng.uniform(0.88, 1.0)
            m.add(X, [(b, (b + 1) % k, k) for b in range(k)], nrm=nr, grey=[0.46] * k + [q], tip=[0.05] * k + [0.95 * q], sway=float(sway(g[1] + d[1] * R)), tr=[0.45] * k + [0.75], rough=0.5)
    return m

# ---------------------------------------------------------------- 9. anemone
def lathe(m, R, Y, at, cols, cap=True, warp=None):
    """turned around the y axis: R[i] (a number or an array by angle), Y[i]; goes from the outer base up and then to the centre. at: (grey, tip, sway, tr, rough) per ring"""
    a = np.arange(cols) / cols * 2 * np.pi; V = [np.stack([r * np.cos(a), np.broadcast_to(y, (cols,)), r * np.sin(a)], -1) for r, y in zip(R, Y)]; V = np.concatenate(V); K = len(R); M = cols
    if warp: V = warp(V)
    F = [(i * M + (j + 1) % M, i * M + j, (i + 1) * M + j, (i + 1) * M + (j + 1) % M) for i in range(K - 1) for j in range(M)]; A = np.repeat(np.array(at, float), M, 0)
    if cap: V = np.vstack([V, V[-M:].mean(0)]); A = np.vstack([A, A[-1]]); k = (K - 1) * M; F += [(k + (j + 1) % M, k + j, len(V) - 1) for j in range(M)]
    m.add(V, F, **{k: A[:, i] for i, k in enumerate(('grey', 'tip', 'sway', 'tr', 'rough')) if i < A.shape[1]})

def anemone(v, lod):
    rng = np.random.default_rng(900 + v); m = Mesh(); n = [138, 128][v]; Rd = [0.158, 0.152][v]; wb = waves(rng, (2, 3, 5), 0.07); cols = 20 if not lod else 9; a = np.arange(cols) / cols * 2 * np.pi; k = 1 + wb(a); ph = rng.random(4) * 6
    lathe(m, [k * r for r in (0.110, 0.112, 0.140, 0.166, 0.130, 0.05)], [-0.03, 0.010, 0.034, 0.046, 0.052, 0.046], [(0.70, 0, 0, 0.2, 0.5), (0.80, 0, 0, 0.2, 0.5), (0.9, 0.1, 0, 0.3, 0.5), (0.7, 0.1, 0, 0.3, 0.5), (0.5, 0, 0, 0.1, 0.5), (0.5, 0, 0, 0.1, 0.5)], cols)
    flow = lambda p: np.array([0.55 + 0.9 * np.sin(11 * p[2] + ph[0]) + 0.5 * np.sin(17 * p[0] + ph[1]), 0, 0.25 + 0.9 * np.sin(12 * p[0] + ph[2]) + 0.5 * np.sin(15 * p[2] + ph[3])]) / 1.6
    idx = range(n) if not lod else range(0, n)
    for i in idx:
        q = np.sqrt((i + 0.5) / n); b = i * GOLD + rng.normal() * 0.06; o = np.array([np.cos(b), 0, np.sin(b)]); p = o * q * Rd * (1 + float(wb(b))) + UP * (0.044 - 0.004 * q); d = unit(UP * (1.0 - 0.85 * q ** 5) + o * (0.05 + 1.35 * q ** 2.2) + rng.normal(size=3) * 0.12); L = ([0.150, 0.120][v] + 0.015 * q) * rng.uniform(0.82, 1.15); f = flow(p); P = [p]
        for _ in range(10): d = unit(d + (f * 0.34 + o * 0.10 * q - UP * 0.20 * q ** 3 + rng.normal(size=3) * 0.05) * 0.5); P.append(P[-1] + d * L / 10)
        P = np.array(P); s, r, tp = [((0, 0.26, 0.52, 0.76, 0.91, 0.985), (0.0078, 0.0080, 0.0076, 0.0074, 0.0092, 0.0066), (0, 0, 0.0, 0.08, 0.60, 1.0, 1.0)), ((0, 0.28, 0.52, 0.72, 0.86, 0.96), (0.0070, 0.0072, 0.0088, 0.0142, 0.0132, 0.0062), (0, 0, 0.0, 0.15, 0.50, 1.0, 1.0))][v]
        if lod: s, r, tp = (0, 0.82), (0.0115, [0.0118, 0.0165][v]), (0, 0.6, 1.0)
        s = np.array(s); K = len(s); sw = np.append(s, 1.0) ** 1.25; g = np.interp(np.append(s, 1.0), [0, 0.5, 0.85, 1], [0.55, 0.78, 0.95, 1.0]); m.tube(resample(P, s * plen(P)), np.array(r) * rng.uniform(0.9, 1.12), 5 if not lod else 3, apex=0.0045 if not lod else L * 0.18, phase=rng.random() * 6, tip=list(tp), sway=sw, grey=g, tr=0.35 + 0.45 * np.append(s, 1.0), rough=0.4)
    if v == 0: m.V = [V * [0.9, 0.96, 0.9] for V in m.V]
    return m

# ---------------------------------------------------------------- 10. leather coral (a folded mushroom)
def leather(v, lod):
    rng = np.random.default_rng(1000 + v); m = Mesh()
    def head(c, Rr, hh, kf, am, cols, lean):
        """one mushroom: a wide foot, a thick cap with a round edge folded unevenly"""
        a = np.arange(cols) / cols * 2 * np.pi; p = rng.random(4) * 6; w = waves(rng, (1, 2, 3, 5), 0.07); psi = lambda t: kf * t + 1.3 * np.sin(t + p[0]) + 0.9 * np.sin(2 * t + p[1]) + p[2]; fo = np.sin(psi(a)); mod = 0.85 + 0.35 * np.sin(2 * a + p[3]); R, Y, at = [], [], []; sw = lambda y: 0.22 * np.clip(y / 0.3, 0, 1.2) ** 1.5
        for r, y, g in ((0.44, -0.035, 0.60), (0.35, 0.18 * hh, 0.66), (0.31, 0.60 * hh, 0.72)) if not lod else ((0.42, -0.035, 0.60), (0.31, 0.6 * hh, 0.72)): R.append(Rr * r * (1 + w(a))); Y.append(np.full(cols, y)); at.append((g, 0, sw(y), 0.15, 0.6))
        rows = ((0.42, 0.060, 0.70, 0), (0.70, 0.042, 0.70, 0), (0.90, 0.030, 0.74, 0.05), (0.985, 0.020, 0.86, 0.5), (1.0, 0.009, 1.0, 1.0), (0.975, 0.0, 0.98, 0.8), (0.90, 0.0, 0.88, 0.35), (0.76, 0.0, 0.84, 0.2), (0.58, 0.0, 0.80, 0.12), (0.38, 0.0, 0.76, 0.08), (0.18, 0.0, 0.72, 0.05)) if not lod else ((0.55, 0.05, 0.70, 0), (1.0, 0.012, 1.0, 1.0), (0.80, 0.0, 0.86, 0.25), (0.40, 0.0, 0.76, 0.08))
        for f, low, g, tp in rows: r = Rr * f * (1 + w(a) * f) * (1 - 0.10 * f * f * fo * fo); y = hh + 0.10 * Rr * f ** 1.5 - 0.20 * Rr * f ** 6 + am * mod * f ** 2.2 * fo - 0.09 * Rr * np.exp(-(f / 0.22) ** 2) - low * (Rr / 0.23); R.append(r); Y.append(y); at.append((g, tp, 0.20 + 0.10 * f, 0.25 + 0.25 * smooth(0.85, 1, f), 0.6))
        def warp(V): r = np.hypot(V[:, 0], V[:, 2]); t = np.arctan2(V[:, 2], V[:, 0]); f = np.clip(r / Rr, 0, 1) * (np.arange(len(V)) >= cols * (3 if not lod else 2)); t2 = t + 0.17 * f ** 2.2 * np.cos(psi(t)); X = np.stack([r * np.cos(t2), V[:, 1], r * np.sin(t2)], -1); return X + np.outer(np.clip(V[:, 1], 0, None), lean) + np.asarray(c, float)
        lathe(m, R, Y, at, cols, warp=warp); m.info.append((cols, len(R)))
    if v == 0: head((0, 0, 0), 0.245, 0.135, 7, 0.052, 82 if not lod else 28, (0.10, 0, 0.06))
    else: head((-0.05, 0, -0.03), 0.200, 0.175, 6, 0.044, 56 if not lod else 18, (-0.12, 0, -0.05)); head((0.125, 0, 0.085), 0.140, 0.085, 4, 0.030, 32 if not lod else 11, (0.35, 0, 0.22))
    return m

# ---------------------------------------------------------------- 11. sea whip
def whip(v, lod):
    rng = np.random.default_rng(1100 + v); m = Mesh(); n = [13, 10][v]; com = np.array([0.10, 0, 0.05]) if v == 0 else np.array([0.42, 0, -0.12])
    for i in range(n):
        q = np.sqrt((i + 0.3) / n); a = i * GOLD + rng.normal() * 0.3; o = np.array([np.cos(a), 0, np.sin(a)]); p = o * 0.055 * q - UP * 0.05; d = unit(UP + o * [0.36, 0.50][v] * q + com * 0.4 + rng.normal(size=3) * 0.05); L = [1.55, 1.40][v] * rng.uniform(0.70, 1.05); P = [p]; c = perp(d, rng); w1, w2 = rng.uniform(0.6, 1.2), rng.random() * 6
        for k in range(28): t = k / 28; d = unit(d + (UP * (0.035 if v == 0 else -0.012 * t) + com * 0.035 * t + c * 0.055 * np.sin(w1 * 7 * t + w2)) * 1.0 + rng.normal(size=3) * 0.008); P.append(P[-1] + d * L / 28)
        P = np.array(P); m.info.append(P); K = 14 if not lod else 4; s = np.linspace(0, 0.985, K); y = np.append(s, 1.0); m.tube(resample(P, s * plen(P)), lerp(0.0112, 0.0070, s) * (1.35 if lod else 1), 5 if not lod else 3, apex=0.012, phase=rng.random() * 6, jit=0 if lod else 0.07, rng=rng, grey=0.72 + 0.2 * y, tip=0.15 * y + 0.85 * smooth(0.86, 1, y), sway=y ** 1.3, tr=0.2 + 0.15 * y, rough=0.7)
    D, F = dome(26 if not lod else 9, -0.1); m.add(D * [0.095, 0.045, 0.085] * (1 + 0.3 * fbm(D, 2.0, 2, v))[:, None] - [0, 0.02, 0], F, grey=0.58, rough=0.9); return m

# ---------------------------------------------------------------- 12. barrel sponge
def barrel(v, lod):
    rng = np.random.default_rng(1200 + v); m = Mesh(); kr = 15; cols = kr * (4 if not lod else 2); a = np.arange(cols) / cols * 2 * np.pi; w = waves(rng, (1, 2, 3, 5), 0.05); ys = np.array([-0.05, 0.03, 0.10, 0.17, 0.24, 0.31, 0.38, 0.45, 0.52, 0.59, 0.66, 0.73, 0.80, 0.86]) if not lod else np.array([-0.05, 0.20, 0.52, 0.85]); R, Y, at = [], [], []
    for y in ys:
        base = np.interp(y, [-0.05, 0.08, 0.30, 0.55, 0.75, 0.90], [0.215, 0.215, 0.285, 0.315, 0.300, 0.285]); P = np.stack([np.cos(a) * 0.9, np.full(cols, y * 1.9), np.sin(a) * 0.9], -1); br = 0.35 + 0.9 * smooth(-0.35, 0.35, fbm(P, 2.6, 2, 5)); rd = np.cos(kr * a + 0.9 * np.sin(4.0 * y + 1)); rd = np.where(rd > 0, np.abs(rd) ** 0.7, 0.60 * rd); cr = 0.40 + 0.85 * smooth(-0.25, 0.30, fbm(np.stack([np.round(kr * a / (2 * np.pi) - 0.01) * 3.7, np.full(cols, y * 7.5), np.zeros(cols)], -1), 1.0, 2, 3)); R.append(base * (1 + w(a + 0.5 * y)) + 0.040 * rd * br * cr * smooth(-0.02, 0.16, y) + 0.014 * fbm(P, 8.0, 2, 9)); Y.append(y + 0.022 * rd * cr); at.append((0.60 + 0.16 * smooth(0, 0.6, y), 0, 0, 0.05, 0.92))
    rim = 0.90 + 0.022 * np.sin(3 * a + 1) + 0.016 * np.cos(kr * a + 0.9 * np.sin(4.6)); r0 = 0.285 * (1 + w(a + 0.45)); th = 0.012 * np.cos(kr * a + 0.9 * np.sin(4.6))
    for dr, dy, g, t in ((0.004, 0.0, 0.98, 1.0), (-0.030, 0.006, 1.0, 1.0), (-0.066, -0.045, 0.80, 0.35), (-0.080, -0.17, 0.66, 0.0), (-0.090, -0.33, 0.56, 0.0), (-0.125, -0.50, 0.48, 0.0), (-0.20, -0.60, 0.42, 0.0)) if not lod else ((-0.012, 0.0, 1.0, 1.0), (-0.082, -0.15, 0.64, 0.0), (-0.14, -0.5, 0.45, 0.0)): R.append(r0 + dr + th * (1 if dr > -0.05 else 0.3)); Y.append(rim + dy); at.append((g, t, 0, 0.15 if t else 0.0, 0.92))
    def warp(V):
        if lod: t = np.arctan2(V[:, 2], V[:, 0]) + (np.pi / 2 - 0.9 * np.sin(4.0 * V[:, 1] + 1)) / kr; r = np.hypot(V[:, 0], V[:, 2]); V = np.stack([r * np.cos(t), V[:, 1], r * np.sin(t)], -1)
        return V * [1.06, 1, 0.95] + np.outer(np.clip(V[:, 1], 0, None) ** 1.5, [0.05, 0, 0.03])
    lathe(m, R, Y, at, cols, warp=warp)
    if lod: V = m.V[-1]; k = np.arange(cols * (len(ys) + 1)); q = V[k] * [1, 0, 1]; o = unit(q); tg = np.stack([-o[:, 2], 0 * o[:, 0], o[:, 0]], -1); m.N[-1][k] = unit(o + tg * (np.where(k % cols % 2 == 0, 1, -1) * np.where(k < cols * len(ys), 1.05, 0.4))[:, None] + UP * np.where(k < cols * len(ys), 0.05, 0.8)[:, None])
    return m

# ---------------------------------------------------------------- 13. giant clam
def clam(v, lod):
    rng = np.random.default_rng(1300 + v); m = Mesh(); Nu, Nv = (46, 8) if not lod else (22, 3); ph = np.linspace(0.035, 0.965, Nu) * np.pi; s = np.array([0.05, 0.24, 0.44, 0.62, 0.78, 0.90, 0.97, 1.0]) if not lod else np.array([0.05, 0.55, 1.0]); K = 5; wv = np.cos(2 * K * (ph - np.pi / 2)) * np.sin(ph) ** 0.5; om = 0.30
    def pt(t, k, off=0.0, up=0.0):
        """a point on the shell (side k = +1/-1) at distance t from the hinge; off thickens it outwards, up rises past the edge"""
        b = (0.265 * np.sin(ph) ** 0.72 + 0.026 * k * wv * t ** 3) * t + up; c = 0.118 * np.sin(np.pi * min(1.0, t) ** 0.62) ** 0.9 + 0.012 * t + off; z = k * c + 0.034 * wv * t ** 1.5; z2 = z * np.cos(om) + k * b * np.sin(om); y = b * np.cos(om) - k * z * np.sin(om) * 0.6; return np.stack([0.278 * np.cos(ph) * t ** 0.85, y + 0.012, z2], -1)
    for k in (1, -1):
        G = np.stack([pt(t, k) for t in s], 1); ring = np.where(np.arange(Nv) % 2, 0.06, 0.0); g = np.tile(0.70 + 0.18 * s + ring * (s < 0.95), (Nu, 1)) + 0.06 * wv[:, None] * k * s
        if k < 0: G = G[::-1]; g = g[::-1]
        m.shell(G, np.tile(lerp(0.018, 0.010, s), (Nu, 1)), attr=dict(grey=g, tip=0.0, tr=0.0, rough=0.88))
        x = ph / np.pi; hole = np.exp(-(((x - 0.40) / 0.045) ** 2)) + 0.6 * np.exp(-(((x - 0.66) / 0.03) ** 2)); ruf = np.sin(2 * K * 1.6 * ph + 1.5 * k) * np.sin(ph) ** 0.5; zc = 0.034 * wv; en = np.sin(ph) ** 0.6
        top = pt(0.97, k, -0.012); mid = np.stack([top[:, 0], top[:, 1] * 0.86 - 0.05 * hole, zc * 0.95 + k * (0.002 + 0.014 * np.minimum(hole, 1))], -1); up = lambda q: np.outer(q * en, UP)
        rows = [mid, lerp(mid, top, 0.22) + up(0.022), lerp(mid, top, 0.62) + up(0.026 + 0.004 * ruf), pt(0.99, k, -0.004, 0.020), pt(1.0, k, 0.020, 0.026 + 0.007 * ruf), pt(1.0, k, 0.048 + 0.012 * ruf, 0.0 + 0.010 * ruf)]
        if lod: rows = [rows[0], rows[2], rows[5]]
        G = np.stack(rows, 1); n = G.shape[1]; g = np.tile(np.array([0.50, 0.78, 0.90, 0.95, 1.0, 0.90]) if not lod else np.array([0.55, 0.9, 0.95]), (Nu, 1)); g = g * (0.88 + 0.12 * np.sin(np.arange(Nu)[:, None] * 2.4 + np.arange(n) * 1.9)); g[:, 0] *= 1 - 0.65 * np.minimum(hole, 1)
        if k > 0: G = G[::-1]; g = g[::-1]
        G[..., 0] *= 0.96; m.info.append(k); m.shell(G, np.full((Nu, n), 0.009), attr=dict(grey=g, tip=1.0, tr=0.45, rough=0.35))
    for i in range(len(m.V)): V = m.V[i]; c, q = np.cos(0.10), np.sin(0.10); m.V[i] = np.stack([V[:, 0], V[:, 1] * c - V[:, 2] * q - 0.026, V[:, 1] * q + V[:, 2] * c], -1)
    return m

# ---------------------------------------------------------------- 14. reef rock
def rock(v, lod):
    rng = np.random.default_rng(1400 + v); m = Mesh()
    E, H, lo, hi = [
        ([((0, 0.22, 0), (0.50, 0.34, 0.45)), ((0.24, 0.36, 0.10), (0.30, 0.25, 0.27)), ((-0.27, 0.20, -0.12), (0.30, 0.27, 0.32)), ((-0.05, 0.42, -0.16), (0.26, 0.20, 0.24)), ((0.30, 0.10, -0.25), (0.26, 0.22, 0.24))], [((0.12, 0.30, 0.47), 0.13), ((-0.38, 0.36, 0.17), 0.11), ((0.52, 0.22, 0.05), 0.10), ((-0.10, 0.52, 0.08), 0.09), ((-0.22, 0.12, 0.42), 0.12), ((0.1, 0.24, -0.48), 0.14)], (-0.75, -0.1, -0.75), (0.75, 0.8, 0.75)),
        ([((-0.38, 0.24, 0.0), (0.24, 0.38, 0.27)), ((0.36, 0.22, 0.04), (0.27, 0.36, 0.26)), ((-0.02, 0.50, 0.0), (0.46, 0.17, 0.25)), ((0.14, 0.58, -0.04), (0.22, 0.17, 0.20)), ((-0.42, 0.10, 0.12), (0.26, 0.20, 0.26))], [((0.0, 0.14, 0.0), 0.20), ((-0.34, 0.46, 0.26), 0.10), ((0.44, 0.40, 0.24), 0.10), ((0.10, 0.62, 0.18), 0.07)], (-0.8, -0.1, -0.6), (0.8, 0.9, 0.6)),
        ([((0, 0.25, 0), (0.38, 0.40, 0.36)), ((0.05, 0.62, 0.02), (0.29, 0.34, 0.27)), ((-0.05, 0.96, 0.0), (0.19, 0.26, 0.18)), ((-0.24, 0.44, 0.12), (0.22, 0.13, 0.22)), ((0.26, 0.72, -0.08), (0.17, 0.10, 0.17)), ((0.22, 0.14, 0.22), (0.26, 0.22, 0.24))], [((0.20, 0.46, 0.28), 0.12), ((-0.22, 0.74, 0.16), 0.10), ((0.0, 0.22, 0.42), 0.13), ((0.16, 0.94, 0.12), 0.07), ((-0.30, 0.20, -0.24), 0.13)], (-0.7, -0.1, -0.7), (0.7, 1.4, 0.7)),
        ([((0, 0.12, 0), (0.34, 0.28, 0.30)), ((0.02, 0.40, 0.02), (0.58, 0.13, 0.46)), ((-0.30, 0.45, -0.10), (0.30, 0.13, 0.30)), ((0.30, 0.34, 0.16), (0.30, 0.12, 0.28)), ((-0.12, 0.10, 0.18), (0.30, 0.20, 0.24))], [((0.40, 0.45, -0.20), 0.09), ((-0.10, 0.52, 0.30), 0.08), ((0.10, 0.20, 0.40), 0.11), ((-0.42, 0.28, 0.26), 0.10)], (-0.85, -0.1, -0.75), (0.85, 0.75, 0.75))][v]
    def base(P):
        d = np.full(len(P), 9.0)
        for c, r in E: d = smin(d, ellip(P, c, r), 0.09)
        for c, r in H: d = smax(d, r - np.linalg.norm(P - np.array(c), axis=1), 0.045)
        if v == 1: d = smax(d, 0.17 - np.hypot(P[:, 0] + 0.02, P[:, 1] - 0.17), 0.06)
        return smax(d, -(P[:, 1] + 0.055), 0.01)
    V, F = sdf_mesh(base, lo, hi, 0.030, 9000); N = np.zeros_like(V)
    for f in F: q = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); N[list(f)] += q
    N = unit(N); n1, n2, n3 = fbm(V, 3.4, 3, v), fbm(V, 9.0, 3, v + 5), fbm(V * [1, 3.2, 1], 2.6, 2, v + 9); k = smooth(-0.05, 0.05, V[:, 1]); rg = 1 - 2.4 * np.abs(fbm(V, 4.6, 2, v + 13)); V = V + N * (0.060 * n1 + 0.040 * n2 + 0.035 * n3 + 0.050 * rg - 0.020)[:, None] * k[:, None]
    o = mesh_obj('r', V, F); modifier(o, 'DECIMATE', ratio=min(1, (1980 if not lod else 356) / tris(o)), use_collapse_triangulate=True); V = verts(o).astype(float); N = normals(o); F = [tuple(f.vertices) for f in o.data.polygons]; bpy.data.objects.remove(o)
    p1, p2 = fbm(V, 4.2, 3, v + 20), fbm(V, 11.0, 2, v + 30); m.add(V, F, grey=np.clip(0.74 + 0.20 * p1 + 0.12 * p2, 0.5, 1.0), tip=np.clip(smooth(0.05, 0.32, p1 + 0.35 * p2) * (0.35 + 0.65 * smooth(-0.2, 0.7, N[:, 1])), 0, 0.85), rough=0.92); return m

# ---------------------------------------------------------------- 15. starfish
def star(v, lod):
    rng = np.random.default_rng(1500 + v); m = Mesh(); segs, knobs = [], []; rr = [(0.030, 0.0235, 0.0195, 0.0145, 0.0080), (0.044, 0.034, 0.025, 0.016, 0.007)][v]
    for i in range(5):
        a = i * 2 * np.pi / 5 + rng.normal() * 0.09; L = [0.142, 0.138][v] * rng.uniform(0.92, 1.06); cu = rng.uniform(-1, 1) * [0.75, 0.42][v]; P = [np.array([0, 0.010, 0])]
        for k in range(4): a += cu / 4; P.append(P[-1] + np.array([np.cos(a), 0, np.sin(a)]) * L / 4)
        for k in range(4): P[k + 1][1] = lerp(0.010, 0.004, (k + 1) / 4); segs.append((P[k].copy(), P[k + 1].copy(), rr[k], rr[k + 1]))
        if v == 1:
            for t in np.linspace(0.16, 0.94, 7): q = resample(np.array(P), np.array([t * L]))[0]; knobs.append((q + UP * (np.interp(t, np.linspace(0, 1, 5), rr) * 0.72), lerp(0.0085, 0.0045, t)))
    S = np.array([1, 1.45, 1]); sq = lambda P: P * S
    def fn(P):
        d = np.full(len(P), 9.0); Q = sq(P)
        for a, b, ra, rb in segs: d = smin(d, capsule(Q, sq(a), sq(b), ra, rb), 0.008 if v == 0 else 0.014)
        for c, r in knobs: d = smin(d, np.linalg.norm(P - c, axis=1) - r, 0.003)
        return smax(d, -(P[:, 1] + 0.004), 0.004)
    V, F = sdf_mesh(fn, (-0.18, -0.012, -0.18), (0.18, 0.055, 0.18), 0.0045, 1200 if not lod else 170); e = 0.0008
    for _ in range(3 if not lod else 0): g = np.stack([fn(V + e * q) - fn(V - e * q) for q in np.eye(3)], -1) / (2 * e); V = V - g * np.clip(fn(V), -0.003, 0.003)[:, None] / (np.sum(g * g, 1)[:, None] + 0.05)
    r = np.hypot(V[:, 0], V[:, 2]); h = V[:, 1]; tip = 0.75 * smooth(0.105, 0.14, r)
    if knobs: tip = np.maximum(tip, np.max([smooth(k[1] * 1.7, k[1] * 0.8, np.linalg.norm(V - k[0], axis=1)) for k in knobs], 0))
    else: tip = np.maximum(tip, 0.55 * smooth(0.10, 0.45, fbm(V, 38.0, 2, 3)))
    m.add(V, F, grey=0.70 + 0.24 * smooth(0.0, 0.025, h), tip=tip, tr=0.05, rough=0.7); return m

# ---------------------------------------------------------------- 16. sea urchin
def urchin(v, lod):
    rng = np.random.default_rng(1600 + v); m = Mesh(); c = np.array([0, 0.036, 0]); D, F = dome(64 if not lod else 14, -0.75); m.add(c + D * [0.043, 0.034, 0.043], F, grey=0.62, tr=0, rough=0.55); n = 146 if not lod else 66
    for i, u in enumerate(fib(n, -0.42, rng, 0.25)):
        L = lerp(0.078, 0.150, smooth(-0.4, 0.55, u[1])) * rng.uniform(0.78, 1.12); d = unit(u + rng.normal(size=3) * 0.05); p = c + u * [0.038, 0.030, 0.038]
        if (p + d * L)[1] < 0.004: d = unit(d + UP * ((0.006 - p[1]) / L - d[1] + 0.02))
        if lod: m.cone(p, d, L, 0.0052, tip=(0, 0.8), grey=(0.6, 1.0), rough=0.45); continue
        m.tube(np.array([p, p + d * L * 0.55 + rng.normal(size=3) * 0.0015]), [0.0027, 0.0018], 3, apex=L * 0.45, phase=rng.random() * 6, tip=[0, 0.35, 1.0], grey=[0.6, 0.85, 1.0], rough=0.45)
    for k in range(len(m.V)): m.V[k] = m.V[k] - UP * 0.013
    return m

# ---------------------------------------------------------------- 17. seagrass
def grass(v, lod):
    rng = np.random.default_rng(1700 + v); m = Mesh(); n = [14, 12][v]; Hm = [0.50, 0.40][v]
    for i in range(n if not lod else [10, 8][v]):
        q = np.sqrt((i + 0.3) / n); a = i * GOLD + rng.normal() * 0.3; o = np.array([np.cos(a), 0, np.sin(a)]); p = o * 0.040 * q - UP * 0.02; d = unit(UP + o * 0.30 * q + rng.normal(size=3) * 0.10); L = Hm * rng.uniform(0.62, 1.05); cu = unit(o + rng.normal(size=3) * 0.8) * [1, 0.2, 1]; P = [p]
        for k in range(16): d = unit(d + cu * 0.055 * (k / 16) * [1.0, 1.7][v]); P.append(P[-1] + d * L / 16)
        t = np.array([0, 0.28, 0.55, 0.80, 1.0]) if not lod else np.array([0, 1.0]); P = np.array(P); m.info.append(P); P = resample(P, t * L); W = rng.uniform(0.0050, 0.0072) * [1.0, 1.25][v] * (np.interp(t, [0, 0.3, 0.8, 1], [0.75, 1.0, 0.95, 0.35]) if not lod else np.array([1.5, 0.9])); sd = perp(unit(P[-1] - P[0]), rng); m.blade(P, W, sd, grey=0.62 + 0.34 * t, tip=0.8 * smooth(0.55, 1, t), sway=t ** 1.4, tr=0.65 + 0.2 * t, rough=0.5)
    return m

# ---------------------------------------------------------------- catalogue: function, number of variants, AO (range, power)
# ================================================================ SECOND BATCH: new species
def limbs(P, S, k):
    """a soft union of many branch segments S = [(a, b, ra, rb)]; computed only around each segment, for speed"""
    d = np.full(len(P), 1.0)
    for a, b, ra, rb in S: a, b = np.asarray(a, float), np.asarray(b, float); e = max(ra, rb) + 3 * k; i = np.nonzero(((P > np.minimum(a, b) - e) & (P < np.maximum(a, b) + e)).all(1))[0]; d[i] = smin(d[i], capsule(P[i], a, b, ra, rb), k)
    return d
def frame(p, d, side=None):
    """a function that moves coordinates with an upright axis (x, y, z) to the origin p, y axis -> d"""
    n = perp(d) if side is None else unit(side - d * np.dot(side, d)); b = np.cross(n, d); return lambda V: p + V[:, :1] * n + V[:, 1:2] * d + V[:, 2:3] * b

# ---------------------------------------------------------------- 18. cabbage coral Turbinaria
def cabbage(v, lod):
    """thin plates folded into each other, wavy bright edges, deep dark gaps between them. v0: a swirling rose + spreading plates; v1: a dome of folded plates"""
    rng = np.random.default_rng(2000 + v); m = Mesh()
    def put(G, vv, kind, t0=0.022, t1=0.0085):
        Nu = len(G); e = smooth(0.84, 1.0, vv); T = lambda x: np.tile(x, (Nu, 1)); m.info.append((kind, G)); m.shell(G, T(lerp(t0, t1, vv ** 0.7)), rim_u=not lod, attr=dict(tip=T(0.32 * smooth(0.35, 0.92, vv) + 0.68 * e), grey=T(0.60 + 0.24 * smooth(0, 0.9, vv) + 0.14 * e), tr=T(0.05 + 0.45 * smooth(0.55, 1, vv)), rough=0.78))
    rows = lambda Nv: np.append(np.linspace(0, 0.88, Nv - 1) ** 0.85, 1.0) if Nv > 2 else np.array([0.0, 1.0])
    def scroll(c, O, R, om, amp, cur, q0, flare, Nu, Nv):
        """one plate: its edge is a winding line on a dome (centre O, radius R) around the direction c, narrowing towards the core"""
        t = perp(c, rng); b = np.cross(c, t); b = b if b[1] <= 0 else -b; u = np.sin(np.linspace(-1, 1, Nu) * np.pi / 2) if Nu > 4 else np.linspace(-1, 1, Nu); vv = rows(Nv); k1, k2 = rng.uniform(0.6, 1.0), rng.uniform(1.2, 1.9); w = rng.random(4) * 6.28; G = np.zeros((Nu, Nv, 3)); top = R * (1 + 0.16 * fbm(c[None], 1.7, 2, v + 3)[0]) * rng.uniform(0.93, 1.07)
        for j, q in enumerate(vv):
            a = om * u * lerp(0.45, 1, q ** 1.1); o = (amp * np.sin(np.pi * k1 * u + w[0]) + cur * (u * u - 0.35)) * lerp(0.40, 1, q ** 1.2) + 0.050 * np.sin(np.pi * k2 * u + w[1]) * q ** 2 + flare * q ** 3; D = unit(c + t * a[:, None] + b * o[:, None]); r = lerp(q0, 1, (q * (1 - 0.62 * np.abs(u) ** 3.4)) ** 0.9) * (1 + 0.055 * np.sin(np.pi * k2 * 0.8 * u + w[2]) * q); G[:, j] = O + D * top * r[:, None]
        G[..., 1] = np.maximum(G[..., 1], -0.045); put(G, vv, 'frond')
    def rose(c, R, h, turns, Nu, Nv, a0, amp):
        """a sheet rolled in a spiral: upright inside, spread outside, with two sizes of waves along the edge"""
        u = np.linspace(0, 1, Nu); th = a0 + u ** 0.66 * turns * 2 * np.pi; vv = rows(Nv); w, w2 = waves(rng, (2.7, 4.3, 7.4), 1.15), waves(rng, (1.3, 2.7), 1.0); Re = R * lerp(0.12, 1.0, u ** 0.95) * (1 + 0.13 * w2(th)); He = h * (1 - 0.66 * u ** 1.5) * (1 + 0.10 * w2(th + 2)); Rb = R * lerp(0.04, 0.50, u); Hb = lerp(0.10 * h, -0.045, smooth(0, 0.5, u)); am = amp * lerp(0.5, 1.0, u); G = np.zeros((Nu, Nv, 3))
        for j, q in enumerate(vv): r = lerp(Rb, Re, lerp(q ** 2.0, q, u)) + am * 0.8 * w(th + 0.9) * q ** 2; y = lerp(Hb, He, lerp(q, 1 - (1 - q) ** 1.8, u)) + am * w(th) * q ** 2.2; G[:, j] = np.stack([c[0] + r * np.cos(th), c[1] + y, c[2] + r * np.sin(th)], -1)
        put(G, vv, 'rose')
    L = lod
    if v == 0:
        rose((-0.04, 0, -0.03), 0.52, 0.40, 4.3, 170 if not L else 44, 5 if not L else 2, 0.6, 0.040); rose((0.40, 0.0, 0.26), 0.23, 0.25, 2.5, 54 if not L else 16, 4 if not L else 2, 2.0, 0.024); k = 14
        for i in range(k): a = i * 2 * np.pi / k + rng.normal() * 0.14; e = rng.uniform(0.00, 0.30); scroll(unit(np.array([np.cos(a), e, np.sin(a)])), np.array([-0.02, 0.0, 0.0]), np.array([0.61, 0.50, 0.59]), rng.uniform(0.30, 0.42), 0.05, rng.uniform(-0.05, 0.18), 0.42, 0.12, 11 if not L else 5, 4 if not L else 2)
        D, F = dome(60 if not L else 18, -0.1); m.add(D * [0.30, 0.20, 0.28] - [0, 0.03, 0], F, grey=0.45, rough=0.9)
    else:
        for c in fib(44, 0.03, rng, 0.24): scroll(unit(c + UP * 0.03), np.array([0, -0.02, 0]), np.array([0.57, 0.50, 0.53]), rng.uniform(0.29, 0.42), 0.06, rng.uniform(0.04, 0.26), 0.46, 0.08, 11 if not L else 5, 4 if not L else 2)
        D, F = dome(80 if not L else 20, -0.1); m.add(D * [0.30, 0.27, 0.28] - [0, 0.03, 0], F, grey=0.42, rough=0.9)
    return m

# ---------------------------------------------------------------- 19. finger coral Porites cylindrica / Goniopora
def pillar(v, lod):
    """v0: a bush of round-tipped branching fingers; v1: a cluster of large upright columns, uneven, on one base"""
    rng = np.random.default_rng(2100 + v); m = Mesh(); S, W, tipP = [], [], []
    if v == 0:
        U = fib(64, 0.15, rng, 0.36); T = (U * [1, 0.72, 1] + UP * 0.28) * np.array([0.40, 0.48, 0.38]) * rng.uniform(0.82, 1.05, len(U))[:, None]; lab, _ = kmeans(T, 21)
        for c in range(21):
            Q = T[lab == c]
            if not len(Q): continue
            g = Q.mean(0); B = np.array([g[0] * 0.34, -0.06, g[2] * 0.34]); K = lerp(B, g, 0.44) + UP * 0.03; X = bez(B, B + UP * 0.10 + (K - B) * 0.2, K, 4); W.append((X, np.array([0.031, 0.029, 0.027, 0.026]), 0))
            for q in Q: d = q - K; X = bez(K, K + d * [0.78, 0.36, 0.78] + perp(d, rng) * 0.014, q, 5); r = rng.uniform(0.0205, 0.0255); W.append((X, r * np.array([1.0, 0.98, 0.98, 1.0, 1.05]), 1)); tipP.append(q)
        lo, hi, vox, k = (-0.52, -0.09, -0.50), (0.52, 0.62, 0.50), 0.0105, 0.012
    else:
        for i, (x, z, h) in enumerate([(0.0, 0.0, 1.0), (0.17, 0.09, 0.80), (-0.16, 0.08, 0.72), (0.03, -0.18, 0.88), (0.27, -0.13, 0.50), (-0.27, -0.10, 0.44), (0.07, 0.25, 0.55), (-0.13, 0.27, 0.33), (0.36, 0.13, 0.27)]):
            r = 0.056 + 0.030 * h * rng.uniform(0.75, 1.1); le = np.array([x, 0, z]) * 0.30 + rng.normal(size=3) * [0.03, 0, 0.03]; n = 8; t = np.linspace(0, 1, n); X = np.array([x, -0.08, z]) + np.outer(t * (h + 0.08), UP) + np.outer(t ** 1.6, le) + np.cumsum(rng.normal(size=(n, 3)) * [0.009, 0, 0.009], 0); R = r * (1.06 - 0.10 * t + 0.13 * np.sin(t * rng.uniform(9, 14) + rng.random() * 6)); R[-1] *= 0.92; W.append((X, R, 1)); tipP.append(X[-1] + UP * r)
            for _ in range(int(h * 3)): j = int(rng.integers(2, n - 1)); a = rng.random() * 6.28; o = np.array([np.cos(a), 0.55, np.sin(a)]); S.append((X[j], X[j] + o * r * 1.02, r * 0.72, r * 0.55))
        for x, z, r in ((0.0, 0.02, 0.17), (0.18, 0.02, 0.13), (-0.16, 0.0, 0.14), (0.02, 0.18, 0.12)): S.append(((x, -0.10, z), (x, -0.055, z), r, r))
        lo, hi, vox, k = (-0.55, -0.09, -0.48), (0.62, 1.20, 0.52), 0.0145, 0.026
    tipP = np.array(tipP); m.info = W; top = 0.5 if v == 0 else 1.05
    def dress(V): d = np.sqrt(((V[:, None] - tipP[None]) ** 2).sum(-1)).min(1); w = smooth(0.072, 0.014, d) if v == 0 else smooth(0.21, 0.045, d); return dict(tip=w, grey=0.62 + 0.24 * smooth(0, 0.8 * top, V[:, 1]) + 0.12 * w, tr=0.06 + 0.12 * w, rough=0.85)
    if v == 0 and lod:
        for X, r, br in W: P = X[[0, -1]] if not br else X[[0, 2, 4]]; q = r[[0, -1]] if not br else r[[0, 2, 4]] * [1, 1, 0.94]; m.tube(P, q * 1.16, 3, apex=0.85 * q[-1] if br else None, phase=rng.random() * 6); m.A[-1][:, [0, 1, 3]] = np.stack([dress(m.V[-1])[k_] for k_ in ('grey', 'tip', 'tr')], -1)
        return m
    for X, r, _ in W: S += [(X[i], X[i + 1], r[i], r[i + 1]) for i in range(len(X) - 1)]
    fn = lambda P: smax(limbs(P, S, k), -(P[:, 1] + 0.06), 0.01); V, F = sdf_mesh(fn, lo, hi, vox, 14000); N = np.zeros_like(V)
    for f in F: q = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); N[list(f)] += q
    N = unit(N); V = V + N * ((0.0042 * fbm(V, 24.0, 2, v) + 0.0030 * fbm(V, 60.0, 1, v + 4)) if v == 0 else (0.016 * fbm(V, 8.0, 2, v) + 0.010 * fbm(V, 22.0, 2, v + 4)))[:, None]; o = mesh_obj('p', V, F); modifier(o, 'DECIMATE', ratio=min(1, ((6600, 5200)[v] if not lod else 840) / tris(o)), use_collapse_triangulate=True); V = verts(o).astype(float); F = [tuple(f.vertices) for f in o.data.polygons]; bpy.data.objects.remove(o); m.add(V, F, **dress(V)); return m

# ---------------------------------------------------------------- 20. bushy sea rods / candelabra (Eunicea, Plexaurella)
def gorgon(v, lod):
    """thick round-tipped rods: they spread out near the base and then turn up like a candelabra; covered with downy polyps"""
    rng = np.random.default_rng(2200 + v); m = Mesh(); W, H, Dz, gap, r0, up, n0 = [(0.52, 0.80, 0.20, 0.088, 0.0135, 0.070, 5), (0.36, 1.12, 0.24, 0.125, 0.0195, 0.085, 4)][v]; occ, axes = [], []
    env = lambda p: (p[0] / W) ** 2 + (p[2] / Dz) ** 2 + (max(p[1], 0) / H) ** 2.4
    def grow(p, d, lev, cut):
        P = [np.array(p, float)]; c = perp(d, rng); ph = rng.random() * 6
        while env(P[-1]) < cut and len(P) < 80: d = unit(d + UP * up * (1 + 0.35 * lev) + c * 0.042 * np.sin(len(P) * 0.26 + ph) + rng.normal(size=3) * 0.030); P.append(P[-1] + d * 0.02)
        if len(P) < 6: return
        P = np.array(P); axes.append((P, lev)); occ.extend(P[2::2]); L = (len(P) - 1) * 0.02
        if lev >= 2: return
        s = 0.07 if lev else 0.05; side = 1 if rng.random() < 0.5 else -1
        while s < L * (0.62 if v == 0 else 0.42):
            i = int(s / 0.02); t = unit(P[i + 1] - P[i]); O = np.array(occ); best, bs = None, -9
            for _ in range(14):
                x = unit(np.array([side * rng.uniform(0.6, 1.0), rng.uniform(-0.1, 0.5), rng.normal() * 0.42])); e = P[i] + x * gap * 1.15 + UP * gap * 0.75; g = np.sqrt(((O - e) ** 2).sum(1)).min() - 0.12 * max(0, env(e) - 0.75)
                if g > bs: best, bs = unit(x + t * 0.25), g
            if bs > gap * 0.72: grow(P[i], best, lev + 1, rng.uniform(0.62, 1.03)); side = -side
            s += rng.uniform(0.045, 0.080) if v == 0 else rng.uniform(0.07, 0.11)
    for i in range(n0): a = [-1.25, 1.20, -0.55, 0.62, 0.05][i] + rng.normal() * 0.08; z = [0.15, -0.15, -0.35, 0.35, 0.0][i]; grow((0.02 * np.sin(a), -0.05, 0.02 * z), unit(np.array([np.sin(a), np.cos(a) * 0.9 + 0.12, z])), 0, rng.uniform(0.88, 1.03))
    axes.sort(key=lambda q: -len(q[0])); m.info = [q[0] for q in axes]; sw = lambda y: (0.62, 0.55)[v] * np.clip(np.asarray(y) / H, 0, 1) ** 1.5; body = []
    for P, lev in axes:
        L = plen(P); r1 = r0 * rng.uniform(0.92, 1.08); th = lambda s: r1 * (1 + 0.55 * np.clip(1 - s / 0.10, 0, 1) * (lev == 0) + 0.06 * smooth(0.5, 1, s / L)); s = np.append(np.linspace(0, L - r1 * 0.75, max(3, round(L / (0.074 if not lod else 0.21)) + 1)), L) if not lod else np.array([0, 0.36, 0.72, 0.985]) * L; r = th(s) * ((1.32, 1.14)[v] if lod else 1); r[-1] *= 0.62 if not lod else 0.9; Q = resample(P, s); y = np.append(Q[:, 1], Q[-1, 1]); h = np.append(s / L, 1.0); m.tube(Q, r, 6 if not lod else 3 + v, apex=r1 * 0.30 if not lod else 0.014, phase=rng.random() * 6, jit=0 if lod else 0.07, rng=rng, grey=0.66 + 0.22 * h, tip=0.18 * h + 0.82 * smooth(0.60, 1.0, h), sway=sw(y), tr=0.12 + 0.2 * h, rough=0.85); body.append((P, L, th))
    D, F = dome(30 if not lod else 9, -0.1); m.add(D * [0.075, 0.040, 0.062] * (1 + 0.3 * fbm(D, 2.0, 2, v))[:, None] - [0, 0.022, 0], F, grey=0.55, rough=0.9)
    if not lod:  # polyps sticking out like down
        n = max(0, 7000 - m.tris()) // 3; tot = sum(L for _, L, _ in body); k = 0
        for P, L, th in body:
            c = max(1, int(n * L / tot)); s = (np.arange(c) + 0.5) / c * (L - 0.012) + 0.010; Q = resample(P, s); T = unit(resample(P, np.minimum(s + 0.01, L)) - resample(P, np.maximum(s - 0.01, 0)))
            for q, t, si in zip(Q, T, s): a = k * GOLD; k += 1; e = perp(t); o = np.cos(a) * e + np.sin(a) * np.cross(t, e); h = si / L; g = float(0.80 + 0.18 * h); w = float(0.22 + 0.18 * h + 0.60 * smooth(0.60, 1.0, h)); z = float(sw(q[1])); m.cone(q + o * th(si) * 0.70, unit(o + t * 0.40), th(si) * 0.30 + rng.uniform(0.0030, 0.0052), 0.0070, phase=rng.random() * 6, grey=(g, 1.0), tip=(w, min(1, w + 0.3)), sway=(z, z), tr=(0.2, 0.45), rough=0.8)
    return m

# ---------------------------------------------------------------- 21. sun coral Tubastraea
def cup(v, lod):
    """clusters of orange cups on a round mound. v0: closed, showing the hollow mouths; v1: open, each cup with a bunch of yellow tentacles"""
    rng = np.random.default_rng(2300 + v); m = Mesh(); N = [48, 32][v]; E = np.array([0.150, 0.112, 0.140]) * [1.0, 0.88][v]; D, F = dome(90 if not lod else 26, -0.1); m.add(D * E * (1 + 0.13 * fbm(D, 2.2, 2, v))[:, None] - [0, 0.018, 0], F, grey=0.55, rough=0.85); U = fib(N, -0.10, rng, 0.13)
    for i, u in enumerate(U):
        d = unit(u + UP * 0.16 + rng.normal(size=3) * 0.07); q = u * E * 0.80; L = [0.050, 0.046][v] + [0.034, 0.040][v] * rng.uniform(0.2, 1.25) * (0.75 + 0.35 * u[1]); R = [0.0300, 0.0225][v] * rng.uniform(0.76, 1.14); seg = ([12, 6][v]) if not lod else [6, 4][v]; a = np.arange(seg) / seg * 2 * np.pi + rng.random() * 6; n = perp(d); b = np.cross(d, n); el = rng.uniform(0.86, 1.0); m.info.append((q, d, L, R))
        if v == 0: prof = ((0.86, 0, 0.56, 0.0, 0.05), (0.95, 0.52, 0.76, 0.04, 0.08), (1.02, 0.86, 0.92, 0.20, 0.15), (0.90, 1.02, 1.0, 0.52, 0.25), (0.66, 0.995, 0.92, 0.72, 0.2), (0.34, 0.83, 0.66, 0.95, 0.1)) if not lod else ((0.90, 0, 0.62, 0.0, 0.05), (1.00, 0.98, 1.0, 0.45, 0.2)); dip = (0.76, 0.55, 0.55) if not lod else (0.74, 0.62, 0.95)
        else: prof = ((0.78, 0, 0.56, 0.0, 0.05), (0.98, 0.94, 0.92, 0.25, 0.2), (0.66, 1.05, 0.90, 0.65, 0.3)) if not lod else ((0.76, 0, 0.60, 0.0, 0.05), (0.98, 1.0, 0.95, 0.4, 0.2)); dip = (1.0, 0.70, 0.8)
        V, A = [], []
        for j, (r, h, g, w, tr) in enumerate(prof): rr = R * r * (1 + (0.10 * (-1.0) ** np.arange(seg) if (v == 0 and not lod and j >= 4) else 0)); V.append(q + d * L * h + (rr * np.cos(a))[:, None] * n + (rr * el * np.sin(a))[:, None] * b); A += [(g * (1 - (0.24 * (k % 2) if (j >= 4 and v == 0) else 0)), w, 0.0, tr, 0.7) for k in range(seg)]
        K = len(prof); F = [(j * seg + k, j * seg + (k + 1) % seg, (j + 1) * seg + (k + 1) % seg, (j + 1) * seg + k) for j in range(K - 1) for k in range(seg)] + [((K - 1) * seg + k, (K - 1) * seg + (k + 1) % seg, K * seg) for k in range(seg)]; V = np.vstack(V + [(q + d * L * dip[0])[None]]); A = np.array(A + [(dip[1], dip[2], 0, 0.1, 0.7)]); m.add(V, F, **{k: A[:, x] for x, k in enumerate(Mesh.KEYS)})
        if v == 1:
            nt = 13 if not lod else 5
            for k in range(nt):
                inn = k % 2 if not lod else 0; x = k / nt * 6.283 + a[0] + rng.normal() * 0.10; o = np.cos(x) * n + np.sin(x) * b; f = (1.28 if not inn else 0.62) + rng.normal() * 0.14; dt = unit(d * np.cos(f) + o * np.sin(f)); l = rng.uniform(0.046, 0.064) * (1.0 if not inn else 0.90); p0 = q + d * L * 0.98 + o * R * (0.72 if not inn else 0.40)
                if lod: m.nub(p0, dt, l * 0.98, 0.0125, w=0.50, phase=x, grey=(0.82, 1.0), tip=(0.6, 1.0), tr=(0.3, 0.55), sway=(0.0, 0.05), rough=0.6); continue
                e = unit(dt + d * rng.uniform(0.25, 0.85) + rng.normal(size=3) * 0.10); p1 = p0 + dt * l * 0.52; m.tube(np.array([p0, p1, p1 + e * l * 0.40]), [0.0060, 0.0062, 0.0046], 3, apex=0.0052, phase=x, grey=np.array([0.76, 0.92, 1.0, 1.0]), tip=np.array([0.50, 0.80, 1.0, 1.0]), tr=np.array([0.25, 0.45, 0.6, 0.6]), sway=np.array([0, 0.02, 0.05, 0.05]), rough=0.6)
    return m

# ---------------------------------------------------------------- 22. mushroom coral Fungia
def mushroom(v, lod):
    """a domed oval disc with thin ridges running from the mouth in the middle to the edge"""
    rng = np.random.default_rng(2400 + v); m = Mesh(); C = 224 if not lod else 44; a = np.arange(C) / C * 2 * np.pi; k = np.arange(C); wb = waves(rng, (2, 3, 5), 0.030)(a); R = 0.205 * (1 + wb); H = 0.058; rs = (0.985, 0.90, 0.75, 0.57, 0.38, 0.21, 0.075, 0.022) if not lod else (0.96, 0.62, 0.20); sg = 0.036 * np.clip(np.cos(a) * 1.3, -1, 1)
    hg = np.array([1.0, 0, 0.50, 0, 0.78, 0, 0.50, 0])[k % 8] if not lod else np.where(k % 2 == 0, 0.62, 0.0); r0 = np.array([0.0, 0, 0.42, 0, 0.16, 0, 0.42, 0])[k % 8] if not lod else 0.0 * a; dm = lambda r: H * np.clip(1 - r ** 2.3, 0, 1) ** 0.80; rows, Y, g, w = [(0.60 * R, 0), (0.95 * R, 0)], [np.full(C, -0.022), 0.006 + 0.08 * wb], [np.full(C, 0.5), np.full(C, 0.55)], [np.zeros(C), np.zeros(C)]
    for r in rs:
        rg = hg * smooth(r0 - 0.10, r0 + 0.10, r); am = 0.0098 * smooth(0.0, 0.09, r) * (0.75 + 0.25 * rng.uniform(0.6, 1.4, C)); rows.append((r * R * (1 + 0.016 * rg * (r > 0.9)), (1 - r) * sg)); Y.append(0.016 + dm(r) + am * (rg - 0.40) + 0.12 * wb * r ** 3 - 0.022 * smooth(0.070, 0.01, r)); t = smooth(0.02, 0.14, r); g.append(0.52 + (0.46 if not lod else 0.34) * rg * t + 0.12 * (1 - t) + 0.10 * lod); w.append(np.clip(0.04 + 0.94 * rg * smooth(0.03, 0.26, r), 0, 1))
    V = np.concatenate([np.stack([r * np.cos(a) + x, np.broadcast_to(y, (C,)), r * np.sin(a) * 0.88], -1) for (r, x), y in zip(rows, Y)]); lathe(m, [1.0] * len(rows), [0.0] * len(rows), [(0.7, 0, 0, 0.10, 0.75)] * len(rows), C); q = m.V[-1]; q[:-1] = V; q[-1] = V[-C:].mean(0) - UP * 0.004; ct = np.radians(7); m.V[-1] = np.stack([q[:, 0], q[:, 1] * np.cos(ct) - q[:, 2] * np.sin(ct), q[:, 1] * np.sin(ct) + q[:, 2] * np.cos(ct)], -1); A = m.A[-1]; A[:-1, 0] = np.concatenate(g); A[:-1, 1] = np.concatenate(w); A[-1, :2] = 0.42, 0.0; return m

# ---------------------------------------------------------------- 23. Christmas tree worm Spirobranchus
def xmas(v, lod):
    """a pair of feathery spirals like two tiny pine trees, ~6 cm tall: each is a solid screw thread with flaring tiers and toothed edges. v1: a large pair with a small pair beside it"""
    rng = np.random.default_rng(2500 + v); m = Mesh(); sets = [[((0, 0, 0), 0.2, 0.054, 0.0195, 5.6)], [((-0.012, 0, 0), 0.5, 0.058, 0.0170, 6.2), ((0.036, 0, 0.018), 2.0, 0.036, 0.0122, 4.6)]][v]
    def crown(p, d, H, R, turns, per, hd, ph):
        to = frame(p, d); K = int(round(turns * per)); g = np.linspace(0, 1, 801); rad = lambda t: R * (1 - t) ** 0.82 + 0.0018; q = np.append(0, np.cumsum(np.sqrt(rad(g[1:])))); t = np.interp(np.linspace(0, q[-1], K + 1), q, g); n = K + 1; od = np.arange(n) % 2 == 0; th = hd * 2 * np.pi * turns * t + ph; pit = 0.84 * H / turns; y = H * 0.13 + 0.84 * H * t; ro = rad(t) * np.where(od, 1.0, 0.76 if not lod else 0.90) * np.minimum(1, 0.55 + t * turns * 1.1); core = lambda t: 0.0010 + 0.15 * rad(np.clip(t, 0, 1))
        ring = lambda r, y: to(np.stack([r * np.cos(th), y, r * np.sin(th)], -1)); I, O, J = ring(core(t), y), ring(ro, y + 0.34 * ro), ring(core(t - 1 / turns) * 0.94, np.maximum(y - 1.05 * pit, 0.0)); z = 0.04 * t
        for A, B, ga, gb, wb, nn in ((I, O, 0.62, np.where(od, 1.0, 0.82), np.where(od, 1.0, 0.55), d), (O, J, np.where(od, 0.94, 0.76), 0.50, 0.0, None)):
            F = [f for i in range(K) for f in ((i, i + 1, n + i + 1), (i, n + i + 1, n + i))]; V = np.vstack([A, B]); f = F[K]; nm = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); mid = V[list(f)].mean(0); want = nn if nn is not None else unit(mid - p - d * np.dot(mid - p, d)) - d * 0.3; F = F if np.dot(nm, want) > 0 else [x[::-1] for x in F]
            e = lambda x: np.broadcast_to(np.asarray(x, float), (n,)); wa = 0.0 if nn is not None else np.where(od, 0.95, 0.45); w = np.append(e(wa), e(wb)); m.add(V, F, grey=np.append(e(ga), e(gb)), tip=w, tr=0.25 + 0.35 * w, sway=np.append(z, z), rough=0.6)
        for i in (0, K): m.add(np.array([I[i], O[i], J[i]]), [(0, 1, 2), (0, 2, 1)], nrm=np.tile(d, (3, 1)), grey=np.array([0.62, 0.94, 0.50]), tip=np.array([0.0, 0.95, 0.0]), tr=0.3, sway=z[i], rough=0.6)
        m.cone(p + d * H * 0.845, d, H * 0.185, rad(0.86) * 0.62, seg=5, grey=(0.8, 1.0), tip=(0.3, 1.0), tr=0.3, sway=0.04, rough=0.6)
    for c, az, H, R, turns in sets:
        c = np.array(c, float); e = np.array([np.cos(az), 0, np.sin(az)]); kt = R / 0.0185; tb = ((0.0090, -0.006), (0.0080, 0.0035), (0.0066, 0.0046), (0.0046, 0.000)) if not lod else ((0.0090, -0.006), (0.0076, 0.0044))
        lathe(m, [r * kt for r, _ in tb], [y * kt if y > 0 else y for _, y in tb], [(0.75, 0.25, 0, 0.1, 0.8), (0.95, 0.45, 0, 0.1, 0.8), (0.9, 0.45, 0, 0.1, 0.8), (0.4, 0, 0, 0, 0.8)][:len(tb)], 7 if not lod else 4, warp=lambda V: V + c)
        for hd in (-1, 1):
            d = unit(UP + e * hd * 0.36 + rng.normal(size=3) * 0.04); p = c + e * hd * 0.0075 * kt + UP * 0.002; ph = rng.random() * 6; m.info.append((p, d, H, R)); lod or crown(p, d, H, R, turns, 11.5, hd, ph)
            if lod: lathe(m, [0.30 * R, 0.90 * R, 0.42 * R, 0.62 * R, 0.24 * R], [0.02 * H, 0.34 * H, 0.40 * H, 0.68 * H, 0.72 * H], [(0.55, 0.05, 0, 0.3, 0.6), (0.98, 0.85, 0.01, 0.5, 0.6), (0.62, 0.2, 0.02, 0.3, 0.6), (0.98, 0.85, 0.03, 0.5, 0.6), (0.66, 0.3, 0.03, 0.3, 0.6)], 5, warp=frame(p, d)); m.V[-1][-1] = p + d * H * 1.02; m.A[-1][-1] = 1.0, 0.9, 0.04, 0.5, 0.6
        q = c + np.cross(e, UP) * 0.006 * kt; m.cone(q + UP * 0.002 * kt, unit(UP + np.cross(e, UP) * 0.6), 0.013 * kt, 0.0030 * kt, seg=4 if not lod else 3, grey=(0.7, 0.95), tip=(0.2, 0.9), rough=0.6)
    return m

# ---------------------------------------------------------------- 24. vase sponge Callyspongia / elephant ear Ianthella
def vase(v, lod):
    """v0: three flared vases with wrinkled, ridged walls; v1: a few thin ear-shaped sheets with wavy lobes and spreading veins"""
    rng = np.random.default_rng(2600 + v); m = Mesh()
    if v == 0:
        for i, (x, z, H, R, le) in enumerate([(0.0, -0.03, 0.74, 0.165, (0.03, -0.07)), (0.12, 0.045, 0.52, 0.130, (0.23, 0.08)), (-0.105, 0.055, 0.36, 0.105, (-0.19, 0.12))]):
            C = 34 if not lod else 11; a = np.arange(C) / C * 2 * np.pi; ph = rng.random(4) * 6.28; hs = np.array([0, 0.05, 0.11, 0.18, 0.26, 0.34, 0.42, 0.50, 0.58, 0.66, 0.74, 0.82, 0.90, 0.96, 1.0]) if not lod else np.array([0, 0.16, 0.42, 0.70, 1.0]); pr = lambda s: np.interp(s, [0, 0.08, 0.30, 0.65, 0.90, 1.0], [0.50, 0.42, 0.52, 0.80, 0.97, 1.04]) * R; lip = 1 + 0.085 * np.sin(2 * a + ph[0]) + 0.05 * np.sin(3 * a + ph[1]); wy = 0.030 * np.sin(2 * a + ph[2]) + 0.018 * np.sin(5 * a + ph[3]); rr, yy, sc, sd = [], [], [], []
            for s_ in hs: rr.append(pr(s_) * lerp(1, lip, s_ ** 1.5)); yy.append(-0.05 + (H + 0.05) * s_ + wy * s_ ** 3); sc.append(s_); sd.append(1)
            for f, s_ in ((0.90, 1.012), (0.80, 0.985), (0.70, 0.80), (0.56, 0.52), (0.40, 0.26)) if not lod else ((0.84, 0.99), (0.50, 0.40)): rr.append(pr(min(1, s_)) * f * (lip if s_ > 0.9 else lerp(1, lip, 0.6))); yy.append(-0.05 + (H + 0.05) * s_ + wy * min(1, s_) ** 3); sc.append(s_); sd.append(-1)
            lathe(m, rr, yy, [(0.7, 0, 0, 0.1, 0.9)] * len(rr), C); V, A = m.V[-1], m.A[-1]; S_, Sd = np.append(np.repeat(sc, C), 0.2), np.append(np.repeat(sd, C), -1); an = np.append(np.tile(a, len(sc)), 0); ra = unit(V * [1, 0, 1]); X = V * [1, 0.62, 1] + i * 3.7; rel = 1 - 2.6 * np.abs(fbm(X, 15.0, 2, 5)); rel2 = fbm(X, 34.0, 1, 8); k = smooth(0.03, 0.20, S_) * (1 - 0.55 * smooth(0.90, 1.0, S_)) * (Sd > 0); amp = 0 if lod else R / 0.165; V += ra * ((0.0235 * rel - 0.004 + 0.006 * rel2) * k * amp)[:, None] + UP * ((0.010 * np.sin(17 * an) * smooth(0.93, 1.0, S_) * (not lod))[:, None]); V[:, 0] *= 1.0; V[:, 2] *= 0.88; t = np.clip(S_, 0, 1) ** 1.6; V += np.stack([x + le[0] * t, 0 * t, z + le[1] * t], -1)
            top = smooth(0.80, 1.0, S_); ins = Sd < 0; A[:, 0] = np.where(ins, lerp(0.42, 0.98, smooth(0.35, 1.0, S_)), 0.62 + 0.14 * S_ + 0.26 * np.clip(rel, -0.9, 1) * k + 0.12 * top); A[:, 1] = np.where(ins, 0.15 + 0.80 * smooth(0.55, 1.0, S_), 0.10 * S_ + 0.30 * np.clip(rel, 0, 1) * k + 0.75 * smooth(0.84, 1.0, S_)); A[:, 2] = 0.06 * np.clip(S_, 0, 1) ** 2; A[:, 3] = 0.08 + 0.42 * smooth(0.7, 1.0, S_); m.info.append((np.array([x, 0, z]), H, R, le, a, lip, wy))
        D, F = dome(40 if not lod else 12, -0.1); m.add(D * [0.18, 0.075, 0.13] * (1 + 0.30 * fbm(D, 2.4, 2, 2))[:, None] + [0.0, -0.030, 0.01], F, grey=0.58, rough=0.9); return m
    for i, (az, H, W, cu, le, px, pz) in enumerate([(0.25, 0.86, 0.43, 0.75, 0.16, 0.0, -0.02), (2.25, 0.66, 0.36, 0.90, 0.26, 0.05, 0.05), (-1.75, 0.60, 0.33, -0.70, 0.24, -0.06, 0.02), (3.55, 0.40, 0.25, 0.80, 0.22, -0.02, 0.07)]):
        Nu, Nv = ((33, 27, 27, 21)[i], 11) if not lod else ((11, 9, 9, 7)[i], 4); u = np.linspace(-1, 1, Nu); vv = np.append(np.linspace(0, 0.93, Nv - 1), 1.0); w = waves(rng, (1.7, 3.1, 4.9), 1.0); f = u * 2.62; lb = 1 + 0.105 * w(u * 3.3 + 1); X1, Y1 = W * np.sign(np.sin(f)) * np.abs(np.sin(f)) ** 0.88 * lb, H * 0.22 + (H * (0.50 + 0.50 * np.cos(f)) - H * 0.22) * lb; G = np.zeros((Nu, Nv, 3)); rib = np.where(np.arange(Nu) % 2 == 0, 1.0, -1.0) * (0 if lod else 1)
        for j, q in enumerate(vv): x = lerp(0.13 * W * u, X1, q); y = lerp(-0.05, Y1, q ** 0.94); z = cu * x * x / W + le * q ** 1.7 + 0.030 * w(u * 2.8 + 0.5) * q ** 2 + 0.0034 * rib * smooth(0.05, 0.3, q); G[:, j] = np.stack([x, y, z], -1)
        ca, sa = np.cos(az), np.sin(az); G = np.stack([G[..., 0] * ca + G[..., 2] * sa + px, G[..., 1], -G[..., 0] * sa + G[..., 2] * ca + pz], -1); e = smooth(0.90, 1.0, vv); T = lambda x: np.tile(x, (Nu, 1)); m.info.append(G); m.shell(G, T(lerp(0.024, 0.0090, vv ** 0.6)), attr=dict(tip=T(0.30 * smooth(0.2, 0.9, vv) + 0.70 * e), grey=T(0.64 + 0.22 * smooth(0, 0.9, vv) + 0.10 * e) + 0.055 * rib[:, None], tr=T(0.20 + 0.42 * smooth(0.1, 0.9, vv)), sway=T(0.12 * vv ** 1.6), rough=0.8))
    D, F = dome(36 if not lod else 12, -0.1); m.add(D * [0.13, 0.055, 0.12] * (1 + 0.25 * fbm(D, 2.0, 2, 3))[:, None] - [0, 0.025, 0], F, grey=0.58, rough=0.9); return m

# ---------------------------------------------------------------- 25. sargassum weed
def sargas(v, lod):
    """flexible stems 1.2 m tall, alternating branches, lance-shaped leaves folded along the midrib, round gas floats at the base of the leaves. v0: tall and thin with many floats; v1: a thick bush with large leaves"""
    rng = np.random.default_rng(2700 + v); m = Mesh(); H = 1.2; n = [5, 6][v]; sw = lambda y: np.clip(np.asarray(y, float) / H, 0, 1.05) ** 1.35 / 1.07; com = np.array([[0.10, 0, 0.04], [0.05, 0, -0.08]][v]); kids = []
    def kite(p, d, side, L, W, w0, fold=0.35):
        """a lance-shaped leaf: 4 triangles, slightly folded along the midrib"""
        nn = np.cross(side, d); md = p + d * L * 0.42; V = np.array([p, md - side * W + nn * W * fold, md + side * W + nn * W * fold, p + d * L - nn * L * 0.06]); y = V[:, 1]; k = len(m.V); two(m, V, [(0, 2, 3), (0, 3, 1)]); A = m.A[-1]; t = np.tile([0.0, 0.5, 0.5, 1.0], 2); A[:, 0] = 0.76 + 0.22 * t; A[:, 1] = np.clip(w0 + 0.28 * t, 0, 1); A[:, 2] = sw(np.tile(y, 2)); A[:, 3] = 0.30 + 0.25 * t; A[:, 4] = 0.6
    def lance(p, d, side, L, W, w0):
        """a lance-shaped leaf up close: 8 triangles, tapered at both ends, bent back, rippled"""
        nn = np.cross(side, d); c = rng.uniform(-0.10, 0.16) * L; tw = rng.normal() * 0.25; f = lambda q, wd, s_: p + d * L * q + nn * (c * q * q + 0.30 * W * abs(s_)) + (side + nn * tw * q) * wd * s_; V = np.array([p, f(0.30, W, -1), f(0.30, W, 1), f(0.68, W * 0.80, -1), f(0.68, W * 0.80, 1), f(1.0, 0, 0)]); two(m, V, [(0, 2, 1), (1, 2, 4, 3), (3, 4, 5)]); A = m.A[-1]; t = np.tile([0.0, 0.35, 0.35, 0.75, 0.75, 1.0], 2); A[:, 0] = 0.76 + 0.22 * t; A[:, 1] = np.clip(w0 + 0.30 * t, 0, 1); A[:, 2] = sw(np.tile(V[:, 1], 2)); A[:, 3] = 0.30 + 0.25 * t; A[:, 4] = 0.6
    for i in range(n):
        q = np.sqrt((i + 0.2) / n); a = i * GOLD + v; o = np.array([np.cos(a), 0, np.sin(a)]); L = 1.24 * ([1.0, 0.92, 0.78, 0.86, 0.66, 0.72][i]); d = unit(UP + o * [0.32, 0.38][v] * q + com * 0.3); P = [o * 0.030 * q - UP * 0.05]; c = perp(d, rng); ph = rng.random() * 6
        for k in range(32): t = k / 32; d = unit(d + UP * [0.050, 0.064][v] + com * 0.030 * t + c * [0.075, 0.055][v] * np.sin(5.2 * t + ph) + rng.normal(size=3) * 0.012); P.append(P[-1] + d * L / 32)
        P = np.array(P); L = plen(P); m.info.append(P); K = 13 if not lod else 5; s = np.linspace(0, 0.985, K); y = np.append(resample(P, s * L)[:, 1], P[-1, 1]); m.tube(resample(P, s * L), lerp(0.0080, 0.0034, s) * (1.5 if lod else 1), 5 if not lod else 3, apex=0.012, phase=rng.random() * 6, grey=0.70 + 0.2 * np.append(s, 1), tip=0.10 + 0.55 * np.clip(y / H, 0, 1), sway=sw(y), tr=0.15, rough=0.65); st = [0.058, 0.056][v]; s0 = 0.08; k = int(rng.integers(0, 9))
        while s0 < L - 0.03:
            h = s0 / L; X = resample(P, np.array([s0, min(L, s0 + 0.01)])); t = unit(X[1] - X[0]); e = perp(t); b = k * GOLD; o2 = np.cos(b) * e + np.sin(b) * np.cross(t, e); l = lerp([0.185, 0.215][v], 0.055, h ** 1.2) * rng.uniform(0.70, 1.15) * smooth(-0.12, 0.20, h); d2 = unit(t * 0.70 + o2 * 0.75); Q = [X[0]]
            for _ in range(5): d2 = unit(d2 + UP * 0.10 + rng.normal(size=3) * 0.05); Q.append(Q[-1] + d2 * l / 5)
            kids.append((np.array(Q), h, l)); k += 1; s0 += st * rng.uniform(0.75, 1.25)
    m.info += [q for q, _, _ in sorted(kids, key=lambda q: -q[2])]; D, F = dome(26 if not lod else 9, -0.1); m.add(D * [0.055, 0.030, 0.055] * (1 + 0.3 * fbm(D, 2.0, 2, v))[:, None] - [0, 0.014, 0], F, grey=0.55, rough=0.9); oc = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]]); OF = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]; nf = 0
    for j, (Q, h, l) in enumerate(kids):
        w0 = float(0.12 + 0.55 * np.clip(Q[0, 1] / H, 0, 1)); LL, WW = lerp([0.120, 0.105][v], [0.070, 0.064][v], h), lerp([0.0118, 0.0190][v], [0.0085, 0.0130][v], h)
        if lod:
            T = unit(Q[-1] - Q[0]); sd = perp(T, rng); kite(Q[0], T, sd, l + LL * 0.60, WW * 2.0, w0)
            if j % 2 == 0: e = unit(T * 0.6 + sd * 0.7 + UP * 0.2); kite(Q[2], e, unit(np.cross(e, UP) + 1e-6), LL * 1.30, WW * 1.9, w0)
            if j % 5 == 0: c = Q[2] + unit(sd * 0.5 + UP) * 0.02; m.add(c + oc * 0.0150, OF, nrm=oc, grey=1.0, tip=min(1, w0 + 0.35), tr=0.45, sway=sw(c[1]), rough=0.45)
            continue
        m.tube(Q[[0, 3, 5]], [0.0026, 0.0021, 0.0016], 3, grey=0.80, tip=w0, tr=0.2, sway=sw(Q[[0, 3, 5], 1]), rough=0.65); s_ = 0.022; k = 0; ln = plen(Q)
        while s_ < ln + 0.004:
            X = resample(Q, np.array([min(s_, ln - 0.002), min(ln, s_ + 0.004)])); t = unit(X[1] - X[0]); e = perp(t); b = k * 2.6 + j; o = np.cos(b) * e + np.sin(b) * np.cross(t, e); end = s_ > ln - 0.012; d = unit(t * (0.55 if not end else 1.0) + o * (0.85 if not end else 0.12) + UP * 0.12); sd = unit(np.cross(d, unit(UP + rng.normal(size=3) * 0.45))); f = rng.uniform(0.78, 1.15); lance(X[0], d, sd, LL * f, WW * f, w0)
            if nf < [150, 90][v] and rng.random() < [0.20 + 0.45 * h, 0.12 + 0.28 * h][v]: r = rng.uniform(0.0095, 0.0140); c = X[0] + unit(o * -0.7 + t * 0.3 + UP * 0.3) * (r + 0.006); m.add(c + oc * r, OF, nrm=oc, grey=1.0, tip=min(1, w0 + 0.40), tr=0.45, sway=sw(c[1]), rough=0.40); nf += 1
            k += 1; s_ += [0.0265, 0.0310][v] * rng.uniform(0.8, 1.2)
    return m

TYPES = {
    'staghorn': (staghorn, 3, 0.30, 1.25), 'table': (table, 2, 0.22, 1.1), 'brain': (brain, 3, 0.35, 1.0), 'finger': (finger, 3, 0.14, 1.45), 'fan': (fan, 3, 0.10, 1.0), 'plate': (plate, 2, 0.22, 1.05),
    'tube': (tube, 2, 0.30, 1.0), 'soft': (soft, 2, 0.16, 1.0), 'anemone': (anemone, 2, 0.11, 1.1), 'leather': (leather, 2, 0.16, 1.0), 'whip': (whip, 2, 0.18, 1.0), 'barrel': (barrel, 1, 0.60, 1.0),
    'clam': (clam, 1, 0.16, 1.0), 'rock': (rock, 4, 0.45, 1.0), 'star': (star, 2, 0.05, 1.0), 'urchin': (urchin, 1, 0.07, 1.0), 'grass': (grass, 2, 0.14, 1.0),
    'cabbage': (cabbage, 2, 0.20, 1.1), 'pillar': (pillar, 2, 0.20, 1.1), 'gorgon': (gorgon, 2, 0.14, 1.0), 'cup': (cup, 2, 0.06, 0.95), 'mushroom': (mushroom, 1, 0.08, 1.0), 'xmas': (xmas, 2, 0.020, 1.0), 'vase': (vase, 2, 0.34, 1.0), 'sargas': (sargas, 2, 0.12, 1.0),
}

# ---------------------------------------------------------------- very distant version (lod2): at most 90 triangles, shown when the coral is less than ~25 pixels tall
# Each kind has its own way of simplifying the shape; the thickness f(fat) is searched automatically so that the area it covers matches lod1; base colour, tip colour and AO are balanced with the game's own shade().
EYES = [(k * 0.5236 + 0.13, (0.08, 0.27, 0.60)[k % 3]) for k in range(12)]
class Glance:
    """looks at the object from 12 sides (without back faces, like the game), remembers which points of which triangles are seen -> measures the covered area and adds up the colours"""
    def __init__(g, ob, C, R, n=84):
        me = ob.data; me.calc_loop_triangles(); k = len(me.vertices); a = np.zeros(k * 3, np.float32); me.vertices.foreach_get('co', a); A = a.reshape(-1, 3).astype(float); t = np.zeros(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', t); T = t.reshape(-1, 3)
        q = np.zeros(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', q); vi = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi); LN = np.zeros((k, 3)); LN[vi] = q.reshape(-1, 3)
        FN = np.cross(A[T[:, 1]] - A[T[:, 0]], A[T[:, 2]] - A[T[:, 0]]); co = [Vector(x) for x in A]; e = (np.arange(n) + 0.5) / n * 2 - 1; I, B, G, g.img = [], [], [], []; C = to_b(np.asarray(C, float))
        for e_, (az, el) in enumerate(EYES):
            d = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]); u = unit(np.cross([0, 0, 1.0], d)); w = np.cross(d, u); fr = np.nonzero(FN @ d > 0)[0]; bv = BVHTree.FromPolygons(co, T[fr].tolist()); im = np.zeros((n, n), np.float32); X, Y = (A - C) @ u / R, (A - C) @ w / R; dd = Vector(-d); H, P = [], []
            for iy in np.nonzero((e > Y.min()) & (e < Y.max()))[0]:
                for ix in np.nonzero((e > X.min()) & (e < X.max()))[0]:
                    h = bv.ray_cast(Vector(C + d * R * 3 + u * e[ix] * R + w * e[iy] * R), dd)
                    if h[2] is not None: im[iy, ix] = 1; H.append(fr[h[2]]); P.append(h[0])
            g.img.append(im)
            if H: H = T[np.array(H)]; P = np.array(P); a, b, c = A[H[:, 0]], A[H[:, 1]], A[H[:, 2]]; N = np.cross(b - a, c - a); m = (N * N).sum(1) + 1e-30; w1 = (np.cross(c - b, P - b) * N).sum(1) / m; w2 = (np.cross(a - c, P - c) * N).sum(1) / m; I.append(H); G.append(np.full(len(H), e_ % 3)); B.append(np.clip(np.stack([w1, w2, 1 - w1 - w2], -1), 0, 1))
        g.i, g.b, g.v = np.concatenate(I), np.concatenate(B), np.concatenate(G); g.cov = np.array([x.mean() for x in g.img]) * 4 * R * R; N = unit((LN[g.i] * g.b[..., None]).sum(1)); g.sun = N @ to_b(unit(np.array([0.30, 0.90, 0.32]))); g.up = N[:, 2]
    def light(g, c, m, raw=False):
        """c = Col, m = _MAT of every vertex -> total colour of the base part (b) and the tip part (t), ratio of ambient light to sunlight (k), glow (e)"""
        C, M = (c[g.i] * g.b[..., None]).sum(1), (m[g.i] * g.b[..., None]).sum(1); ao, w, t = C[:, 3], M[:, 3], M[:, 1]; S = np.clip((g.sun + 0.45 * t) / (1 + 0.45 * t), 0, 1) * (0.65 + 0.35 * ao) + t * (np.clip(-g.sun, 0, 1) * 0.65 + 0.35) * 0.35; E = ao * (0.60 + 0.40 * g.up); L = (S + 0.9 * E)[:, None]; r = C[:, :3]
        if raw: return dict(L=r.sum(1) * L[:, 0])
        y = r.mean(1) * L[:, 0]; return dict(y=np.array([y[g.v == q].mean() for q in range(3)]), b=(r * L * (1 - w)[:, None]).mean(0), t=(r * L * w[:, None]).mean(0), k=(r.mean(1) * E).mean() / (r.mean(1) * S).mean(), e=((w * w * 3.4 + 0.12) * (0.3 + 0.7 * ao)).mean())
def blur2(a): return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
def misfit(a, b): return float(np.mean([np.abs(blur2(x) - blur2(y)).sum() / max(1, blur2(y).sum()) for x, y in zip(a.img, b.img)]))
def attrs(ob): return get_attr(ob, 'Col').astype(float), get_attr(ob, '_MAT').astype(float)
def paint(src, dst, near, split=False):
    """colour, AO and _MAT of the distant version are the mean of the nearest vertices of the near version. split: base and tip are separate parts (clam: shell, mantle), each takes its own colour"""
    a, b, na, nb = verts(src), verts(dst), normals(src), normals(dst); c, m = attrs(src); s, d = (m[:, 3] > 0.5) & split, (attrs(dst)[1][:, 3] > 0.5) & split; A, B = np.zeros((len(b), 4)), np.zeros((len(b), 4))
    for part in sorted(set(d.tolist())):
        I = np.nonzero(s == part)[0]; kd = KDTree(len(I)); [kd.insert(a[i], q) for q, i in enumerate(I)]; kd.balance()
        for i in np.nonzero(d == part)[0]:  # only vertices facing the same way, so that the upper side of a thin sheet does not pick up the colour of the underside
            h = kd.find_n(b[i], near * 5); j = I[[x[1] for x in h]]; f = na[j] @ nb[i]; k = np.argsort(np.array([x[2] for x in h]) + 0.25 * (f < 0.25))[:near]; j = j[k]; w = np.array([1 / (h[q][2] + 0.02) for q in k]); w /= w.sum(); A[i], B[i] = (c[j] * w[:, None]).sum(0), (m[j] * w[:, None]).sum(0)
    put_attr(dst, 'Col', A); put_attr(dst, '_MAT', B)
def settle(ob, g, ref):
    """balances the distant version: base part, tip part (right for EVERY colour table), occlusion and glow all match the version shown just before it"""
    c, m = attrs(ob); fr = ref['t'].sum() / (ref['t'].sum() + ref['b'].sum()); w0 = np.clip(m[:, 3], 0.004, 0.996); w0 = np.log(w0 / (1 - w0)); w0 -= w0.mean(); on = fr > 2e-3; ga = 1.0; ny = np.array(normals(ob), float)[:, 1]; sg = lambda q: 1 / (1 + np.exp(-np.clip(q, -40, 40))); n = len(c)
    for it in range(45):
        if on:  # the tip part is linear in each vertex's w -> find the shift by bisection
            x = g.light(c, m, True); a = np.bincount(g.i.ravel(), (g.b * x['L'][:, None]).ravel(), n); a /= a.sum(); lo, hi = -45.0, 45.0
            for _ in range(40): md = (lo + hi) / 2; lo, hi = (md, hi) if (a * sg(w0 * ga + md)).sum() < fr else (lo, md)
            m[:, 3] = sg(w0 * ga + (lo + hi) / 2)
        x = g.light(c, m); ga = float(np.clip(ga * (ref['e'] / x['e']) ** 0.6, 0.15, 5.0)) if on else ga
        z = np.log(ref['y'] / x['y']); c[:, :3] *= np.exp(np.clip((z[2] - z[0]) * 0.5, -0.2, 0.2) * ny)[:, None]; q = (ref['b'] + ref['t']) / (x['b'] + x['t']); full = q.mean() > 1.01 and c[:, :3].min(1).max() >= 1; c[:, 3] = np.clip(c[:, 3] * (q.mean() ** 0.8 if full else (ref['k'] / x['k']) ** 0.6), 0.02, 1); c[:, :3] = np.clip(c[:, :3] * q ** 0.8, 0, 1)  # when a colour is already at its maximum, ease the occlusion so that it is bright enough
    put_attr(ob, 'Col', c); put_attr(ob, '_MAT', m); x = g.light(c, m); return float(np.max(np.abs((x['b'] + x['t']) / (ref['b'] + ref['t']) - 1))), x['t'].sum() / (x['t'].sum() + x['b'].sum()) - fr, x['k'] / ref['k'], x['e'] / ref['e'], x['y'] / ref['y']

# --- rough shapes shared by several kinds
def kmeans(X, k):
    d = ((X - X.mean(0)) ** 2).sum(1); C = [X[np.argmax(d)]]; d = ((X - C[0]) ** 2).sum(1)
    for _ in range(k - 1): C.append(X[np.argmax(d)]); d = np.minimum(d, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(25): lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1); C = np.array([X[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(k)])
    return lab, C
def spindle(m, a, t, r, mid=0.58, phase=0.5):
    """a bunch of branches: a spindle of 6 triangles pointed at both ends, widest at mid"""
    d = unit(t - a); n = perp(d); b = np.cross(d, n); k = np.arange(3) * 2.0944 + phase; m.add(np.vstack([lerp(a, t, mid) + r * (np.cos(k)[:, None] * n + np.sin(k)[:, None] * b), t, a]), [(j, (j + 1) % 3, 3) for j in range(3)] + [((j + 1) % 3, j, 4) for j in range(3)])
def blob(m, c, R, rng):
    """a round lump of 8 triangles with the normals of a sphere"""
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]; A *= np.sign(np.linalg.det(A)); P = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]]) @ A.T; m.add(c + P * R, [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)], nrm=P)
def stitch(a, b, A, B):
    """stitches two closed loops with different vertex counts by increasing angle (a first, b second along the outline from the outer base upwards)"""
    i = j = 0; n, k = len(a), len(b); F = []; nx = lambda G, q: G[q % len(G)] + 2 * np.pi * (q // len(G))
    if k == 1: return [(a[(i + 1) % n], a[i], b[0]) for i in range(n)]
    while i < n or j < k:
        if j >= k or (i < n and nx(A, i + 1) <= nx(B, j + 1)): F.append((a[(i + 1) % n], a[i % n], b[j % k])); i += 1
        else: F.append((a[i % n], b[j % k], b[(j + 1) % k])); j += 1
    return F
def two(m, V, F, N=None):
    """a thin two-sided sheet"""
    V = np.asarray(V, float); n = len(V); m.add(np.vstack([V, V]), list(F) + [tuple(n + i for i in f[::-1]) for f in F], nrm=None if N is None else np.vstack([N[0], N[1]]))
def lift(V, F, k):
    """two-sided normals for a rough sheet, tilted to the sky by the share k: the outside of the funnel does not go dark when it stands in for a whole cluster of plates"""
    V = np.asarray(V, float); N = np.zeros_like(V)
    for f in F: N[list(f)] += unit(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]))
    N = unit(N); return unit(N + UP * k), unit(-N + UP * k)
def leaf(m, a, t, w, spin):
    """a thin branch: a pointed two-sided sheet of 2 triangles, normals tilted to both sides so that the shading is round like a branch"""
    d = unit(t - a); n = perp(d); b = np.cross(d, n); s = np.cos(spin) * n + np.sin(spin) * b; k = np.cross(s, d); e = np.array([-0.9, 0.9, 0.0])[:, None] * s; two(m, np.array([a - s * w, a + s * w, t]), [(0, 1, 2)], (unit(k + e + UP * 0.6), unit(-k + e + UP * 0.6)))
def rdome(counts, elev):
    """a dome built from rings: counts = vertices in each ring from the base up (ring 0 = the base edge), elev = elevation (rad) -> directions, faces, ring index"""
    D, I, ang, n = [], [], [], 0
    for q, (k, e) in enumerate(zip(counts, elev)):
        a = (np.arange(k) + (0.5 * (q % 2) if k > 1 else 0)) / k * 2 * np.pi; D.append(np.stack([np.cos(a) * np.cos(e), np.full(k, np.sin(e)), np.sin(a) * np.cos(e)], -1)); I.append(list(range(n, n + k))); ang.append(a); n += k
    return np.vstack(D), [f for q in range(len(counts) - 1) for f in stitch(I[q], I[q + 1], ang[q], ang[q + 1])], np.repeat(np.arange(len(counts)), counts)
def wrap(o, c, D):
    """outer radius of o in each direction D seen from the centre c"""
    o.data.calc_loop_triangles(); bv = BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [tuple(t.vertices) for t in o.data.loop_triangles]); H = [bv.ray_cast(Vector(to_b(c + d * 3)), Vector(to_b(-d))) for d in D]; return np.array([3 - h[3] if h[2] is not None else np.nan for h in H])
def tips(o, q=0.97): return verts(o)[get_attr(o, '_MAT')[:, 3] > q].astype(float)

# --- kind by kind: (m1 = frame of lod1, o = lod0, l = lod1, v) -> f(fat) -> Mesh
def far_bush(n, extra=None, foot=None, y0=0.03, w=0.011):
    """the n most important branches (real axes of the near version, or tips grouped into n bunches when there is a foot), each a pointed two-sided sheet"""
    def go(m1, o, l, v):
        if foot is None: A = [(P[0], P[-1]) for P in m1.info[:n]]
        else: T = tips(o); lab, _ = kmeans(T, n); A = [(np.array([q[0] * foot, y0, q[2] * foot]), q) for q in (T[lab == c][np.argmax((T[lab == c] ** 2).sum(1))] for c in range(n) if (lab == c).any())]
        def f(fat):
            m = Mesh()
            for i, (a, t) in enumerate(A): leaf(m, a, t + (t - a) * 0.03, w * fat * (1.35 if foot is None and i < 9 else 1), i * 2.4)
            if extra: extra(m, v)
            return m
        return f
    return go
def far_dome(counts, elev, c, floor=-0.04, bump=0.0):
    """a dome fitted closely to the outside of the near version; bump: vertices alternate in and out"""
    def go(m1, o, l, v):
        D, F, q = rdome(counts, elev); c_ = np.array(c); J = np.vstack([unit(D + np.random.default_rng(k).normal(size=D.shape) * 0.05) for k in range(7)]); r = np.nanpercentile(wrap(o, c_, J).reshape(7, -1), 70, axis=0); r = np.where(np.isnan(r), np.nanmedian(r), r) * (1 + bump * np.random.default_rng(9 + v).uniform(-1, 1, len(D)))
        def f(fat): m = Mesh(); X = c_ + D * (r * fat)[:, None]; k = counts[0]; a = np.arctan2(D[:k, 2], D[:k, 0]); R = np.array([np.hypot(X[k:2 * k, 0], X[k:2 * k, 2])[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(D[k:2 * k, 2], D[k:2 * k, 0]) - x)))))] for x in a]) * 0.96; X[:k] = np.stack([R * np.cos(a), np.full(k, floor), R * np.sin(a)], -1); m.add(X, F); return m
        return f
    return go
def far_studs(counts, elev, c, core, n, r0, push=1.03, floor=-0.03, q_=60, dig=0.66, pts=None):
    """a dome-shaped core slightly smaller than the outer surface + n cones of 3 triangles pointing out at n clusters of branch tips: a jagged outline, bright tips and dark gaps like the near version"""
    def go(m1, o, l, v):
        D, F, _ = rdome(counts, elev); c_ = np.array(c, float); J = np.vstack([unit(D + np.random.default_rng(k).normal(size=D.shape) * 0.12) for k in range(21)]); r = np.nanpercentile(wrap(o, c_, J).reshape(21, -1), q_, axis=0) * core; T = tips(o) if pts is None else pts; lab, _ = kmeans(T, n); P = np.array([(lambda Q: Q[np.argsort(-((Q - c_) ** 2).sum(1))[:max(1, len(Q) // 5)]].mean(0))(T[lab == i]) for i in range(n) if (lab == i).any()])
        def f(fat):
            m = Mesh(); X = c_ + D * (r * fat)[:, None]; k = counts[0]; X[:k] = np.stack([X[k:2 * k, 0] * 0.97, np.full(k, floor), X[k:2 * k, 2] * 0.97], -1); m.add(X, F)
            for i, t in enumerate(P): d = unit(t - c_); L = np.linalg.norm(t - c_); a = c_ + d * L * dig; a[1] = max(a[1], 0.0); e = c_ + d * L * push; m.cone(a, unit(e - a), np.linalg.norm(e - a), r0 * fat, phase=i * 1.9); m.V[-1][:, 1] = np.maximum(m.V[-1][:, 1], floor)
            return m
        return f
    return go
def far_dec(k, near=False, sink=None):
    def go(m1, o, l, v):
        q = copy(l if near else o, 'temp'); modifier(q, 'DECIMATE', ratio=k / tris(q), use_collapse_triangulate=True); V = verts(q).astype(float); F = [tuple(f.vertices) for f in q.data.polygons]; bpy.data.objects.remove(q); c = (V.min(0) + V.max(0)) / 2 * [1, 0, 1]; V[:, 1] = np.where(V[:, 1] < 0.02, sink, V[:, 1]) if sink else V[:, 1]
        def f(fat): m = Mesh(); m.add(np.where(V[:, 1:2] > 0, (V - c) * fat + c, (V - c) * [fat, 1, fat] + c), F); return m
        return f
    return go
def far_table(m1, o, l, v):
    def f(fat):
        m = Mesh()
        for (c, R, h, out, top, q_), n in zip(m1.info, [(26,), (17, 14)][v]):
            a = (np.arange(n) + 0.3) / n * 2 * np.pi; z = np.arange(n) % 2; r = out(a) * np.where(z, 1.05, 0.94) * fat; x, w = r * np.cos(a), r * np.sin(a); rim = np.stack([x, top(x, w) + 0.004 + 0.010 * z, w], -1); b = np.arange(4) / 4 * 2 * np.pi + 0.4; g = lambda rr, y: np.stack([rr * np.cos(b), np.full(4, y), rr * np.sin(b)], -1)
            V = np.vstack([g(0.25 * q_, -0.04), g(0.15 * q_, 0.60 * h), rim]) + c; A, B, C = list(range(4)), list(range(4, 8)), list(range(8, 8 + n)); m.add(V, stitch(A, B, b, b) + stitch(B, C, b, a)); e = np.stack([np.cos(a), 0 * a, np.sin(a)], -1); m.add(np.vstack([rim, [[0, top(0, 0) + 0.060, 0]]]) + c, stitch(list(range(n)), [n], a, None), nrm=np.vstack([unit(UP + e * 0.35), [UP]]))
        return m
    return f
def far_fan(m1, o, l, v):
    parts = []
    for (outline, root, place), n in zip(m1.info, [(21,), (21,), (14, 7)][v]):
        hub = np.array([root[0], root[1] + 0.09]); th = np.linspace(-2.0, 2.0, 161); t = np.linspace(0.02, 1.4, 277); D = np.stack([np.sin(th), np.cos(th)], -1); reach = np.array([(t * outline(hub + d * t[:, None])).max() for d in D]); ok = np.nonzero(reach > 0.30 * reach.max())[0]; lo, hi = th[ok[0]], th[ok[-1]]; pit = (hi - lo) / n; parts.append((root, place, hub, [(x, float(np.interp(x, th, reach))) for x in lo + (np.arange(n) + 0.5) * pit], pit))
    def f(fat):
        m = Mesh()
        for root, place, hub, B, pit in parts:
            pl = lambda X: place(X[:, 0], X[:, 1], 0.0 * X[:, 0]); R = max(r for _, r in B); q = pl(np.array([root, hub + [0, 0.42 * R]])); m.cone(q[0], unit(q[1] - q[0]), np.linalg.norm(q[1] - q[0]), 0.034)
            for i, (x, r) in enumerate(B):
                r = r * (1.0 if i % 2 else 0.93); d = np.array([np.sin(x), np.cos(x)]); e = np.array([d[1], -d[0]]); k = 0.62 if i % 2 else 0.70; w = pit * 0.5 * k * r * 0.60 * fat; X = pl(np.array([hub + d * 0.04 * r, hub + d * k * r - e * w, hub + d * k * r + e * w, hub + d * r])); s = unit(X[2] - X[1]); u = unit(X[3] - X[0]); nn = unit(np.cross(s, u)); tw = 0.7 * (-1) ** i; s = s * math.cos(tw) + nn * math.sin(tw); nn = unit(np.cross(s, u)); md = (X[1] + X[2]) / 2; hw = np.linalg.norm(X[2] - X[1]) / 2; X[1], X[2] = md - s * hw, md + s * hw; T = np.array([[0, 0], [-1.0, 0], [1.0, 0], [0, 0.5]]); tl = T[:, :1] * s + T[:, 1:] * u; two(m, X, [(0, 2, 3), (0, 3, 1)], (unit(nn + tl), unit(-nn + tl)))
        return m
    return f
def far_plate(m1, o, l, v):
    def f(fat):
        m = Mesh()
        for kind, G in m1.info:
            n = len(G); A, Z = G[:, 0], G[:, 0] + (G[:, -1] - G[:, 0]) * fat
            if kind == 'whorl': i = np.round(np.linspace(0, n - 1, 9 if n > 20 else 5)).astype(int); k = len(i); X = np.vstack([A[i], Z[i]]); T = [f for j in range(k - 1) for f in ((j, k + j, k + j + 1), (j, k + j + 1, j + 1))]; two(m, X, T, lift(X, T, 0.9))
            else: u = np.array([0.14, 0.5, 0.86] if v == 0 else [0.10, 0.36, 0.64, 0.90]) * (n - 1); i = np.floor(u).astype(int); w = (u - i)[:, None]; E = Z[i] * (1 - w) + Z[np.minimum(i + 1, n - 1)] * w; X = np.vstack([A.mean(0), E]); T = [(0, j + 1, j + 2) for j in range(len(E) - 1)]; two(m, X, T, lift(X, T, 0.5))
        if v == 1: D, F, _ = rdome((5, 5, 1), (-0.1, 0.55, 1.57)); m.add(D * [0.25, 0.36, 0.23] - [0, 0.02, 0], F)
        return m
    return f
def far_tube(m1, o, l, v):
    def f(fat):
        m = Mesh(); k = 3 if v == 0 else 4; a = np.arange(k) / k * 2 * np.pi + 0.4
        for Q, pr in m1.info:
            A, T = Q[0], Q[-1]; d = unit(T - A); n = perp(d); b = np.cross(d, n); g = lambda c, r: c + r * (np.cos(a)[:, None] * n + np.sin(a)[:, None] * b); V = np.vstack([g(A, pr[0] * fat), g(T, pr[-1] * 1.05 * fat), T - d * 0.9 * pr[-1]]); m.add(V, [f for j in range(k) for f in ((j, (j + 1) % k, k + (j + 1) % k), (j, k + (j + 1) % k, k + j), (k + j, k + (j + 1) % k, 2 * k))])
        m.cone(np.array([0, -0.03, 0]), UP, 0.09, 0.17, seg=4); return m
    return f
def far_soft(m1, o, l, v):
    T, r, heads = m1.info; X = np.array([g for g, _, _ in heads]); D = np.array([d for _, d, _ in heads]); z = np.array([q for _, _, q in heads]); gr = [0.078, 0.074][v]; lab, _ = kmeans(X, 10)
    def f(fat):
        m = Mesh(); m.tube(np.array([T[0], T[-1]]), [0.066, 0.048], 3, phase=0.3)
        for c in range(10):
            i = lab == c; w = z[i] ** 2; q = (X[i] * w[:, None]).sum(0) / w.sum(); d = unit(D[i].mean(0)); R = (gr * z[i].max() * 1.12 + 0.5 * np.sqrt((((X[i] - q) ** 2).sum(1) * w).sum() / w.sum())) * fat; n = perp(d); b = np.cross(d, n); k = np.arange(3) * 2.0944 + c * 2.4; g = lambda k, y, s: s * (np.cos(k)[:, None] * n + np.sin(k)[:, None] * b) + y * d
            P = np.vstack([g(k, 0.62, 0.84), g(k + 1.0472, -0.52, 0.90)]); m.add(q + P * R, [(0, 1, 2), (5, 4, 3)] + [f for j in range(3) for f in ((j, 3 + (j + 2) % 3, 3 + j), (j, 3 + j, (j + 1) % 3))], nrm=unit(P))
        return m
    return f
def disc_anemone(m, v): lathe(m, [0.125, 0.205], [-0.03, 0.070], [(0.7, 0, 0, 0, 0.5)] * 2, 9); m.V[-1][-1, 1] = [0.150, 0.120][v]
def far_leather(m1, o, l, v):
    def f(fat):
        m = Mesh()
        for (cols, rows), V in zip(m1.info, m1.V):
            G = V[:cols * rows].reshape(rows, cols, 3); rim = G[3]; y = rim[:, 1]; pk = [i for i in range(cols) if (y[i] - y[i - 1]) * (y[(i + 1) % cols] - y[i]) <= 0]; pk = pk if len(pk) >= 6 else list(range(0, cols, 2)); st = list(range(0, cols, max(2, cols // 5)))[:5]; c = G[0].mean(0) * [1, 0, 1]; W = rim[pk]; ct = V[-1]; W = ct + (W - ct) * [fat, 1, fat]; ang = lambda P: np.unwrap(np.arctan2(P[:, 2] - ct[2], P[:, 0] - ct[0])) % (2 * np.pi); S0, S1 = G[0][st], G[1][st]
            a0 = np.array(st) / cols * 2 * np.pi; a1 = np.array(pk) / cols * 2 * np.pi; n0, n1 = len(st), len(pk); A, B, C = list(range(n0)), list(range(n0, 2 * n0)), list(range(2 * n0, 2 * n0 + n1)); m.add(np.vstack([S0, S1, W]), stitch(A, B, a0, a0) + stitch(B, C, a0, a1)); e = unit((W - ct) * [1, 0, 1]); m.add(np.vstack([W, ct]), stitch(list(range(n1)), [n1], a1, None), nrm=np.vstack([unit(UP + e * 0.55), [UP]]))
        return m
    return f
def far_whip(m1, o, l, v):
    P = m1.info; T = np.array([p[-1] for p in P]); lab, _ = kmeans(T, 7); pick = [P[max(np.nonzero(lab == c)[0], key=lambda i: T[i, 1])] for c in range(7)]
    def f(fat):
        m = Mesh()
        for i, q in enumerate(pick): L = plen(q); m.tube(resample(q, np.array([0, 0.45, 0.80]) * L), np.array([0.0112, 0.0105, 0.0095]) * 2.0 * fat, 3, apex=0.20 * L, phase=i * 1.3) if i < 4 else m.tube(resample(q, np.array([0, 0.55]) * L), np.array([0.0112, 0.0100]) * 2.0 * fat, 3, apex=0.45 * L, phase=i * 1.3)
        return m
    return f
def far_barrel(m1, o, l, v):
    n = 12; a = np.arange(n) / n * 2 * np.pi; D = np.stack([np.cos(a), 0 * a, np.sin(a)], -1); R = [np.nanmean([wrap(o, np.array([0.05 * y ** 1.5, y, 0.03 * y ** 1.5]), unit(D + np.stack([-np.sin(a), 0 * a, np.cos(a)], -1) * k)) for k in (-0.2, -0.07, 0.07, 0.2)], 0) for y in (0.0, 0.42, 0.82)]
    def f(fat):
        m = Mesh(); lathe(m, [R[0] * fat, R[1] * fat, R[2] * fat, R[2] * 0.72], [-0.05, 0.42, 0.90, 0.86], [(0.7, 0, 0, 0, 0.9)] * 4, n, warp=lambda V: V + np.outer(np.clip(V[:, 1], 0, None) ** 1.5, [0.05, 0, 0.03])); m.V[-1][-1, 1] = 0.40; k = np.arange(3 * n); o_ = unit(m.V[-1][k] * [1, 0, 1]); m.N[-1][k] = unit(o_ + np.stack([-o_[:, 2], 0 * o_[:, 0], o_[:, 0]], -1) * np.where(k % n % 2 == 0, 0.5, -0.5)[:, None]); return m
    return f
def seam(A, B, u, w):
    """stitches two open edges with different vertex counts, u and w are the 0..1 positions of each vertex along its edge"""
    i = j = 0; F = []
    while i < len(A) - 1 or j < len(B) - 1:
        if i == len(A) - 1 or (j < len(B) - 1 and w[j + 1] <= u[i + 1]): F.append((A[i], B[j], B[j + 1])); j += 1
        else: F.append((A[i], B[j], A[i + 1])); i += 1
    return F
def far_clam(m1, o, l, v):
    """each shell is two closed strips: the shell (foot -> shoulder -> edge of the mantle) and the mantle (zigzag outer edge -> bottom of the gap)"""
    def f(fat):
        m = Mesh()
        for O, M in ((m1.V[0], m1.V[1]), (m1.V[2], m1.V[3])):
            O, M = O[:66].reshape(22, 3, 3), M[:66].reshape(22, 3, 3)[::-1]; e = M[:, 2] + UP * 0.012; q = lambda R, k: (R[np.round(np.linspace(0, 21, k)).astype(int)] * [fat, 1, fat], np.linspace(0, 1, k))
            for rows, tip in (((q(O[:, 0], 6), q(lerp(O[:, 1], O[:, 2], 0.72), 7), q(e, 11)), 0.0), ((q(e, 11), q(M[:, 0], 8)), 1.0)):
                n = np.cumsum([0] + [len(r) for r, _ in rows]); X = np.vstack([r for r, _ in rows]); T = [f for i in range(len(rows) - 1) for f in seam(range(n[i], n[i + 1]), range(n[i + 1], n[i + 2]), rows[i][1], rows[i + 1][1])]; m.add(X, T, nrm=lift(X, T, 0.6)[0], tip=tip)
        return m
    return f
def far_grass(m1, o, l, v):
    P = m1.info; T = np.array([p[-1] for p in P]); k = min(9, len(P)); lab, _ = kmeans(T, k); pick = [P[max(np.nonzero(lab == c)[0], key=lambda i: T[i, 1])] for c in range(k)]
    def f(fat):
        m = Mesh()
        for i, q in enumerate(pick): leaf(m, q[0], q[-1], 0.010 * fat, i * 2.4 + 0.4)
        return m
    return f
def wedge(m, a, t, w, spin):
    """a thick blunt rod: like leaf but with a wide end at the tip"""
    d = unit(t - a); n = perp(d); b = np.cross(d, n); s = np.cos(spin) * n + np.sin(spin) * b; k = np.cross(s, d); e = np.array([0.0, 0.9, -0.9])[:, None] * s; two(m, np.array([a, t + s * w, t - s * w]), [(0, 1, 2)], (unit(k + e + UP * 0.6), unit(-k + e + UP * 0.6)))
def far_tiers(prof, mid=0.70, n=8, seed=40):
    """three stacked funnels, bright edges and dark gaps, closed with no holes (cabbage coral). prof: (radius, height) as fractions of the near version"""
    def go(m1, o, l, v):
        a = np.arange(n) / n * 2 * np.pi + 0.2; V0 = verts(o).astype(float); az = np.arctan2(V0[:, 2], V0[:, 0]); h = np.hypot(V0[:, 0], V0[:, 2]); R = np.array([np.percentile(h[np.abs(np.angle(np.exp(1j * (az - x)))) < 0.36], 97) for x in a]); H = V0[:, 1].max(); J = np.random.default_rng(seed + v).uniform(-1, 1, (6, n, 2)); K = len(prof)
        def f(fat):
            m = Mesh(); X = []
            for q, (r, y) in enumerate(prof): k = q / (K - 1); rr = lerp(R, R.mean(), k) * r * fat * (1 + 0.09 * J[q, :, 0] * (q > 0)); X.append(np.stack([rr * np.cos(a), np.where(q == 0, y, y * H + 0.035 * J[q, :, 1]), rr * np.sin(a)], -1))
            i = lambda q, j: q * n + j % n; m.add(np.vstack(X + [[[0, H * mid, 0]]]), [f for q in range(K - 1) for j in range(n) for f in ((i(q, j), i(q + 1, j), i(q + 1, j + 1)), (i(q, j), i(q + 1, j + 1), i(q, j + 1)))] + [(i(K - 1, j), K * n, i(K - 1, j + 1)) for j in range(n)]); return m
        return f
    return go
def far_pillar(m1, o, l, v):
    W = [(X, r) for X, r, _ in m1.info]
    if v == 0: Q = np.array([X[-1] for X, _, br in m1.info if br]); lab, _ = kmeans(Q, 26); Q = [Q[lab == c].mean(0) for c in range(26) if (lab == c).any()]
    def f(fat):
        m = Mesh()
        if v == 0:
            D, F, _ = rdome((8, 8, 5, 1), (-0.05, 0.10, 0.75, 1.57)); X = D * [0.25, 0.27, 0.24]; X[:8] = np.stack([X[8:16, 0] * 0.8, np.full(8, -0.05), X[8:16, 2] * 0.8], -1); m.add(X, F)
            for i, q in enumerate(Q): wedge(m, q * [0.45, 0.42, 0.45], q * 1.03, 0.040 * fat, i * 2.4)
            return m
        for i, (X, r) in enumerate(W): m.tube(X[[0, -1]], np.array([r[0], r[-1]]) * 1.16 * fat, 3, apex=0.75 * r[-1], phase=i * 1.7)
        return m
    return f
def far_sargas(m1, o, l, v):
    ns = [5, 6][v]; S, B = m1.info[:ns], m1.info[ns:]; X = np.array([np.append(q[0], q[-1]) for q in B]); k = 44 - ns; lab, _ = kmeans(X, k); A = [(X[lab == c, :3].mean(0), X[lab == c, 3:].mean(0), (lab == c).sum()) for c in range(k) if (lab == c).any()]
    def f(fat):
        m = Mesh()
        for i, P in enumerate(S): leaf(m, P[0], P[-1], 0.009, i * 2.4)
        for i, (a, t, c) in enumerate(A): d = t - a; L = np.linalg.norm(d); d = d / L; (wedge if i % 2 else leaf)(m, a - d * 0.02, a + d * (L + 0.050), 0.036 * fat * np.sqrt(c / 2.5), i * 2.4)
        return m
    return f
def far_gorgon(m1, o, l, v):
    P = m1.info; n = len(P); k = min(n, 44); q = min((88 - 2 * k) // 4, k)
    def f(fat):
        m = Mesh(); w = 0.021 * fat
        for i, X in enumerate(P[:k]):
            if i >= q: wedge(m, X[0], X[-1], w * 1.25, i * 2.4); continue
            Q = resample(X, np.array([0, 0.5, 1.0]) * plen(X)); d = unit(Q[2] - Q[0]); a = perp(d); s = np.cos(i * 2.4) * a + np.sin(i * 2.4) * np.cross(d, a); nn = np.cross(s, d); V = np.array([Q[0], Q[1] - s * w, Q[1] + s * w, Q[2] - s * w, Q[2] + s * w]); e = np.array([0, -0.9, 0.9, -0.9, 0.9])[:, None] * s; two(m, V, [(0, 2, 1), (1, 2, 4), (1, 4, 3)], (unit(nn + e + UP * 0.6), unit(-nn + e + UP * 0.6)))
        return m
    return f
def far_lumps(hi, lo, c, jit=0.10, floor=-0.03):
    """a closed dome of 76 triangles, raised vertices (cup rims / finger tips, bright) between sunken ones (gaps, dark)"""
    def go(m1, o, l, v):
        k = (12, 12, 12, 8, 1); D, F, q = rdome(k, (-0.05, 0.16, 0.56, 1.02, 1.57)); c_ = np.array(c); J = np.vstack([unit(D + np.random.default_rng(i).normal(size=D.shape) * jit) for i in range(21)]); r = np.nanpercentile(wrap(o, c_, J).reshape(21, -1), 88, axis=0); i = np.concatenate([np.arange(n) for n in k]); up = ((i + (q == 2)) % 2 == 0) | (q == 4); r = np.where(np.isnan(r), np.nanmedian(r), r) * np.where(up, hi, lo)
        def f(fat): m = Mesh(); X = c_ + D * (r * fat)[:, None]; X[:12] = np.stack([X[12:24, 0] * 0.96, np.full(12, floor), X[12:24, 2] * 0.96], -1); m.add(X, F); return m
        return f
    return go
def far_mushroom(m1, o, l, v):
    V = m1.V[-1]; C = (len(V) - 1) // 5; j = np.round(np.arange(12) / 12 * C).astype(int) // 2 * 2
    def f(fat):
        m = Mesh(); X = np.vstack([(V[q * C + j] + V[q * C + (j + 1) % C]) / 2 for q in (0, 2, 3)] + [V[-1:] + UP * 0.012]); c = V[-1] * [1, 0, 1]; X = c + (X - c) * [fat, 1, fat]; m.add(X, [f for q in range(2) for i in range(12) for f in ((q * 12 + i, (q + 1) * 12 + (i + 1) % 12, q * 12 + (i + 1) % 12), (q * 12 + i, (q + 1) * 12 + i, (q + 1) * 12 + (i + 1) % 12))] + [(24 + i, 36, 24 + (i + 1) % 12) for i in range(12)]); return m
    return f
def far_xmas(m1, o, l, v):
    def f(fat):
        m = Mesh()
        for i, (p, d, H, R) in enumerate(m1.info): n = perp(d); b = np.cross(d, n); a = np.arange(4) * np.pi / 2 + i; m.add(np.vstack([p + d * H * 0.16 + R * 0.80 * fat * (np.cos(a)[:, None] * n + np.sin(a)[:, None] * b), p + d * H * 1.03, p - UP * 0.003]), [f for j in range(4) for f in ((j, (j + 1) % 4, 4), ((j + 1) % 4, j, 5))])
        return m
    return f
def far_vase(m1, o, l, v):
    def f(fat):
        m = Mesh()
        if v == 0:
            for (c, H, R, le, a, lip, wy), n in zip(m1.info, (7, 6, 5)):
                i = np.round(np.arange(n) / n * len(a)).astype(int); b = a[i]; g = lambda r, y, t: c + np.stack([r * np.cos(b) + le[0] * t, y + 0 * b, r * np.sin(b) * 0.88 + le[1] * t], -1); V = np.vstack([g(0.44 * R * fat, -0.05, 0.0), g(0.66 * R * fat, 0.46 * H, 0.30), g(1.04 * R * lip[i] * fat, H + wy[i], 1.0), c + [le[0] * 0.70, 0.70 * H, le[1] * 0.70]]); m.add(V, [f for r in (0, 1) for j in range(n) for f in ((r * n + j, (r + 1) * n + (j + 1) % n, r * n + (j + 1) % n), (r * n + j, (r + 1) * n + j, (r + 1) * n + (j + 1) % n))] + [(2 * n + j, 3 * n, 2 * n + (j + 1) % n) for j in range(n)])
            return m
        for i, G in enumerate(m1.info):
            Nu, Nv = G.shape[:2]; e = np.round(np.linspace(1, Nu - 2, 7 if i < 3 else 5)).astype(int); c = G[Nu // 2, 0]; E = G[Nu // 2, 0] + (G[e, -1] - c) * [fat, 1, fat]; k = len(e)
            if i == 3: two(m, np.vstack([c, E]), [(0, j + 1, j + 2) for j in range(k - 1)]); continue
            M = G[[Nu // 4, Nu // 2, Nu - 1 - Nu // 4], Nv // 2]; two(m, np.vstack([c, M, E]), [(0, 1, 2), (0, 2, 3), (0, 4, 1), (0, 3, 3 + k), (1, 4, 5), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 8), (2, 8, 3), (3, 8, 9), (3, 9, 10)])
        return m
    return f
FAR = {  # kind: (how to simplify, how many near vertices give the colour)
    'staghorn': (far_bush(44, w=0.024), 6), 'table': (far_table, 6), 'brain': (far_dec(88), 6), 'finger': (far_studs((8, 8, 5, 1), (-0.05, 0.10, 0.68, 1.57), (0, 0.012, 0), 0.86, 18, 0.076, 1.02, -0.025, dig=0.72), 3), 'fan': (far_fan, 8), 'plate': (far_plate, 20), 'tube': (far_tube, 3), 'soft': (far_soft, 8),
    'anemone': (far_studs((8, 8, 5, 1), (-0.05, 0.18, 0.70, 1.57), (0, 0.03, 0), 0.62, 18, 0.050, 1.03, dig=0.45), 4), 'leather': (far_leather, 5), 'whip': (far_whip, 6), 'barrel': (far_barrel, 3), 'clam': (far_clam, 1), 'rock': (far_dec(86, sink=-0.055), 3), 'star': (far_dec(64, True), 3), 'urchin': (far_bush(38, lambda m, v: blob(m, np.array([0, 0.024, 0]), np.array([0.05, 0.036, 0.05]), np.random.default_rng(1)), 0.12, 0.024, 0.006), 6), 'grass': (far_grass, 6),
    'cabbage': (lambda m1, o, l, v: far_tiers([((0.55, -0.045), (1.00, 0.30), (0.74, 0.20), (0.76, 0.66), (0.46, 0.48), (0.38, 0.98)), ((0.55, -0.045), (1.00, 0.44), (0.76, 0.36), (0.78, 0.82), (0.44, 0.68), (0.36, 1.00))][v])(m1, o, l, v), 4), 'pillar': (far_pillar, 4), 'gorgon': (far_gorgon, 6), 'cup': (far_lumps(1.04, 0.87, (0, 0.015, 0)), 4), 'mushroom': (far_mushroom, 90), 'xmas': (far_xmas, 5), 'vase': (far_vase, 4), 'sargas': (far_sargas, 10),
}
def far(kind, v, m1, o, l):
    """builds lod2: searches the thickness so that its coverage matches lod1, paints it from lod0, balances the brightness with lod1"""
    fn, near = FAR[kind]; f = fn(m1, o, l, v); A = verts(o); C, R = (A.min(0) + A.max(0)) / 2, np.linalg.norm(np.ptp(A, 0)) / 2 * 1.03; ref = Glance(l, C, R); name = f'{kind}_{v}_lod2'; x, hist, ob, best = 0.0, [], None, None
    for it in range(7):
        q = make('tam', f(float(np.exp(x)))); g = Glance(q, C, R); y = float(np.log(g.cov.mean() / ref.cov.mean())); hist.append((x, y))
        if best is None or abs(y) < abs(best[0]):
            if best: bpy.data.objects.remove(best[1])
            best = (y, q, g, x)
        else: bpy.data.objects.remove(q)
        if abs(best[0]) < 0.012: break
        x = float(np.clip(x - y * 0.7 if len(hist) < 2 or abs(hist[-1][0] - hist[-2][0]) < 1e-6 or abs(hist[-1][1] - hist[-2][1]) < 1e-6 else hist[-1][0] - hist[-1][1] * (hist[-1][0] - hist[-2][0]) / (hist[-1][1] - hist[-2][1]), max(-0.9, best[3] - 0.5), min(1.1, best[3] + 0.5)))
    y, ob, g, x = best; ob.name = name; ob.data.name = name; paint(o, ob, near, kind == 'clam')
    if kind in ('rock', 'brain'): borrow(o, ob, near=2 if kind == 'rock' else 8); g = Glance(ob, C, R)
    e = settle(ob, g, ref.light(*attrs(l))); a = verts(ob); d = np.ptp(a, 0)
    print(f'     lod2 {tris(ob):3d} tris, {len(a):3d} vertices | thickness {np.exp(x):.2f} | covers {np.exp(y) * 100:.0f}% outline off by {misfit(g, ref) * 100:.0f}% | colour off by {e[0] * 100:.1f}% tips {e[1] * 100:+.1f}% occlusion x{e[2]:.2f} glow x{e[3]:.2f} height {e[4][0]:.2f} {e[4][1]:.2f} {e[4][2]:.2f} | {d[0]:.2f} x {d[1]:.2f} x {d[2]:.2f}'); return ob

def build(kind):
    fn, nv, dist, pw = TYPES[kind]; out = []
    for v in range(nv):
        t = time.time(); o = make(f'{kind}_{v}_lod0', fn(v, 0), seed=v + len(kind)); bake_ao(o, dist, 40, ground=0.0, power=pw); crevice(o); m1 = fn(v, 1); l = make(f'{kind}_{v}_lod1', m1, seed=v + len(kind)); transfer(o, l, {'barrel': 2, 'rock': 3, 'table': 6}.get(kind, 10)); cv = match(o, l)
        if kind == 'rock' or (kind, v) == ('pillar', 1): borrow(o, l)
        a = verts(o); d = np.ptp(a, 0); print(f'  {o.name}: {tris(o)} tris, {len(a)} vertices | lod1 {tris(l)} ({tris(l) / tris(o) * 100:.0f}%, covers {cv * 100:.0f}%) | {d[0]:.2f} x {d[1]:.2f} x {d[2]:.2f}, y {a[:, 1].min():.3f} | AO {get_attr(o, "Col")[:, 3].mean():.2f} | {time.time() - t:.1f}s'); out += [o, l] + ([far(kind, v, m1, o, l)] if kind in FAR else [])
    return out

# ---------------------------------------------------------------- test pictures: coloured as in the game
TINT = {'staghorn': ('#c98a4b', '#cfe0ff'), 'table': ('#a9805a', '#e9d9c4'), 'brain': ('#a7a14a', '#d8d890'), 'finger': ('#c25f86', '#ffd3df'), 'fan': ('#c8452f', '#ffb08a'), 'plate': ('#8f7fc0', '#f1e6ff'), 'tube': ('#8a63b8', '#d9b8ff'), 'soft': ('#e0607a', '#ffd9d0'), 'anemone': ('#8f9a5a', '#c78bff'), 'leather': ('#c9b680', '#fff2cf'), 'whip': ('#d0613a', '#ffc7a0'), 'barrel': ('#9a5a48', '#d8a48c'), 'clam': ('#b9ae9a', '#2b6cff'), 'rock': ('#8d8172', '#8d8172'), 'star': ('#2f62d8', '#7fa6ff'), 'urchin': ('#1b1720', '#4a3a5a'), 'grass': ('#5f9a3e', '#a8c860'), 'cabbage': ('#8f8a2c', '#e6e070'), 'pillar': ('#9a8a58', '#f2e8c0'), 'gorgon': ('#8c6f9c', '#ecd8f0'), 'cup': ('#d8481c', '#ffc23a'), 'mushroom': ('#6a3f7c', '#c8e06a'), 'xmas': ('#d8641c', '#fff0c8'), 'vase': ('#b8688c', '#f4c8e0'), 'sargas': ('#6b5a1e', '#d8b84a')}
def look(fog=0.0, bg='#1b5f8c'):
    """test material: Col.rgb x (the coral's colour -> tip colour by _MAT.w) x AO, plus translucency, plus water haze by distance"""
    mat = bpy.data.materials.new('pvm'); mat.use_nodes = True; mat.use_backface_culling = True; nt = mat.node_tree; N = nt.nodes; K = nt.links; N.clear(); out = N.new('ShaderNodeOutputMaterial')
    def attr(n, t='GEOMETRY'): a = N.new('ShaderNodeAttribute'); a.attribute_name = n; a.attribute_type = t; return a
    def mixc(a, b, f, mode='MIX'):
        x = N.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = mode; x.inputs['Factor'].default_value = f if np.isscalar(f) else 0
        if not np.isscalar(f): K.new(f, x.inputs['Factor'])
        K.new(a, x.inputs[6]); K.new(b, x.inputs[7]); return x.outputs[2]
    c, mt, t1, t2 = attr('Col'), attr('_MAT'), attr('tint', 'OBJECT'), attr('tip', 'OBJECT'); sp = N.new('ShaderNodeSeparateColor'); K.new(mt.outputs['Color'], sp.inputs['Color'])
    base = mixc(mixc(mixc(t1.outputs['Color'], t2.outputs['Color'], mt.outputs['Alpha']), c.outputs['Color'], 1.0, 'MULTIPLY'), c.outputs['Alpha'], 0.85, 'MULTIPLY'); bs = N.new('ShaderNodeBsdfPrincipled'); K.new(base, bs.inputs['Base Color']); K.new(sp.outputs[0], bs.inputs['Roughness']); bs.inputs['Specular IOR Level'].default_value = 0.25
    kd, co, nz, wv, bm, ad = attr('pattern', 'OBJECT'), N.new('ShaderNodeTexCoord'), N.new('ShaderNodeTexNoise'), N.new('ShaderNodeMath'), N.new('ShaderNodeBump'), N.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 11.0; nz.inputs['Detail'].default_value = 1.0; ad.inputs['Scale'].default_value = 55.0; ad.inputs['Detail'].default_value = 3.0; K.new(co.outputs['Object'], nz.inputs['Vector']); K.new(co.outputs['Object'], ad.inputs['Vector']); wv.operation = 'SINE'; ml0 = N.new('ShaderNodeMath'); ml0.operation = 'MULTIPLY'; ml0.inputs[1].default_value = 95.0; K.new(nz.outputs[0], ml0.inputs[0]); K.new(ml0.outputs[0], wv.inputs[0]); hx = N.new('ShaderNodeMix'); hx.data_type = 'FLOAT'; K.new(kd.outputs['Fac'], hx.inputs['Factor']); K.new(ad.outputs[0], hx.inputs[2]); K.new(wv.outputs[0], hx.inputs[3]); K.new(hx.outputs[0], bm.inputs['Height']); bm.inputs['Distance'].default_value = 0.006; bm.inputs['Strength'].default_value = 0.7; K.new(bm.outputs[0], bs.inputs['Normal'])
    tr = N.new('ShaderNodeBsdfTranslucent'); K.new(base, tr.inputs['Color']); mx = N.new('ShaderNodeMixShader'); ml = N.new('ShaderNodeMath'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = 0.55; K.new(sp.outputs[1], ml.inputs[0]); K.new(ml.outputs[0], mx.inputs[0]); K.new(bs.outputs[0], mx.inputs[1]); K.new(tr.outputs[0], mx.inputs[2]); last = mx.outputs[0]
    if fog: cd = N.new('ShaderNodeCameraData'); e = N.new('ShaderNodeEmission'); e.inputs['Color'].default_value = (*srgb(bg), 1); f = N.new('ShaderNodeMath'); f.operation = 'MULTIPLY'; f.inputs[1].default_value = -fog; K.new(cd.outputs['View Distance'], f.inputs[0]); g = N.new('ShaderNodeMath'); g.operation = 'EXPONENT'; K.new(f.outputs[0], g.inputs[0]); q = N.new('ShaderNodeMixShader'); K.new(g.outputs[0], q.inputs[0]); K.new(e.outputs[0], q.inputs[1]); K.new(last, q.inputs[2]); last = q.outputs[0]
    K.new(last, out.inputs['Surface']); return mat

def shot(path, obs, views, size=(1400, 900), cols=2, fov=28, fog=0.0, bg='#1b5f8c', shade=True):
    """views: [(eye, target)] in the game's coordinates. obs: objects already in place, with ob['tint'], ob['tip']"""
    sc = bpy.context.scene; mat = look(fog, bg); keep = [o for o in sc.objects if o.type == 'MESH']
    for o in keep: o.hide_render = o not in obs
    for me in {o.data for o in obs}: me.materials.clear(); me.materials.append(mat)
    w = bpy.data.worlds.new('pv'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (*srgb(bg), 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.85; tmp_ob = []
    for d, e, col in (((-0.45, -0.8, -0.5), 4.6, (1, 0.96, 0.88)), ((0.7, 0.4, 0.5), 0.6, (0.45, 0.75, 1))): L = bpy.data.lights.new('pv', 'SUN'); L.energy = e; L.color = col; L.angle = 0.03; L.use_shadow = shade; q = bpy.data.objects.new('pv', L); q.rotation_mode = 'QUATERNION'; q.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(to_b(np.array(d)))); sc.collection.objects.link(q); tmp_ob.append(q)
    cam = bpy.data.cameras.new('pv'); cam.angle = math.radians(fov); co = bpy.data.objects.new('pv', cam); sc.collection.objects.link(co); tmp_ob.append(co); sc.camera = co; cam.clip_start = 0.01; cam.clip_end = 200
    sc.render.engine = 'BLENDER_EEVEE'; rows = math.ceil(len(views) / cols); W, H = size[0] // cols, size[1] // rows; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.image_settings.file_format = 'PNG'; sc.view_settings.view_transform = 'AgX'; sheet = np.zeros((rows * H, cols * W, 4), np.float32)
    for i, (eye, tgt) in enumerate(views):
        p, q = Vector(to_b(np.array(eye, float))), Vector(to_b(np.array(tgt, float))); co.location = p; co.rotation_mode = 'QUATERNION'; co.rotation_quaternion = (q - p).to_track_quat('-Z', 'Y'); tmp = path + f'.{i}.png'; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(tmp); a = np.zeros(W * H * 4, np.float32); im.pixels.foreach_get(a); r, c = i // cols, i % cols; y0 = (rows - 1 - r) * H; sheet[y0:y0 + H, c * W:(c + 1) * W] = a.reshape(H, W, 4); bpy.data.images.remove(im); os.remove(tmp)
    im = bpy.data.images.new('sheet', cols * W, rows * H); im.pixels.foreach_set(sheet.ravel()); im.filepath_raw = path; im.file_format = 'PNG'; im.save(); print('PICTURE', path)
    for o in tmp_ob: bpy.data.objects.remove(o)
    for me in {o.data for o in obs}: me.materials.clear()

def sheet(kind, obs, folder):
    """variants side by side: from the side, at an angle from above (as a diver sees them), up close, distant version"""
    A = [o for o in obs if o.name.endswith('lod0')]; B = [o for o in obs if o.name.endswith('lod1')]; w = max(np.ptp(verts(o)[:, 0]) for o in A) * 1.12; h = max(verts(o)[:, 1].max() for o in A); n = len(A)
    for g in (A, B):
        for i, o in enumerate(g): o.location = to_b(np.array([(i - (n - 1) / 2) * w, 0, 0])); o['tint'] = [float(x) for x in srgb(TINT[kind][0])]; o['tip'] = [float(x) for x in srgb(TINT[kind][1])]
    T = math.tan(math.radians(14)); c = (0, h * 0.47, 0); x0 = (-(n - 1) / 2) * w; R = max(w * n / 2, h * 1.75) * 1.03; D = R / T; r1 = max(w / 2, h * 0.86) * 0.80; d1 = r1 / T; r2 = max(w * n / 2, h * 0.9) * 1.05; d2 = r2 / T
    v = lambda D, el, az=0: (math.sin(az) * math.cos(el) * D, math.sin(el) * D, math.cos(az) * math.cos(el) * D); p = lambda c, e: (tuple(np.add(c, e)), c)
    shot(f'{folder}/{kind}_a.png', A, [p(c, v(D, 0.10)), p(c, v(D, 0.80, 0.0))], cols=1); shot(f'{folder}/{kind}_b.png', A, [p((x0, h * 0.5, 0), v(d1, 0.42, -0.35))], size=(700, 450), cols=1); shot(f'{folder}/{kind}_c.png', B, [p(c, v(d2, 0.35))], size=(700, 450), cols=1)
    im = [bpy.data.images.load(f'{folder}/{kind}_{q}.png') for q in 'bc']; px = [np.array(i.pixels[:], np.float32).reshape(450, 700, 4) for i in im]; J = bpy.data.images.new('j', 1400, 450); J.pixels.foreach_set(np.concatenate(px, 1).ravel()); J.filepath_raw = f'{folder}/{kind}_b.png'; J.file_format = 'PNG'; J.save(); os.remove(f'{folder}/{kind}_c.png')
    for o in obs: o.location = (0, 0, 0)

def farsheet(obs, path):
    """pairs of lod1 | lod2 side by side: <path>_large.png to check the shape, <path>_real.png drawn at the real size of 25 pixels and then enlarged 4 times"""
    P = [(a, b) for a in obs for b in obs if a.name.endswith('lod1') and b.name == a.name[:-1] + '2']; cols = 7; show = []; rows = max(6, math.ceil(len(P) / cols)); cw, ch = 2.0, 9 / 14 * 2.0 * cols / rows
    for q, (a, b) in enumerate(P):
        V = verts(a); d = np.ptp(V, 0); k = min(ch * 0.80 / d[1], 0.96 / max(d[0], d[2])); kind = a.name.rsplit('_', 2)[0]; t = PAL[kind][int(a.name.split('_')[1]) % len(PAL[kind])]
        for i, o in enumerate((a, b)): o.scale = (k,) * 3; o.rotation_euler = (0, 0, 0.5); o.location = to_b(np.array([(q % cols - (cols - 1) / 2) * cw + (i - 0.5) * 0.98, -(q // cols) * ch, 0])); o['tint'] = [float(x) for x in srgb(t[0])]; o['tip'] = [float(x) for x in srgb(t[1])]; o['pattern'] = 0.0; show.append(o)
    bpy.context.view_layer.update(); T = math.tan(math.radians(6)); D = cols * cw / 2 / T; el = 0.22; c = (0, -(rows - 1) / 2 * ch + ch * 0.36, 0); eye = (0, c[1] + math.sin(el) * D, math.cos(el) * D)
    shot(path + '_large.png', show, [(eye, c)], cols=1, fov=12)
    for name, shade in (('_real.png', True), ('_unshaded.png', False)): shot(path + name, show, [(eye, c)], size=(350, 225), cols=1, fov=12, shade=shade); im = bpy.data.images.load(path + name); a = np.zeros(350 * 225 * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(225, 350, 4).repeat(4, 0).repeat(4, 1); J = bpy.data.images.new('j', 1400, 900); J.pixels.foreach_set(a.ravel()); J.filepath_raw = path + name; J.file_format = 'PNG'; J.save()
    for o in show: o.location = (0, 0, 0); o.scale = (1, 1, 1); o.rotation_euler = (0, 0, 0)

PAL = {'staghorn': [('#c49a5c', '#e8e4ff'), ('#6f86c9', '#dfe9ff'), ('#a9b06a', '#f4f0c8')], 'table': [('#a07a58', '#ecdcc6'), ('#7d8a55', '#dfe6b0'), ('#8a6d98', '#ecd6f2')], 'brain': [('#8f9a45', '#c8cf80'), ('#b08a4a', '#d8c080'), ('#6f8f6a', '#b0d0a0')], 'finger': [('#c8557f', '#ffc4d6'), ('#c7a043', '#fff0b0'), ('#8a5bb0', '#dcc0ff')], 'fan': [('#c23b2a', '#ff9c78'), ('#d9772b', '#ffd090'), ('#8e3f86', '#e6a4e0'), ('#d8b040', '#fff0a8')], 'plate': [('#9a7a58', '#f0e0c8'), ('#7d8f4f', '#e8f0b8'), ('#8574b4', '#efe4ff')], 'tube': [('#8a5fc0', '#dcc0ff'), ('#d8a53a', '#fff0a0')], 'soft': [('#d9405c', '#ffb4a8'), ('#e58a3c', '#ffe2a8'), ('#b04fc0', '#f4c0ff')], 'anemone': [('#7f8a4c', '#c070ff'), ('#c9b48a', '#ffb8d8')], 'leather': [('#c8b47c', '#fff0c8'), ('#a8a070', '#e8e4b8')], 'whip': [('#cf5a30', '#ffc090'), ('#d8c5a0', '#ffffff')], 'barrel': [('#8f5246', '#d09a80')], 'clam': [('#b5ab98', '#1f62ff')], 'rock': [('#85796a', '#a8687c'), ('#7d7a70', '#7f8a5c')], 'star': [('#2458d8', '#80a8ff'), ('#e0662a', '#ffd070')], 'urchin': [('#1a1620', '#57466a')], 'grass': [('#5f9a3e', '#b0cc68')], 'cabbage': [('#8f8a2c', '#e6e070'), ('#a8812c', '#f6dc88')], 'pillar': [('#9a8a58', '#f2e8c0'), ('#7f8f6a', '#dcecc0')], 'gorgon': [('#8c6f9c', '#ecd8f0'), ('#a08a50', '#f0e2a8')], 'cup': [('#d8481c', '#ffb03a'), ('#e06a1c', '#ffd84a')], 'mushroom': [('#6a3f7c', '#c8e06a')], 'xmas': [('#d8641c', '#fff0c8'), ('#2a4ac0', '#d8e8ff')], 'vase': [('#b8688c', '#f4c8e0'), ('#b89a34', '#f0e488')], 'sargas': [('#6b5a1e', '#d8b84a'), ('#7a6a24', '#c8c050')]}
def collage(obs, path, seed=11, which='lod0'):
    """the whole reef: about 65 corals of every kind on uneven ground, the diver's eye 2.5 m away, at a low angle"""
    rng = np.random.default_rng(seed); by = {}; [by.setdefault(o.name.split('_')[0], []).append(o) for o in obs if o.name.endswith(which)]; g = lambda x, z: 0.55 * np.exp(-((z + 1.7) / 1.0) ** 2) * (0.75 + 0.35 * np.sin(1.3 * x + 0.8)) + 0.10 * np.sin(2.1 * x + 1) * np.sin(1.9 * z) + 0.03 * np.sin(6 * x) * np.sin(5 * z + 2) - 0.02
    n = 150; X, Z = np.meshgrid(np.linspace(-7, 7, n), np.linspace(-11, 3.4, n), indexing='ij'); V = np.stack([X.ravel(), g(X, Z).ravel(), Z.ravel()], -1); nz = fbm(V, 3.0, 4, 2); V[:, 1] += 0.05 * nz; F = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(n - 1) for j in range(n - 1)]; gr = mesh_obj('ground', V, F, np.clip(0.75 + 0.35 * nz[:, None], 0.4, 1) * np.ones(3)); gr['tint'] = [float(c) for c in srgb('#a99c80')]; gr['tip'] = gr['tint']; show = [gr]
    def add(kind, i, x, y, z, sc, yaw, tx=0.0, tz=0.0):
        src = by[kind][i % len(by[kind])]; o = bpy.data.objects.new('copy', src.data); bpy.context.scene.collection.objects.link(o); o.rotation_euler = (tx, tz, yaw); o.scale = (sc,) * 3; o.location = to_b(np.array([x, y, z])); t = PAL[kind][int(rng.integers(len(PAL[kind])))]; h = rng.uniform(0.85, 1.12); o['tint'] = [float(c * h) for c in srgb(t[0])]; o['tip'] = [float(c) for c in srgb(t[1])]; o['pattern'] = 1.0 if kind == 'brain' else 0.0; show.append(o); return o
    if 'rock' in by:
        for i, (x, z, sc) in enumerate([(-1.7, -1.9, 1.05), (-0.45, -2.3, 1.15), (0.9, -2.0, 1.0), (2.2, -2.2, 1.2), (-2.8, -2.6, 1.2), (0.25, -1.1, 0.62), (-1.25, -0.75, 0.55), (1.75, -0.85, 0.6), (3.6, -3.2, 1.3), (-0.6, -3.8, 1.5)]): add('rock', i, x, g(x, z) - 0.10 * sc, z, sc, rng.random() * 6.28)
    bpy.context.view_layer.update(); vs, ps, off = [], [], 0
    for o in show: o.data.calc_loop_triangles(); vs += [o.matrix_world @ q.co for q in o.data.vertices]; ps += [tuple(k + off for k in t.vertices) for t in o.data.loop_triangles]; off += len(o.data.vertices)
    bvh = BVHTree.FromPolygons(vs, ps); put = []
    want = [('table', 4, 0.60, 0.95), ('barrel', 1, 0.42, 0.9), ('staghorn', 10, 0.34, 0.95), ('plate', 5, 0.42, 0.85), ('brain', 6, 0.36, 0.75), ('fan', 5, 0.38, 0.95), ('whip', 2, 0.28, 0.9), ('tube', 3, 0.28, 0.85), ('leather', 4, 0.23, 1.0), ('soft', 6, 0.27, 0.95), ('anemone', 4, 0.27, 0.9), ('clam', 1, 0.28, 1.0), ('finger', 12, 0.20, 1.0), ('urchin', 2, 0.15, 1.0), ('grass', 6, 0.10, 1.0), ('star', 3, 0.14, 1.0), ('cabbage', 4, 0.50, 0.62), ('pillar', 5, 0.36, 0.72), ('gorgon', 5, 0.30, 0.80), ('vase', 3, 0.40, 0.70), ('sargas', 5, 0.26, 0.85), ('cup', 6, 0.20, 0.85), ('mushroom', 5, 0.19, 0.80), ('xmas', 14, 0.05, 1.3)]
    for kind, cnt, r, sc in want:
        if kind not in by: continue
        for i in range(cnt):
            for _ in range(500):
                front = kind in ('star', 'urchin', 'grass', 'clam', 'anemone', 'finger', 'leather', 'cup', 'mushroom', 'xmas'); z = rng.uniform(-1.6, 0.95) if front else rng.uniform(-3.3, 0.25); x = rng.uniform(-1, 1) * (1.15 + 0.60 * (1.25 - z)); q = sc * rng.uniform(0.78, 1.15); hit = bvh.ray_cast(Vector(to_b(np.array([x, 4.0, z]))), Vector((0, 0, -1)))
                if hit[0] is None or hit[1].z < 0.62 or any((x - a) ** 2 + (z - b) ** 2 < ((r * q + c) * 0.74) ** 2 for a, b, c in put): continue
                put.append((x, z, r * q)); N = hit[1]; add(kind, i, x, hit[0].z - 0.012, z, q, rng.uniform(-0.6, 0.6) if kind == 'fan' else rng.random() * 6.28, -N.y * 0.0 + rng.normal() * 0.05, rng.normal() * 0.05); break
    print('reef:', len(show) - 1, 'corals,', sum(tris(o) for o in show[1:]), 'triangles')
    shot(path + '.png', show, [((0.15, 1.05, 2.75), (0.0, 0.42, -0.6))], cols=1, fov=62, fog=0.085, bg='#17669c'); shot(path + '_near.png', show, [((-1.0, 0.95, 1.55), (-0.7, 0.30, -0.4)), ((1.0, 1.20, 1.45), (0.75, 0.25, -0.4))], size=(1400, 700), cols=2, fov=52, fog=0.085, bg='#17669c')
    for o in show[1:]: bpy.data.objects.remove(o)
    bpy.data.objects.remove(gr)

if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []; opt = {}
    for k in ('--sheet', '--collage', '--far', '--out'):
        if k in argv: i = argv.index(k); opt[k] = argv[i + 1]; del argv[i:i + 2]
    exp = '--export' in argv; kinds = [a for a in argv if not a.startswith('--')] or list(TYPES); kinds = list(TYPES) if exp else kinds; reset(); t0 = time.time(); every = []
    for k in kinds: print(k); obs = build(k); every += obs; sheet(k, obs, opt['--sheet']) if '--sheet' in opt else None
    print('total', sum(tris(o) for o in every), 'triangles,', f'{time.time() - t0:.0f}s')
    if '--far' in opt: farsheet(every, os.path.join(opt['--far'], 'far'))
    if '--collage' in opt: collage(every, os.path.join(opt['--collage'], 'collage'))
    if exp: export(opt.get('--out', os.path.join(MODELS, 'corals.glb')), every)
