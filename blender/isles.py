"""Six limestone islands in the style of Ha Long and Lan Ha bays (isles.glb). y = 0 is the waterline, the origin is in the middle of the island, in metres.
Run: Blender --background --factory-startup --python blender/isles.py -- [0..5] [view|game|evening|near|beach] [grain] [export]   (game: as large as in the game, without back faces · grain: imitates the grain of leaves and rock · export: write the file, give no island number)
How they are built: an island = many "pillars" of rock pushed into each other. Each pillar is a regular grid: vertices close together around it (~2 m) for the grooves and vertical stripes, sparse along its height, with double rows exactly at the ledges and the tide notch.
Grooves, cracks and coloured stripes come from noise stretched along the vertical axis, computed in island coordinates, so cracks run on from one pillar to the next. Ledges are planes all tilted the same way (the bedding of the rock).
Trees are separate convex clumps scattered on the tops, ledges and cracks; only where an eye near the water can see them.
_MAT: x roughness · y = 1 trees, 0 rock and sand · z = 1 a band of wet rock (sand) near the water · w = 0"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boat import *
from mathutils.kdtree import KDTree

UP = Vector((0, 1, 0))
def nz(P, lam, oc=2, seed=0., sy=1.): return fbm(np.asarray(P, float) * [1 / lam, sy / lam, 1 / lam], 1., oc, seed)          # noise with wavelength lam (m); sy < 1: stretched vertically
def tri(F): return [(f[0], f[k], f[k + 1]) for f in F for k in range(1, len(f) - 1)]
def vnorm(V, F):
    """Vertex normals, larger faces count more"""
    T = np.array(tri(F)); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, T[:, k], n)
    return unit(N)
def tree_of(V, F): return BVHTree.FromPolygons([Vector(p) for p in V], tri(F), all_triangles=True)

class Isle:
    def __init__(s, name, seed, dip=(0., 0.), dx=2., dy=6., notch=2.6, big=2.4, fl=1.5, cr=3.2, r0=3.6, veg=0., bald=0., blk=.8):
        s.name, s.seed, s.dip, s.dx, s.dy, s.notch, s.big, s.fl, s.cr, s.r0, s.veg, s.bald, s.blk = name, seed, dip, dx, dy, notch, big, fl, cr, r0, veg, bald, blk; s.rg = np.random.default_rng(seed); s.rocks = []; s.more = []; s.puffs = []

# ===================== ROCK =====================
def cnorm(V, F, ang=40.):
    """Normals by face angle: where two faces differ by more than ang degrees the edge stays sharp"""
    fn = np.zeros((len(F), 3))
    for i, f in enumerate(F):
        for k in range(1, len(f) - 1): fn[i] += np.cross(V[f[k]] - V[f[0]], V[f[k + 1]] - V[f[0]])
    fu = unit(fn); adj = [[] for _ in range(len(V))]; c = math.cos(math.radians(ang))
    for i, f in enumerate(F):
        for v in f: adj[v].append(i)
    adj = [np.array(a) for a in adj]; o = []
    for i, f in enumerate(F): o.append(np.array([unit((fn[g] * ((fu[g] @ fu[i]) > c)[:, None]).sum(0)) for g in (adj[v] for v in f)]))
    return o
def patch(I, P): return smooth(.12, .20, .75 * nz(P, 36, 2, I.seed + 20, .8) + .5 * nz(P, 12, 2, I.seed + 21, .6) + I.veg - .12) * smooth(6, 9, P[:, 1])          # 0..1: where trees cover the wall
def groove(P, t, lam, seed, sy):
    """Horizontal distance (m) to the nearest crack: a crack is where the noise changes sign"""
    a = nz(P, lam, 2, seed, sy); g = np.abs(nz(P + t * .7, lam, 2, seed, sy) - nz(P - t * .7, lam, 2, seed, sy)) / 1.4; return np.abs(a) / (g + .012)
def carve(I, P, n, d_=None, lim=99.):
    """Pushes the wall along the horizontal direction n: large waves, vertical grooves, deep cracks, the notch cut by the waves. Returns the new position and how hollow it is 0..1 (to shade it)"""
    s = I.seed; y = P[:, 1]; t = np.stack([-n[:, 2], 0 * y, n[:, 0]], -1); u = nz(P, 34, 2, s, .5); pat = .25 + .75 * smooth(-.30, .20, nz(P, 42, 2, s + 1, .8)); g = groove(P, t, 13, s + 2, .05); k = groove(P, t, 30, s + 3, .03); hy = smooth(3, 10, y); hk = hy * smooth(-.45, -.1, nz(P, 50, 2, s + 13, .9))
    d = I.big * u + hy * pat * I.fl * (smooth(0, 2.4, g) - .75) - I.cr * hk * np.clip(1 - k / 1.5, 0, 1); y = y / np.where(y > 1, 1 + .34 * nz(P * [1, 0, 1], 21, 2, s + 31), 1); nd = np.minimum(I.notch * np.clip(.85 + 1.4 * nz(P * [1, 0, 1], 26, 2, s + 4), .3, 1.5), .34 * lim); d = np.maximum(d, -.45 * lim)
    d -= nd * np.interp(y, [-3, -.8, .5, 1.5, 2.5, 3.5, 4.9, 9], [.55, .92, 1, 1, .86, .42, -.10, 0]); return P + (n if d_ is None else d_) * d[:, None], np.clip(hy * pat * .6 * smooth(1.3, 0, g) + hk * smooth(1.6, .3, k), 0, 1)
def stitch(a, ta, b, tb):
    """Joins two closed loops with different vertex counts, matched by angle"""
    F, i, j, na, nb, w = [], 0, 0, len(a), len(b), 2 * np.pi
    while i < na or j < nb:
        A = ta[(i + 1) % na] + w * ((i + 1) // na); B = tb[(j + 1) % nb] + w * ((j + 1) // nb)
        if j >= nb or (i < na and A <= B): F.append((a[i % na], b[j % nb], a[(i + 1) % na])); i += 1
        else: F.append((a[i % na], b[j % nb], b[(j + 1) % nb])); j += 1
    return F

FOOT = (-3, .2, 1.8, 3.3, 4.9)
def tower(I, c, r, P, rim=(.80, .62, 0.), n=5, rot=0., taper=.05, lean=(0., 0., 0., 0.), peak=(0., 0.), e=1.9, led=(), waist=0., bul=1.2, Q=26, dx=None, jit=.28, foot=FOOT, rimf=None, pan=.8):
    """One pillar: the shaft is a polygon of n faces (each with its own slope, shifted a little past every ledge: pan), its rim rises and falls by rim = (high, low, direction in degrees of the high side), the top domes up to P. led: [(height, width of the ledge)]; lean: tilt (x, z, curve x, curve z)"""
    rg = I.rg; c = np.array(c, float); led = sorted(led); ph = math.radians(rot) + (np.arange(n) + rg.uniform(-jit, jit, n)) * 2 * np.pi / n; d0 = np.hypot(r[0] * np.cos(ph), r[1] * np.sin(ph)) * rg.uniform(.90, 1.05, n); tk = taper * rg.uniform(-.3, 2.2, n) if not callable(taper) else np.array([taper(math.degrees(a) % 360) for a in ph]); ks = int(rg.integers(0, 90))
    phs = [ph] + [ph + rg.uniform(-.11, .11, n) for _ in led]; dds = [0 * ph] + [rg.uniform(-1, 1, n) * pan for _ in led]
    def L(y): y = np.asarray(y, float); return np.stack([lean[0] * y + lean[2] * y * y, lean[1] * y + lean[3] * y * y], -1)
    def rad(th, y, k=0):
        y = np.asarray(y, float) * np.ones_like(th); D = d0 + dds[k] - tk * np.maximum(0, y - 6)[:, None] + bul * np.sin(np.pi * np.clip((y - 5) / (.55 * P), 0, 1))[:, None]; D = np.maximum(D * (1 - waist * np.exp(-((y - 2) / (.20 * P)) ** 2))[:, None], .16 * d0)
        return ((np.maximum(np.cos(th[:, None] - phs[k]), 1e-4) / D) ** Q).sum(-1) ** (-1 / Q)
    def at(th, y, rr): y = np.asarray(y, float) * np.ones_like(th); l = L(y); return np.stack([c[0] + l[:, 0] + rr * np.cos(th), y, c[1] + l[:, 1] + rr * np.sin(th)], -1)
    # columns of vertices: placed right in the cracks, evenly spaced between them
    dx = dx or I.dx; t = np.linspace(0, 2 * np.pi, 1441); q = at(t, .32 * P, rad(t, .32 * P)); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; W = a[-1]; fx = []
    for lam, sd, sy in ((30, 3, .03), (13, 2, .05)):
        v = nz(q, lam, 2, I.seed + sd, sy)
        for i in np.where(v[:-1] * v[1:] < 0)[0]:
            x = a[i] + (a[i + 1] - a[i]) * v[i] / (v[i] - v[i + 1])
            if all(min(abs(x - g), W - abs(x - g)) > dx * 1.05 for g in fx): fx.append(x)
    fx = sorted(fx) or [0.]; g = []
    for i, x in enumerate(fx): x2 = fx[i + 1] if i + 1 < len(fx) else fx[0] + W; m = max(1, int(round((x2 - x) / dx))); m = max(m, 2) if x2 - x > dx * 1.3 else m; g += [x] + [x + (x2 - x) * (j + rg.uniform(-.14, .14)) / m for j in range(1, m)]
    g = np.sort(np.mod(g, W)); N = len(g); fa = np.array(fx); gid = np.searchsorted(fa, g + 1e-6) % len(fa); onk = np.min(np.abs(g[:, None] - fa), 1) < .2; th = np.interp(g, a, t)
    B = at(th, .4 * P, rad(th, .4 * P)); yr = P * (rim[1] + (rim[0] - rim[1]) * (.5 + .5 * np.cos(th - math.radians(rim[2])))) if rimf is None else rimf(B); yr = np.maximum(yr + .10 * P ** .9 * nz(B * [1, 0, 1], 15, 2, ks), foot[-1] + 1.5)
    wv = 1 + .34 * nz(B * [1, 0, 1], 21, 2, I.seed + 31); rows = [(y * (wv if y > 1 else 1) + np.zeros(N), np.zeros(N), 0) for y in foot]; prev, cum = rows[-1][0], np.zeros(N); lines = []
    def fill(top, last, k):
        m = max(1, int(round(np.mean(top - prev) / I.dy)))
        for i in range(1, m + last): f = i / m; rows.append((prev + (top - prev) * (f + (0 if i == m else .30 / m * nz(B * [1, 0, 1] + [0, 40 * i, 0], 9, 2, ks + 1))), cum, k))
    for i, (y0, w) in enumerate(led):
        l = y0 + I.dip[0] * B[:, 0] + I.dip[1] * B[:, 2] + 5. * nz(B * [1, 0, 1], 17, 2, ks + 2 + i); act = smooth(7, 12, l) * smooth(-3, -8, l - yr); l = np.maximum(np.clip(l, foot[-1] + 1.5, yr - 3), prev + 1.5); w_ = w * act * smooth(-.18, .25, nz(B * [1, 0, 1], 22, 2, ks + 5 + i)); fill(l, 0, i); rows.append((l - .15, cum, i)); lines.append(len(rows) - 1); cum = cum + w_; rows.append((l + .5, cum, i + 1)); prev = l + .5
    yr = np.maximum(yr, prev + 1.5); fill(yr, 1, len(led)); K = len(rows); blk = np.zeros((K, len(fa))); cur = rg.uniform(-1, 1, len(fa))
    for i in range(len(foot), K): sw = rg.random(len(fa)) < .34; cur = np.where(sw, rg.uniform(-1, 1, len(fa)), cur); blk[i] = cur
    V = np.concatenate([at(th, y, np.maximum(rad(th, y, k) - w + np.where(onk, 0, blk[i][gid] * I.blk), .12 * min(r))) for i, (y, w, k) in enumerate(rows)])
    G = V.reshape(K, N, 3); T = np.roll(G, -1, 1) - np.roll(G, 1, 1); nh = unit(np.stack([T[..., 2], 0 * T[..., 0], -T[..., 0]], -1)).reshape(-1, 3); rd = np.tile(np.stack([np.cos(th), 0 * th, np.sin(th)], -1), (K, 1)); V, dent = carve(I, V, nh, rd / np.clip((rd * nh).sum(-1), .55, 1)[:, None] if max(r) < 2. * min(r) else None, min(r)); F = [(i * N + j, (i + 1) * N + j, (i + 1) * N + (j + 1) % N, i * N + (j + 1) % N) for i in range(K - 1) for j in range(N)]
    # the top
    R = V[-N:]; S = np.array([c[0] + L(P)[0] + peak[0], P, c[1] + L(P)[1] + peak[1]]); m = int(np.clip(round(np.mean(np.linalg.norm((R - S)[:, [0, 2]], axis=1)) / 5.), 2, 7)); V = [V]; cap = [np.zeros(K * N)]; off = K * N; ids, ta = list(range((K - 1) * N, K * N)), th; yr = R[:, 1]
    for i in range(1, m): q = 1 - i / m; n2 = max(5, int(round(N * min(.62, q)))); ix = np.unique(np.round(np.arange(n2) * N / n2).astype(int) % N); X = S + (R[ix] - S) * q; X[:, 1] = yr[ix] + (P - yr[ix]) * (1 - q ** e) + .05 * P ** .8 * nz(X * [1, 0, 1], 11, 2, ks + 9); new = list(range(off, off + len(ix))); off += len(ix); V.append(X); cap.append(np.ones(len(ix))); F += stitch(ids, ta, new, th[ix]); ids, ta = new, th[ix]
    V.append(S[None]); cap.append(np.ones(1)); F += [(ids[j], off, ids[(j + 1) % len(ids)]) for j in range(len(ids))]; V = np.concatenate(V); cap = np.concatenate(cap); D = np.zeros(len(V)); D[:len(dent)] = dent
    I.rocks.append(dict(V=V, F=F, cap=cap, dent=D, lines=[V[i * N:(i + 1) * N] for i in lines], rim=R)); return I.rocks[-1]

def bridge(I, x0, x1, xc, w, h, top, zc=0., tz=9., ny=12, dx=2.2):
    """A strip of rock joining two blocks with an arch cut below (centre xc, half width w, height h). top: a function x -> height of the top; zc: the middle z. The tide notch at the foot of the arch widens its mouth"""
    k = max(2, round(w * 2.6 / dx)); u = -np.cos(np.linspace(0, np.pi, k)); yb = -3 + (h + 3) * np.sqrt(np.maximum(0, 1 - np.abs(u) ** 2.3)); xa = xc + w * u + np.sign(u) * I.notch * np.interp(yb, [1.5, 2.5, 3.5, 5.], [1, .86, .42, 0]); nl, nr = (max(2, round(abs(a - b) / dx)) for a, b in ((x0, xa[0]), (x1, xa[-1]))); xs = np.r_[np.linspace(x0, xa[0], nl + 1)[:-1], xa, np.linspace(xa[-1], x1, nr + 1)[1:]]; yb = np.r_[np.full(nl, -3.), yb, np.full(nr, -3.)]; f = np.linspace(0, 1, ny) ** 1.3; R = []
    for x, b in zip(xs, yb):
        t_ = top(x); y = b + (t_ - b) * f; hw = tz * (1 - .30 * np.clip(y / t_, 0, 1) ** 2.2); fr = np.stack([0 * y + x, y, zc + hw], -1); bk = np.stack([0 * y + x, y, zc - hw], -1)[::-1]; cp = np.array([(x, t_ + 3.2, zc + hw[-1] * .55), (x, t_ + 4.4, zc), (x, t_ + 3.2, zc - hw[-1] * .55)]); ud = np.array([(x, b + .6, zc - hw[0] * .45), (x, b + .9, zc), (x, b + .6, zc + hw[0] * .45)]); R.append(np.concatenate([fr, cp, bk, ud]))
    M = len(R[0]); V = np.concatenate(R); F = [(i * M + j, i * M + (j + 1) % M, (i + 1) * M + (j + 1) % M, (i + 1) * M + j) for i in range(len(xs) - 1) for j in range(M)]; N = vnorm(V, F); j = np.arange(len(V)) % M; front, back = j < ny, (j >= ny + 3) & (j < 2 * ny + 3)
    if np.sum(N[front, 2]) < 0: F = flip(F); N = -N
    nh = np.zeros_like(V); nh[front, 2] = 1; nh[back, 2] = -1; V2, D = carve(I, V, nh, None, tz); cap = ((j >= ny) & (j < ny + 3)).astype(float); under = j >= 2 * ny + 3; V2[~(front | back)] = V[~(front | back)]; D[~(front | back)] = 0; V2[under, 1] += (2.6 * np.abs(nz(V, 7, 2, I.seed + 12)) - 1.)[under] * smooth(6, 14, V[under, 1]); V2[cap > 0, 1] += 1.8 * nz(V[cap > 0], 12, 2, 5); F = [f_ for f_ in F if max(V2[i, 1] for i in f_) > -2.6]
    I.rocks.append(dict(V=V2, F=F, cap=cap, dent=D, lines=[], rim=V2[:0])); return I.rocks[-1]

def rubble(I, pts, r=(2., 5.)):
    """A boulder at the foot of the wall: an icosahedron subdivided once, distorted, half sunk"""
    rg = I.rg
    for x, z in pts:
        s = rg.uniform(*r); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.); V = np.array([v.co for v in bm.verts]); bm.verts.index_update(); F = [tuple(v.index for v in f.verts) for f in bm.faces]; bm.free(); q = rg.uniform(0, 50); V = V * (1 + .55 * nz(V + q, 1.6, 2, 3))[:, None]
        for _ in range(5): d = unit(rg.normal(size=3) + [0, .3, 0]); h = V @ d; V = V - np.maximum(0, h - rg.uniform(.55, .8))[:, None] * d                                                     # flatten a few faces
        V = V * s * np.array([rg.uniform(.9, 1.4), rg.uniform(.65, 1.), rg.uniform(.9, 1.3)]) + [x, rg.uniform(-.1, .35) * s, z]; V[:, 1] = np.maximum(V[:, 1], -3); V, F = out(V, F); F = [f for f in F if V[list(f), 1].max() > -2]; I.rocks.append(dict(V=V, F=F, cap=np.zeros(len(V)), dent=np.zeros(len(V)), lines=[], rim=V[:0], ang=28, bare=1))

def inside(bvh, p):
    """Which points are inside a solid (open at the bottom): count how often a vertical ray crosses its faces"""
    o = Vector(p); k = 0
    for _ in range(12):
        h = bvh.ray_cast(o, UP)
        if h[0] is None: break
        k += 1; o = h[0] + UP * 1e-3
    return k % 2 == 1
def clean(I):
    """Drops the faces that lie entirely inside another solid"""
    bv = [tree_of(r['V'], r['F']) for r in I.rocks]; bx = [(r['V'].min(0), r['V'].max(0)) for r in I.rocks]
    for i, r in enumerate(I.rocks):
        hid = np.zeros(len(r['V']), bool)
        for j, b in enumerate(bv):
            if j == i: continue
            lo, hi = bx[j]
            for k in np.where(~hid & np.all((r['V'] > lo) & (r['V'] < hi), 1))[0]: hid[k] = inside(b, r['V'][k])
        def gone(f):
            if not all(hid[k] for k in f): return False
            A = r['V'][list(f)]; q = [A.mean(0)] + [(A[k] + A[k - 1]) / 2 for k in range(len(f))] + [(A[k] + A.mean(0)) / 2 for k in range(len(f))]; return all(any(np.all((x > bx[j][0]) & (x < bx[j][1])) and inside(b, x) for j, b in enumerate(bv) if j != i) for x in q)
        r['F'] = [f for f in r['F'] if not gone(f)]

def under(I, V):
    """0..1: rock right under the canopy"""
    kd = KDTree(max(1, len(I.puffs))); [kd.insert(Vector(q[0]), i) for i, q in enumerate(I.puffs)]; kd.balance(); rm = max([q[2] for q in I.puffs] + [.1]); o = np.zeros(len(V))
    for i, p in enumerate(V):
        for c, j, d in kd.find_range(Vector(p), rm * 1.3): o[i] = max(o[i], float(smooth(1.3, .85, d / I.puffs[j][2])))
    return o
def paint_rock(I, V, n, cap, dent, r_veg=1.):
    """Limestone: warm grey, white patches where it broke recently, black water stripes and ochre ones running down, ledges covered with mossy soil, a dark wet foot"""
    s, y = I.seed, V[:, 1]; a, b = nz(V, 32, 3, s + 5, .8), nz(V, 8, 3, s + 6, .4); st = nz(V, 3.7, 2, s + 7, .03) + .45 * nz(V, 13, 2, s + 8, .05); oc = nz(V, 9, 2, s + 9, .05) + .5 * nz(V, 30, 2, s + 10, .5)
    C = mix(srgb('#77756f'), srgb('#a7a296'), np.clip(.5 + .9 * a + .5 * b, 0, 1)[:, None]); C = mix(C, srgb('#d2cbbc'), (.78 * smooth(.08, .42, nz(V, 17, 3, s + 11, .55)))[:, None]); C = mix(C, srgb('#b07f4c'), (.62 * smooth(.10, .50, oc))[:, None]); C = mix(C, srgb('#363532'), (.86 * smooth(.04, .38, st + .22 * a))[:, None]); C = C * (1 - .45 * dent)[:, None]
    g = np.maximum(np.maximum(smooth(.38, .72, n[:, 1]) * smooth(4, 8, y), patch(I, V)) * r_veg, under(I, V)); C = mix(C, mix(srgb('#2f4219'), srgb('#4a6428'), np.clip(.5 + 1.3 * b + .5 * a, 0, 1)[:, None]), (.95 * g)[:, None]); C = mix(C, mix(srgb('#2f4219'), srgb('#4a6428'), np.clip(.5 + 1.3 * b + .5 * a, 0, 1)[:, None]), cap[:, None])
    w = smooth(3.7, 2.1, y + 1.1 * b); C = mix(C, srgb('#2e2a25'), (.86 * w)[:, None]); C = mix(C, srgb('#4b4a2c'), (.5 * smooth(.6, -.3, y))[:, None])
    M = np.zeros((len(V), 4)); M[:, 0] = .88 - .45 * w; M[:, 1] = np.maximum(cap, .9 * g); M[:, 2] = smooth(2.6, 1.0, y + .6 * b) * (cap < .5); return np.clip(C, .002, 1), M

# ===================== TREES =====================
_p = (1 + 5 ** .5) / 2; ICO = unit(np.array([(-1, _p, 0), (1, _p, 0), (-1, -_p, 0), (1, -_p, 0), (0, -1, _p), (0, 1, _p), (0, -1, -_p), (0, 1, -_p), (_p, 0, -1), (_p, 0, 1), (-_p, 0, -1), (-_p, 0, 1)], float)); ICF = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
LEAF = [srgb(c) for c in ('#1b2a10', '#2c4119', '#456026', '#66803a', '#8f9a4e')]
def leaf(t): t = np.clip(np.asarray(t, float), 0, .999) * 4; i = t.astype(int); f = (t - i)[..., None]; L = np.array(LEAF); return L[i] * (1 - f) + L[i + 1] * f
def lump(I, p, n, r, sq=.72, t=.4, tall=1.): I.puffs.append((np.asarray(p, float), unit(np.asarray(n, float)), r, sq, t, tall))          # a clump: centre, direction, radius, flatness, shade of green, vertical stretch

def face(N, g):
    """Pulls a corner normal towards the mesh face if it points the wrong way (the underside of the clumps)"""
    g = unit(g); d = N @ g; return N if d.min() > -.02 else unit(N + np.maximum(0, .2 - d)[:, None] * g * 1.05)
def crowns(I, rock, eyes):
    """Each clump is a dome of leaves: those that rise against the sky are distorted icosahedra, the rest just cones of 6 or 7 sides.
    Normals follow a sphere (not the mesh faces), so light and dark are round; bright tops and dark bases keep the domes apart while still reading as one canopy"""
    rg = I.rg; P = []; ns = 0
    def put(V, F, U, n, hh, t, jn=.36): N = unit(unit(U) * .8 + .45 * n + [0, .12, 0] + jn * rg.normal(size=(len(V), 3))); C = leaf(t + .20 * hh + .10 * rg.normal(size=len(V))) * np.clip(.74 + .30 * hh + .15 * rg.normal(size=len(V)), .36, 1.2)[:, None]; P.append((V, F, C, np.tile([.85, 1., 0, 0], (len(V), 1)), [face(N[list(f)], np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])) for f in F]))
    for p, n, r, sq, t, tall in I.puffs:
        q = Vector(p + n * r * sq * .8); sky = 0
        for e in eyes:
            d = (q - e).normalized(); sky += rock.ray_cast(q + d * .1, d)[0] is None and rock.ray_cast(q, -d, (q - e).length)[0] is None
            if sky > 7: break
        sky = sky > 7
        ns += sky; sc = r * rg.uniform(.92, 1.1, 3); fl = lambda X: (X - (X @ n)[:, None] * n * (1 - sq)) * [1, tall, 1] * sc + p
        if sky:
            R = np.array(Quaternion(rg.normal(size=4)).normalized().to_matrix()); U = ICO @ R.T; rr = np.where(rg.random(12) < .36, rg.uniform(.60, .80, 12), rg.uniform(.94, 1.26, 12)); hh = U @ unit(n + [0, .7, 0]); put(fl(U * rr[:, None]), ICF, U, n, hh - .5 * (rr < .85), t)
        else:
            k = 5 if r < .5 * I.r0 else int(rg.integers(6, 8)); a = (np.arange(k) + rg.uniform(-.3, .3, k)) / k * 2 * np.pi + rg.uniform(0, 6); e1 = unit(np.cross(n, (.31, .2, .93))); e2 = np.cross(n, e1); w = rg.uniform(.70, 1.30, k)[:, None]; U = np.concatenate([[n + .18 * rg.normal(size=3)], np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2 - .12 * n, [-n]]); U[0] = unit(U[0]); V = U.copy(); V[1:-1] *= w; V[-1] *= .5; put(fl(V), [(0, i + 1, (i + 1) % k + 1) for i in range(k)] + [(k + 1, (i + 1) % k + 1, i + 1) for i in range(k)], U, n, np.r_[.95, np.where(w[:, 0] < .9, -.95, -.62), -1] if n[1] > .55 else np.r_[.35, .15 + 1.1 * U[1:-1, 1] - .3 * (w[:, 0] < .9), -1], t)
    print('  canopy', len(P), '| against the sky', ns); return P

def visible(V, F, ids, bv, eyes):
    """Faces with at least one point that can be seen from one of the eyes"""
    E = np.array([tuple(e) for e in eyes]); o = np.zeros(len(F), bool)
    for i in ids:
        A = V[list(F[i])]; n = unit(sum(np.cross(A[k] - A[0], A[k + 1] - A[0]) for k in range(1, len(A) - 1))); c = A.mean(0); dt = (E - c) @ n; od = np.argsort(-dt); od = od[dt[od] > 0]; P = [Vector(c + n * .03)] + [Vector(c * .25 + a * .75 + n * .03) for a in A]
        for j in od:
            for p in P:
                d = eyes[j] - p; L = d.length
                if bv.ray_cast(p, d / L, L)[0] is None: o[i] = True; break
            if o[i]: break
    return o
def spread(F, on, nv):
    """Widens the kept area by one more ring of neighbouring faces"""
    v = np.zeros(nv, bool)
    for f, k in zip(F, on):
        if k: v[list(f)] = True
    return np.array([k or any(v[i] for i in f) for f, k in zip(F, on)])

VIEWS = [(math.cos(a) * d, y, math.sin(a) * d) for d, y in ((1., 1.5), (2.4, 6.)) for a in np.arange(14) / 14 * 2 * np.pi + (.2 if d > 1 else 0)]
def grow(I, dens=1., cap_k=.54, walls=1., sky=7):
    """Scatters the trees: thick on the tops, in rows on the ledges, in connected patches on the walls; skips places never seen from the water"""
    rg = I.rg; V = np.concatenate([r['V'] for r in I.rocks]); o = np.r_[0, np.cumsum([len(r['V']) for r in I.rocks])]; T = np.array([[i + o[k] for i in t] for k, r in enumerate(I.rocks) for t in tri(r['F'])]); cap = np.concatenate([r['cap'] for r in I.rocks]); bvh = BVHTree.FromPolygons([Vector(p) for p in V], [tuple(t) for t in T], all_triangles=True); I.bvh = bvh; R = np.abs(V[:, [0, 2]]).max(); eyes = [Vector((x * (R + 130), y, z * (R + 130))) for x, y, z in VIEWS]
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; n = np.cross(B - A, C - A); ar = np.linalg.norm(n, axis=1) / 2; n = n / (2 * ar[:, None] + 1e-9); ct = cap[T].mean(1); rs = np.concatenate([np.full(len(tri(r['F'])), r.get('rs', 1.)) for r in I.rocks]); lo = np.concatenate([np.full(len(tri(r['F'])), r.get('lo', 6.5)) for r in I.rocks]); thin = np.concatenate([np.full(len(tri(r['F'])), r.get('thin', 1.)) for r in I.rocks]); m = int(min(60000, ar.sum() / (I.r0 ** 2) * 16)); pk = rg.choice(len(T), m, p=ar / ar.sum()); w = rg.dirichlet((1, 1, 1), m); P = np.einsum('ij,ijk->ik', w, V[T[pk]]); n = n[pk]; ct = ct[pk] > .3; s = I.seed; up = n[:, 1]
    a, b = nz(P, 36, 2, s + 20, .8), nz(P, 12, 2, s + 21, .6); ledge = smooth(.30, .5, up); want = np.where(ct, 1 - .95 * smooth(.30, .42, .8 * a + .4 * b + I.bald), np.maximum(ledge, walls * patch(I, P))) * smooth(0, 1, (P[:, 1] - lo[pk]) / np.where(lo[pk] > 5, 2.5, .6)) * thin[pk]
    r = rs[pk] * I.r0 * np.where(ct, rg.uniform(.45, 1.0, m), np.where(up > .35, rg.uniform(.38, .80, m), rg.uniform(.34, .70, m))); order = np.argsort(rg.random(m) - .35 * (r / I.r0)); X = np.zeros((9000, 3)); Rr = np.zeros(9000); k = 0; cand = []
    def seen(p): v = Vector(p); return [e for e in eyes if bvh.ray_cast(v, (e - v).normalized(), (e - v).length)[0] is None]
    for i in order:
        if rg.random() > want[i] * dens or k >= 9000: continue
        q = P[i]
        if k and np.any(np.linalg.norm(X[:k] - q, axis=1) < cap_k * (Rr[:k] + r[i])): continue
        q2 = q + n[i] * r[i] * .5 + [0, r[i] * .3, 0]; e = seen(q2)
        if len(e) < 1: continue
        X[k], Rr[k] = q, r[i]; k += 1; t = .44 + .30 * a[i] + .14 * b[i] + .05 * rg.normal() + (.22 if rg.random() < .06 else 0) - (0 if ct[i] else .05)
        if ct[i]: lump(I, q + n[i] * r[i] * .15, unit(n[i] + [0, .8, 0]), r[i], rg.uniform(.65, .92), t)
        else: lump(I, q, unit(n[i] + [0, .45, 0]), r[i], rg.uniform(.42, .62), t, rg.uniform(.75, 1.1))
        if ct[i] and sky: cand.append((sum(bvh.ray_cast(Vector(q2) + UP * 2, (Vector(q2) - x).normalized())[0] is None for x in e) + rg.random(), q, n[i], t))
    al = [q for q in I.puffs if q[1][1] < .5]; pc = np.array([q[0] for q in I.puffs]); lone = {id(q) for q in al if np.sum(np.linalg.norm(pc - q[0], axis=1) < 1.9 * I.r0) < 4}; I.puffs = [q for q in I.puffs if id(q) not in lone]
    # a few tall trees stand out against the sky: thin trunks, crowns of two or three tiers
    done = []
    for sk, q, nn, t in sorted(cand, key=lambda x: -x[0]):
        if len(done) >= sky: break
        if any(np.linalg.norm(q - d) < 10 for d in done): continue
        done.append(q); h = I.r0 * rg.uniform(.9, 1.4); d = np.array([rg.uniform(-.2, .2), 1, rg.uniform(-.2, .2)]); top = q + d * h; V_, F_ = pipe([q - [0, .5, 0], q + d * h * .55, top], [.32, .24, .12], 3); I.more.append((V_, F_, np.tile(srgb('#6b5f4e'), (len(V_), 1)), np.tile([.9, .4, 0, 0], (len(V_), 1)), cnorm(V_, F_, 80)))
        for j in range(4): lump(I, top + np.array([rg.uniform(-1, 1), (.25, -.1, -.35, -.6)[j], rg.uniform(-1, 1)]) * I.r0 * (.25, .5, .55, .5)[j], (0, 1, 0), I.r0 * (.55, .62, .6, .5)[j], .78, t + .03)
    print('  trees', k, 'clumps,', len(done), 'tall trees')

# ===================== COLLECTING, DROPPING HIDDEN FACES, EXPORTING =====================
class Solid:
    """The collected rock mesh with its search tree"""
    def __init__(s, V, F): s.V, s.T = V, [tuple(t) for t in tri(F)]; s.b = BVHTree.FromPolygons([Vector(p) for p in V], s.T, all_triangles=True); s.find_nearest, s.ray_cast = s.b.find_nearest, s.b.ray_cast
def finish(I, budget=17850, ao=13., n=36):
    P = []
    for r in I.rocks: N = vnorm(r['V'], r['F']); C, M = paint_rock(I, r['V'], N, r['cap'], r['dent'], 0. if r.get('bare') else 1.) if 'C' not in r else (r['C'], r['M']); P.append((r['V'], r['F'], C, M, cnorm(r['V'], r['F'], r.get('ang', 42))))
    V, F, C, M = merge([p[:4] for p in P]); NC = [c for p in P for c in p[4]]; rock = Solid(V, F); R = np.abs(V[:, [0, 2]]).max(); ey = lambda n_, d, y, o=0.: [Vector((math.cos(a) * d, y, math.sin(a) * d)) for a in (np.arange(n_) + o) / n_ * 2 * np.pi]; eyes = ey(40, R + 110, 1.5) + ey(20, R + 420, 2., .5) + ey(20, R + 160, 10., .25); ex = sum(len(f) - 2 for p in I.more for f in p[1])
    nr0 = sum(len(f) - 2 for f in F); nq = len(F); P = [(V, F, C, M, NC)] + crowns(I, rock, eyes) + I.more; V, F, C, M = merge([p[:4] for p in P]); NC = [c for p in P for c in p[4]]; part = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(P)]); nf = nq + sum(len(p[1]) for p in P[1:len(P) - len(I.more)]); full = np.array([1] + [14 if len(p[1]) == 20 else len(p[1]) / 2 for p in P[1:]]); jit = .15 * I.rg.random(len(P)); drop = set(); Vv = [Vector(p) for p in V]
    # check which faces show; drop whole clumps that show too little, then keep dropping the least visible ones while over budget; afterwards check again, because neighbouring clumps may show new faces
    for turn in range(6):
        on = np.array([part[i] not in drop for i in range(len(F))]); ids = [i for i in range(nf) if on[i]]; bv = BVHTree.FromPolygons(Vv, [tuple(t) for t in tri([F[i] for i in np.where(on)[0]])], all_triangles=True); see = visible(V, F, ids, bv, eyes); see[nf:] = True; see[:nq] = spread(F[:nq], see[:nq], len(V)); cnt = np.bincount(part[nq:nf][see[nq:nf]], minlength=len(P)); nr = sum(len(f) - 2 for f, k in zip(F[:nq], see) if k); tot = nr + ex + cnt.sum(); fr = cnt / full + jit; k0 = len(drop)
        for i in np.argsort(fr):
            if cnt[i] == 0 or i in drop: continue
            if fr[i] > .30 and tot <= budget: break
            drop.add(i); tot -= cnt[i]
        if len(drop) == k0: break
    keep = [i for i in range(len(F)) if see[i] and part[i] not in drop]; F = [F[i] for i in keep]; NC = [NC[i] for i in keep]; dup = set(); ok = []
    for f in F: k = tuple(sorted(f)); ok.append(k not in dup and len(set(f)) == len(f)); dup.add(k)
    F = [f for f, k in zip(F, ok) if k]; NC = [c for c, k in zip(NC, ok) if k]; use = np.unique(np.concatenate([np.array(f) for f in F])); mp = -np.ones(len(V), int); mp[use] = np.arange(len(use)); V, C, M = V[use], C[use], M[use]; F = [tuple(mp[i] for i in f) for f in F]; ob = mesh_obj(I.name, V, F, C, M); nl = np.concatenate(NC)
    if len(ob.data.loops) == len(nl): ob.data.normals_split_custom_set([tuple(p) for p in to_b(nl)])
    else: print('  !! corner count changed', len(ob.data.loops), len(nl), ': own normals dropped')
    a = bake_ao(ob, ao, n, power=1.1); c = get_attr(ob, 'Col'); a2 = bake_ao(ob, ao * .22, 24, power=.8); c[:, 3] = a * (.35 + .65 * a2); put_attr(ob, 'Col', c); v = verts(ob); print('MESH', I.name, tris(ob), 'triangles', len(v), 'vertices | rock', nr, '(before dropping hidden faces', nr0, ') leaves', cnt.sum(), 'dropped', len(drop), 'clumps, other', ex); print('BOUNDS', I.name, v.min(0).round(1), v.max(0).round(1)); return ob

# ===================== SIX ISLANDS =====================
def isle_0():
    """A tall pointed tower: one peak shooting up, low shoulders on both sides"""
    I = Isle('isle_0', 11, (.10, .06), 1.7, 6., 3.4, 1.8, 1.5, 3., 3.)
    tower(I, (0, 0), (21, 18), 103, (.84, .64, 200), 5, 12, .055, (.05, .01, -.0002, 0), (1, 0), 1.35, [(29, 2.6), (54, 4.2), (77, 3.4)])
    tower(I, (20, 6), (15, 13), 66, (.88, .66, 20), 5, 40, .05, (.02, .02, 0, 0), (0, 0), 1.7, [(22, 2.2), (44, 3.2)]); tower(I, (-19, -7), (14, 15), 46, (.86, .58, 190), 5, 5, .05, (-.02, 0, 0, 0), (0, 0), 1.8, [(21, 3)])
    tower(I, (6, -20), (12, 9), 34, (.8, .5, 270), 4, 30, .06, led=[(17, 2)]); tower(I, (-14, 17), (10, 9), 26, (.8, .5, 100), 5, 0, .06); tower(I, (35, 1), (8, 7), 20, (.8, .5, 0), 5, 20, .06)
    rubble(I, [(-33, 6), (28, -15), (-24, -24)], (2.5, 5)); clean(I); grow(I); return I

def isle_1():
    """A ridge of many peaks, 235 m long, highest towards one end and then falling away"""
    I = Isle('isle_1', 23, (.05, -.08), 3.1, 9., 3.6, 2.2, 1.9, 3.8, 4.6, veg=-.05, blk=1.)
    for c, r, P, rim, n, rot, e, led in (((-94, 5), (19, 16), 43, (.86, .60, 180), 5, 10, 1.9, [(22, 3)]), ((-64, -4), (22, 19), 71, (.84, .60, 160), 5, 44, 1.6, [(27, 3), (50, 3)]), ((-29, 2), (24, 22), 97, (.82, .58, 200), 6, 20, 1.45, [(30, 3), (56, 4), (78, 3)]), ((7, -5), (21, 19), 60, (.80, .62, 90), 5, 60, 1.9, [(30, 3.5)]),
                                    ((38, 3), (25, 21), 83, (.86, .56, 10), 5, 15, 1.7, [(26, 3), (52, 4)]), ((72, -3), (21, 17), 52, (.84, .58, 330), 5, 36, 2., [(26, 3)]), ((101, 4), (14, 12), 30, (.84, .5, 0), 5, 0, 2., [(15, 2)])):
        tower(I, c, r, P, rim, n, rot, .05, (I.rg.uniform(-.03, .03), I.rg.uniform(-.03, .03), 0, 0), e=e, led=led)
    for c, r, P in (((-46, 21), (13, 10), 38), ((-12, -24), (15, 11), 41), ((22, 22), (12, 9), 27), ((56, -19), (13, 10), 33), ((-78, -19), (12, 9), 28), ((86, 14), (10, 8), 19)): tower(I, c, r, P, (.86, .55, I.rg.uniform(0, 360)), 5, I.rg.uniform(0, 72), .05, led=[(P * .5, 2)])
    rubble(I, [(-112, 10), (3, 25), (114, -4), (-30, 30)], (3, 6)); clean(I); grow(I, cap_k=.58, sky=12); return I

def isle_2():
    """Tilted slabs: three slabs overlapping like scales, their heads upright, their backs sloping 30 degrees, with the bedding parallel to the backs"""
    I = Isle('isle_2', 37, (-.55, .04), 2.3, 7., 3.4, 1.8, 1.4, 3.2, 3.7, bald=-.05); tp = lambda d: -.07 if abs(d - 180) < 50 else .30 if d < 35 or d > 325 else .05
    tower(I, (-36, 0), (60, 21), 88, n=6, rot=4, taper=tp, peak=(-44, 0), e=1.12, led=[(-7, 3), (7, 3.5)], rimf=lambda B: 78 - .60 * (B[:, 0] + 92), pan=.6, Q=18, jit=.12)
    tower(I, (30, -9), (37, 14), 56, n=6, rot=8, taper=tp, peak=(-26, 0), e=1.12, led=[(33, 2.5)], rimf=lambda B: 49 - .58 * (B[:, 0] + 5), pan=.6, Q=18, jit=.12); tower(I, (82, 6), (19, 10), 30, n=6, rot=0, taper=tp, peak=(-12, 0), e=1.12, led=[(58, 2)], rimf=lambda B: 25 - .54 * (B[:, 0] - 64), pan=.6, Q=18, jit=.12)
    tower(I, (-84, -17), (10, 9), 30, (.85, .55, 180), 5, 0); tower(I, (2, 17), (15, 9), 21, (.85, .5, 200), 5, 20, led=[(11, 2)]); rubble(I, [(-103, 5), (-99, -12), (108, 10), (50, 14), (58, -20)], (2.5, 5.5)); clean(I); grow(I, cap_k=.57, sky=9); return I

def isle_3():
    """Twin rocks: two pillars with narrow feet and large heads, leaning towards each other"""
    I = Isle('isle_3', 41, (.06, .10), 1.5, 5., 3.2, 1.8, 1.3, 2.6, 2.7, veg=-.06)
    tower(I, (-22, 0), (16, 13), 66, (.86, .66, 200), 5, 20, .02, (.02, .01, .0014, 0), (2, 0), 1.6, [(25, 1.6), (45, 1.5)], waist=.34, bul=3.2, pan=.25); tower(I, (25, 3), (14, 12), 47, (.88, .62, 330), 5, 50, .02, (-.02, 0, -.0024, 0), (-1, 0), 1.8, [(22, 2)], waist=.38, bul=3.)
    tower(I, (3, -17), (8, 6), 15, (.8, .5, 90), 5, 0); tower(I, (41, -8), (7, 6), 12, (.8, .5, 0), 5, 30); rubble(I, [(-6, 6), (8, 10), (-38, 9), (13, -9), (-34, -13)], (2, 4.2)); clean(I); grow(I, sky=5); return I

def isle_4():
    """A sea arch: a large block joined to a leg of rock by an arch, with the sky showing through"""
    I = Isle('isle_4', 53, (.07, .05), 1.9, 6., 3.2, 1.8, 1.4, 3., 3.3)
    tower(I, (-42, -1), (24, 19), 63, (.86, .60, 180), 6, 10, .05, (0, 0, 0, 0), (2, 0), 1.6, [(24, 3), (44, 3.4)]); tower(I, (-66, 7), (13, 12), 37, (.84, .55, 180), 5, 30, led=[(18, 2.4)]); tower(I, (42, 0), (14, 13), 51, (.86, .62, 20), 5, 25, .04, (.03, 0, 0, 0), e=1.8, led=[(20, 2), (36, 2)]); tower(I, (60, -6), (9, 8), 23, (.8, .5, 0), 5, 0); tower(I, (-27, 20), (11, 8), 24, (.84, .5, 90), 5, 12)
    bridge(I, -34, 42, 8, 18, 28, lambda x: 43 + 2.6 * math.sin(x * .16 + 1) - .05 * x, 0., 9.5); rubble(I, [(-8, 13), (24, -13), (-82, 2), (71, 3)], (2, 4.5)); clean(I); grow(I, sky=8); return I

def palm(I, p, h, az, lean):
    """A coconut palm: a curved trunk leaning at the base and rising at the top, 14 drooping fronds, each with two rows of comb-like leaflets, upper and lower sides"""
    rg = I.rg; d = np.array([math.cos(az), 0, math.sin(az)]); s = np.linspace(0, 1, 7); path = np.asarray(p, float) + np.stack([d * lean * h * math.sin(k * math.pi / 2) ** 1.0 + [0, h * k - .3, 0] for k in s]); V, F = pipe(path, np.interp(s, [0, .12, 1], [.34, .22, .14]), 5); C = srgb('#8d7f69') * (1 + .5 * nz(V, 1.3, 2, 3))[:, None]; I.more.append((V, F, C, np.tile([.9, .1, 0, 0], (len(V), 1)), cnorm(V, F, 80))); top = path[-1]; T0 = unit(path[-1] - path[-2])
    for k in range(3): a = k * 2.1 + az; q, f = lathe([(0, -.20), (.17, 0), (0, .20)], 4, top + np.array([math.cos(a) * .3, -.32, math.sin(a) * .3])); I.more.append((q, f, np.tile(srgb('#7f8a3a'), (len(q), 1)), np.tile([.6, .3, 0, 0], (len(q), 1)), cnorm(q, f, 100)))
    nf = 14; m = 6
    for i in range(nf):
        a = i * 2.39996 + rg.uniform(-.2, .2); u = i / (nf - 1); el = math.radians(62 - 92 * u + rg.uniform(-7, 7)); L = h * .07 + rg.uniform(3.5, 4.4); H = np.array([math.cos(a), 0, math.sin(a)]); drop = rg.uniform(.85, 1.25) * (1 + .35 * u); t = np.linspace(0, 1, m + 1); ang = el - drop * t ** 1.25 * 1.25; st = np.stack([np.cos(ang)[:, None] * H + np.sin(ang)[:, None] * [0, 1, 0]], 0)[0]; R = top + T0 * .1 + np.r_[np.zeros((1, 3)), np.cumsum((st[1:] + st[:-1]) / 2 * L / m, 0)]; S = np.cross(H, (0, 1, 0)); w = .92 * np.sin(np.pi * (.16 + .80 * (t[:-1] + .5 / m))) ** .8; base = srgb('#5d7a2c') * rg.uniform(.75, 1.25) if u < .82 else srgb('#9a8a4a') * rg.uniform(.7, 1.)
        for sd in (1, -1):
            V, F = [], []
            for j in range(m): b = len(V); up = unit(np.cross(S, st[j])) ; up = up if up[1] > 0 or abs(up[1]) < .2 else -up; tip = R[j + 1] + st[j] * L / m * .35 + S * sd * w[j] - np.array([0, 1, 0]) * w[j] * .62; V += [R[j], R[j + 1], tip]; F.append((b, b + 1, b + 2))
            V = np.array(V); F = [f if np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])[1] > 0 else f[::-1] for f in F]; c = np.tile(base, (len(V), 1)); c[2::3] *= 1.25; N = vnorm(V, F); N = unit(N + [0, .35, 0]); M = np.tile([.6, 1., 0, 0], (len(V), 1)); I.more.append((V, F, c, M, [N[list(f)] for f in F])); I.more.append((V - N * .015, flip(F), c * .8, M, [-N[list(f)] for f in flip(F)]))

def isle_5():
    """A low island: a crescent of white sand, a row of palms leaning out to sea, a few rocks behind"""
    I = Isle('isle_5', 67, (.08, .05), 1.8, 5.5, 2.8, 1.6, 1.3, 2.4, 2.9); rg = I.rg; dg = [-20, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 230, 270, 310, 340, 360]; Rf = pchip(dg, [80, 98, 93, 71, 48, 37, 36, 45, 67, 89, 97, 85, 47, 33, 45, 80, 98]); na = 84; th = np.arange(na) / na * 2 * np.pi; cz = -4.; R = Rf(np.degrees(th)) + 3 * nz(np.stack([np.cos(th) * 60, 0 * th, np.sin(th) * 60], -1), 26, 2, 4); V, F, off, ids, ta = [], [], 0, None, None
    ring = lambda th, r, y: np.stack([r * np.cos(th), y + 0 * th, cz + r * np.sin(th)], -1)
    for k, (d, y) in enumerate(((17, -3.), (8, -1.3), (2.5, -.3), (0, .02), (-3, .7), (-7, 1.7), (-12, 3.0), (-17, 4.0), (.76, 4.7), (.48, 5.3), (.22, 5.7))):
        st = 1 if k < 8 else 2 if k < 10 else 6; t = th[::st]; r = R[::st] + d if k < 8 else (R[::st] - 17) * d; P = ring(t, r, y); P[:, 1] += (.12 if k < 8 else .55) * nz(P, 9 if k < 8 else 14, 2, 8) * (0 if k in (0, 3) else 1); new = list(range(off, off + len(P))); off += len(P); V.append(P)
        if ids: F += stitch(ids, ta, new, t)
        ids, ta = new, t
    V.append(np.array([[0, 5.9, cz]])); F += [(ids[j], off, ids[(j + 1) % len(ids)]) for j in range(len(ids))]; V = np.concatenate(V); y = V[:, 1]; inl = np.r_[np.zeros(7 * na), np.full(na, .35), np.ones(off + 1 - 8 * na)]; n1 = nz(V, 7, 3, 9); C = mix(srgb('#e6dabd'), srgb('#f3ebd8'), np.clip(.5 + n1, 0, 1)[:, None]); w = smooth(.55, .15, y + .12 * n1); C = mix(C, srgb('#b8a681'), (.8 * w)[:, None]); g = smooth(.3, .7, inl + .5 * n1); C = mix(C, mix(srgb('#66703a'), srgb('#3d4d20'), np.clip(.5 + 1.2 * n1, 0, 1)[:, None]), g[:, None]); M = np.zeros((len(V), 4)); M[:, 0] = .95 - .5 * w; M[:, 1] = g; M[:, 2] = w
    I.rocks.append(dict(V=V, F=F, cap=g, dent=0 * y, lines=[], rim=V[:0], C=C, M=M, lo=3.4, rs=1.05, ang=80, thin=.17))
    for c, r, P, rim, n, rot, led in (((-62, -17), (22, 15), 34, (.86, .55, 200), 5, 15, [(16, 3)]), ((-36, -25), (18, 12), 25, (.84, .55, 100), 5, 40, [(13, 2)]), ((-86, -8), (10, 9), 18, (.84, .5, 180), 5, 0, []), ((61, -21), (14, 10), 20, (.86, .5, 30), 5, 25, []), ((77, -13), (8, 7), 12, (.8, .5, 0), 5, 50, [])): tower(I, c, r, P, rim, n, rot, .05, led=led)
    rubble(I, [(-97, 4), (92, -4), (88, 9), (-14, -36), (20, -34)], (1.8, 4)); clean(I); grow(I, cap_k=.60, sky=4)
    for t, d, h, ln, daz in ((23, -15, 13., .28, .2), (31, -18, 15.5, .16, -.4), (39, -13, 12., .38, .1), (45, -18, 17., .14, .5), (55, -14, 13.5, .32, -.1), (63, -18, 16., .20, .3), (77, -13, 12.5, .40, 0.), (92, -17, 17.5, .13, -.5), (104, -13, 13.5, .34, .1), (117, -17, 15.5, .20, .4), (127, -13.5, 12.5, .38, -.1), (137, -18, 16.5, .15, .3), (147, -14, 13., .30, -.2)): a = math.radians(t); r = float(Rf(t)) + d - 2; palm(I, (r * math.cos(a), float(np.interp(-d + 2, [12, 17, 22], [3., 4., 4.4])), cz + r * math.sin(a)), h, a + daz, ln)
    return I

ISLES = [isle_0, isle_1, isle_2, isle_3, isle_4, isle_5]

def pics(ob, tags):
    v = verts(ob); R = np.abs(v[:, [0, 2]]).max(); H = v[:, 1].max(); f = lambda az, d, y=1.2, k=1., up=.42: ((math.sin(math.radians(az)) * d, y, math.cos(math.radians(az)) * d), (0, H * up, 0), math.degrees(2 * math.atan(max(R * 1.12, H * .60 * 1.4) / d)) * k)
    if 'view' in tags: shot(f'{SHOT}/{ob.name}.png', [ob], [f(a, 260) for a in (155, 235, 335, 60)], cols=2, haze=(.0006, '#cfe0ec'), scale=9, view='ACES 1.3', lum=1.8, expo=-.5)
    if 'evening' in tags: shot(f'{SHOT}/{ob.name}_evening.png', [ob], [((math.sin(math.radians(a)) * 300, 1.1, math.cos(math.radians(a)) * 300), (0, 41, 0), 74) for a in (-30, 60)], cols=1, cull=True, mode='dusk', haze=(.0005, '#ffb070'), scale=9, view='ACES 1.3', lum=1.8, expo=-.5, near=1.)
    if 'beach' in tags: shot(f'{SHOT}/{ob.name}_beach.png', [ob], [((14, 1.2, 105), (4, 11, 20), 62)], cols=1, cull=True, haze=(.0005, '#cfe0ec'), scale=9, view='ACES 1.3', lum=1.8, expo=-.5, near=.5)
    if 'near' in tags: shot(f'{SHOT}/{ob.name}_near.png', [ob], [f(165, 170, 1.2, .62, .36)], cols=1, haze=(.0005, '#cfe0ec'), scale=9, view='ACES 1.3', lum=1.8, expo=-.5)
    if 'game' in tags: shot(f'{SHOT}/{ob.name}_game.png', [ob], [((math.sin(math.radians(a)) * 250, 1.1, math.cos(math.radians(a)) * 250), (0, 41, 0), 84) for a in (165, -12)], cols=1, cull=True, leaf='grain' in tags, haze=(.0008, '#cfe0ec'), scale=9, view='ACES 1.3', lum=1.8, expo=-.5)

if __name__ == '__main__':
    if 'leaks' in ARGS:
        for k in [int(a) for a in ARGS if a.isdigit()]: reset(); I = ISLES[k](); leaks([(r['V'], r['F'], (0, 0, 0), (0, 0, 0, 0)) for r in I.rocks], [f'block {i}' for i in range(len(I.rocks))], (150, 320), 90, 9000, ymin=1.); sys.exit()
    reset(); want = [int(a) for a in ARGS if a.isdigit()] or list(range(len(ISLES))); obs = []
    for k in want:
        ob = finish(ISLES[k]()); obs.append(ob); pics(ob, ARGS)
    if 'export' in ARGS: export(os.path.join(MODELS, 'isles.glb'), obs)
