"""Things that float on the surface (surface.glb): a wooden dive boat in the style of Nha Trang, a basket boat, dive flag buoys, crested terns. y = 0 is the waterline, the bow points to +Z, +X is the port side.
Run: Blender --background --factory-startup --python blender/boat.py -- [boat lod1 basket buoy tern] [view names...] [export]
_MAT: x roughness · y translucency (flags, canvas) · z = fluttering cloth (boat, buoy: 0 at the pole to 1 at the edge) or bird wings (signed, 1 at the tip) · w = lit at night (bulbs 1, windows .35)
Built by collecting pieces: each piece is (vertices, faces, colour, _MAT); q = 0 the detailed version, q = 1 the distant version (same formulas, fewer loops, no small items)."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

SHOT = os.path.join(DRAFT, 'surface'); os.makedirs(SHOT, exist_ok=True)
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

# ===================== TOOLS =====================
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def pchip(xs, ys):
    """A curve through the given points that never overshoots"""
    X, Y = np.asarray(xs, float), np.asarray(ys, float); h = np.diff(X); s = np.diff(Y) / h; m = np.zeros(len(X)); m[0], m[-1] = s[0], s[-1]
    for i in range(1, len(X) - 1):
        if s[i - 1] * s[i] > 0: a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = (a + b) / (a / s[i - 1] + b / s[i])
    def f(x):
        x = np.clip(np.asarray(x, float), X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); t = (x - X[i]) / h[i]
        return (1 + 2 * t) * (1 - t) ** 2 * Y[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * Y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1]
    return f
def vol(V, F): return sum(float(np.dot(V[f[0]], np.cross(V[f[k]], V[f[k + 1]]))) for f in F for k in range(1, len(f) - 1))
def out(V, F): V = np.asarray(V, float); c = V.mean(0); return (V, F) if vol(V - c, F) > 0 else (V, [tuple(f[::-1]) for f in F])          # closed solid: flip the faces so that they point outwards
def flip(F): return [tuple(f[::-1]) for f in F]
def cvx(V, F):
    """Convex solid: each face points outwards"""
    V = np.asarray(V, float); c = V.mean(0); o = []
    for f in F: a = V[list(f)]; n = np.cross(a[1] - a[0], a[2] - a[0]); o.append(tuple(f) if np.dot(n, a.mean(0) - c) > 0 else tuple(f[::-1]))
    return V, o
def box(c, s, b=0., R=None):
    """A box centred at c with sides s; b = bevelled edges (44 triangles), b = 0: sharp edges (12 triangles)"""
    h = np.asarray(s, float) / 2; V, F = [], []
    if b <= 0:
        for a in range(3):
            for g in (1, -1): u, v = (a + 1) % 3, (a + 2) % 3; P = np.zeros((4, 3)); P[:, a] = g * h[a]; P[:, u] = np.array([-1, 1, 1, -1]) * h[u]; P[:, v] = np.array([-1, -1, 1, 1]) * h[v]; k = len(V); V += list(P); F.append((k, k + 1, k + 2, k + 3) if g > 0 else (k + 3, k + 2, k + 1, k))
        V = np.array(V)
    else:
        ix = lambda s_, a: (int(s_[0] > 0) * 4 + int(s_[1] > 0) * 2 + int(s_[2] > 0)) * 3 + a
        for i in range(8):
            g = np.array([1 if i & 4 else -1, 1 if i & 2 else -1, 1 if i & 1 else -1])
            for a in range(3): p = h - b; p = p.copy(); p[a] = h[a]; V.append(g * p)
        for a in range(3):
            u, v = (a + 1) % 3, (a + 2) % 3
            def S(sa, su, sv): r = [0, 0, 0]; r[a], r[u], r[v] = sa, su, sv; return r
            for g in (1, -1): F.append(tuple(ix(S(g, *e), a) for e in ((-1, -1), (1, -1), (1, 1), (-1, 1))))
            for su in (1, -1):
                for sv in (1, -1): F.append((ix(S(-1, su, sv), u), ix(S(1, su, sv), u), ix(S(1, su, sv), v), ix(S(-1, su, sv), v)))
        F += [(i * 3, i * 3 + 1, i * 3 + 2) for i in range(8)]; V, F = cvx(np.array(V), F)
    if R is not None: V = V @ np.asarray(R).T
    return V + np.asarray(c, float), F
def rot(ax, d): return np.array(Matrix.Rotation(math.radians(d), 3, Vector(ax)))
def rect(w, h, b=0.): w, h = w / 2, h / 2; return np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) if b <= 0 else np.array([(-w + b, -h), (w - b, -h), (w, -h + b), (w, h - b), (w - b, h), (-w + b, h), (-w, h - b), (-w, -h + b)])
def sweep(path, prof, side, up, hard=True, cap=True, skip=()):
    """Sweeps the section prof ((M,2) or (K,M,2), coordinates along side/up) along path. hard: sharp edges. skip: section edges that need no faces"""
    P = np.asarray(path, float); K = len(P); pr = np.asarray(prof, float); pr = np.broadcast_to(pr, (K, *pr.shape[-2:])); M = pr.shape[1]; s, u = (np.broadcast_to(np.asarray(a, float), (K, 3)) for a in (side, up))
    R = P[:, None] + pr[..., :1] * s[:, None] + pr[..., 1:] * u[:, None]; V, F = [], []
    if hard:
        for e in range(M):
            if e in skip: continue
            k = len(V); V += list(R[:, [e, (e + 1) % M]].reshape(-1, 3)); F += [(k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(K - 1)]
    else: V = list(R.reshape(-1, 3)); F = [(i * M + e, i * M + (e + 1) % M, (i + 1) * M + (e + 1) % M, (i + 1) * M + e) for i in range(K - 1) for e in range(M) if e not in skip]
    if cap:
        for i, r in ((0, 1), (K - 1, 0)): k = len(V); V += list(R[i]); f = tuple(range(k, k + M)); F.append(f[::-1] if r else f)
    V = np.array(V); T = P[-1] - P[0] if np.linalg.norm(P[-1] - P[0]) > 1e-6 else P[1] - P[0]; a = pr[0]; area = sum(a[k, 0] * a[(k + 1) % M, 1] - a[(k + 1) % M, 0] * a[k, 1] for k in range(M)); return V, F if area * np.dot(np.cross(s[0], u[0]), T) > 0 else flip(F)
def beam(p0, p1, w, h, up=(0, 1, 0), b=0., cuts=(), cap=True):
    """A wooden bar from p0 to p1; cuts: distances from both ends where extra loops are inserted (for smooth AO)"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L = np.linalg.norm(p1 - p0); T = (p1 - p0) / L; up = np.asarray(up, float); up = up if abs(np.dot(up, T)) < .98 else np.array([0, 0, 1.]); s = unit(np.cross(T, up)); u = np.cross(s, T); g = sorted({0, L, *[c for c in cuts if c < L * .49], *[L - c for c in cuts if c < L * .49]})
    return sweep(p0 + np.array(g)[:, None] * T, rect(w, h, b), s, u, hard=b <= 0, cap=cap)
def pipe(path, r, seg=6, cap=False): path = np.asarray(path, float); return tube(path, np.broadcast_to(np.asarray(r, float), len(path)), seg, cap)
def lathe(prof, seg, c=(0, 0, 0), ax=(0, 1, 0), ang=None):
    """A turned object: prof = [(radius, height)...]; writing a point twice makes that edge sharp. ang: angles of the columns (degrees)"""
    A = np.radians(ang) if ang is not None else np.arange(seg) / seg * 2 * np.pi; seg = len(A); ax = unit(ax); e1 = unit(np.cross(ax, (0.3, .2, 1) if abs(ax[2]) < .9 else (1, .1, 0))); e2 = np.cross(ax, e1); V, R = [], []
    for r, h in prof:
        k = len(V)
        if r < 1e-6: V.append(ax * h); R.append([k] * seg)
        else: V += list(ax * h + r * (np.cos(A)[:, None] * e1 + np.sin(A)[:, None] * e2)); R.append(list(range(k, k + seg)))
    F = []
    for i in range(len(prof) - 1):
        if abs(prof[i][0] - prof[i + 1][0]) + abs(prof[i][1] - prof[i + 1][1]) < 1e-9: continue
        for j in range(seg): j2 = (j + 1) % seg; f = [R[i][j], R[i][j2], R[i + 1][j2], R[i + 1][j]]; f = list(dict.fromkeys(f)); F += [tuple(f)] if len(f) > 2 else []
    V, F = out(np.array(V), F); return V + np.asarray(c, float), F
def torus(c, ax, R, r, n=14, m=6, flat=1., ang=None):
    ax = unit(ax); e1 = unit(np.cross(ax, (0, 1, 0) if abs(ax[1]) < .9 else (0, 0, 1))); e2 = np.cross(ax, e1); a = np.radians(ang) if ang is not None else np.arange(n) / n * 2 * np.pi; n = len(a); b = np.arange(m) / m * 2 * np.pi; d = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
    V = (np.asarray(c, float) + d[:, None] * (R + r * np.cos(b))[None, :, None] + ax * (r * flat * np.sin(b))[None, :, None]).reshape(-1, 3); return V, [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(n) for j in range(m)]
def grid(P, fl=False, wu=False, wv=False):
    P = np.asarray(P, float); a, b = P.shape[:2]; F = [(i * b + j, ((i + 1) % a) * b + j, ((i + 1) % a) * b + (j + 1) % b, i * b + (j + 1) % b) for i in range(a if wu else a - 1) for j in range(b if wv else b - 1)]; return P.reshape(-1, 3), flip(F) if fl else F
def sheet(P, th=.004, rim=False):
    """A thin sheet with two real sides; rim: closes the edges"""
    P = np.asarray(P, float); du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1); n = unit(np.cross(du, dv)); a, f = grid(P + n * th / 2); b, g = grid(P - n * th / 2, True); k, (r, c) = len(a), P.shape[:2]; F = f + [tuple(i + k for i in q) for q in g]
    if rim: e = [i * c for i in range(r)] + [(r - 1) * c + j for j in range(1, c)] + [i * c + c - 1 for i in range(r - 2, -1, -1)] + [j for j in range(c - 2, 0, -1)]; F += [(e[i] + k, e[(i + 1) % len(e)] + k, e[(i + 1) % len(e)], e[i]) for i in range(len(e))]
    return np.concatenate([a, b]), F
def cutm(V, F, L, planes):
    """Cuts the mesh along planes (point, direction); L (n,k) is data carried by the vertices and interpolated"""
    bm = bmesh.new(); ly = [bm.verts.layers.float.new(f'l{k}') for k in range(L.shape[1])]; vs = []
    for p, l in zip(V, L):
        v = bm.verts.new(p); vs.append(v)
        for a, x in zip(ly, l): v[a] = x
    for f in F: bm.faces.new([vs[i] for i in f])
    for co, no in planes: bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-4, plane_co=co, plane_no=no)
    bm.verts.index_update(); V = np.array([v.co for v in bm.verts]); L = np.array([[v[a] for a in ly] for v in bm.verts]); F = [tuple(v.index for v in f.verts) for f in bm.faces]; bm.free(); return V, F, L
def leaks(parts, labels, R=(5, 14), n=70, m=5000, seed=1, ymin=-6., skip=0):
    """Finds flipped faces: from many camera positions around the object it shoots rays at points on the faces; wherever a ray hits the back of a face it prints the piece (line of code) and the coordinates"""
    V, F, _, _ = merge(parts); lab = [l for (_, f, _, _), l in zip(parts, labels) for _ in f]; T, tl = [], []
    for f, l in zip(F, lab):
        for k in range(1, len(f) - 1): T.append((f[0], f[k], f[k + 1])); tl.append(l)
    bvh = BVHTree.FromPolygons([Vector(p) for p in V], T, all_triangles=True); rg = np.random.default_rng(seed); T = np.array(T); A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); c = (V.min(0) + V.max(0)) / 2; bad = {}; tot = 0
    N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    for i in range(n):
        d = rg.normal(size=3); d /= np.linalg.norm(d); d[1] = d[1] * .6; o = c + d * rg.uniform(*R); o[1] = max(o[1], ymin); ov = Vector(o)
        for t in rg.choice(len(T), m // n * 4, p=A ** .5 / (A ** .5).sum()):
            w = rg.dirichlet((1, 1, 1)); q = w @ V[T[t]]; dr = Vector(q - o); h = bvh.ray_cast(ov, dr.normalized())
            if h[0] is None: continue
            tot += 1
            if np.dot(N[h[2]], np.array(dr)) > 1e-4 * dr.length: bad.setdefault(tl[h[2]], []).append(np.array(h[0]))
    print('FACE CHECK', tot, 'rays,', sum(map(len, bad.values())), 'hit the back of a face')
    for l, p in sorted(bad.items(), key=lambda x: -len(x[1]))[:14]: p = np.array(p); print('  line', l, len(p), 'times, e.g.', p[0].round(2), p[len(p) // 2].round(2))

def text(s, size, res=1, bold=.018):
    """Text as a flat mesh (x, y), facing +Z"""
    cu = bpy.data.curves.new('t', 'FONT'); cu.body = s; cu.size = size; cu.resolution_u = res; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.offset = bold * size; ob = bpy.data.objects.new('t', cu); bpy.context.scene.collection.objects.link(ob); me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(ob)
    V = np.array([v.co for v in me.vertices]); F = [tuple(p.vertices) for p in me.polygons]; F = [f if np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])[2] > 0 else f[::-1] for f in F]; return V, F

class Kit:
    """A basket that collects pieces. add() takes (V, F), colour (hex string, colour array or function(V)), roughness..."""
    def __init__(s, q=0): s.P = []; s.L = []; s.q = q
    def add(s, g, c, ro=.6, ss=0., z=0., w=0., k=.10, f=2.5, mir=False):
        V, F = g; V = np.asarray(V, float); ln = sys._getframe(1).f_lineno
        for sg in ((1, -1) if mir else (1,)):
            U = V * [sg, 1, 1]; C = c(U) if callable(c) else np.asarray(c, float) if not isinstance(c, str) else srgb(c) * (1 + k * (fbm(U, f, 3, len(s.P) % 7) + .5 * fbm(U, f * 4, 2, 3))[:, None])
            M = np.zeros((len(V), 4)); M[:, 0], M[:, 1], M[:, 2], M[:, 3] = ro, ss, z, w; s.P.append((U, F if sg > 0 else flip(F), np.clip(np.broadcast_to(C, (len(V), 3)), 0, 1), M)); s.L.append(ln)
        return s
    def leaks(s): leaks(s.P, s.L)
    def mesh(s, name, ao=.9, n=48, power=1.0, wn=True):
        if 'count' in ARGS:
            tot = {}
            for (V, F, _, _), l in zip(s.P, s.L): tot[l] = tot.get(l, 0) + sum(len(f) - 2 for f in F)
            for l, n_ in sorted(tot.items(), key=lambda x: -x[1])[:40]: print('  line', l, n_)
        if 'leaks' in ARGS: s.leaks()
        V, F, C, M = merge(s.P); ob = mesh_obj(name, V, F, C, M)
        if wn: modifier(ob, 'WEIGHTED_NORMAL', mode='FACE_AREA', weight=50, keep_sharp=False)
        if ao: bake_ao(ob, ao, n, power=power)
        print('MESH', name, tris(ob), 'triangles', len(V), 'vertices'); return ob

# ===================== TEST PICTURES =====================
SKY = dict(day=('#6f9fd0', '#cfe0ec', (.489, .656, -.872), 4.2, (1, .95, .87), 1.0), dusk=('#33406e', '#ffb070', (.62, .075, -.78), 2.6, (1, .5, .22), .8), night=('#0a1026', '#26345c', (.3, .8, -.5), .35, (.6, .75, 1), .5), under=('#c8eefa', '#9fb8ae', (.38, .86, -.35), 2.4, (.85, 1, .95), .75))
def shot(path, obs, views, size=(1400, 900), cols=2, mode='day', water=True, sun=None, expo=0., haze=None, scale=1., view='AgX', lum=1., cull=False, leaf=False, near=.02):
    """A test picture with sky and water; back faces show pink to catch flipped ones (cull: hide back faces as the game does). views: [(camera position, target, fov)]. mode: day | dusk | night | under (camera under water, no water surface drawn)"""
    sc = bpy.context.scene; hi, lo, sd, se, scol, amb = SKY[mode]; sd = sun or sd; junk = []; N = lambda nt, t: nt.nodes.new('ShaderNode' + t)
    mat = bpy.data.materials.new('sh'); mat.use_nodes = True; nt = mat.node_tree; bs = nt.nodes['Principled BSDF']; at = N(nt, 'Attribute'); at.attribute_name = 'Col'; mt = N(nt, 'Attribute'); mt.attribute_name = '_MAT'; mx = N(nt, 'Mix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs['Factor'].default_value = .85; sp = N(nt, 'SeparateColor')
    nt.links.new(at.outputs['Color'], mx.inputs[6]); nt.links.new(at.outputs['Alpha'], mx.inputs[7]); nt.links.new(mx.outputs[2], bs.inputs['Base Color']); nt.links.new(mt.outputs['Color'], sp.inputs['Color']); nt.links.new(sp.outputs[0], bs.inputs['Roughness']); bs.inputs['Emission Color'].default_value = (1, .62, .28, 1)
    if mode in ('night', 'dusk'): ml = N(nt, 'Math'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = 6; nt.links.new(mt.outputs['Alpha'], ml.inputs[0]); nt.links.new(ml.outputs[0], bs.inputs['Emission Strength'])
    ge = N(nt, 'NewGeometry'); em = N(nt, 'Emission'); em.inputs[0].default_value = (1, 0, .8, 1); em.inputs[1].default_value = 3; ms = N(nt, 'MixShader'); nt.links.new(ge.outputs['Backfacing'], ms.inputs[0]); nt.links.new(bs.outputs[0], ms.inputs[1]); nt.links.new(em.outputs[0], ms.inputs[2]); nt.links.new(ms.outputs[0], nt.nodes['Material Output'].inputs[0])
    if haze: cd = N(nt, 'CameraData'); ml = N(nt, 'Math'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = -haze[0]; ex = N(nt, 'Math'); ex.operation = 'EXPONENT'; m3 = N(nt, 'MixShader'); hz = N(nt, 'Emission'); hz.inputs[0].default_value = (*srgb(haze[1]), 1); hz.inputs[1].default_value = amb; nt.links.new(cd.outputs['View Distance'], ml.inputs[0]); nt.links.new(ml.outputs[0], ex.inputs[0]); nt.links.new(ex.outputs[0], m3.inputs[0]); nt.links.new(hz.outputs[0], m3.inputs[1]); nt.links.new(ms.outputs[0], m3.inputs[2]); nt.links.new(m3.outputs[0], nt.nodes['Material Output'].inputs[0])
    if leaf:  # imitates the leaf and rock grain that the game's material adds: noise by position, trees (_MAT.y) with a grain of ~1.5 m, rock stretched vertically
        tc = N(nt, 'TexCoord'); n1 = N(nt, 'TexNoise'); n1.inputs['Scale'].default_value = .62; n1.inputs['Detail'].default_value = 3; n1.inputs['Roughness'].default_value = .65; mp = N(nt, 'Mapping'); mp.inputs['Scale'].default_value = (.55, .55, .06); n2 = N(nt, 'TexNoise'); n2.inputs['Scale'].default_value = 1.; n2.inputs['Detail'].default_value = 4; nt.links.new(tc.outputs['Object'], n1.inputs['Vector']); nt.links.new(tc.outputs['Object'], mp.inputs[0]); nt.links.new(mp.outputs[0], n2.inputs['Vector'])
        def rng_(o, a, b): r = N(nt, 'MapRange'); r.inputs[1].default_value = .32; r.inputs[2].default_value = .68; r.inputs[3].default_value = a; r.inputs[4].default_value = b; nt.links.new(o, r.inputs[0]); return r.outputs[0]
        def mixf(f, a, b): m = N(nt, 'Mix'); m.data_type = 'FLOAT'; nt.links.new(f, m.inputs[0]); nt.links.new(a, m.inputs[2]); nt.links.new(b, m.inputs[3]); return m.outputs[0]
        g = mixf(sp.outputs[1], rng_(n2.outputs[0], .72, 1.18), rng_(n1.outputs[0], .38, 1.45)); mm = N(nt, 'Mix'); mm.data_type = 'RGBA'; mm.blend_type = 'MULTIPLY'; mm.inputs['Factor'].default_value = 1; nt.links.new(mx.outputs[2], mm.inputs[6]); nt.links.new(g, mm.inputs[7]); nt.links.new(mm.outputs[2], bs.inputs['Base Color'])
        bu = N(nt, 'Bump'); bu.inputs['Strength'].default_value = 1.; nt.links.new(mixf(sp.outputs[1], rng_(n2.outputs[0], 0, .5), rng_(n1.outputs[0], 0, 1.5)), bu.inputs['Height']); nt.links.new(bu.outputs[0], bs.inputs['Normal'])
    if cull: mat.use_backface_culling = True; mat.use_backface_culling_shadow = False; em.inputs[1].default_value = 0; nt.links.remove(ms.inputs[0].links[0]); ms.inputs[0].default_value = 0
    for o in [o for o in sc.objects if o.type == 'MESH']: o.hide_render = o not in obs
    for o in obs: o.data.materials.clear(); o.data.materials.append(mat)
    w = bpy.data.worlds.new('sh'); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes['Background']; tc = N(nt, 'TexCoord'); sx = N(nt, 'SeparateXYZ'); rp = N(nt, 'ValToRGB'); nt.links.new(tc.outputs['Generated'], sx.inputs[0]); nt.links.new(sx.outputs[2], rp.inputs[0]); nt.links.new(rp.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = amb
    e = rp.color_ramp.elements; e[0].position, e[1].position = (0., .55) if mode != 'under' else (-.0, 1.); e[0].color = (*srgb(lo), 1); e[1].color = (*srgb(hi), 1)
    if mode == 'under': mp = N(nt, 'MapRange'); mp.inputs[1].default_value = -1; mp.inputs[2].default_value = 1; nt.links.new(sx.outputs[2], mp.inputs[0]); nt.links.new(mp.outputs[0], rp.inputs[0]); e = rp.color_ramp.elements.new(.5); e.color = (*srgb('#3f93b8'), 1)
    L = bpy.data.lights.new('sh', 'SUN'); L.energy = se * lum; L.color = scol; L.angle = .01; lo_ = bpy.data.objects.new('sh', L); lo_.rotation_mode = 'QUATERNION'; lo_.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(-to_b(np.array(sd, float)))); sc.collection.objects.link(lo_); junk.append(lo_)
    if water:
        me = bpy.data.meshes.new('sh'); me.from_pydata([(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [], [(0, 1, 2, 3)]); wo = bpy.data.objects.new('sh', me); sc.collection.objects.link(wo); junk.append(wo); wm = bpy.data.materials.new('shw'); wm.use_nodes = True; nt = wm.node_tree; bs = nt.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (*srgb('#0c4a5c' if mode == 'day' else '#0a1c2a'), 1); bs.inputs['Roughness'].default_value = .12
        tc = N(nt, 'TexCoord'); no = N(nt, 'TexNoise'); no.inputs['Scale'].default_value = .9 / scale; no.inputs['Detail'].default_value = 5; bu = N(nt, 'Bump'); bu.inputs['Strength'].default_value = .35; bu.inputs['Distance'].default_value = .25 * scale; nt.links.new(tc.outputs['Object'], no.inputs['Vector']); nt.links.new(no.outputs[0], bu.inputs['Height']); nt.links.new(bu.outputs[0], bs.inputs['Normal']); me.materials.append(wm)
    cam = bpy.data.cameras.new('sh'); co = bpy.data.objects.new('sh', cam); sc.collection.objects.link(co); junk.append(co); sc.camera = co; cam.clip_start = near; cam.clip_end = 5000; co.rotation_mode = 'QUATERNION'
    sc.render.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = 24
    try: sc.eevee.use_raytracing = True
    except Exception: pass
    rows = math.ceil(len(views) / cols); W, H = size[0] // cols, size[1] // rows; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.image_settings.file_format = 'PNG'; sc.view_settings.view_transform = view; sc.view_settings.exposure = expo; S = np.zeros((rows * H, cols * W, 4), np.float32)
    for i, (p, t, fov) in enumerate(views):
        cam.angle = math.radians(fov); p, t = Vector(to_b(np.array(p, float))), Vector(to_b(np.array(t, float))); co.location = p; co.rotation_quaternion = (t - p).to_track_quat('-Z', 'Y'); tmp = f'{path}.{i}.png'; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(tmp); a = np.zeros(W * H * 4, np.float32); im.pixels.foreach_get(a); r, c = i // cols, i % cols; y0 = (rows - 1 - r) * H; S[y0:y0 + H, c * W:(c + 1) * W] = a.reshape(H, W, 4); bpy.data.images.remove(im); os.remove(tmp)
    im = bpy.data.images.new('sh', cols * W, rows * H); im.pixels.foreach_set(S.ravel()); im.filepath_raw = path; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im); print('PICTURE', path)
    for o in junk: bpy.data.objects.remove(o)
    for o in obs: o.data.materials.clear()

# ===================== THE BOAT =====================
# The hull: stations from the transom (u = 0) to the stem (u = 1), each a Bezier curve from the keel (t = 0) to the gunwale (t = 1); t follows length, so the planks close up at both ends as on a real boat
KU = [0, .1, .25, .42, .58, .72, .83, .91, .965, 1]
HF = {k: pchip(KU, v) for k, v in dict(
    zs=[-5.55, -4.42, -2.72, -.80, 1.02, 2.62, 3.92, 4.86, 5.43, 5.72], zk=[-5.25, -4.25, -2.70, -.80, 1.00, 2.42, 3.36, 3.88, 4.08, 4.15],
    ys=[1.10, .97, .87, .84, .90, 1.05, 1.25, 1.44, 1.58, 1.70], yk=[-.10, -.30, -.55, -.66, -.68, -.68, -.67, -.64, -.58, -.50],
    B=[1.36, 1.50, 1.66, 1.70, 1.66, 1.50, 1.24, .88, .48, .07], p=[1, 1, 1, 1, 1, .9, .75, .62, .57, .55],
    a1=[.80, .80, .80, .80, .74, .56, .36, .20, .12, 1], b1=[.02, .02, .02, .02, .03, .07, .14, .22, .28, .33], a2=[1, .99, .97, .95, .93, .86, .74, .62, .56, 1], b2=[.42, .38, .36, .34, .36, .44, .54, .62, .66, .67]).items()}
def sec(u, t, n=90):
    """One station on the +X side: points at the given t"""
    f = {k: float(v(u)) for k, v in HF.items()}; s = np.linspace(0, 1, n); a, b, c, d = (1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s ** 3; q = b * f['b1'] + c * f['b2'] + d
    P = np.stack([a * .06 + b * f['a1'] * f['B'] + c * f['a2'] * f['B'] + d * f['B'], f['yk'] + (f['ys'] - f['yk']) * q, f['zk'] + (f['zs'] - f['zk']) * q ** f['p']], -1); g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g /= g[-1]
    return np.stack([np.interp(t, g, P[:, k]) for k in range(3)], -1)
def hullP(us, ts): return np.stack([sec(u, np.asarray(ts, float)) for u in us])
def hullN(us, t): us = np.asarray(us, float); a, b = hullP(np.clip(us + .004, 0, 1), [t])[:, 0], hullP(np.clip(us - .004, 0, 1), [t])[:, 0]; c, d = hullP(us, [min(t + .01, 1)])[:, 0], hullP(us, [max(t - .01, 0)])[:, 0]; return unit(np.cross(c - d, a - b))
def skin(u, y, off=0.):
    """A point on the hull at station u and height y; off > 0 moves inwards"""
    P = sec(u, np.linspace(0, 1, 120)); p = np.stack([np.interp(y, P[:, 1], P[:, k]) for k in range(3)], -1); return p - np.array([off, 0, 0])
def u_at(z, y): us = np.linspace(0, 1, 200); return float(np.interp(z, [skin(u, y)[2] for u in us], us))
_g = hullP(np.linspace(0, 1, 90), np.linspace(0, 1, 60)); _v, _f = grid(_g); HB = BVHTree.FromPolygons([Vector(p) for p in _v], [f for f in _f])
def on_hull(z, y):
    """Projects sideways from the +X side onto the hull: the point hit and its normal"""
    h = HB.ray_cast(Vector((4, y, z)), Vector((-1, 0, 0))); n = np.array(h[1]); return np.array(h[0]), n if n[0] > 0 else -n
NAVY, RED, YEL, CREAM, WOOD, DECK, STEEL = '#1d2733', '#b02a1c', '#e6ae1f', '#ece4cf', '#9a6b3f', '#b08a5c', '#aab2b6'
YD, YF = .42, 1.02                                                                                                     # the main deck, the foredeck
def deck_y(z): return YF if z > 2.62 else YD

def hull_col(P, t, sid, led, rnd, far=0.):
    """Old blue paint: each plank has its own shade, faded streaks run along the grain, water stains run down; near the waterline a cream line, below it red-brown antifouling, and a band of algae at the waterline"""
    y = P[:, 1]; n1, n2, n3, n4 = fbm(P * [1, 1, .4], 1.3, 3, 1), fbm(P * [2, 2.4, .45], 2.2, 4, 2), fbm(P * [1, .12, 1], 4.5, 2, 5), fbm(P * [1, 1, .6], 1.9, 3, 8); r = rnd[sid.astype(int)]; r2 = np.roll(rnd, 7)[sid.astype(int)]
    C = mix(srgb('#174f96'), srgb('#3a86ce'), np.clip(.5 + .7 * n1 + .55 * r, 0, 1)[:, None]); C = mix(C, srgb('#8fb4cf'), (.42 * smooth(.12, .55, n2 + .22 * r2))[:, None]); C = C * (1 - .28 * smooth(.10, .5, n3) * smooth(-.1, .5, y))[:, None]
    for z in (3.55, 1.85, -.1, -2.2, -4.35): C *= (1 - .38 * np.exp(-((P[:, 2] - z) / .30) ** 2 - ((y - .44) / .30) ** 2))[:, None]                                                                                  # black marks rubbed by the tyres
    C = np.where((t > .885)[:, None], mix(srgb('#123a74'), srgb('#235f9f'), np.clip(.5 + n1 + .5 * n2, 0, 1)[:, None]) * (1 - far) + srgb(YEL) * far, C); C = np.where((y < .15)[:, None], srgb('#e9e2cd') * (1 - .25 * smooth(-.1, .5, n2))[:, None], C)
    un = mix(srgb('#a34a33'), srgb('#6e4030'), np.clip(.5 + .8 * n4 + .5 * r, 0, 1)[:, None]); un = mix(un, srgb('#cbb096'), (.55 * smooth(.12, .5, n2 + .15 * r2))[:, None]); un = mix(un, srgb('#6a7036'), (.60 * smooth(.02, .42, n4 + .3 * n2))[:, None])
    C = np.where((y < .10)[:, None], un, C); al = smooth(-.40, -.05, y + .20 * n4 + .10 * n2) * smooth(.19, .06, y + .07 * n2); C = mix(C, mix(srgb('#3f501d'), srgb('#7b8830'), np.clip(.5 + 1.3 * n2, 0, 1)[:, None]), (.92 * al)[:, None])
    return C * np.where(led > .5, .45, 1)[:, None]

def hull_trim(V): y = V[:, 1]; n = fbm(V, 3, 3, 2); return np.where((y > .10)[:, None], srgb(RED) * (1 + .3 * n)[:, None], mix(srgb('#6d7a2c'), srgb('#5b3a2a'), smooth(.05, -.15, y + .1 * n)[:, None]))

def boards(K, c00, c10, c01, c11, n, rows, c, ro=.7, gap=.010, var=.10, fl=False, seed=0, dark=.35, mir=False, sub=.003):
    """A panel of joined planks: n planks laid from c00 to c10, grain running from c00 to c01; each plank slightly different in colour, dark gaps set in"""
    a, b, d, e = (np.asarray(v, float) for v in (c00, c10, c01, c11)); W = np.linalg.norm(b - a); g = gap / max(W, 1e-6) / 2; R = np.asarray(rows, float); rg = np.random.default_rng(seed); at = lambda s, t: (a * (1 - s) + b * s) * (1 - t) + (d * (1 - s) + e * s) * t; N = unit(np.cross(b - a, d - a)) * (-1 if fl else 1)
    for i in range(n):
        s0, s1 = i / n + (g if i else 0), (i + 1) / n - (g if i < n - 1 else 0); col = srgb(c) * (1 + var * rg.uniform(-1, 1)); P = np.array([[at(s, t) for t in R] for s in (s0, s1)]); K.add(grid(P, fl), lambda V, col=col: col * (1 + .16 * fbm(V * [1.5, 1.5, 1.5], 2.6, 3, 4))[:, None], ro, mir=mir)
        if i < n - 1 and gap > 0: P = np.array([[at(s, t) - N * sub for t in (R[0], R[-1])] for s in (s1 - g * 3, s1 + g * 5)]); K.add(grid(P, fl), srgb(c) * dark, .9, mir=mir)

def window(K, c, ax, up, w, h, mull=0, fr=CREAM, lit=.35, sill=True, q=0):
    """A window mounted on the wall: dark glass, painted frame, red sill"""
    ax, up = unit(ax), unit(up); n = np.cross(ax, up); c = np.asarray(c, float); cur = (-1, -.62, -.52, .52, .62, 1) if not q else (-1, 1); P = np.array([[c + ax * w / 2 * s + up * h / 2 * t + n * .012 for t in (-1, .1, 1)] for s in cur]); K.add(grid(P), lambda V: mix(mix(srgb('#2a3d45'), srgb('#6d8f99'), smooth(-.5, .5, (V - c) @ up / h)[:, None]), srgb('#b9c3b4'), (.8 * (np.abs((V - c) @ ax) / w > .29) * (q == 0))[:, None]), .08, w=lit)
    if q: return
    f, d = .055, .035; R = np.stack([ax, up, n], 1)
    for s in (-1, 1): K.add(box(c + ax * s * (w / 2 + f / 2) + n * d / 2, (f, h + 2 * f, d), 0, R), fr, .5); K.add(box(c + up * s * (h / 2 + f / 2) + n * d / 2, (w, f, d), 0, R), fr, .5)
    for i in range(mull): K.add(box(c + ax * w * ((i + 1) / (mull + 1) - .5) + n * .024, (.028, h, .024), 0, R), fr, .5)
    if sill: K.add(box(c - up * (h / 2 + f + .02) + n * .035, (w + .16, .035, .08), 0, R), RED, .5)

def write(K, s, size, P, X, Y, col, ro=.45, res=1, off=.008):
    """Writes text on a plane: P origin, X reading direction, Y up"""
    V, F = text(s, size, res); X, Y = unit(X), unit(Y); K.add((np.asarray(P, float) + V[:, :1] * X + V[:, 1:2] * Y + np.cross(X, Y) * off, F), col, ro)

BULBS = [(s * 1.53, 2.055, z) for z in (.10, -1.10, -2.40, -3.65) for s in (1, -1)]
BOW, LADDER = (0., 1.27, 5.86), (.65, 0., -6.20)

def boat(q=0):
    K = Kit(q); hi = q == 0; rng = np.random.default_rng(5); rnd = rng.uniform(-1, 1, 40); A = K.add
    # ---- the outer hull: separate planks, each lower edge overlapping by 7 mm to cast a line of shadow
    tb = np.r_[np.linspace(0, .885, 11), 1.]; e = .0035; us = np.r_[np.linspace(0, .80, 25), np.linspace(.80, 1, 12)[1:]] if hi else np.array([0, .12, .28, .45, .6, .72, .82, .9, .96, 1]); V, F, L = [], [], []; k0 = 0
    def strip(t0, t1, o0, o1, sid, led):
        nonlocal k0; Pn = hullP(us, [t0, t1]); N = np.stack([hullN(us, t0), hullN(us, t1)], 1); Pn = Pn + N * np.array([o0, o1])[None, :, None]; Pn[-1] = hullP([1.], [t0, t1])[0]; v, f = grid(Pn, True); V.append(v); F.extend([tuple(i + k0 for i in x) for x in f]); L.append(np.tile([[t0, sid, led], [t1, sid, led]], (len(us), 1))); k0 += len(v)
    if hi:
        for i in range(11):
            strip(tb[i] + (e if i else 0), tb[i + 1] - (e if i < 10 else 0), .007 if i else 0, 0, i, 0)
            if i < 10: strip(tb[i + 1] - e, tb[i + 1] + e, 0, .007, i, 1)
    else:
        for i, (a, b) in enumerate(((0, .38), (.38, .62), (.62, .885), (.885, 1))): strip(a, b, 0, 0, i, 0)
    V, L = np.concatenate(V), np.concatenate(L); V, F, L = cutm(V, F, L, [((0, y, 0), (0, 1, 0)) for y in ((.155, .145, .105, .095, .0, -.12, -.27) if hi else (.155, .145, .105, .095, -.15))])
    if vol(V - [0, .3, 0], F) < 0: F = flip(F)
    for sg in (1, -1): U = V * [sg, 1, 1]; y = V[:, 1]; A((U, F if sg > 0 else flip(F)), hull_col(U, np.where(L[:, 1] == (10 if hi else 3), .95, .5), L[:, 1] + (0 if sg > 0 else 15), L[:, 2], rnd, .16 * q), 1); K.P[-1][3][:, 0] = np.where(y < .1, .62, .46) + .1 * fbm(U, 3, 2, 4)
    # ---- the transom, with a door for divers to step down to the platform (x from .30 to 1.0, above y = .46)
    G0, G1, GY = .30, 1.0, .46; ts = np.unique(np.r_[0, tb]) if hi else np.array([0, .4, .7, .885, 1]); E = sec(0, ts); xs = np.array([-1.4, -1.0, -.65, -.33, 0, G0, .65, G1, 1.4]) if hi else np.array([-1.4, 0, G0, G1, 1.4]); Pt = np.array([[(np.clip(x, -p[0], p[0]), p[1], p[2]) for x in xs] for p in E]); V, F = grid(Pt); F = [tuple(dict.fromkeys(f)) for f in F]; F = [f for f in F if np.linalg.norm(V[f[1]] - V[f[0]]) > 1e-4 or np.linalg.norm(V[f[2]] - V[f[3]]) > 1e-4]
    V, F, _ = cutm(V, F, np.zeros((len(V), 1)), [((0, y, 0), (0, 1, 0)) for y in ((GY, .155, .145, .105, .095, .0) if hi else (GY, .15, .10))]); mid = np.array([V[list(f)].mean(0) for f in F]); F = [f for f, m in zip(F, mid) if not (G0 < m[0] < G1 and m[1] > GY)]; n = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]])
    if n[2] > 0: F = flip(F)
    tt = np.interp(V[:, 1], E[:, 1], ts); A((V, F), hull_col(V, np.where(tt > .90, .95, .5), (tt * 11).astype(int) + 4, np.zeros(len(V)), rnd), .5)
    te = np.linspace(0, 1, 12) if hi else ts; tr = sec(0, te); tT = unit(np.gradient(tr, axis=0)); tN = unit(np.cross(tT, (0, .247, .969))); tN = tN * np.where(tN[:, :1] < 0, -1, 1); A(sweep(tr + tN * .004 - np.array([0, 0, .006]), rect(.05, .045), tN, unit((0, .247, .969)), cap=True), hull_trim, .5, mir=True)
    bz = hullP(np.linspace(0, .11, 5), [0.])[:, 0]; A(grid([[p * [-1, 1, 1] - [.01, .004, 0], p + [.01, -.004, 0]] for p in bz], True), lambda V: hull_col(V, V[:, 0] * 0, V[:, 0] * 0, V[:, 0] * 0, rnd), .6)
    # ---- the inside of the hull, the deck floor
    ui = np.r_[np.linspace(.004, .74, 14 if hi else 5), np.linspace(.74, .955 if hi else .99, 8 if hi else 4)[1:]]; zc = lambda u, y: float(skin(u, y)[2]); ub = u_at(2.62, YF); fore = np.r_[ub, ui[ui > ub + .02]]; aft = np.r_[ui[ui < ub - .02], u_at(2.62, YD)]
    for us_, yd in ((aft, YD), (fore, YF)):
        def inner(u, yy): p = skin(u, yy); w = np.clip((u - .70) / .25, 0, 1); p = p - unit([1, 0, .9 * w]) * (.085 if hi else .125); p[0] = max(p[0], .02); return p + [0, 0, .06 if u < .02 else 0]
        rows = [0, .22, .6, 1.] if hi else [0, 1.]; P = np.array([[inner(u, yd + (float(HF['ys'](u)) - .01 - yd) * r) for r in rows] for u in us_]); A(grid(P), lambda V: mix(srgb('#2e6fae'), srgb('#5a96c4'), np.clip(.5 + .9 * fbm(V, 2, 3, 3), 0, 1)[:, None]), .55, mir=True)
        ed = P[:, 0]; nb = 13 if hi else 2; g = .035; cs = sorted({-1, 1, *[c for i in range(1, nb) for c in ((2 * i / nb - 1) - g / 2 / 1.5, (2 * i / nb - 1) + g / 2 / 1.5)]}) if hi else [-1, 0, 1]
        for j in range(len(cs) - 1):
            if hi and j % 2: continue
            P2 = np.array([[(p[0] * s, yd, p[2]) for s in cs[j:j + 2]] for p in ed]); col = srgb(DECK) * (1 + .12 * rng.uniform(-1, 1)); A(grid(P2), lambda V, col=col: col * (1 + .3 * fbm(V, 1.8, 3, 6))[:, None], .8)
        if hi:
            for j in range(1, len(cs) - 1, 2): P2 = np.array([[(p[0] * s, yd - .003, p[2]) for s in (cs[j] - .012, cs[j + 1] + .012)] for p in ed]); A(grid(P2), srgb('#3a2c1e'), .9)
    oi = .1 if hi else .17; p, p2 = skin(ub, YF, oi), skin(u_at(2.62, YD), YD, oi); A(grid([[(-p2[0], YD, 2.62), (-p[0], YF, 2.62)], [(p2[0], YD, 2.62), (p[0], YF, 2.62)]], True), '#3a7ab4', .6)
    zt = lambda y: float(np.interp(y, E[:, 1], E[:, 2]))
    if not hi: A(grid([[(x * .80, YD, zt(YD) + .075), (x, 1.09, zt(1.09) + .075)] for x in (-1.27, G0 + .05)]), '#3f80b8', .55); A(grid([[(x * .86, YD, zt(YD) + .075), (x, 1.09, zt(1.09) + .075)] for x in (G1 - .05, 1.22)]), '#3f80b8', .55); A(box((0, 2.84, 3.09), (1.9, .17, .03), 0, rot((1, 0, 0), 6)), '#a9b2b8', .5)
    for x in (G0 - .01, G1 + (.01 if hi else .06)): A(beam((x, .28, zt(.28) - .01), (x, 1.13, zt(1.13) + .02), .09 if hi else .18, .17, (0, 0, 1), .012 if hi else 0), CREAM, .5)
    if hi:
        xl = float(skin(.02, YD)[0]) - .07; cl = lambda x: float(np.clip(x, -xl, xl))
        for x0, x1 in ((-1.27, G0), (G1, 1.27)): A(grid([[(cl(x), YD, zt(YD) + .075), (x, 1.09, zt(1.09) + .075)] for x in np.linspace(x0, x1, 4 if x0 < 0 else 2)]), '#3f80b8', .55)
        A(box((.65, .46, zt(.46) + .03), (.70, .035, .20)), WOOD, .7)
        for z in np.arange(-5.0, 2.5, .62): u = u_at(z, .6); a, b = skin(u, YD, .10), skin(u, float(HF['ys'](u)) - .02, .115); A(beam(a, b, .06, .06, (1, 0, 0), cap=False), '#4a86ba', .6, mir=True)          # the frames
    # ---- the gunwale, a red rubbing strake, a gold line
    ug = np.r_[np.linspace(0, .8, 17), .84, .88, .91, .94, .965, .985] if hi else us[:-1]; top = hullP(ug, [1.])[:, 0]; T = unit(np.gradient(top, axis=0)); Sg = unit(np.cross((0, 1, 0), T)); Sg = Sg * np.where(Sg[:, :1] < 0, -1, 1); Up = np.cross(T, Sg); Up = Up * np.where(Up[:, 1:2] < 0, -1, 1)
    A(sweep(top - Sg * .035 + Up * .02, rect(.20, .075, .014 if hi else 0), Sg, Up, hard=not hi), lambda V: mix(srgb(NAVY), srgb('#5a5148'), (.6 * smooth(.1, .5, fbm(V, 3, 3, 2)))[:, None]), .5, mir=True)
    for t, h, d, c, o in ((.885, .10, .045, RED, 0), (.930, .032, .016, YEL, 0), (.972, .032, .014, YEL, 0))[:3 if hi else 1]:
        R0, N = hullP(ug, [t])[:, 0], hullN(ug, t); U_ = unit(hullP(ug, [min(t + .02, 1)])[:, 0] - R0); pr = [(-.01, -h / 2), (d * .72, -h * .42), (d, -h * .12), (d, h * .12), (d * .72, h * .42), (-.01, h / 2)] if h > .05 and hi else [(-.01, -h / 2), (d, -h * .4), (d, h * .4), (-.01, h / 2)]
        A(sweep(R0, pr, N, U_, hard=h < .05, skip=(len(pr) - 1,), cap=True), c, .5, mir=True, k=.16)
    # ---- the rim of the transom
    for x0, x1 in ((-1.30, G0 - .05), (G1 + .05, 1.30)): A(beam((x0, 1.12, zt(1.12) + .03), (x1, 1.12, zt(1.12) + .03), .19, .075, b=.014 if hi else 0), NAVY, .5)
    uc = np.array([.925, .95, .975, 1.]) if hi else us[-2:]; tc = hullP(uc, [1.])[:, 0] - [0, .012, 0]; A(grid([[p * [-1, 1, 1], p] for p in tc]), WOOD, .7); b0, b1 = skin(uc[0], YF, .03), tc[0]; A(grid([[b0 * [-1, 1, 1], b1 * [-1, 1, 1]], [b0, b1 + [0, 0, 0]]], True), '#3a7ab4', .6)
    # ---- the stem: a tall red wooden post
    ys = np.array([-.60, -.46, -.28, 0, .10, .16, .5, 1.0, 1.5, 1.72, 1.92, 1.925, 2.02, 2.025, 2.16] if hi else [-.6, -.3, 0, .15, 1.0, 1.7, 2.16]); q0 = lambda y: np.clip((y + .5) / 2.2, 0, None); zz = np.where(ys < 1.7, 4.15 + 1.57 * q0(np.minimum(ys, 1.7)) ** .55, 5.72 + (ys - 1.7) * .36); zz[0] = 3.96; pth = np.stack([0 * ys, ys, zz], -1); T = unit(np.gradient(pth, axis=0)); Nf = np.stack([0 * ys, -T[:, 2], T[:, 1]], -1); w = np.interp(ys, [-.6, 0, 1.7, 2.16], [.13, .16, .185, .175])
    def stemc(V): y = V[:, 1]; n = fbm(V, 4, 3, 1); C = mix(srgb(RED), srgb('#8d2016'), np.clip(.3 + n, 0, 1)[:, None]); C = mix(C, srgb('#7c5a44'), (.5 * smooth(.3, .6, fbm(V, 7, 2, 4)))[:, None]); k = np.repeat(np.arange(len(ys)), 8 if hi else 1)[:len(V)] if len(V) >= len(ys) * 8 else np.zeros(len(V)); C[:len(k)] = np.where(((k == 11) | (k == 12))[:, None], srgb(YEL), C[:len(k)]); C = np.where((y < .13)[:, None], mix(srgb('#6b3024'), srgb('#4d5a22'), np.clip(smooth(-.5, .05, y) + n, 0, 1)[:, None]), C); return C
    A(sweep(pth + Nf * .055, np.stack([rect(a, .27, .022 if hi else 0) for a in w]), (1, 0, 0), Nf, hard=not hi), stemc, .5)
    if hi:
        A(beam((-.62, 1.79, 5.18), (.62, 1.79, 5.18), .13, .13, b=.018), RED, .5); A(beam((0, 1.0, 5.18), (0, 2.02, 5.18), .15, .15, (0, 0, 1), .018), RED, .5)                                           # the beam for the anchor line
        for x in (-.52, .52): A(beam((x, 1.84, 5.18), (x, 1.98, 5.18), .07, .07, (0, 0, 1), .01), RED, .5)
        A(torus((0, 1.27, 5.835), (1, 0, 0), .055, .013, 10, 5), '#6d6a66', .4); A(pipe([(0, 1.27, 5.835), (.03, 1.40, 5.83), (.13, 1.62, 5.70), (.17, 1.78, 5.50), (.16, 1.88, 5.22), (.05, 1.89, 5.10), (.02, 1.80, 5.08)], .016, 5), '#cbb68a', .9)      # the anchor ring and its line
    # ---- the keel, skeg, rudder, propeller
    uk = np.linspace(.095, 1, 16 if hi else 6); tk = hullP(uk, [0.])[:, 0]; kb = pchip([-5.4, -4.3, -2, 0, 2.4, 3.3, 3.9, 4.3], [-.92, -.91, -.90, -.885, -.87, -.82, -.73, -.58]); bot = kb(tk[:, 2]); topk = tk[:, 1] + .05; c = (bot + topk) / 2; h = topk - bot; undc = lambda V: mix(mix(srgb('#6f3125'), srgb('#4a3324'), np.clip(.5 + fbm(V, 2, 3, 1), 0, 1)[:, None]), srgb('#4c5628'), (.6 * smooth(0, .4, fbm(V, 2.6, 3, 9)))[:, None])
    A(sweep(np.stack([0 * c, c, tk[:, 2]], -1), np.stack([rect(.125, a, .012 if hi else 0) for a in h]), (1, 0, 0), (0, 1, 0), hard=not hi), undc, .65); A(beam((0, -.885, -4.2), (0, -.885, -5.36), .10, .065, b=.01 if hi else 0), undc, .65)
    ry = np.linspace(-.845, -.17, 5 if hi else 2); a = lambda y: -4.80; b_ = lambda y: np.interp(y, [-.85, -.6, -.17], [-5.30, -5.36, -5.24]); prof = np.array([(0, .012), (.12, .030), (.4, .030), (.75, .017), (1, .005)]) if hi else np.array([(0, .02), (1, .01)]); Q = [[(x, y, a(y) + (b_(y) - a(y)) * s_) for s_, x in np.r_[prof, prof[::-1] * [1, -1]]] for y in ry]
    V, F = out(*loft([np.array(r) for r in Q])); A((V, F), undc, .6); A(lathe([(.0, -.95), (.032, -.95), (.032, -.08), (0, -.08)] if hi else [(.03, -.9), (.03, -.08)], 7 if hi else 4, (0, 0, -4.90)), '#8b8478', .4)
    if hi:
        for y in (-.72, -.40): A(box((0, y, -4.99), (.085, .05, .30)), '#7d776c', .45)
        A(lathe([(0, 0), (.062, 0), (.058, .30), (.040, .34), (0, .34)], 9, (0, -.56, -4.02), (0, 0, -1)), undc, .6); A(lathe([(.0, 0), (.052, 0), (.060, .05), (.058, .16), (.040, .22), (.018, .29), (0, .30)], 10, (0, -.56, -4.36), (0, 0, -1)), '#b88a3e', .3)
    r_, tw = np.linspace(.045, .285, 6 if hi else 2), np.radians(np.linspace(58, 24, 6 if hi else 2)); ch = np.interp(r_, [.045, .12, .2, .25, .285], [.055, .085, .098, .080, .030])
    for i in range(3):
        cs = np.linspace(-1, 1, 5 if hi else 2); P = np.array([[(x, r, -4.46 + .012) for x in cs] for r in r_]); P = np.stack([np.stack([c_ * cs * np.cos(t), np.full(len(cs), r), -4.46 - c_ * cs * np.sin(t) + .016 * (1 - cs ** 2)], -1) for r, c_, t in zip(r_, ch, tw)]); V, F = sheet(P, .012, True); A((V @ rot((0, 0, 1), 120 * i + 15).T + [0, -.56, 0], F), lambda V: mix(srgb('#c79a4a'), srgb('#6f7a4a'), np.clip(.35 + 1.2 * fbm(V, 6, 3, 2), 0, 1)[:, None]), .32)
    # ---- the boat's eyes: raised wood, red and gold rim, white eye, black pupil
    ec, en = on_hull(4.62, .93); fwd = unit(np.array([0, 1, 0]) * .16 + np.cross((0, 1, 0), en) * -1); fwd = fwd if fwd[2] > 0 else -fwd; eu = unit(np.cross(en, fwd)); eu = eu if eu[1] > 0 else -eu
    def eye(s, o, n=20 if hi else 10): a = np.arange(n) / n * 2 * np.pi; x, y = np.cos(a), np.sin(a); x = np.where(x < 0, x * 1.25, x); y = y * np.where(np.cos(a) < 0, (1 - (np.cos(a) ** 2) * .62), 1); y = y + .10 * x * x * (x < 0); return proj(np.stack([x * .27 * s + .03, y * .165 * s], -1), o)
    def proj(p, o):
        r = []
        for a, b in p:
            P = ec + fwd * a + eu * b; h = HB.ray_cast(Vector(P + en * .6), Vector(-en)); r.append(np.array(h[0]) + en * o if h[0] is not None else P + en * o)
        return np.array(r)
    lay = [(1.24, -.004, YEL), (1.20, .020, YEL), (1.13, .022, YEL), (1.125, .022, '#101114'), (.96, .024, '#101114'), (.95, .024, '#f3efe4'), (.5, .028, '#f3efe4'), (0, .030, '#f3efe4')] if hi else [(1.22, .012, YEL), (1.12, .014, '#101114'), (.95, .016, '#f3efe4'), (0, .018, '#f3efe4')]
    def disc(lay, f): R = [f(s, o) for s, o, _ in lay[:-1]] + [f(1e-4, lay[-1][1])[:1]]; n = len(R[0]); V = np.concatenate(R); F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(R) - 2) for j in range(n)] + [((len(R) - 2) * n + j, (len(R) - 2) * n + (j + 1) % n, len(V) - 1) for j in range(n)]; C = np.concatenate([np.tile(srgb(c), (len(r), 1)) for r, (_, _, c) in zip(R, lay)]); w = sum(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) for f in F); return V, F if np.dot(w, en) > 0 else flip(F), C
    V, F, C = disc(lay, eye); A((V, F), lambda U, C=C: C, .4, mir=True); pc = lambda x0, y0, r, n: lambda s, o: proj(np.stack([x0 + r * s * np.cos(np.arange(n) / n * 2 * np.pi), y0 + r * s * np.sin(np.arange(n) / n * 2 * np.pi)], -1), o)
    V, F, C = disc([(1., .020, '#0b0c0e'), (.93, .040, '#0b0c0e'), (0, .046, '#0b0c0e')], pc(.035, .002, .128, 18 if hi else 8)); A((V, F), lambda U, C=C: C, .15, mir=True)
    if hi: V, F, C = disc([(1., .040, '#ffffff'), (0, .050, '#ffffff')], pc(.080, .050, .030, 7)); A((V, F), lambda U, C=C: C, .2, mir=True)
    # ---- the registration number at the bow
    if hi:
        for sg in (1, -1):
            V, F = text('KH 2412', .27, 1, .022); o = []
            for x, y in V[:, :2]: z = 2.72 - sg * x; p, n = on_hull(z, .60 + .075 * (z - 2.72) + y); o.append((p + n * .012) * [sg, 1, 1])
            A((np.array(o), F), '#eef0ee', .5, k=.05)
    cabin(K, q, zt); return K

def roof_y(x): return 2.50 + .085 * (1 - (np.asarray(x, float) / 1.58) ** 2)
def cabin(K, q, zt):
    """Everything on deck: wheelhouse, roof, posts, tank racks, string lights, rails, dive platform, ladder"""
    hi = q == 0; A = K.add; rng = np.random.default_rng(9); BL, BL2, WH = '#3f8fcb', '#2b6ca8', '#e8e3d3'
    # ---- the wheelhouse: z .72 to 2.62, upright planks, blue below and white above, windows on three sides
    X0, X1, ZA, ZF0, ZF1, YM, YT = 1.12, 1.08, .72, 2.66, 2.52, 1.42, 2.46; xm = X0 + (X1 - X0) * (YM - YD) / (YT - YD); zf = lambda y: ZF0 + (ZF1 - ZF0) * (y - YF) / (YT - YF); r3 = (0, .25, 1) if hi else (0, 1)
    nb = 9 if hi else 1; boards(K, (X0, YD, ZF0), (X0, YD, ZA), (xm, YM, zf(YM)), (xm, YM, ZA), nb, r3, BL, .5, seed=1, mir=True); boards(K, (xm, YM, zf(YM)), (xm, YM, ZA), (X1, YT, ZF1), (X1, YT, ZA), nb, (0, .75, 1) if hi else (0, 1), WH, .5, seed=2, mir=True)
    boards(K, (-X0, YF, ZF0), (X0, YF, ZF0), (-xm, YM, zf(YM)), (xm, YM, zf(YM)), nb, r3, BL, .5, seed=3); boards(K, (-xm, YM, zf(YM)), (xm, YM, zf(YM)), (-X1, YT, ZF1), (X1, YT, ZF1), nb, (0, .75, 1) if hi else (0, 1), WH, .5, seed=4)
    boards(K, (X0, YD, ZA), (-X0, YD, ZA), (xm, YM, ZA), (-xm, YM, ZA), nb, r3, BL, .5, seed=5); boards(K, (xm, YM, ZA), (-xm, YM, ZA), (X1, YT, ZA), (-X1, YT, ZA), nb, (0, .75, 1) if hi else (0, 1), WH, .5, seed=6)
    fu = unit([0, YT - YM, ZF1 - zf(YM)])
    for x in (-.70, 0, .70): window(K, (x, 1.86, zf(1.86)), (1, 0, 0), fu, .54, .56, q=q)
    sx = unit([X1 - xm, YT - YM, 0])
    for z, w in ((2.08, .62), (1.24, .66)):
        for sg in (1, -1): window(K, (sg * (xm + (X1 - xm) * (1.86 - YM) / (YT - YM)), 1.86, z), (0, 0, -sg), sx * [sg, 1, 1], w, .56, 1 if hi else 0, q=q)
    if hi:
        for p0, p1 in (((xm + .012, YM, zf(YM) + .03), (xm + .012, YM, ZA - .03)),): A(beam(p0, p1, .045, .07), RED, .5, mir=True); A(beam(np.array(p0) + [.004, .062, 0], np.array(p1) + [.004, .062, 0], .03, .03), YEL, .5, mir=True)
        A(beam((-xm - .03, YM, zf(YM) + .012), (xm + .03, YM, zf(YM) + .012), .045, .07), RED, .5); A(beam((-xm - .03, YM + .062, zf(YM) + .014), (xm + .03, YM + .062, zf(YM) + .014), .03, .03), YEL, .5)
        for z0, z1 in ((ZF0, ZF1), (ZA, ZA)): A(beam((X0, YD, z0), (X1, YT, z1), .075, .075, (0, 0, 1), .012), CREAM, .5, mir=True)
        A(box((0, 1.36, ZA - .02), (.72, 1.84, .05), .01), '#7a4a28', .5); A(box((0, 1.36, ZA - .035), (.60, 1.0, .05), .008), '#8d5a33', .5); window(K, (0, 1.92, ZA - .05), (-1, 0, 0), (0, 1, 0), .40, .44, sill=False); A(lathe([(.0, 0), (.022, .01), (.022, .03), (0, .035)], 6, (.27, 1.35, ZA - .06), (0, 0, -1)), '#c9a24a', .25)
    window(K, (-.76, 1.86, ZA), (-1, 0, 0), (0, 1, 0), .42, .52, q=q)
    # ---- the roof: slightly curved, faded painted boards on top, cream planks with cross beams below, a blue fascia with a gold line
    Z0, Z1, XR = -4.55, 3.10, 1.58; zs, xs = np.linspace(Z0, Z1, 10 if hi else 2), np.linspace(-XR, XR, 9 if hi else 5); A(grid([[(x, float(roof_y(x)) + .05, z) for x in xs] for z in zs]), lambda V: mix(srgb('#8fa9ad'), srgb('#b9b39b'), np.clip(.5 + 1.2 * fbm(V, .9, 4, 2), 0, 1)[:, None]), .75)
    if hi:
        for i in range(12):
            x0, x1 = -XR + 2 * XR * i / 12 + .006, -XR + 2 * XR * (i + 1) / 12 - .006; col = srgb('#d9cda8') * (1 + .10 * rng.uniform(-1, 1)); A(grid([[(x, float(roof_y(x)) - .02, z) for x in (x0, x1)] for z in np.linspace(Z0, Z1, 8)], True), lambda V, col=col: col * (1 + .15 * fbm(V, 1.5, 3, 2))[:, None], .7)
        A(grid([[(x, float(roof_y(x)) - .012, z) for x in np.linspace(-XR, XR, 7)] for z in (Z0, Z1)], True), srgb('#4a3d2a'), .9)
        for z in np.r_[np.linspace(-4.25, .5, 6), 2.85]: A(sweep([(x, float(roof_y(x)) - .06, z) for x in np.linspace(-1.5, 1.5, 6)], rect(.055, .08), (0, 0, 1), (0, 1, 0), skip=(2,), cap=False), '#c9b78c', .7)
    else: A(grid([[(x, float(roof_y(x)) - .02, z) for x in xs] for z in zs], True), '#c9bd9a', .7)
    cz = np.linspace(Z0 - .02, Z1 + .02, 7) if hi else (Z0, Z1); A(sweep([(XR + .012, 2.485, z) for z in cz], rect(.032, .19), (1, 0, 0), (0, 1, 0)), BL2, .5, mir=True); fx = np.linspace(-XR - .02, XR + .02, 9 if hi else 3)
    for z in (Z0, Z1): A(sweep([(x, float(roof_y(np.clip(x, -XR, XR))) - .015, z) for x in fx], rect(.032, .19), (0, 0, 1), (0, 1, 0)), BL2, .5)
    if hi:
        A(sweep([(XR + .034, 2.44, z) for z in cz[[0, 2, 4, 6]]], rect(.014, .030), (1, 0, 0), (0, 1, 0)), YEL, .5, mir=True); A(sweep([(XR + .034, 2.545, z) for z in cz[[0, 2, 4, 6]]], rect(.014, .036), (1, 0, 0), (0, 1, 0)), CREAM, .5, mir=True)
        for z, d in ((Z0, -1), (Z1, 1)): A(sweep([(x, float(roof_y(np.clip(x, -XR, XR))) - .06, z + d * .022) for x in fx], rect(.014, .030), (0, 0, 1), (0, 1, 0)), YEL, .5)
    # ---- awning posts and long beams
    PZ = (.52, -.70, -1.90, -3.10, -4.30); XP = 1.40
    for z in PZ if hi else PZ[1::3] + (PZ[4],):
        A(beam((XP, YD, z), (XP, 2.42, z), .085, .085, (0, 0, 1), .012 if hi else 0, (.5, 1.0) if hi else ()), CREAM, .5, mir=True)
        if hi:
            for d in (-1, 1):
                if (z == PZ[0] and d > 0): continue
                pr = [(0, 0), (.34, 0), (.30, -.045), (.17, -.08), (.09, -.16), (.05, -.30), (0, -.34)]; A(sweep([(XP - .016, 2.36, z + d * .04), (XP + .016, 2.36, z + d * .04)], pr, (0, 0, d), (0, 1, 0)), BL, .5, mir=True)
    if hi: A(sweep([(XP, 2.40, z) for z in np.linspace(-4.52, .7, 5)], rect(.07, .085), (1, 0, 0), (0, 1, 0)), BL2, .5, mir=True)
    for y, r in ((1.16, .024), (1.42, .018)) if hi else ((1.3, .03),): A(pipe([(XP + .045, y, -4.30), (XP + .045, y, .60)], r, 6 if hi else 3, True), '#dfe3e2', .35, mir=True)                                   # side rail
    # ---- canvas rolled up under the fascia
    if hi:
        zt_ = np.linspace(-4.15, .50, 15); rr = .058 + .010 * np.sin(np.arange(15) * 1.7) - .016 * (np.arange(15) % 4 == 2); A(pipe(np.stack([0 * zt_ + 1.475, 2.325 + .008 * np.sin(np.arange(15) * 2.3), zt_], -1), rr, 7, True), lambda V: mix(srgb('#1d63b8'), srgb('#5d97d6'), np.clip(.4 + 1.3 * fbm(V, 5, 3, 1), 0, 1)[:, None]), .6, .15, mir=True)
    # ---- string lights
    for sg in (1, -1):
        hk = np.array([(sg * 1.53, 2.24, z) for z in (.70, -.50, -1.75, -3.025, -4.28)]); path = [hk[0]]
        for a, b, bl in zip(hk[:-1], hk[1:], [B for B in BULBS if B[0] * sg > 0]):
            m = np.array(bl) + [0, .075, 0]
            for t in ((.35, 1) if hi else (1,)): path.append(a * (1 - t) + m * t - [0, .035 * math.sin(math.pi * t), 0])
            for t in ((.65, 1) if hi else (1,)): path.append(m * (1 - t) + b * t - [0, .035 * math.sin(math.pi * t), 0])
        A(pipe(path, .0065 if hi else .011, 3), '#15161a', .6)
    for B in BULBS: A(lathe([(0, -.062), (.026, -.054), (.044, -.026), (.047, .0), (.036, .028), (.020, .046)] if hi else [(0, -.06), (.05, -.005), (.0, .05)], 9 if hi else 4, B), '#ffdf9e', .15, .3, w=1., k=0); hi and A(lathe([(.021, .042), (.024, .046), (.022, .082), (0, .088)], 6, B), '#1a1b1e', .5)
    # ---- tank racks on both sides, benches in front of them
    zk = np.linspace(-3.95, -1.05, 9); TK = ['#e8b91e', '#dfe2e2', '#e8b91e', '#c9ced1', '#2f86c8', '#e8b91e', '#dfe2e2', '#d7552a', '#e8b91e']
    for sg in (1, -1):
        A(beam((sg * 1.22, .60, -4.12), (sg * 1.22, .60, -.88), .27, .045, b=.008 if hi else 0), WOOD, .7)
        if hi:
            for x in (1.095, 1.345): A(beam((sg * x, 1.06, -4.12), (sg * x, 1.06, -.88), .03, .07), WOOD, .7)
            for z in (-4.10, -2.5, -.90): A(beam((sg * 1.095, YD, z), (sg * 1.095, 1.10, z), .05, .05, (0, 0, 1)), WOOD, .7)
        for i, z in enumerate(zk if hi else zk[::2]):
            c = TK[(i + (4 if sg < 0 else 0)) % 9]; y0 = .625 + .008 * rng.uniform(-1, 1); x = sg * 1.22; a = rng.uniform(0, 50); prof = [(.091, .0), (.091, .05), (.0895, .05), (.0895, .48), (.070, .548), (.022, .585)] if hi else [(.09, 0), (.09, .5), (0, .62)]; g = lathe(prof, 8 if hi else 5, (x, y0, z)); cc = lambda V, c=c, y0=y0: np.where((V[:, 1] < y0 + .0495)[:, None], srgb('#17181b'), srgb(c) * (1 + .15 * fbm(V, 7, 2, 1))[:, None]); A(g, cc if hi else c, .35)
            if hi: A(lathe([(.017, .57), (.017, .648), (0, .652)], 6, (x, y0, z)), '#c3c8ca', .25); A(box((x, y0 + .625, z), (.105, .026, .030), 0, rot((0, 1, 0), a)), '#b4babd', .25); A(beam((x + .06 * math.cos(a), y0 + .625, z + .06 * math.sin(a)), (x + .088 * math.cos(a), y0 + .625, z + .088 * math.sin(a)), .03, .03), '#16171a', .6)
        boards(K, (sg * .70, .87, -.95) if sg > 0 else (sg * 1.04, .87, -.95), (sg * 1.04, .87, -.95) if sg > 0 else (sg * .70, .87, -.95), (sg * .70, .87, -4.05) if sg > 0 else (sg * 1.04, .87, -4.05), (sg * 1.04, .87, -4.05) if sg > 0 else (sg * .70, .87, -4.05), 3 if hi else 1, (0, .5, 1) if hi else (0, 1), '#b98a55', .6, gap=.014, seed=7, fl=False)
        if hi: A(beam((sg * .70, .845, -.95), (sg * .70, .845, -4.05), .03, .05), WOOD, .7); [A(beam((sg * .74, YD, z), (sg * .74, .84, z), .05, .05, (0, 0, 1), cap=False), WOOD, .7) for z in (-1.0, -2.5, -4.0)]
    A(box((0, .62, -2.5), (.80, .40, 1.5), .02 if hi else 0), '#4c93c9', .55)
    if hi: A(box((0, .835, -2.5), (.86, .035, 1.56), .01), '#c79a63', .6)
    # ---- orange life jackets stowed under the ceiling
    if hi:
        for i, z in enumerate(np.linspace(-3.9, .1, 8)): A(box((0 + .05 * (-1) ** i, 2.36, z), (.62, .10, .40), .035, rot((0, 1, 0), 6 * (-1) ** i)), '#e2601c', .8, k=.2)
        for x in (-.36, .36): A(pipe([(x, 2.29, z) for z in np.linspace(-4.2, .4, 3)], .012, 4, True), '#d8d2c0', .8)
    # ---- the roof top: rails, life ring, water tank, name board, flagpole, blue spotlight
    yr = 2.55; rl = '#e6e8e4'; ps = [(1.50, z) for z in np.linspace(-4.42, 1.5, 6 if hi else 3)]
    for x, z in ps: A(pipe([(x, yr - .02, z), (x, yr + .67, z)], .019, 6 if hi else 3, True), rl, .4, mir=True)
    for y in (.36, .66) if hi else (.66,): A(pipe([(1.50, yr + y, 1.5), (1.50, yr + y, -4.42), (0, yr + y, -4.42)] if not hi else [(1.50, yr + y, 1.5), (1.50, yr + y, -1.5), (1.50, yr + y, -4.32), (1.47, yr + y, -4.39), (1.40, yr + y, -4.42), (0, yr + y, -4.42)], .019, 6 if hi else 3), rl, .4, mir=True)
    if hi: [A(pipe([(x, yr, -4.42), (x, yr + .66, -4.42)], .017, 5), rl, .4) for x in (-.75, 0, .75)]
    an = np.sort(np.r_[np.arange(16) * 22.5, [a + d for a in (0, 90, 180, 270) for d in (20, -20)]]) if hi else None
    for x, z in ((1.565, -.95), (-1.565, -2.75)):
        V, F = torus((x, yr + .40, z), (1, 0, 0), .27, .062, m=6 if hi else 4, n=10, ang=np.sort(np.r_[[a + d for a in (45, 135, 225, 315) for d in (-19, -18, 18, 19)], [0, 90, 180, 270]]) if hi else None); th = np.degrees(np.arctan2(V[:, 1] - yr - .40, V[:, 2] - z)) % 90; A((V, F), lambda U, th=th: np.where((np.abs(th - 45) < 18.5)[:, None], srgb('#f2efe6'), srgb('#e4571b')), .5)
    A(lathe([(0, 0), (.27, 0), (.29, .05), (.29, .28), (.30, .30), (.29, .32), (.29, .60), (.27, .70), (.25, .73), (.10, .75), (0, .75)] if hi else [(0, 0), (.29, 0), (.29, .72), (0, .74)], 14 if hi else 6, (-.80, yr + .03, -.55)), '#2467bd', .35)
    A(box((.55, yr + .16, -3.2), (1.0, .26, .6), .05 if hi else 0), '#3f7a56', .8, k=.25)                                                                              # a pile of gear under a green tarpaulin
    A(box((0, 2.84, 3.05), (2.36, .46, .05), .01 if hi else 0, rot((1, 0, 0), 6)), '#1b4f94', .5); R = rot((1, 0, 0), 6)
    if hi:
        for p, s_ in (((0, .225, .03), (2.36, .035, .02)), ((0, -.225, .03), (2.36, .035, .02)), ((1.165, 0, .03), (.035, .46, .02)), ((-1.165, 0, .03), (.035, .46, .02))): A(box(np.array([0, 2.84, 3.05]) + R @ np.array(p), s_, 0, R), YEL, .5)
        write(K, 'XANH THẲM', .33, np.array([0, 2.825, 3.05]) + R @ np.array([0, 0, .025]), R @ [1, 0, 0], R @ [0, 1, 0], '#fbf6e6'); write(K, 'XANH THẲM', .17, (-.50, .80, zt(.80) - .004), (-1, 0, 0), (0, 1, -.25), '#f3ecd4'); write(K, 'NHA TRANG', .12, (-.50, .60, zt(.60) - .004), (-1, 0, 0), (0, 1, -.25), '#f3ecd4')
        for x in (-.9, .9): A(beam((x, 2.56, 3.0), (x, 2.80, 3.02), .05, .05, (0, 0, 1)), WOOD, .7)
    mz = 1.85; A(lathe([(.045, 0), (.034, 1.95), (.034, 1.95), (.036, 2.0), (0, 2.06)] if hi else [(.05, 0), (.04, 2.05)], 8 if hi else 4, (0, yr + .02, mz)), '#e9e7de', .45); hi and A(lathe([(.0445, 0), (.043, .20)], 8, (0, yr + .98, mz)), RED, .45)
    fl, fh = .82, .54; ny, nx = (6, 11) if hi else (2, 4); uu, vv = np.linspace(0, 1, nx), np.linspace(0, 1, ny); wv = lambda u, v: (.055 * u + .03) * np.sin(u * 7.2 + v * .9) * np.minimum(1, u * 3)
    def flagp(u, v): return np.stack([wv(u, v), yr + 1.93 - fh + fh * v - .05 * u * u, mz - .045 - fl * u * .95], -1)
    P = flagp(*np.meshgrid(uu, vv, indexing='ij')); V, F = sheet(P, .006 if hi else .03, True); uf = np.tile(np.repeat(uu, ny), 2); A((V, F), '#d3221c', .75, .45, z=uf, k=.05)
    if hi:                                                                                                              # a five-pointed gold star, on both sides
        for sd in (1, -1):
            a = np.pi / 2 + np.arange(10) * np.pi / 5; r = np.where(np.arange(10) % 2 == 0, .155, .0592); su, sv = .5 + r * np.cos(a) / fl, .5 + r * np.sin(a) / fh; pu, pv = np.r_[su, .5], np.r_[sv, .5]; pt = flagp(pu, pv); e = .004; nn = unit(np.cross(flagp(pu + e, pv) - flagp(pu - e, pv), flagp(pu, pv + e) - flagp(pu, pv - e))) * sd; V = pt + nn * .009; F = [(i, (i + 1) % 10, 10) for i in range(10)]; F = F if np.dot(np.cross(V[1] - V[0], V[10] - V[0]), nn[0]) > 0 else flip(F); A((V, F), '#f7cf1d', .75, .45, z=pu, k=.03)
        A(beam((-.46, yr + .80, mz), (.46, yr + .80, mz), .04, .04), '#d9d6cb', .5)
        for x in (-.42, .42): ax = unit((0, -.30, 1)); A(lathe([(0, -.17), (.045, -.165), (.085, -.10), (.105, 0), (.112, 0), (.112, .02), (.098, .02)], 10, np.array([x, yr + .93, mz + .10]), ax), '#2f7a58', .4); A(lathe([(.099, .012), (0, .022)], 10, np.array([x, yr + .93, mz + .10]), ax), '#e8efe9', .12)
        A(pipe([(.9, yr, .9), (.9, yr + .9, .9), (.9, yr + 2.3, .86)], .008, 4), '#d8d8d4', .4)
    # ---- the bow: a blue plastic drum, the anchor, a coil of rope, the hatch
    if hi:
        A(box((-.05, YF + .10, 3.55), (.72, .20, .62), .02), '#4f97cd', .55); A(box((-.05, YF + .215, 3.55), (.80, .04, .70), .012), WOOD, .6)
        for r, y in ((.22, .03), (.19, .08), (.21, .13)): A(torus((-.62, YF + y, 3.45), (.05 * r, 1, .08), r, .032, 12, 5), '#c9b48a', .9)
        an = np.array([.10, YF + .13, 4.35]); A(pipe([an + [-.42, 0, 0], an + [.42, .02, 0]], .028, 6, True), '#5c5a57', .5); A(pipe([an + [.30, .02, -.34], an + [.40, .03, -.20], an + [.44, .02, 0], an + [.40, .03, .20], an + [.30, .02, .34]], .030, 6, True), '#5c5a57', .5); A(pipe([an + [-.33, 0, -.28], an + [-.33, 0, .28]], .022, 5, True), '#5c5a57', .5)
        for z in (3.1, 4.0, 4.75): u = u_at(z, 1.3); p = skin(u, float(HF['ys'](u)), .05); A(pipe([p, p + [0, .43, 0]], .018, 5, True), rl, .4, mir=True)                                                                  # bow rail
        A(pipe([skin(u, float(HF['ys'](u)), .05) + [0, .42, 0] for u in (u_at(z, 1.3) for z in (3.1, 3.6, 4.0, 4.4, 4.75))], .018, 5, True), rl, .4, mir=True)
    # ---- tyres hung along the sides as fenders
    for i, z in enumerate((3.55, 1.85, -.1, -2.2, -4.35)):
        p, n = on_hull(z, .46 if i else .62); n = unit(n * [1, .35, 1]); tl = .5
        A(torus(p + n * .085, n, .235, .085, 13 if hi else 7, 6 if hi else 4, .95), lambda V: srgb('#1b1c1e') * (1 + .5 * fbm(V, 5, 3, 1))[:, None], .8, mir=True); u = u_at(z, .9); g = skin(u, float(HF['ys'](u)), -.06) + [0, .03, 0]
        if hi: A(pipe([p + n * .10 + [0, .20, 0], (p + n * .1 + g) / 2 + [.02, .05, 0], g], .012, 4), '#b9a57c', .9, mir=True)
    # ---- the dive platform behind the stern, its struts, the ladder
    P0, P1 = -5.40, -6.12
    for i in range(6 if hi else 1): w = (P0 - P1) / (6 if hi else 1); A(box((0, .285, P0 - w * (i + .5)), (2.30, .032, w - (.016 if hi else 0)), .006 if hi else 0), '#a9855a', .75, k=.18)
    if hi:
        for x in (-1.05, 0, .38, 1.05): A(beam((x, .235, P0 + .02), (x, .235, P1 + .02), .06, .07), WOOD, .75)
        for x in (-1.05, 1.05): A(pipe([(x, .21, P1 + .10), (x, .02, zt(.02) - .005)], .020, 6), STEEL, .3)
        A(beam((-1.17, .262, P1 - .015), (1.17, .262, P1 - .015), .03, .10), RED, .5)
    lx, lz = LADDER[0], LADDER[2]
    for s in (-1, 1):
        x = lx + s * .21; A(pipe([(x, .32, -5.72), (x, .78, -5.74), (x, 1.00, -5.80), (x, 1.07, -5.92), (x, 1.00, -6.06), (x, .74, -6.135), (x, .30, -6.17), (x, -.2, -6.225), (x, -1.28, -6.40)] if hi else [(x, .3, -5.72), (x, 1.05, -5.9), (x, .3, -6.17), (x, -1.28, -6.4)], .021, 7 if hi else 3, True), lambda V: mix(srgb(STEEL), srgb('#5e6a3a'), (.75 * smooth(.12, -.25, V[:, 1] + .2 * fbm(V, 6, 2, 1)))[:, None]), .28)
    for y in (.02, -.27, -.56, -.85, -1.14) if hi else (-.27, -.8): z = np.interp(y, [-1.28, -.2, .30], [-6.40, -6.225, -6.17]); A(box((lx, y, z), (.42, .030, .085), 0), lambda V: mix(srgb('#8d9698'), srgb('#59652f'), np.clip(.4 + 1.5 * fbm(V, 6, 2, 1), 0, 1)[:, None]), .4)
    if hi: A(lathe([(.045, 0), (.045, .10), (.045, .10), (.034, .10), (.034, .02), (0, .02)], 8, (-.95, .33, zt(.33) + .02), (0, 0, -1)), '#3b3a38', .5)                                                         # exhaust pipe

# ===================== THE BASKET BOAT =====================
def basket():
    K = Kit(); A = K.add; prof = pchip([0, .45, .68, .84, .935, .985, 1.0], [-.205, -.198, -.160, -.065, .085, .29, .50]); rs = np.array([.10, .30, .48, .63, .75, .845, .912, .955, .980, .992, 1.0])
    def shell(rs, n, off, amp, inner, c1, c2, seed):
        a = np.arange(n) / n * 2 * np.pi; W = np.where((np.arange(n)[None] + np.arange(len(rs))[:, None]) % 2 == 0, 1., -1.); W[-1] *= .3; r = rs[:, None] - off + amp * W * (-1 if inner else 1) * np.minimum(1, rs * 1.5)[:, None]; y = prof(rs)[:, None] + off * .9 - amp * W * (-1 if inner else 1) * (1 - rs[:, None] ** 3); P = np.stack([r * np.cos(a), y * np.ones(n), r * np.sin(a)], -1); V = np.vstack([P.reshape(-1, 3), [[0, float(prof(0)) + off * .9, 0]]]); F = []
        for i in range(len(rs) - 1):
            for j in range(n): q = [i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]; q = q if W[i, j] > 0 else q[1:] + q[:1]; F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        F += [(len(V) - 1, (j + 1) % n, j) for j in range(n)]; f = F[0]; o = np.dot(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]), [0, -1, 0]); k = F[-1]; o2 = np.dot(np.cross(V[k[1]] - V[k[0]], V[k[2]] - V[k[0]]), [0, -1, 0]); h = len(F) - n; F = (F[:h] if (o > 0) != inner else flip(F[:h])) + (F[h:] if (o2 > 0) != inner else flip(F[h:]))
        w = np.r_[W.ravel(), 0]; nz, nf = fbm(V, 1.6, 3, seed), fbm(V, 6, 3, seed + 1); return (V, F), mix(srgb(c1), srgb(c2), np.clip(.48 + .34 * w + .5 * nz + .3 * nf, 0, 1)[:, None])
    g, C = shell(rs, 60, 0, .0075, False, '#33241a', '#92693a', 1); y = g[0][:, 1]; C = mix(C, srgb('#4c5727'), (.75 * smooth(.08, -.06, y + .10 * fbm(g[0], 3, 3, 4)))[:, None]); A(g, C, .55); g, C = shell(rs[[0, 1, 2, 3, 4, 5, 6, 8, 10]], 48, .030, .0065, True, '#6f4e2c', '#cda163', 5); A(g, C, .75)
    m = 72; an = np.arange(m) / m * 360; b = (np.arange(m) % 3 == 0); V, F = torus((0, .485, 0), (0, 1, 0), .987, .034, m, 6, 1.15, an); rr = np.repeat(np.where(b, 1.18, .97), 6); cc = np.array([.987 * np.cos(np.radians(an))]).T; ctr = np.repeat(np.stack([V.reshape(m, 6, 3).mean(1)[:, k] for k in range(3)], -1), 6, 0); V = ctr + (V - ctr) * rr[:, None] + [0, .012, 0]; A((V, F), lambda U: np.where(np.repeat(b, 6)[:, None], srgb('#5b3f22'), srgb('#c39a5e') * (1 + .35 * fbm(U, 9, 2, 3))[:, None]), .7)
    for r in (.60,):                                                                                                    # ribs across the inside
        for k in range(4): t = math.radians(k * 45 + 11); d = np.array([math.cos(t), 0, math.sin(t)]); s = np.array([-d[2], 0, d[0]]); x = np.linspace(-.92, .92, 8); A(sweep([d * v + [0, float(prof(abs(v) + .025)) + .040, 0] for v in x], rect(.05, .010), s, (0, 1, 0), skip=(0,), cap=False), '#b58a4e', .7)
    A(beam((-.90, .27, -.12), (.90, .27, -.12), .26, .035, b=.008), '#9a744a', .7)                                      # the seat
    p0, p1 = np.array([-.35, .10, .62]), np.array([.62, .56, -.62]); T = unit(p1 - p0); A(pipe([p0, (p0 + p1) / 2, p1], [.019, .019, .017], 6, True), '#b08a58', .6)                       # the paddle laid across
    bl = np.array([(0, .022), (.05, .055), (.18, .078), (.40, .082), (.47, .062), (.50, .03)]); s = unit(np.cross(T, (0, 1, 0))); u = np.cross(s, T); Q = np.array([[p1 + T * (t - .05) + s * w * k for k in (-1, 0, 1)] for t, w in bl]); A(sheet(Q, .018, True), '#2f7fb8', .5)
    return K

# ===================== DIVE FLAG BUOY =====================
def buoy():
    K = Kit(); A = K.add; ORG, WHT = '#ee5a14', '#f2eee2'; e = .9; an = np.sort([k * 45 + d for k in range(8) for d in (e, 22.5, 45 - e)]); prof = [(0, -.200), (.12, -.192), (.24, -.150), (.31, -.07), (.33, .02), (.305, .11), (.23, .185), (.115, .222), (.045, .23)]; V, F = lathe(prof, 0, (0, .055, 0), ang=an); th = np.degrees(np.arctan2(V[:, 2], V[:, 0])); e1 = V[1] - [0, V[1][1], 0]; t0 = math.degrees(math.atan2(e1[2], e1[0]))
    sec_ = np.repeat(np.arange(8), 3); col = [srgb(WHT)] + [srgb(ORG if s % 2 else WHT) for _ in prof[1:] for s in sec_]; C = np.array(col); ny = V[:, 1]; C = mix(C, srgb('#6a7433'), (.5 * smooth(.02, -.10, ny + .1 * fbm(V, 6, 2, 1)))[:, None]); C[0] = srgb('#7a4a22'); A((V, F), C, .4)
    A(lathe([(.05, .20), (.085, .20), (.085, .20), (.085, .245), (.085, .245), (0, .262)], 10, (0, .055, 0)), '#1a1b1e', .6); A(torus((0, .068, 0), (0, 1, 0), .335, .013, 20, 4), '#23262b', .7)
    A(pipe([(0, -.62, 0), (0, .2, 0), (0, 1.42, 0)], .0125, 6, True), '#e9e7dd', .4); A(lathe([(0, -.74), (.035, -.73), (.052, -.68), (.052, -.58), (.03, -.54), (.0, -.53)], 8), '#5c6063', .5); A(torus((0, -.775, 0), (1, 0, 0), .032, .008, 8, 4), '#9aa0a2', .3); A(lathe([(0, 0), (.022, .008), (.022, .03), (0, .045)], 6, (0, 1.41, 0)), '#ee5a14', .4)
    # the dive flag: red, with a white stripe from the top corner at the pole to the outer bottom corner
    fl, fh, y1 = .50, .38, 1.38; us, vs = np.linspace(0, 1, 9), np.linspace(0, 1, 5); G, Fg = grid([[(u, v, 0) for v in vs] for u in us]); nd = unit([fh, fl, 0]); hw = .040; V, F, L = cutm(G * [fl, fh, 0], Fg, np.zeros((len(G), 1)), [((0, fh, 0) + nd * s, nd) for s in (hw, -hw)])
    d = (V - [0, fh, 0]) @ nd; pos = lambda V: np.stack([.075 * np.maximum(V[:, 0] / fl, 0) ** .8 * np.sin(V[:, 0] / fl * 6.4 + V[:, 1] * 3) * .8, y1 - fh + V[:, 1] - .035 * (V[:, 0] / fl) ** 2, -.012 - V[:, 0] * .96], -1); fm = [np.mean(d[list(f)]) for f in F]
    for lab, c in ((0, '#d81e1a'), (1, '#f7f4ea')):
        fs = [f for f, m in zip(F, fm) if (abs(m) < hw) == bool(lab)]; ids = sorted({i for f in fs for i in f}); mp = {j: i for i, j in enumerate(ids)}; W = V[ids]; P = pos(W); h = 1e-3; n = unit(np.cross(pos(W + [h, 0, 0]) - pos(W - [h, 0, 0]), pos(W + [0, h, 0]) - pos(W - [0, h, 0]))); f2 = [tuple(mp[i] for i in f) for f in fs]
        for sd in (1, -1): U = P + n * .0004 * sd; a = U[f2[0][0]], U[f2[0][1]], U[f2[0][2]]; ok = np.dot(np.cross(a[1] - a[0], a[2] - a[0]), n[f2[0][0]] * sd) > 0; A((U, f2 if ok else flip(f2)), c, .7, .45, z=W[:, 0] / fl, k=.03)
    return K

# ===================== CRESTED TERN =====================
def tern():
    """Thalasseus bergii: white body, grey back and wings, black cap, yellow bill, forked tail, narrow pointed wings bent at the wrist. Wingspan 1 m"""
    K = Kit(); A = K.add
    zz = np.array([.205, .190, .165, .135, .105, .065, .01, -.05, -.105, -.155, -.20]); hw = np.array([.004, .013, .020, .0225, .021, .029, .040, .041, .031, .018, .008]); tp = np.array([.004, .016, .024, .025, .021, .028, .036, .034, .026, .017, .009]); bt = np.array([.004, .011, .018, .021, .021, .034, .046, .045, .032, .016, .006]); yc = np.array([.018, .020, .022, .021, .015, .006, 0, 0, .003, .006, .008]); a = np.arange(10) / 10 * 2 * np.pi
    R = [np.stack([w * np.cos(a), y + np.where(np.sin(a) > 0, t, b) * np.sin(a), 0 * a + z], -1) for z, w, t, b, y in zip(zz, hw, tp, bt, yc)][::-1]; V, F = loft(R); V, F = out(V, F); s = np.sin(np.arctan2(V[:, 1] - np.interp(V[:, 2], zz[::-1], yc[::-1]), np.maximum(1e-6, np.hypot(V[:, 0], 0)))); z = V[:, 2]
    C = mix(srgb('#f4f4f1'), srgb('#a9b0b6'), (smooth(.25, .75, s) * smooth(.12, .08, z))[:, None]); C = mix(C, srgb('#121317'), (smooth(.02, .28, s) * smooth(.112, .128, z))[:, None]); A((V, F), C, .6)
    A(loft([np.array([(.0055 * math.cos(t) * k, .017 + dy + .0068 * math.sin(t) * k, z) for t in np.arange(5) / 5 * 2 * np.pi]) for z, k, dy in ((.196, 1.15, 0), (.225, .85, .0005), (.252, .3, -.004))]), '#f0a818', .35)
    for sg in (1, -1): A(lathe([(.0042, 0), (0, .0026)], 6, (sg * .0195, .0275, .163), (sg, .12, .25)), '#050506', .1)
    # wings: sections along the span
    ts = np.array([0, .10, .22, .34, .46, .58, .70, .82, .92, 1.]); xw = .008 + .492 * ts; le = np.interp(ts, [0, .18, .42, .55, .75, 1], [.062, .070, .100, .090, .030, -.095]); te = np.interp(ts, [0, .22, .42, .6, .8, .92, 1], [-.058, -.046, -.014, -.020, -.060, -.090, -.104]); yw = .018 + np.interp(ts, [0, .4, 1], [0, .030, .022]); th = np.interp(ts, [0, .4, 1], [.013, .008, .002]); cf = np.array([0, .28, .68, 1.]); hh = np.array([.3, 1., .55, .12]); cam = np.array([0, .009, .006, 0])
    up = np.array([[(x, y + h * t * .5 + c * (1 - q_), l + (e - l) * c_) for c_, h, c in zip(cf, hh, cam)] for x, l, e, y, t, q_ in zip(xw, le, te, yw, th, ts)]); dn = np.array([[(x, y - h * t * .5 + c * (1 - q_), l + (e - l) * c_) for c_, h, c in zip(cf, hh, cam)] for x, l, e, y, t, q_ in zip(xw, le, te, yw, th, ts)]); tt = np.repeat(ts, 4); ct = np.tile(cf, 10)
    pc = np.clip((tt - .55) / .45, 0, 1); Cu = mix(srgb('#aab1b8'), srgb('#4c5157'), (smooth(.25, .95, pc) * (.35 + .65 * ct))[:, None]); Cu = mix(Cu, srgb('#e9ebec'), (.5 * smooth(.8, 1, ct) * (1 - pc))[:, None]); Cd = mix(srgb('#f1f2f0'), srgb('#4a5057'), (.9 * smooth(.2, .8, pc) * smooth(.55, 1, ct))[:, None])
    ring = np.concatenate([up, dn[:, ::-1]], 1); Cr = np.concatenate([Cu.reshape(10, 4, 3), Cd.reshape(10, 4, 3)[:, ::-1]], 1).reshape(-1, 3); tr = np.repeat(ts, 8)
    for sg in (1, -1): V, F = grid(ring * [sg, 1, 1], wv=True); V, F = out(V, F + [tuple(range(72, 80))[::-1]]); A((V, F), Cr, .6, .25 * tr, z=sg * tr)
    # forked tail
    for sg in (1, -1): P = np.array([[(0, .010, -.165), (sg * .012, .010, -.165)], [(sg * .002, .010, -.215), (sg * .026, .009, -.210)], [(sg * .022, .008, -.262), (sg * .037, .007, -.255)], [(sg * .042, .006, -.318), (sg * .044, .006, -.316)]]); A(sheet(P if sg > 0 else P[:, ::-1], .003, True), '#c3c9cd', .6, .3)
    return K

# ===================== RUN =====================
def look(name, ob, tags):
    B = {'a': [((9.5, 3.2, 9), (0, 1.1, .6), 42), ((13, .9, 0), (0, 1.25, 0), 52), ((-7, 2.6, -11), (0, 1.0, -1), 42), ((2.6, .8, 14), (0, 1.3, 2), 42)], 'bow': [((4.6, 1.3, 8.6), (.3, 1.15, 4.2), 40)], 'stern': [((3.6, 1.6, -9.6), (.2, .9, -5), 42)], 'side': [((6.8, 1.7, -2.6), (0, 1.5, -2.2), 50)], 'top': [((5, 7.5, 5), (0, 1.6, 0), 55)], 'night': [((7.5, 1.0, -7), (0, 1.6, -1), 50), ((9, 1.2, 5), (0, 1.6, -.5), 50)],
         'bottom': [((5, -4.5, 5), (0, -.3, 0), 58), ((3.2, -2.2, -8), (0, -.4, -4.4), 45), ((-4, -3.2, -6.5), (0, -.3, -1), 55), ((1.5, -1.5, 8.2), (0, .1, 3.6), 48)]}
    T = dict(basket=[((2.1, 1.5, 2.2), (0, .1, 0), 42), ((2.4, .45, .4), (0, .15, 0), 42), ((.2, 2.9, .9), (0, .1, 0), 42), ((1.6, -1.6, 1.5), (0, 0, 0), 48)], buoy=[((1.9, 1.0, 2.0), (0, .45, -.1), 48), ((-2.4, .5, .2), (0, .42, -.1), 48), ((1.6, -1.5, 1.6), (0, .15, 0), 52), ((.3, 1.2, -2.6), (0, .45, 0), 48)], tern=[((.6, .5, .8), (0, 0, 0), 42), ((0, 1.3, .001), (0, 0, -.03), 42), ((.5, -.7, .4), (0, 0, 0), 42), ((1.0, .1, .1), (0, 0, 0), 42)])
    if name.startswith('boat'):
        for t in tags:
            if t in B: shot(f'{SHOT}/{name}_{t}.png', [ob], B[t], cols=2 if len(B[t]) > 1 else 1, mode='under' if t == 'bottom' else 'dusk' if t == 'night' else 'day', water=t != 'bottom')
    elif name in T: shot(f'{SHOT}/{name}.png', [ob], T[name], water=False)

if __name__ == '__main__':
    reset(); want = [a for a in ARGS if a in ('boat', 'lod1', 'basket', 'buoy', 'tern')] or ['boat', 'lod1', 'basket', 'buoy', 'tern']; obs = []
    for n in want:
        ob = (boat(0).mesh('boat', .9, 48, 1.1) if n == 'boat' else boat(1).mesh('boat_lod1', .9, 40, 1.1) if n == 'lod1' else basket().mesh('basket', .5, 48) if n == 'basket' else buoy().mesh('buoy', .3, 40) if n == 'buoy' else tern().mesh('tern', .06, 40, .7, wn=False)); obs.append(ob); V = verts(ob); print('BOUNDS', ob.name, V.min(0).round(2), V.max(0).round(2))
        if 'view' in ARGS: look(ob.name, ob, ARGS)
    if 'export' in ARGS:
        export(os.path.join(MODELS, 'surface.glb'), obs); r = lambda p: [round(float(x), 3) for x in p]; json.dump(dict(lamps=[r(b) for b in BULBS], bow=r(BOW), ladder=r(LADDER)), open(os.path.join(MODELS, 'surface.json'), 'w')); print('EXPORTED surface.json')
