"""Green turtle (Chelonia mydas), 1.3 m from the beak to the tips of the rear flippers: turtle.glb + turtle_c.jpg + turtle_n.jpg. Proportions measured from photographs taken straight from above.
This file shapes the mesh and lays out the UVs; turtle_skin.py paints the skin. Run: Blender ... turtle.py -- [final]  (without "final" it only exports to the draft folder)
_MAT.z = front flippers (signed), _MAT.w = rear flippers (signed)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animals import *
reset(); rng = np.random.default_rng(5); S = 1.895e-3; px = lambda x, y: (x * S, (490 - y) * S)

# ===== SHELL: the network of scutes (seen from above), the right half and then its mirror =====
def curve(pts, k=1200):
    P = np.array([px(*p) for p in pts]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t /= t[-1]; g = np.linspace(0, 1, k); return by_arc(np.stack([spline(t, P[:, 0])(g), spline(t, P[:, 1])(g)], -1), g)
IN = curve([(0, 284), (32, 286), (70, 305), (112, 338), (142, 368), (158, 398), (167, 450), (163, 503), (152, 555), (133, 604), (104, 645), (72, 676), (38, 699), (0, 707)]); OUT = curve([(0, 267), (46, 269), (101, 300), (140, 342), (166, 400), (182, 450), (187, 500), (180, 550), (160, 600), (128, 650), (90, 692), (50, 722), (16, 742), (0, 733)])
P2, mir = [], []
def add(x, z):
    i = len(P2); P2.append((x, z))
    if abs(x) < 1e-6: mir.append(i)
    else: P2.append((-x, z)); mir.extend((i + 1, i))
    return i
at = lambda C, g: C[int(round(np.clip(g, 0, 1) * (len(C) - 1)))]; near_g = lambda C, x, y: float(((C - np.array(px(x, y))) ** 2).sum(1).argmin()) / (len(C) - 1)
def ladder(C, marks, step):
    """Spreads vertices along curves, with a vertex guaranteed at every key point. Returns {key point: index}, list of vertices"""
    L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); ms = sorted(marks); ids, pos = [], {}
    for a, b in zip(ms, ms[1:] + [None]):
        pos[a] = len(ids)
        if b is None: ids.append(add(*(at(C, a) * [0 if a >= 1 else 1, 1]))); break
        n = max(1, int(math.ceil((b - a) * L / step - .3)))
        for q in range(n): g = a + (b - a) * q / n; p = at(C, g); ids.append(add(0 if g <= 0 else p[0], p[1]))
    return pos, ids
fO = np.r_[0, .052, np.linspace(.052, 1, 12)[1:]]; gM = [0] + [float(((IN - (at(OUT, f) + (np.array([0, .02]) - at(OUT, f)) * .12)) ** 2).sum(1).argmin()) / (len(IN) - 1) for f in fO[1:-1]] + [1.0]
nI = {k: near_g(IN, *p) for k, p in dict(n1=(70, 305), s1=(158, 396), s2=(163, 503), s3=(133, 604), b4=(72, 676)).items()}
for k in nI:   # merge key points that coincide
    q = min(gM, key=lambda g: abs(g - nI[k])); nI[k] = q if abs(q - nI[k]) < .012 else nI[k]
posI, Iv = ladder(IN, sorted(set(gM) | set(nI.values())), .024); posO, Ov = ladder(OUT, list(fO), .03)
seg_ = lambda pos, ids, a, b: ids[pos[a]:pos[b] + 1] if pos[a] <= pos[b] else ids[pos[b]:pos[a] + 1][::-1]
node = {k: add(*px(*p)) for k, p in dict(a1=(28, 333), b1=(49, 393), a2=(34, 432), b2=(57, 495), a3=(28, 529), b3=(45, 584), a4=(24, 629), m1=(0, 328), m2=(0, 429), m3=(0, 525), m4=(0, 624)).items()}
for k, g in nI.items(): node[k] = Iv[posI[g]]
def edge(p, q, step=.024):
    a, b = np.array(P2[p]), np.array(P2[q]); L = np.linalg.norm(b - a); n = max(2, int(round(L / step))); d = (b - a) / L; w = np.array([-d[1], d[0]]); A = rng.normal(0, .0035); B = rng.normal(0, .002); out = [p]
    for i in range(1, n): t = i / n; out.append(add(*(a + (b - a) * t + w * (A * math.sin(math.pi * t) + B * math.sin(3 * math.pi * t)))))
    return out + [q]
Ed = {k: edge(node[k[:2]], node[k[2:]]) for k in 'n1a1 a1m1 a1b1 b1a2 a2m2 b1s1 a2b2 b2a3 a3m3 b2s2 a3b3 b3a4 a4m4 b3s3 a4b4'.split()}; g_ = lambda k: nI[k]; I_ = lambda a, b: seg_(posI, Iv, a, b)
def chain(*ps):
    o = []
    for p in ps: o += p[:-1]
    return o
R_ = lambda k: Ed[k][::-1]; M_ = lambda ids: [mir[i] for i in ids]; scutes = []
def twin(path): return path + [mir[i] for i in path[::-1]][1:-1]                                   # close the outline of the right half with its mirror image
V_ = [twin(chain(I_(0, g_('n1')), Ed['n1a1'], Ed['a1m1']) + [node['m1']]), twin(chain(R_('a1m1'), Ed['a1b1'], Ed['b1a2'], Ed['a2m2']) + [node['m2']]), twin(chain(R_('a2m2'), Ed['a2b2'], Ed['b2a3'], Ed['a3m3']) + [node['m3']]),
      twin(chain(R_('a3m3'), Ed['a3b3'], Ed['b3a4'], Ed['a4m4']) + [node['m4']]), twin(chain(R_('a4m4'), Ed['a4b4'], I_(g_('b4'), 1.0)) + [Iv[-1]])]
for lp, (x, y) in zip(V_, ((0, 316), (0, 412), (0, 508), (0, 608), (0, 686))): scutes.append((lp, px(x, y), 'v'))
C_ = [chain(Ed['n1a1'], Ed['a1b1'], Ed['b1s1'], I_(g_('s1'), g_('n1'))), chain(Ed['b1a2'], Ed['a2b2'], Ed['b2s2'], I_(g_('s2'), g_('s1')), R_('b1s1')), chain(Ed['b2a3'], Ed['a3b3'], Ed['b3s3'], I_(g_('s3'), g_('s2')), R_('b2s2')), chain(Ed['b3a4'], Ed['a4b4'], I_(g_('b4'), g_('s3')), R_('b3s3'))]
for lp, (x, y) in zip(C_, ((92, 380), (98, 474), (92, 567), (76, 642))): c = px(x, y); scutes += [(lp, c, 'c'), (M_(lp), (-c[0], c[1]), 'c')]
seam = [None] + [edge(Iv[posI[gM[k]]], Ov[posO[fO[k]]], .022) for k in range(1, len(fO) - 1)] + [edge(Iv[-1], Ov[-1], .03)]
scutes.append((twin(chain(I_(0, gM[1]), seam[1], seg_(posO, Ov, fO[1], 0.0)) + [Ov[0]]), px(0, 276), 'm'))
for k in range(1, len(fO) - 1):
    lp = chain(I_(gM[k], gM[k + 1]), seam[k + 1], seg_(posO, Ov, fO[k + 1], fO[k]), seam[k][::-1]); c = np.mean([P2[i] for i in lp], 0) * [1, 1]; c = c + (np.array(P2[Ov[posO[fO[k + 1]]]]) - c) * .25; scutes += [(lp, c, 'm'), (M_(lp), c * [-1, 1], 'm')]

ZC = .05; oa = np.arctan2(OUT[:, 1] - ZC, OUT[:, 0]); ok = np.argsort(oa); OR = np.hypot(OUT[:, 0], OUT[:, 1] - ZC)
def rho(x, z): a = np.arctan2(z - ZC, np.abs(x)); return np.hypot(x, z - ZC) / np.interp(a, oa[ok], OR[ok])
DOME = mono([0, .25, .45, .62, .76, .87, .94, 1, 1.05], [1, .975, .905, .785, .625, .42, .275, .165, .1]); RIM = mono([-.5, -.3, 0, .2, .33, .43], [-.012, -.004, 0, .006, .026, .044])
def shell_y(x, z): r = rho(x, z); return RIM(z) + .205 * (DOME(r) - .165) + .006 * np.exp(-(np.asarray(x) / .03) ** 2) * smooth(.05, -.25, z)
nseam = len(P2); X = [np.array(P2)]; rel = [np.full(nseam, -.0026)]; T = []; fid = []; off = nseam; isO = np.zeros(nseam, bool); isO[Ov] = True; isO[M_(Ov)] = True   # fid = which scute each triangle belongs to
for sid, (lp, c, kind) in enumerate(scutes):
    p = np.array([P2[i] for i in lp]); c = np.asarray(c, float); n = len(lp); area = (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum(); rs = {'m': (0, .5), 'v': (0, .78, .52, .24), 'c': (0, .79, .53, .25)}[kind]; prev = np.array(lp); dc = p - c; ln = np.linalg.norm(dc, axis=1); n0 = len(T)
    fl = lambda t: t if area < 0 else [q[::-1] for q in t]
    for m, r in enumerate(rs):
        rr = np.clip(1 - .0052 / ln, .3, .97) if m == 0 else np.full(n, r); q = c + dc * rr.reshape(-1, 1); ids = np.arange(off, off + n); off += n; X.append(q); rel.append(np.full(n, {0: .0004}.get(m, .0014 + .0012 * m)))
        T += fl([t for j in range(n) for t in ((prev[j], prev[(j + 1) % n], ids[(j + 1) % n]), (prev[j], ids[(j + 1) % n], ids[j]))]); prev = ids
    X.append(c[None]); rel.append(np.array([.0042 if kind != 'm' else .0018])); T += fl([(prev[j], prev[(j + 1) % n], off) for j in range(n)]); off += 1; fid += [sid] * (len(T) - n0)
X = np.concatenate(X); rel = np.concatenate(rel); rel[:nseam][isO] = -.0005; Vs = np.stack([X[:, 0], shell_y(X[:, 0], X[:, 1]) + rel, X[:, 1]], -1); T = np.array(T); nTs = len(T)
# the lower edge of the shell
edge_ids = Ov + M_(Ov)[::-1][1:-1]; e3 = Vs[edge_ids]; c0 = np.array([0, 0, ZC]); d1 = (c0 - e3) * [1, 0, 1]; d1 = unit(d1); vr = (0, .015, .041, .098); u1 = e3 + d1 * .008 + [0, -.013, 0]; u2 = e3 + d1 * .034 + [0, -.0165, 0]; u3 = e3 + d1 * .09 + [0, -.022, 0]; n = len(edge_ids); o = len(Vs); Vs = np.concatenate([Vs, u1, u2, u3]); rg = [np.array(edge_ids)] + [np.arange(o + k * n, o + (k + 1) * n) for k in range(3)]; Tu = []; jr = []
for r_, (A, B) in enumerate(zip(rg, rg[1:])):
    for j in range(n): k = (j + 1) % n; Tu += [(A[j], B[j], B[k]), (A[j], B[k], A[k])]; jr += [((j, r_), (j, r_ + 1), (j + 1, r_ + 1)), ((j, r_), (j + 1, r_ + 1), (j + 1, r_))]
Tu = np.array(Tu); jr = np.array(jr); q = Vs[Tu[0]]; w = np.cross(q[1] - q[0], q[2] - q[0]); out_ = q.mean(0) * [1, 0, 1] - c0 * [1, 0, 1] + [0, -.3, 0]
if np.dot(w, out_) < 0: Tu = Tu[:, ::-1]; jr = jr[:, ::-1]
q = Vs[T[len(T) // 2]]; T = T if np.cross(q[1] - q[0], q[2] - q[0])[1] > 0 else T[:, ::-1]; T = np.concatenate([T, Tu]); Ms = np.zeros((len(Vs), 4)); Ms[:, 0] = .45
shell = dict(V=Vs, T=T, C=np.ones((len(Vs), 4)), M=Ms, N=vnormals(Vs, T)); print('SHELL', len(T))
# unroll the shell onto a plane: from the top of the shell to the edge by true length along the curved surface
th_ = np.linspace(-np.pi, np.pi, 721); rh_ = np.linspace(0, 1.06, 107); Rt = np.interp(np.arctan2(np.sin(th_), np.abs(np.cos(th_))), oa[ok], OR[ok]); gr = rh_[None] * Rt[:, None]; gy = shell_y((np.cos(th_)[:, None] * gr).ravel(), (np.sin(th_)[:, None] * gr).ravel() + ZC).reshape(gr.shape); Lt = np.concatenate([np.zeros((721, 1)), np.cumsum(np.hypot(np.diff(gr, axis=1), np.diff(gy, axis=1)), 1)], 1)
def flat(P):
    """(x, z) seen from above -> unrolled coordinates (metres)"""
    P = np.asarray(P, float).reshape(-1, 2); th = np.arctan2(P[:, 1] - ZC, P[:, 0]); r = np.hypot(P[:, 0], P[:, 1] - ZC); a = (th + np.pi) / (2 * np.pi) * 720; i = np.clip(a.astype(int), 0, 719); f = a - i; b = np.clip(r / np.interp(a, np.arange(721), Rt), 0, 1.06) / 1.06 * 106; j = np.clip(b.astype(int), 0, 105); g = b - j; L = (Lt[i, j] * (1 - g) + Lt[i, j + 1] * g) * (1 - f) + (Lt[i + 1, j] * (1 - g) + Lt[i + 1, j + 1] * g) * f; return np.stack([np.cos(th) * L, np.sin(th) * L], -1)
Fs = flat(np.stack([Vs[:, 0], Vs[:, 2]], -1))

# ===== SOFT BODY + PLASTRON + NECK + HEAD: one grid of rings =====
zs = [.716, .708, .692, .665, .63, .59, .55, .51, .475, .44, .405, .365, .30, .2, .1, 0, -.1, -.2, -.3, -.38, -.43, -.47, -.505, -.535]; Dn = lambda z: .716 - np.asarray(z, float)
W_ = spline(Dn(zs), [0, .0178, .031, .046, .061, .071, .0735, .070, .070, .084, .122, .185, .243, .297, .326, .334, .322, .285, .226, .142, .076, .034, .019, .003], np.sqrt); T_ = spline(Dn(zs), [-.023, .003, .027, .052, .070, .078, .075, .060, .044, .034, .028, .024, .02, .02, .02, .02, .02, .016, .01, 0, -.014, -.03, -.042, -.055], np.sqrt)
B_ = spline(Dn(zs), [-.026, -.041, -.052, -.060, -.066, -.070, -.071, -.069, -.071, -.083, -.098, -.111, -.122, -.13, -.133, -.131, -.126, -.116, -.101, -.086, -.076, -.069, -.064, -.060], np.sqrt)
Yc = mono(Dn(zs), [-.025, -.02, -.014, -.008, -.004, -.002, 0, -.004, -.012, -.02, -.026, -.026, -.024, -.022, -.021, -.021, -.021, -.021, -.022, -.03, -.045, -.05, -.053, -.057]); Ym = mono(Dn([.716, .69, .66, .63, .605, .585, .565, .53, .48, .42, .36, .2, 0, -.2, -.38, -.535]), [-.027, -.030, -.0275, -.0275, -.034, -.044, -.05, -.042, -.03, -.036, -.045, -.05, -.05, -.05, -.05, -.057])
nT = mono(Dn([.72, .6, .45, .3, -.3, -.53]), [2, 2.15, 2, 2.2, 2.2, 2]); nB = mono(Dn([.72, .6, .45, .3, -.3, -.53]), [2, 2.1, 2.1, 2.7, 2.7, 2]); G = np.linspace(0, 1, 161); TM = .5
def sect(z):
    d = float(Dn(z)); w, t, b, y, m = (float(f(d)) for f in (W_, T_, B_, Yc, Ym)); w = max(w, 1e-4); lo = quarter(w, max(y - b, 1e-4), float(nB(d)))[::-1] * [1, -1]; P = np.concatenate([quarter(w, max(t - y, 1e-4), float(nT(d))), lo[1:]]) + [0, y]; m = np.clip(m, b + .03 * (t - b), t - .03 * (t - b)); i = int(np.searchsorted(-P[:, 1], -m)); f = (P[i - 1, 1] - m) / (P[i - 1, 1] - P[i, 1] + 1e-12); M = lerp(P[i - 1], P[i], f); return by_arc(np.vstack([P[:i], M]), G), by_arc(np.vstack([M, P[i:]]), G)
def point(z, t, smooth_=False):
    U, L = sect(z); t = np.asarray(t, float); u = np.clip(t / TM, 0, 1); q = np.clip((t - TM) / (1 - TM), 0, 1); up = t <= TM; A = np.stack([np.where(up, np.interp(u, G, U[:, k]), np.interp(q, G, L[:, k])) for k in (0, 1)], -1); e = .006
    f = lambda s_: np.stack([np.where(up, np.interp(u + s_, G, U[:, k]), np.interp(q + s_, G, L[:, k])) for k in (0, 1)], -1); g = unit(f(e) - f(-e)); n = np.stack([-g[:, 1], g[:, 0]], -1); n[t <= 1e-9] = (0, 1); n[t >= 1 - 1e-9] = (0, -1); h = np.zeros(len(t))
    lu, ll = (np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in (U, L)); aw = np.where(up, (1 - u) * lu, q * ll); mouth = float(smooth(.575, .60, z)); tipf = mouth * float(smooth(.7078, .690, z))
    h -= .0036 * tipf * np.exp(-(aw / .0022) ** 2); h += np.where(up, .0016 * np.exp(-((aw - .006) / .004) ** 2), 0) * tipf                    # the mouth line, the edge of the upper beak overhanging slightly
    if not smooth_: h += (.0014 + .0009 * math.sin(z * 90)) * math.cos((z - .536) / .0143333 * math.pi) * float(smooth(.425, .445, z) * (1 - smooth(.505, .53, z)))                          # neck folds
    h += .0065 * np.exp(-((z - .636) / .021) ** 2 - ((A[:, 1] - .021) / .017) ** 2)                                                                       # the bumps of the eyes
    A = A + n * h[:, None]; A[(t <= 1e-9) | (t >= 1 - 1e-9), 0] = 0; return np.stack([A[:, 0], A[:, 1], np.full(len(t), z)], -1)
H = np.r_[np.linspace(0, 1, 9)[:-1] * .46, .478, .5, .522, .5 + .5 * np.linspace(.12, 1, 7)]; Zr = np.r_[.7153, .7125, .7075, .6995, .689, np.linspace(.678, .548, 12), np.linspace(.536, .45, 7), np.linspace(.435, .25, 9), np.linspace(.21, -.24, 8), np.linspace(-.27, -.43, 7), -.455, -.48, -.505, -.525]
sk = Skin(); rings, ts, tt = [], [], []
for z in Zr: P = point(z, H); rings.append(sk.add(np.concatenate([P, P[-2:0:-1] * [-1, 1, 1]]))); ts.append(np.r_[H, 2 - H[-2:0:-1]]); tt += list(ts[-1])
n = len(rings[0]); mirror = {r[j]: r[(n - j) % n] for r in rings for j in range(n)}; near = lambda z: int(np.abs(Zr - z).argmin()); skip = []; tags = []; limbs = []; other = lambda s_: [(i, (n - 1 - j) % n) for i, j in s_]; K = len(H)
base = Skin(); base.V = sk.V.copy(); base.grid(rings, ts); bN = vnormals(sk.V, base.tris())
def fin(i0, i1, j0, j1, secs, zt, c, sd, kind, fil, tip, k0=1., k1=.9):
    Lp, s_ = hole(rings, i0, i1, j0, j1); skip.extend(s_ + other(s_)); nv, F, Tn, R = limb(sk.V[Lp], bN[Lp], secs, fil=fil, k0=k0, k1=k1, tip=tip); M = len(Lp); z = np.r_[[zt[0] * (q / (fil + 1)) ** 2 for q in range(1, fil + 1)], zt, 1.0]; nr = len(z) - 1; fr, fc, fs = np.r_[np.repeat(z[:-1], M), 1], np.r_[np.tile(c, nr), 1], np.r_[np.tile(sd, nr), 0]
    P_ = np.concatenate([sk.V[Lp], nv])
    for sg, L_ in ((1, Lp), (-1, np.array([mirror[i] for i in Lp]))): ids = plug(sk, L_, nv * [sg, 1, 1], F, Tn, sg < 0); tags.append((kind, ids, fr, fc, fs, sg)); limbs.append(dict(kind=kind, sg=sg, loop=L_, ids=ids, P=P_, M=M, n1=i1 - i0, n2=j1 - j0, c=c))
    return Lp
def blade(root, L, ph, dl, eL, eT, tH, ts_, c, sd, turn=.2, camber=.0, roll=0.0):
    """Sections along a flipper: ph(t) = angle swept back (degrees), dl(t) = angle pointing down. Returns the sections and the function of the axis"""
    def ax(t): g = np.linspace(0, max(t, 1e-6), 40); p, d = np.radians(ph(g)), np.radians(dl(g)); v = np.stack([np.cos(p) * np.cos(d), -np.sin(d), -np.sin(p) * np.cos(d)], -1); return root + (v[:-1] + v[1:]).sum(0) / 2 * L * max(t, 1e-6) / 39, v[-1], p[-1]
    def frame(t): P, v, p = ax(t); e = np.array([math.sin(p), 0, math.cos(p)]); e = unit(e - v * np.dot(e, v)); return P, v, e, unit(np.cross(e, v))
    return [foil(P + e * eL(t), P + e * eT(t), up, float(tH(t)), c, sd, camber=camber * (1 - t), edge=.0025) for t in ts_ for P, v, e, up in [frame(t)]], frame
# front flippers
i0, i1 = near(.412), near(.27); j0, j1 = 6, 11; root = sk.V[hole(rings, i0, i1, j0, j1)[0]].mean(0); c1, d1_ = foil_map(i1 - i0, j1 - j0, .09, .93); FL = .57; tF = np.r_[.1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .895, .93, .96, .985]
eL = spline([0, .1, .22, .36, .5, .65, .8, .92, 1], [.055, .066, .082, .086, .078, .062, .042, .022, .004]); eT = spline([0, .1, .22, .36, .5, .65, .8, .92, 1], [-.05, -.062, -.078, -.084, -.078, -.062, -.042, -.022, -.004]); hF = spline([0, .15, .35, .6, .85, 1], [.062, .046, .030, .019, .009, .004]); Rf = root + [.012, .0, .016]
secF, frF = blade(Rf, FL, lambda g: -4 + 52 * smooth(-.1, 1, g), lambda g: 9 - 5 * g, eL, eT, hF, tF, c1, d1_, camber=.012); LF = fin(i0, i1, j0, j1, secF, tF, c1, d1_, 'front', 3, frF(1.0)[0])
# rear flippers: short paddles
i0, i1 = near(-.27), near(-.405); j0, j1 = 6, 11; rootB = sk.V[hole(rings, i0, i1, j0, j1)[0]].mean(0); c2, d2 = foil_map(i1 - i0, j1 - j0, .1, .92); tB = np.r_[.14, .24, .34, .44, .54, .64, .73, .81, .88, .94, .98]
bL = spline([0, .2, .5, .75, .9, 1], [.045, .046, .058, .062, .046, .012]); bT = spline([0, .2, .5, .75, .9, 1], [-.045, -.045, -.055, -.062, -.05, -.012]); hB = spline([0, .3, .7, 1], [.05, .026, .012, .005]); Rb_ = rootB + [.006, -.002, -.012]
secB, frB = blade(Rb_, .265, lambda g: 52 + 14 * g, lambda g: 8 - 3 * g, bL, bT, hB, tB, c2, d2); fin(i0, i1, j0, j1, secB, tB, c2, d2, 'rear', 3, frB(1.0)[0])
# eyes
def on(p): P = point(p[2], np.linspace(.03, .5, 160), True); k = np.argsort(P[:, 1]); f = lambda y, Q: np.array([np.interp(y, Q[np.argsort(Q[:, 1]), 1], Q[np.argsort(Q[:, 1]), 0]), y, Q[0, 2]]); A = f(p[1], P); e = .003; U_ = f(p[1] + e, P) - f(p[1] - e, P); F_ = f(p[1], point(p[2] + e, np.linspace(.03, .5, 160), True)) - f(p[1], point(p[2] - e, np.linspace(.03, .5, 160), True)); return A, unit(np.cross(U_, F_))
sg_ = 20; Rb, top = .0215, .0066; bh = lambda o: top - Rb + np.sqrt(np.maximum(1e-8, Rb ** 2 - (o ** 2).sum(1))); r6 = oval(.0162, .0105, sg_, 1.1); ud = lambda a, b: updown(sg_, a, b)
lids = [(oval(.0265, .0195, sg_), 0, 0), (oval(.0236, .0168, sg_, 1, .0004), ud(.0024, .0016), .3), (oval(.0214, .0147, sg_, 1.02, .0006), ud(.0012, .0006), .65), (oval(.0189, .0127, sg_, 1.05, .0003), ud(.0054, .0036), 1), (oval(.0174, .0114, sg_, 1.08), ud(.0068, .0046), 1), (r6, bh(r6) + .0006, 1)]
i0, i1 = near(.670), near(.603); Le, s_ = hole(rings, i0, i1, 2, 7); skip += s_ + other(s_); eA, eN, eF, eU, eI = socket(sk, (Le, np.array([mirror[i] for i in Le])), on, (.06, .021, .636), (0, -.22, 1), lids, sg_); tags += [('eye', ids, np.repeat(np.arange(len(lids) + 1), sg_), None, None, s1) for ids, s1 in zip(eI, (1, -1))]
sk.grid(rings, ts, skip); nose = sk.add([(0, -.0245, .716)])[0]; sk.fan(rings[0], nose); tail = sk.add([(0, -.058, -.537)])[0]; sk.fan(rings[-1], tail, True)
V, T = sk.V, sk.tris(); N = vnormals(V, T); nV = len(V)

# ===== UNROLLING THE SKIN ONTO THE IMAGE: each triangle corner has flat coordinates (metres) within its piece. Left and right share a piece (mirrored), except for the shell. =====
HEAD, BODY, SHELL, RIM, EYE, FT, FB, RT, RB = 0, 1, 2, 3, 7, 8, 9, 10, 11   # RIM takes 3..6
adv, at_, ab_, mo_, rid = np.zeros(nV), np.zeros(nV), np.zeros(nV), np.full(nV, .05), np.zeros(nV, int); jm = int(np.abs(H - TM).argmin()); nose_p = V[nose]; pv = np.tile(nose_p, (K, 1)); mm = 0; aR = []
for r_, ids in enumerate(rings): P = V[ids[:K]]; mm += np.linalg.norm(P - pv, axis=1).mean(); pv = P; aR.append(.716 - mm); fp = point(Zr[r_], np.linspace(0, 1, 400), True); a = np.interp(H, np.linspace(0, 1, 400), np.r_[0, np.cumsum(np.linalg.norm(np.diff(fp, axis=0), axis=1))]); f = np.r_[a, a[-2:0:-1]]; adv[ids] = .716 - mm; at_[ids] = f; ab_[ids] = a[-1] - f; mo_[ids] = f - a[jm]; rid[ids] = r_
adv[nose] = .716; at_[nose] = at_[rings[0][:K]].mean(); ab_[nose] = at_[nose]; mo_[nose] = 0; rid[nose] = 0; adv[tail] = aR[-1] - np.linalg.norm(V[rings[-1][:K]] - V[tail], axis=1).mean(); at_[tail] = ab_[tail] = at_[rings[-1][:K]].mean(); rid[tail] = len(rings) - 1
P = point(eA[2], np.linspace(0, 1, 500), True); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linalg.norm(P - eA, axis=1).argmin(); eQ = np.array([np.interp(eA[2], Zr[::-1], aR[::-1]), a[q]]); zf = unit(np.array([0, 0, 1.]) - eN * eN[2]); yu = unit(np.cross(zf, eN)); yu *= np.sign(yu[1])
def arc_of(q):
    P = point(q[2], np.linspace(0, 1, 400), True); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return a[np.linalg.norm(P - q, axis=1).argmin()], a[-1], np.interp(TM, np.linspace(0, 1, 400), a)
for ids, s1 in zip(eI, (1, -1)): r = np.array([arc_of(V[i] * [s1, 1, 1]) for i in ids]); adv[ids] = np.interp(V[ids, 2], Zr[::-1], aR[::-1]); at_[ids] = r[:, 0]; ab_[ids] = r[:, 1] - r[:, 0]; mo_[ids] = r[:, 0] - r[:, 2]; rid[ids] = near(eA[2])
iN = near(.412); isl = np.where(rid[T].max(1) <= iN, HEAD, BODY); b_ = np.minimum(ab_, .40) + .1 * np.maximum(0, ab_ - .40); pc = np.where((isl == HEAD)[:, None, None], np.stack([adv, at_], -1)[T], np.stack([adv, b_], -1)[T]); ex = np.stack([at_, ab_, mo_], -1)[T]; spans = {}
for L in limbs:
    M, n1, n2, P = L['M'], L['n1'], L['n2'], L['P']; nr = (len(P) - 1) // M; h_ = 2 * (n1 + 1) + n2 - 1; kl = h_ + n2 // 2; kt = n1 + (n2 + 1) // 2; top_ = np.r_[np.arange(kl, M), np.arange(0, kt + 1)]; bot = np.arange(kt, kl + 1)[::-1]; cs = np.r_[L['c'], 0]; ct = P[:-1].reshape(nr, M, 3).mean(1); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ct, axis=0), axis=1))]; u = np.r_[np.repeat(u, M), u[-1] + np.linalg.norm(P[-1] - ct[-1])]
    vv = np.zeros((2, len(P))); lim = np.zeros((nr, 5))
    for r_ in range(nr):
        lim[r_, 0] = u[r_ * M]
        for s_, sq in enumerate((top_, bot)): a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[r_ * M + sq], axis=0), axis=1))]; md = np.interp(.5, L['c'][sq], a); vv[s_, r_ * M + sq] = md - a; lim[r_, 1 + 2 * s_:3 + 2 * s_] = md, md - a[-1]
    loc = np.full(nV, -1); loc[L['loop']] = np.arange(M); loc[L['ids']] = M + np.arange(len(L['ids'])); new = np.zeros(nV, bool); new[L['ids']] = True; tm = np.nonzero(new[T].any(1))[0]; lt = loc[T[tm]]; assert (lt >= 0).all(); isT = np.isin(lt % M, top_) | (lt == nr * M); up_ = isT.all(1); k0 = {'front': FT, 'rear': RT}[L['kind']]; isl[tm] = np.where(up_, k0, k0 + 1); pc[tm] = np.stack([u[lt], np.where(up_[:, None], vv[0][lt], vv[1][lt])], -1); spans[k0] = np.vstack([lim, [u[-1], 0, 0, 0, 0]])
body = dict(V=V, T=T, C=np.ones((nV, 4)), M=np.zeros((nV, 4)), N=N); body['M'][:, 0] = .6
for kind, ids, fr, fc, fs, s1 in tags:
    if kind != 'eye': body['M'][ids, 2 if kind == 'front' else 3] = fr * s1; body['M'][ids, 1] = .2 * smooth(.25, .8, fr) * smooth(.15, .5, fc)
ao(body, others=(shell,), dist=.22, samples=48); ao(shell, others=(body,), dist=.12, samples=48)
# the shell and its lower edge
sp = Fs[shell['T'][:nTs]]; sx = np.concatenate([np.stack([Vs[:, 0], Vs[:, 2]], -1)[shell['T'][:nTs]], np.tile(np.array(fid, float)[:, None, None], (1, 3, 1))], 2)
e2 = Vs[edge_ids]; cu = np.r_[0, np.cumsum(np.linalg.norm(np.roll(e2, -1, 0) - e2, axis=1))]; hf = cu[len(Ov) - 1]; tot = cu[-1]; uj = np.where(np.arange(len(cu)) < len(Ov), cu, hf * (tot - cu) / (tot - hf)); ub = np.array([uj[np.abs(uj[:len(Ov)] - hf * k / 4).argmin()] for k in range(5)]); um = uj[jr[:, :, 0]]; sgm = np.clip(np.searchsorted(ub, um.mean(1)) - 1, 0, 3); rp = np.stack([um - ub[sgm][:, None], np.array(vr)[jr[:, :, 1]]], -1); rx = np.stack([um, np.array(vr)[jr[:, :, 1]], np.zeros(um.shape)], -1); seams = np.array([uj[posO[fO[k]]] for k in range(1, len(fO) - 1)])
# eyes
P_, T_, I_l, C_l, X_l = [body, shell], [T, shell['T']], [isl, np.r_[np.full(nTs, SHELL), RIM + sgm]], [pc, sp, rp], [ex, sx, rx]
for s1 in (1, -1):
    m = np.array([s1, 1, 1]); b = ball((eA + eN * (top - Rb)) * m, Rb, eN * m, eU * m, [(0, (0, 0, 0), .08), (8, (0, 0, 0), .08), (16, (0, 0, 0), .08), (24, (0, 0, 0), .08, 1.1), (32, (0, 0, 0), .08, 1.3), (40, (0, 0, 0), .08, 1.42)], 18); d = (b['V'] - (eA + eN * (top - Rb)) * m) / Rb; g = np.arccos(np.clip(d @ (eN * m), -1, 1)); sd_ = np.cross(eU * m, eN * m) * s1; qx, qy = d @ sd_, d @ (eU * m); l = np.hypot(qx, qy) + 1e-9; e = np.stack([g * qx / l, g * qy / l], -1) * Rb; P_.append(b); T_.append(b['T']); I_l.append(np.full(len(b['T']), EYE)); C_l.append(e[b['T']]); X_l.append(np.zeros((len(b['T']), 3, 3)))
W = merge_parts(P_); isl, pc, ex = np.concatenate(I_l), np.concatenate(C_l), np.concatenate(X_l); cm = np.array([0, .03, 0]); assert len(isl) == len(W['T']) == len(pc)
for k in range(12): q = pc[isl == k].reshape(-1, 2); print('PIECE', k, len(q) // 3, 'triangles', q.min(0).round(3), q.max(0).round(3), 'size', np.ptp(q, 0).round(3))
np.savez(SHOT + '/turtle_geo.npz', V=W['V'], T=W['T'], N=W['N'], C=W['C'], M=W['M'], isl=isl, pc=pc, ex=ex, seams=seams, eQ=eQ, scP=np.concatenate([flat([P2[i] for i in lp]) for lp, c, k in scutes]), scN=[len(lp) for lp, c, k in scutes], scC=flat([c for lp, c, k in scutes]), scK=[k for lp, c, k in scutes], scO=np.concatenate([isO[lp] for lp, c, k in scutes]), nos=np.array(BVHTree.FromPolygons([Vector(p) for p in V], [tuple(int(i) for i in t) for t in T]).ray_cast(Vector((.0075, .012, .9)), Vector((0, 0, -1)))[0]), cm=cm, spanF=spans[FT], spanB=spans[RT])
# ===== PAINTING THE SKIN AND EXPORTING: the GLB and both images go to one place (by default the draft folder; add "final" to overwrite raw/models) =====
import turtle_skin, shutil
OUT = SHOT + '/out'; sk_ = turtle_skin.Skin(dict(np.load(SHOT + '/turtle_geo.npz', allow_pickle=True))); cI, nI_ = sk_.paint(); lin = turtle_skin.dec(cI).astype(np.float32); vertex_paint(W, W['T'], sk_.uvc, lin, nI_[..., 2:]); W['V'] = W['V'] - cm; ob = solid('turtle', W); dress(ob, W['T'], sk_.uvc, turtle_skin.SIZE); nt = tris(ob)
info = dict(length=round(float(np.ptp(W['V'][:, 2])), 3), pivotMain=root - cm, pivotSecond=rootB - cm, eye=eA + eN * top - cm, tris=nt); print('TOTAL', nt, 'body', len(T), 'shell', len(shell['T']), info)
export_uv(OUT + '/turtle.glb', ob); turtle_skin.jpg(OUT + '/turtle_c.jpg', cI); turtle_skin.jpg(OUT + '/turtle_n.jpg', nI_)
if 'final' in ARGS:
    for f in ('turtle.glb', 'turtle_c.jpg', 'turtle_n.jpg'): shutil.copyfile(f'{OUT}/{f}', f'{MODELS}/{f}')
    note('turtle', info)
