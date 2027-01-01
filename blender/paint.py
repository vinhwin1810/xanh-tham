"""Skin painting tools for the turtle and the whale: laying out UVs, baking colour + normal + roughness images, and a small camera to check them.
Uses only numpy, so it runs both in Blender and in plain Python.
Conventions: UVs are in pixels of the real image, x to the right, y DOWN (as in glTF; the game loads with flipY = false).
Normals in the OpenGL style: positive r = tilted to the right of the image, positive g = tilted to the TOP of the image. b = roughness."""
import numpy as np, os, math, zlib, struct, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
f4, i4 = np.float32, np.int32

# ---------- maths ----------
def srgb(h): h = h.lstrip('#'); c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(f4)
def enc(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1 / 2.4) - .055)
def dec(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def smo(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t
def mix(a, b, t):
    """Mixes colour a into b by the mask t (N,)"""
    t = np.asarray(t, f4); t = t[:, None] if t.ndim == 1 else t; return a * (1 - t) + b * t
def nrm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def run(fn, q, n=1 << 16, work=3):
    """Calls fn on each piece of a bundle of arrays q (dict), a few threads at a time, then joins the results"""
    N = len(next(iter(q.values())))
    with ThreadPoolExecutor(work) as ex: R = list(ex.map(lambda i: fn({k: v[i:i + n] for k, v in q.items()}), range(0, N, n)))
    return [np.concatenate([r[k] for r in R]) for k in range(len(R[0]))]

# ---------- noise ----------
_r = np.random.default_rng(20251); _M = 4095; _P = _r.permutation(4096).astype(i4); _a = _r.random(4096) * 2 * np.pi; _gx, _gy = np.cos(_a).astype(f4), np.sin(_a).astype(f4); _g3 = nrm(_r.normal(size=(4096, 3))).astype(f4); _u3 = _r.random((4096, 4)).astype(f4)
_fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
def pn2(x, y, seed=0):
    """2D Perlin noise, about -1..1"""
    x, y = np.asarray(x, f4), np.asarray(y, f4); xi, yi = np.floor(x), np.floor(y); fx, fy = x - xi, y - yi; xi = xi.astype(i4) + seed * 131; yi = yi.astype(i4) + seed * 57; u, v = _fade(fx), _fade(fy); A, B = _P[xi & _M], _P[(xi + 1) & _M]
    g = lambda h, dx, dy: _gx[h] * dx + _gy[h] * dy
    a, b = g(_P[(A + yi) & _M], fx, fy), g(_P[(B + yi) & _M], fx - 1, fy); c, d = g(_P[(A + yi + 1) & _M], fx, fy - 1), g(_P[(B + yi + 1) & _M], fx - 1, fy - 1); a += (b - a) * u; c += (d - c) * u; return (a + (c - a) * v) * 1.5
def pn3(p, seed=0):
    """3D Perlin noise at the points p (N,3), about -1..1"""
    p = np.asarray(p, f4); I = np.floor(p); f = p - I; I = I.astype(i4); x, y, z = I[:, 0] + seed * 131, I[:, 1] + seed * 57, I[:, 2] + seed * 29; fx, fy, fz = f.T; u, v, w = _fade(fx), _fade(fy), _fade(fz); out = 0
    for dx in (0, 1):
        A = _P[(x + dx) & _M]; wx = u if dx else 1 - u
        for dy in (0, 1):
            B = _P[(A + y + dy) & _M]; wy = wx * (v if dy else 1 - v)
            for dz in (0, 1): h = _P[(B + z + dz) & _M]; out = out + wy * (w if dz else 1 - w) * (_g3[h, 0] * (fx - dx) + _g3[h, 1] * (fy - dy) + _g3[h, 2] * (fz - dz))
    return out * 1.6
def fb2(x, y, o=3, seed=0, g=.5):
    s, a, n = 0, 1., 0.
    for k in range(o): f = 2.03 ** k; s = s + a * pn2(x * f + k * 7.3, y * f - k * 3.1, seed + k); n += a; a *= g
    return s / n * 1.25
def fb3(p, f=1., o=3, seed=0, g=.5):
    s, a, n = 0, 1., 0.; p = np.asarray(p, f4)
    for k in range(o): s = s + a * pn3(p * (f * 2.03 ** k) + k * 5.7, seed + k); n += a; a *= g
    return s / n * 1.25
def cell3(p, seed=0, jit=.9):
    """3D Voronoi cells of size 1. Returns (distance to the cell edge, distance to the centre, random numbers (N,4) of the cell)"""
    p = np.asarray(p, f4); I = np.floor(p); f = p - I; I = I.astype(i4); fx, fy, fz = f.T; X, Y, Z = I[:, 0] + seed * 131, I[:, 1] + seed * 57, I[:, 2] + seed * 29; N = len(p); b1 = np.full(N, 99, f4); b2 = b1.copy(); s1 = np.zeros((3, N), f4); s2 = s1.copy(); id1 = np.zeros(N, i4)
    for dx in (-1, 0, 1):
        A = _P[(X + dx) & _M]
        for dy in (-1, 0, 1):
            B = _P[(A + Y + dy) & _M]
            for dz in (-1, 0, 1):
                h = _P[(B + Z + dz) & _M]; q = (dx + .5 + jit * (_u3[h, 0] - .5) - fx, dy + .5 + jit * (_u3[h, 1] - .5) - fy, dz + .5 + jit * (_u3[h, 2] - .5) - fz); d = q[0] ** 2 + q[1] ** 2 + q[2] ** 2; m = d < b1; m2 = ~m & (d < b2)
                b2[m] = b1[m]; b2[m2] = d[m2]; b1[m] = d[m]; id1[m] = h[m]
                for k in range(3): s2[k][m] = s1[k][m]; s2[k][m2] = q[k][m2]; s1[k][m] = q[k][m]
    return (b2 - b1) / (2 * np.sqrt(((s2 - s1) ** 2).sum(0)) + 1e-6), np.sqrt(b1), _u3[_P[id1]]
def cells(x, y, S, W=None, soft=0., near=None):
    """2D Voronoi cells around the seeds S (M,2), W = each seed's own size (metres, larger ones push outwards). Returns (seed index, distance to the edge, dx, dy to the centre). soft: rounds the corners (metres)"""
    S = np.asarray(S, f4); W = np.zeros(len(S), f4) if W is None else np.asarray(W, f4) ** 2; N = len(x); I, B, DX, DY = np.zeros(N, i4), np.zeros(N, f4), np.zeros(N, f4), np.zeros(N, f4)
    for a in range(0, N, 1 << 13):
        s = slice(a, a + (1 << 13)); X, Y = x[s], y[s]; k = np.arange(len(S)); r = near
        if near: c = (X.min() - r, X.max() + r, Y.min() - r, Y.max() + r); k = np.nonzero((S[:, 0] > c[0]) & (S[:, 0] < c[1]) & (S[:, 1] > c[2]) & (S[:, 1] < c[3]))[0]; k = k if len(k) > 2 else np.arange(len(S))
        dx, dy = X[:, None] - S[None, k, 0], Y[:, None] - S[None, k, 1]; d = dx * dx + dy * dy - W[None, k]; i = d.argmin(1); r_ = np.arange(len(X)); d1 = d[r_, i]; D = np.hypot(S[k][i][:, None, 0] - S[None, k, 0], S[k][i][:, None, 1] - S[None, k, 1]); b = (d - d1[:, None]) / (2 * D + 1e-9); b[r_, i] = 9
        if soft > 0: q = np.partition(b, min(3, b.shape[1] - 1), 1)[:, :4]; m = q.min(1, keepdims=True); B[s] = (m[:, 0] - soft * np.log(np.exp(-(q - m) / soft).sum(1)))
        else: B[s] = b.min(1)
        I[s] = k[i]; DX[s] = dx[r_, i]; DY[s] = dy[r_, i]
    return I, B, DX, DY
def darts(rnd, box, rad, tries=6000, fixed=(), inside=None, relax=0):
    """Sows seeds spaced by the radius rad(x, y). fixed = [(x, y, r)] already there. Returns (M,3): x, y, r"""
    C = rnd.random((tries, 2)) * [box[1] - box[0], box[3] - box[2]] + [box[0], box[2]]; R = rad(C[:, 0], C[:, 1]); ok = np.ones(tries, bool) if inside is None else inside(C[:, 0], C[:, 1]); out = np.array([list(f) for f in fixed], float).reshape(-1, 3)
    for (x, y), r, k in zip(C, R, ok):
        if not k: continue
        if len(out) and (np.hypot(out[:, 0] - x, out[:, 1] - y) < (out[:, 2] + r)).any(): continue
        out = np.vstack([out, [x, y, r]])
    return out
def seg_dist(x, y, A, B, near=None):
    """Distance from points to a set of segments A->B (M,2). Returns (distance, nearest segment, position 0..1 along it)"""
    A, B = np.asarray(A, f4), np.asarray(B, f4); N = len(x); O, K, U = np.full(N, 9, f4), np.zeros(N, i4), np.zeros(N, f4)
    for a in range(0, N, 1 << 14):
        s = slice(a, a + (1 << 14)); X, Y = x[s], y[s]; k = np.arange(len(A))
        if near is not None:
            lo, hi = np.minimum(A, B) - near, np.maximum(A, B) + near; k = np.nonzero((hi[:, 0] > X.min()) & (lo[:, 0] < X.max()) & (hi[:, 1] > Y.min()) & (lo[:, 1] < Y.max()))[0]
            if not len(k): continue
        e = B[k] - A[k]; px, py = X[:, None] - A[None, k, 0], Y[:, None] - A[None, k, 1]; t = np.clip((px * e[None, :, 0] + py * e[None, :, 1]) / ((e ** 2).sum(1) + 1e-12)[None], 0, 1); d = np.hypot(px - t * e[None, :, 0], py - t * e[None, :, 1]); i = d.argmin(1); r = np.arange(len(X)); O[s] = d[r, i]; K[s] = k[i]; U[s] = t[r, i]
    return O, K, U

# ---------- the image sheet ----------
def _spread(v): v = v.astype(np.int64); v = (v | v << 8) & 0xff00ff; v = (v | v << 4) & 0xf0f0f0f; v = (v | v << 2) & 0x33333333; return (v | v << 1) & 0x55555555
class Sheet:
    """uvc (T,3,2) in pixels of an n x n image; bakes at size n*k and shrinks it for smooth edges; pad = how many pixels bleed past the UV edges"""
    def __init__(s, uvc, n, k=2, pad=8):
        s.n, s.k, s.uvc = n, k, np.asarray(uvc, float); m = n * k; P = s.uvc * k; a, b, c = P[:, 0], P[:, 1], P[:, 2]; A = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); s.area = np.abs(A) / 2 / k / k; A = np.where(np.abs(A) < 1e-9, 1e-9, A)
        cy, cx, bx, by = (c[:, 1] - a[:, 1]) / A, (c[:, 0] - a[:, 0]) / A, (b[:, 0] - a[:, 0]) / A, (b[:, 1] - a[:, 1]) / A; tri = np.full((m, m), -1, i4); lo = np.floor(P.min(1) - .5).astype(int).clip(0, m - 1); hi = np.ceil(P.max(1) - .5).astype(int).clip(0, m - 1); e = 1e-6; G = np.arange(m) + .5
        for t in range(len(P)):
            x0, y0 = lo[t]; x1, y1 = hi[t] + 1; X = G[x0:x1] - a[t, 0]; Y = (G[y0:y1] - a[t, 1])[:, None]; wb = X * cy[t] - Y * cx[t]; wc = Y * bx[t] - X * by[t]; q = tri[y0:y1, x0:x1]; q[(wb >= -e) & (wc >= -e) & (wb + wc <= 1 + e)] = t
        core = tri >= 0; s.used = core.mean()
        for q in range(pad * k):
            for (d, r) in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1))), ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))) if q % 3 else (((slice(1, None), slice(1, None)), (slice(None, -1), slice(None, -1))), ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))), ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))), ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))):
                D = tri[d]; R = tri[r].copy(); w = (D < 0) & (R >= 0); D[w] = R[w]
        y, x = np.nonzero(tri >= 0); o = np.argsort(_spread(x >> 4) | _spread(y >> 4) << 1, kind='stable'); s.y, s.x = y[o].astype(i4), x[o].astype(i4); s.t = tri[s.y, s.x]; s.core = core[s.y, s.x]; t = s.t; X = s.x + .5 - a[t, 0]; Y = s.y + .5 - a[t, 1]; wb = np.clip(X * cy[t] - Y * cx[t], -.6, 1.6); wc = np.clip(Y * bx[t] - X * by[t], -.6, 1.6); s.w = np.stack([1 - wb - wc, wb, wc], -1).astype(f4)
        s.px = ((s.x + .5) / k).astype(f4); s.py = ((s.y + .5) / k).astype(f4)
    def at(s, Ac):
        """Interpolates values given at the triangle corners, Ac (T,3) or (T,3,c)"""
        A = np.asarray(Ac, f4); q = A[s.t]; return (q * s.w).sum(1) if A.ndim == 2 else np.einsum('nkc,nk->nc', q, s.w)
    def relief(s, h, su, sv):
        """Height h (metres) -> normals. su, sv: metres per pixel across and down"""
        m = s.n * s.k; H = np.full((m, m), np.nan, f4); H[s.y, s.x] = h; g = []
        for dy, dx in ((0, 1), (1, 0)):
            r = H[np.minimum(s.y + dy, m - 1), np.minimum(s.x + dx, m - 1)]; l = H[np.maximum(s.y - dy, 0), np.maximum(s.x - dx, 0)]; a, b = np.isnan(r), np.isnan(l); r[a] = h[a]; l[b] = h[b]; g.append((r - l) / np.maximum(2 - a - b.astype(f4), 1) * s.k)
        return nrm(np.stack([-g[0] / su, g[1] / sv, np.ones(len(h), f4)], -1))
    def small(s, v):
        """Shrinks to the real image; empty places are filled with the nearest colour"""
        n = s.n; v = v.reshape(len(v), -1); i = (s.y // s.k).astype(np.int64) * n + s.x // s.k; w = np.bincount(i, minlength=n * n).astype(f4); I = np.stack([np.bincount(i, weights=v[:, c], minlength=n * n) for c in range(v.shape[1])], -1).astype(f4) / np.maximum(w, 1)[:, None]; return pushpull(I.reshape(n, n, -1), w.reshape(n, n) > 0)
def pushpull(I, W):
    if W.all() or min(W.shape) < 2: return I
    h, w = W.shape; q = lambda A: A.reshape(h // 2, 2, w // 2, 2, *A.shape[2:]).sum((1, 3)); a = q(W.astype(f4)); C = pushpull(q(I * W[..., None]) / np.maximum(a, 1)[..., None], a > 0); return np.where(W[..., None], I, C.repeat(2, 0).repeat(2, 1))

# ---------- writing and reading images ----------
def png(path, I):
    """I (h,w,3) 0..1, already sRGB encoded"""
    a = (np.clip(I, 0, 1) * 255 + .5).astype(np.uint8); h, w = a.shape[:2]; raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], 1).tobytes(); ck = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d)); open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + ck(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + ck(b'IDAT', zlib.compress(raw, 5)) + ck(b'IEND', b''))
def jpg(path, I, q=88, kb=890, sample='1x1'):
    """Writes a JPG with full colour (4:4:4) through cjpeg; over kb it lowers the quality step by step"""
    a = (np.clip(I, 0, 1) * 255 + .5).astype(np.uint8); ppm = path + '.ppm'; open(ppm, 'wb').write(b'P6 %d %d 255\n' % (a.shape[1], a.shape[0]) + a.tobytes()); exe = shutil.which('cjpeg') or '/opt/homebrew/bin/cjpeg'
    while True:
        subprocess.run([exe, '-quality', str(q), '-sample', sample, '-optimize', '-outfile', path, ppm], check=True); sz = os.path.getsize(path)
        if sz <= kb * 1024 or q < 60: break
        q -= 2
    os.remove(ppm); print('JPG', path, sz // 1024, 'KB, quality', q); return q
def read(path):
    """Reads a JPG through djpeg -> (h,w,3) 0..1"""
    d = subprocess.run([shutil.which('djpeg') or '/opt/homebrew/bin/djpeg', '-ppm', path], check=True, capture_output=True).stdout; h = d.split(b'\n', 3); w, hh = map(int, h[1].split()); return (np.frombuffer(h[3], np.uint8).reshape(hh, w, 3) / 255).astype(f4)
def mips(I):
    o = [I]
    while min(o[-1].shape[:2]) > 1: A = o[-1]; o.append(A.reshape(A.shape[0] // 2, 2, A.shape[1] // 2, 2, -1).mean((1, 3)))
    return o
def sample(M, u, v, lod):
    """Looks up an image with mipmaps (trilinear). u, v in pixels of the original image"""
    lod = np.clip(lod, 0, len(M) - 1.001); a = np.floor(lod).astype(int); f = (lod - a)[:, None]; out = np.zeros((len(u), M[0].shape[2]), f4)
    for l in np.unique(np.r_[a, a + 1]):
        for w_, k in (((1 - f), a == l), (f, a + 1 == l)):
            if not k.any(): continue
            A = M[l]; h, w = A.shape[:2]; x = u[k] / 2 ** l - .5; y = v[k] / 2 ** l - .5; xi, yi = np.floor(x), np.floor(y); fx, fy = (x - xi)[:, None], (y - yi)[:, None]; xi, yi = xi.astype(int), yi.astype(int); g = lambda i, j: A[np.clip(j, 0, h - 1), np.clip(i, 0, w - 1)]; out[k] += w_[k] * ((g(xi, yi) * (1 - fx) + g(xi + 1, yi) * fx) * (1 - fy) + (g(xi, yi + 1) * (1 - fx) + g(xi + 1, yi + 1) * fx) * fy)
    return out
def metric(Pc, uvc):
    """Pc (T,3,3) positions of the three corners -> (dP/du, dP/dv): metres per pixel"""
    e1, e2 = Pc[:, 1] - Pc[:, 0], Pc[:, 2] - Pc[:, 0]; a, b = uvc[:, 1] - uvc[:, 0], uvc[:, 2] - uvc[:, 0]; D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; D = np.where(np.abs(D) < 1e-9, 1e-9, D)[:, None]; return (e1 * b[:, 1:] - e2 * a[:, 1:]) / D, (e2 * a[:, :1] - e1 * b[:, :1]) / D

# ---------- the checking camera: its light copies the game's formulas (src/water.js, src/post.js) ----------
KD, KC, W0, SUNC = np.array([.056, .029, .014]), np.array([.062, .0365, .0275]), np.array([.012, .178, .480]), np.array([15.5, 13.6, 11.2])
def _aces(x):
    x = x @ np.array([[.59719, .07600, .02840], [.35458, .90834, .13383], [.04823, .01566, .83777]]); x = (x * (x + .0245786) - .000090537) / (x * (.983729 * x + .4329510) + .238081); return np.clip(x @ np.array([[1.60475, -.10208, -.00327], [-.53108, 1.10813, -.07276], [-.07367, -.00605, 1.07602]]), 0, 1)
def _inscat(d, s, y): k = KC - KD * d[:, 1:2] * .93; return W0 * KC * np.exp(KD * y) * (1 - np.exp(-k * s[:, None])) / k
def shot(G, tex, eye, tgt, fov=50, size=(700, 450), aa=2, y0=-7., sun=(.489, .82, -.4), caus=.0, raw=None):
    """G: dict V, N, T, uvc, C (rgb, ao), M. tex: (linear colour mips, normal mips) or None. Returns an sRGB image. raw = 'colour' | 'normal' to see one alone"""
    W, H = size[0] * aa, size[1] * aa; V, T = np.asarray(G['V'], float), G['T']; eye, tgt = np.asarray(eye, float), np.asarray(tgt, float); f = nrm(tgt - eye); r = nrm(np.cross(f, [0, 1, 1e-4])); u = np.cross(r, f); P = V - eye; z = P @ f; k = H / 2 / math.tan(math.radians(fov) / 2); zz = np.maximum(z, 1e-4); sx, sy, iz = W / 2 + P @ r / zz * k, H / 2 - P @ u / zz * k, 1 / zz
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; fn = np.cross(B - A, C - A); ok = ((fn * (eye - A)).sum(1) > 0) & (z[T].min(1) > .02); X, Y = sx[T], sy[T]; ok &= (X.max(1) > 0) & (X.min(1) < W) & (Y.max(1) > 0) & (Y.min(1) < H); Zb = np.zeros((H, W), f4); I = np.full((H, W), -1, i4); D = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (Y[:, 1] - Y[:, 0]) * (X[:, 2] - X[:, 0]); D = np.where(np.abs(D) < 1e-9, 1e-9, D); q = iz[T]; gx, gy = np.arange(W) + .5, np.arange(H) + .5
    cy, cx, bx, by = (Y[:, 2] - Y[:, 0]) / D, (X[:, 2] - X[:, 0]) / D, (X[:, 1] - X[:, 0]) / D, (Y[:, 1] - Y[:, 0]) / D; x0, x1, yy0, yy1 = np.floor(X.min(1) - .5).clip(0, W - 1).astype(int), np.ceil(X.max(1) + .5).clip(1, W).astype(int), np.floor(Y.min(1) - .5).clip(0, H - 1).astype(int), np.ceil(Y.max(1) + .5).clip(1, H).astype(int)
    for t in np.nonzero(ok)[0]:
        xs, ys = slice(x0[t], x1[t]), slice(yy0[t], yy1[t]); px, py = gx[xs] - X[t, 0], (gy[ys] - Y[t, 0])[:, None]; wb = px * cy[t] - py * cx[t]; wc = py * bx[t] - px * by[t]; d = q[t, 0] + wb * (q[t, 1] - q[t, 0]) + wc * (q[t, 2] - q[t, 0]); zb = Zb[ys, xs]; m = (wb >= -1e-6) & (wc >= -1e-6) & (wb + wc <= 1 + 1e-6) & (d > zb); zb[m] = d[m]; I[ys, xs][m] = t
    yi, xi = np.nonzero(I >= 0); t = I[yi, xi]; px, py = gx[xi] - X[t, 0], gy[yi] - Y[t, 0]; wb = px * cy[t] - py * cx[t]; wc = py * bx[t] - px * by[t]; w = np.stack([1 - wb - wc, wb, wc], -1) * q[t]; w /= w.sum(1, keepdims=True); ip = lambda a: (a[T[t]] * w[..., None]).sum(1); p = ip(V); N = nrm(ip(G['N'])); C4 = ip(G['C']); Mt = ip(G['M']); alb, ro = C4[:, :3], Mt[:, 0]; vv = p - eye; dist = np.linalg.norm(vv, axis=1); vd = vv / dist[:, None]; tn = np.tile([0, 0, 1.], (len(t), 1))
    if tex is not None:
        uv = (G['uvc'][t] * w[..., None]).sum(1); Tu, Tv = metric(V[T], G['uvc']); su, sv = np.linalg.norm(Tu, axis=1), np.linalg.norm(Tv, axis=1); nv = np.clip(-(N * vd).sum(1), .25, 1); lod = np.log2(np.maximum(dist / k / np.sqrt(su * sv)[t] / np.sqrt(nv), .5)); alb = sample(tex[0], uv[:, 0], uv[:, 1], lod); nn = sample(tex[1], uv[:, 0], uv[:, 1], lod); ro = nn[:, 2]; xy = nn[:, :2] * 2 - 1; tn = np.concatenate([xy, np.sqrt(np.maximum(0, 1 - (xy ** 2).sum(1)))[:, None]], 1)
        # tangent frame derived from derivatives as in the shader: T = grad u, B = -grad v (positive g points to the top of the image)
        Nf = nrm(fn)[t]; a_, b_ = Tu[t], Tv[t]; gu, gv = np.cross(b_, Nf), np.cross(Nf, a_); dt = (a_ * gu).sum(1, keepdims=True); gu, gv = gu / dt, gv / dt; s_ = 1 / np.sqrt(np.maximum((gu ** 2).sum(1), (gv ** 2).sum(1)))[:, None]; N = nrm(gu * s_ * tn[:, :1] - gv * s_ * tn[:, 1:2] + N * tn[:, 2:])
    if raw == 'colour': c = alb
    elif raw == 'normal': c = dec(N * .5 + .5)
    else:
        S = nrm(np.asarray(sun, float)); y = y0 + p[:, 1:2]; qn = -(vd * N).sum(1, keepdims=True); N = nrm(N - vd * np.maximum(0, .3 - qn)); ndl = (N @ S)[:, None]; ao = C4[:, 3:]; sss = Mt[:, 1:2]; sp = G.get('spec', 1.1); ro = ro[:, None].clip(.2, 1); pat = 1.
        if caus: a_ = p[:, 0] * 5 + 1.7 * pn3(p * 2.2, 3); b_ = p[:, 2] * 5 + 1.7 * pn3(p * 2.2, 4); pat = lerp(1, 2.4 * (1 - np.minimum(1, np.abs(pn2(a_, b_, 5)) * 2.4)) ** 2 + .45, caus)[:, None]
        sunl = SUNC * .78 * np.exp(KD * y / S[1]) * pat; dif = np.clip((ndl + sss * .45) / (1 + sss * .45), 0, 1); tr = sss * (np.clip(-ndl, 0, 1) * .65 + .35) * (.35 + .65 * np.clip(vd @ S, 0, 1)[:, None] ** 3); aoc = ao ** (1 + .55 * (1 - alb)); kn = N[:, 1:2]; dn, sd, up = np.array([1.45, 2.45, 3.]) * np.exp(KD * .85 * y), np.array([.3, 1.05, 1.62]) * np.exp(KD * y), np.array([.66, .92, .8]) * np.exp(KD * 1.2 * y); am = lerp(lerp(up, sd, smo(-1, .1, kn)), dn, smo(-.1, 1, kn)); c = alb * (sunl * (dif * lerp(1, ao, .35) + tr) + am * aoc) * .3183
        R = vd - 2 * (vd * N).sum(1, keepdims=True) * N; nv = np.clip(-(vd * N).sum(1, keepdims=True), 0, 1); Fr = lerp(.022, 1, (1 - nv) ** 5) * sp; rd = nrm(lerp(R, N, ro * .5)); env = (W0 * KC / (KC - KD * rd[:, 1:2] * .93) * np.exp(KD * y) + np.array([3.4, 4.6, 5.2]) * smo(.6, .78, rd[:, 1:2]) * np.exp(KD * y)) * ao; h = nrm(S - vd); a2 = np.maximum(ro * ro, .012); nh = np.clip((N * h).sum(1, keepdims=True), 0, 1); dd = nh * nh * (a2 * a2 - 1) + 1; Dg = np.minimum(a2 * a2 / (3.1416 * dd * dd), 60); c = c + Fr * env * (1 - ro * .6) + sunl * np.clip(ndl, 0, 1) * Dg * .25 * .028 * sp
        c = c * np.exp(-KC * dist[:, None]) + _inscat(vd, dist, y0 + eye[1])
    if raw: im = np.full((H, W, 3), .25); im[yi, xi] = c
    else:
        gx2, gy2 = np.meshgrid((np.arange(W) + .5 - W / 2) / k, (H / 2 - np.arange(H) - .5) / k); dd = nrm(f + gx2[..., None] * r + gy2[..., None] * u).reshape(-1, 3); im = _inscat(dd, np.full(len(dd), 45.), y0 + eye[1]).reshape(H, W, 3); im[yi, xi] = c
    im = im.reshape(size[1], aa, size[0], aa, 3).mean((1, 3))
    if raw: return enc(im)
    im = _aces(im); l = (im @ np.array([.2126, .7152, .0722]))[..., None]; im = np.clip(lerp(l, im, 1.16), 0, 1); im = lerp(im, im * im * (3 - 2 * im), .28); return np.clip(im, 0, 1) ** (1 / 2.2)
def orbit(c, az, el, d): a, e = math.radians(az), math.radians(el); return np.asarray(c, float) + d * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
def board(path, ims, cols=2):
    rows = [np.concatenate(ims[i:i + cols], 1) for i in range(0, len(ims), cols)]; w = max(r.shape[1] for r in rows); png(path, np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows], 0)); print('PICTURE', path)
