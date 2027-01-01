"""The sculpting toolkit of the game. Run: Blender --background --factory-startup --python blender/<file>.py
All coordinates are written in THE GAME'S SYSTEM: +X to the side (metres), +Y up, +Z forward (the animal's nose). lib converts to Blender's system by itself, and back when it exports a GLB.
"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion, noise as mnoise
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS, DRAFT = os.path.join(ROOT, 'raw', 'models'), os.path.join(ROOT, 'draft'); os.makedirs(DRAFT, exist_ok=True)  # raw version; after exporting run: node tools/pack.mjs

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def to_b(v):  # game -> Blender
    v = np.asarray(v, float); return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)
def to_g(v):  # Blender -> game
    v = np.asarray(v, float); return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)

def mesh_obj(name, verts, faces, col=None, mat=None, smooth=True, coll=None):
    """verts: (N,3) in the game's system; faces: list of tuples; col: (N,3) linear colours 0..1; mat: (N,4) = _MAT."""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in to_b(verts)], [], [tuple(int(i) for i in f) for f in faces]); me.validate(clean_customdata=False); me.update()
    ob = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(ob)
    set_attrs(ob, col, mat)
    if smooth: me.shade_smooth()
    return ob

def set_attrs(ob, col=None, mat=None):
    me = ob.data; n = len(me.vertices)
    c = me.color_attributes.get('Col') or me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); me.color_attributes.active_color = c
    a = np.ones((n, 4), np.float32)
    if col is not None: a[:, :np.asarray(col).shape[1]] = col
    c.data.foreach_set('color', a.ravel())
    m = me.attributes.get('_MAT') or me.attributes.new('_MAT', 'FLOAT_COLOR', 'POINT')
    b = np.zeros((n, 4), np.float32); b[:, 0] = 0.7
    if mat is not None: b[:] = mat
    m.data.foreach_set('color', b.ravel())

def get_attr(ob, name):
    me = ob.data; d = me.attributes[name].data; a = np.zeros(len(d) * 4, np.float32); d.foreach_get('color', a); return a.reshape(-1, 4)
def put_attr(ob, name, a): ob.data.attributes[name].data.foreach_set('color', np.asarray(a, np.float32).ravel())
def verts(ob):
    a = np.zeros(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', a); return to_g(a.reshape(-1, 3))
def set_verts(ob, v): ob.data.vertices.foreach_set('co', to_b(v).astype(np.float32).ravel()); ob.data.update()
def normals(ob):
    a = np.zeros(len(ob.data.vertices) * 3, np.float32); ob.data.vertex_normals.foreach_get('vector', a); return to_g(a.reshape(-1, 3))
def tris(ob): ob.data.calc_loop_triangles(); return len(ob.data.loop_triangles)

def join(name, obs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]; bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.name = name; o.data.name = name; return o

def modifier(ob, kind, **kw):
    m = ob.modifiers.new(kind, kind)
    for k, v in kw.items(): setattr(m, k, v)
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier=m.name); return ob

def copy(ob, name):
    o = ob.copy(); o.data = ob.data.copy(); o.name = name; o.data.name = name; bpy.context.scene.collection.objects.link(o); return o

def lod(ob, name, target_tris):
    o = copy(ob, name); t = tris(o)
    if t > target_tris: modifier(o, 'DECIMATE', ratio=target_tris / t, use_collapse_triangulate=True)
    o.data.shade_smooth(); return o

def bake_ao(ob, dist=0.5, samples=40, ground=None, power=1.0, others=(), seed=3):
    """Computes the occlusion (AO) of every vertex by shooting rays and writes it into the alpha channel of Col. ground: height of the ground (game's system) or None."""
    vs, ps, off = [], [], 0
    for o in (ob, *others):
        o.data.calc_loop_triangles(); vs += [v.co.copy() for v in o.data.vertices]; ps += [tuple(i + off for i in t.vertices) for t in o.data.loop_triangles]; off += len(o.data.vertices)
    bvh = BVHTree.FromPolygons(vs, ps); rng = np.random.default_rng(seed)
    u = rng.random((samples, 2)); r = np.sqrt(u[:, 0]); ph = u[:, 1] * 2 * np.pi; H = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(np.maximum(0, 1 - u[:, 0]))], -1)
    n = len(ob.data.vertices); nn = np.zeros(n * 3, np.float32); ob.data.vertex_normals.foreach_get('vector', nn); nn = nn.reshape(-1, 3); out = np.ones(n, np.float32); eps = dist * 0.012
    for i, v in enumerate(ob.data.vertices):
        N = Vector(nn[i]);
        if N.length < 0.5: N = Vector((0, 0, 1))
        q = Vector((0, 0, 1)).rotation_difference(N); o0 = v.co + N * eps; hit = 0.0
        for h in H:
            d = q @ Vector(h); t = bvh.ray_cast(o0, d, dist)[3]; k = 0.0
            if t is not None: k = 1.0 - (t / dist) ** 1.5
            if ground is not None and d.z < -1e-3:
                tg = (ground - o0.z) / d.z
                if 0 <= tg < dist: k = max(k, 0.6 * (1.0 - tg / dist))
            hit += k
        out[i] = max(0.0, 1.0 - hit / samples) ** power
    c = get_attr(ob, 'Col'); c[:, 3] = out; put_attr(ob, 'Col', c); return out

def fbm(p, freq=1.0, oct=4, seed=0.0):
    p = np.asarray(p, float); out = np.empty(len(p))
    for i, q in enumerate(p): out[i] = mnoise.fractal(Vector((q[0] * freq + seed * 17.1, q[1] * freq + seed * 3.7, q[2] * freq - seed * 9.3)), 1.0, 2.0, oct)
    return out  # about -1..1

def srgb(h):
    """'#rrggbb' -> linear colour"""
    h = h.lstrip('#'); c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def smooth(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): return np.asarray(a) * (1 - t) + np.asarray(b) * t

def loft(rings, close_start=True, close_end=True):
    """rings: a list of loops (all with M points, game's system). Returns (verts, faces); faces point outwards when the loops run COUNTERCLOCKWISE seen from +Z and are ordered by INCREASING z."""
    M = len(rings[0]); V = np.concatenate(rings, 0); F = []
    for i in range(len(rings) - 1):
        for j in range(M): a, b = i * M + j, i * M + (j + 1) % M; F.append((a, b, b + M, a + M))
    V = list(V)
    if close_start: c = len(V); V.append(np.mean(rings[0], 0)); F += [(c, (j + 1) % M, j) for j in range(M)]
    if close_end: c = len(V); V.append(np.mean(rings[-1], 0)); k = (len(rings) - 1) * M; F += [(c, k + j, k + (j + 1) % M) for j in range(M)]
    return np.array(V), F

def tube(path, radii, seg=8, cap=True, up=(0.13, 1, 0.21)):
    """A tube along a curve: path (K,3), radii (K,) -> (verts, faces). For coral branches, hoses and tentacles."""
    P = np.asarray(path, float); K = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    n = np.cross(T[0], up); n /= np.linalg.norm(n) + 1e-9; rings = []; a = np.arange(seg) / seg * 2 * np.pi
    for i in range(K):
        n = n - T[i] * np.dot(n, T[i]); n /= np.linalg.norm(n) + 1e-9; b = np.cross(T[i], n); rings.append(P[i] + radii[i] * (np.cos(a)[:, None] * n + np.sin(a)[:, None] * b))
    return loft(rings, cap, cap)

def merge(parts):
    """[(verts, faces, col, mat), ...] -> merged into one"""
    V, F, C, M, o = [], [], [], [], 0
    for v, f, c, m in parts:
        n = len(v); V.append(np.asarray(v, float)); F += [tuple(i + o for i in q) for q in f]
        C.append(np.broadcast_to(np.asarray(c, float), (n, 3))); M.append(np.broadcast_to(np.asarray(m, float), (n, 4))); o += n
    return np.concatenate(V), F, np.concatenate(C), np.concatenate(M)

def export(path, obs=None, skins=False):
    bpy.ops.object.select_all(action='DESELECT')
    for o in (obs or [o for o in bpy.context.scene.objects if o.type == 'MESH']): o.hide_set(False); o.select_set(True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=not skins, export_attributes=True, export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True, export_normals=True, export_tangents=False, export_texcoords=False, export_materials='NONE', export_animations=False, export_skins=skins, export_morph=False, export_extras=True)
    print('EXPORTED', path, os.path.getsize(path) // 1024, 'KB')

def preview(path, obs=None, views=(('3q', 35, 15), ('side', 90, 0), ('top', 0, 85), ('front', 0, 5)), size=(1400, 900), bg='#1b5f8c', dist=None, target=None, cols=2, fov=28):
    """Photographs several angles and joins them into ONE picture. Each angle: (name, angle around the vertical axis from +Z (0 = looking straight at the nose, 90 = from +X), elevation)."""
    sc = bpy.context.scene; mat = bpy.data.materials.new('pv'); mat.use_nodes = True; nt = mat.node_tree; bs = nt.nodes['Principled BSDF']
    at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'Col'; mt = nt.nodes.new('ShaderNodeAttribute'); mt.attribute_name = '_MAT'; mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs['Factor'].default_value = 1
    nt.links.new(at.outputs['Color'], mx.inputs[6]); nt.links.new(at.outputs['Alpha'], mx.inputs[7]); nt.links.new(mx.outputs[2], bs.inputs['Base Color']); sp = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(mt.outputs['Color'], sp.inputs['Color']); nt.links.new(sp.outputs[0], bs.inputs['Roughness'])
    show = obs or [o for o in sc.objects if o.type == 'MESH']
    for o in [o for o in sc.objects if o.type == 'MESH']: o.hide_render = o not in show
    for o in show: o.data.materials.clear(); o.data.materials.append(mat)
    pts = np.concatenate([to_g(np.array([o.matrix_world @ v.co for v in o.data.vertices])) for o in show]); lo, hi = pts.min(0), pts.max(0); c = np.array(target) if target is not None else (lo + hi) / 2; R = np.linalg.norm(hi - lo) / 2
    w = bpy.data.worlds.new('pv'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (*srgb(bg), 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.9
    for (d, e, col) in (((-0.5, -0.75, -0.6), 4.2, (1, 0.96, 0.88)), ((0.7, 0.4, 0.5), 0.7, (0.45, 0.75, 1))):
        L = bpy.data.lights.new('pv', 'SUN'); L.energy = e; L.color = col; L.angle = 0.05; lo_ = bpy.data.objects.new('pv', L); lo_.rotation_mode = 'QUATERNION'; lo_.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(to_b(np.array(d)))); sc.collection.objects.link(lo_)
    cam = bpy.data.cameras.new('pv'); cam.angle = math.radians(fov); co = bpy.data.objects.new('pv', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = 0.001; cam.clip_end = 1000
    sc.render.engine = 'BLENDER_EEVEE'; rows = math.ceil(len(views) / cols); W, H = size[0] // cols, size[1] // rows; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.image_settings.file_format = 'PNG'; sc.view_settings.view_transform = 'AgX'
    D = dist or R / math.sin(math.radians(fov) / 2) * 1.05; sheet = np.zeros((rows * H, cols * W, 4), np.float32)
    for i, (nm, az, el) in enumerate(views):
        a, e = math.radians(az), math.radians(el); d = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]); p = Vector(to_b(c + d * D)); co.location = p; co.rotation_mode = 'QUATERNION'; co.rotation_quaternion = (Vector(to_b(c)) - p).to_track_quat('-Z', 'Y')
        tmp = path + f'.{i}.png'; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(tmp); a_ = np.zeros(W * H * 4, np.float32); im.pixels.foreach_get(a_); r, cc = i // cols, i % cols; y0 = (rows - 1 - r) * H; sheet[y0:y0 + H, cc * W:(cc + 1) * W] = a_.reshape(H, W, 4); bpy.data.images.remove(im); os.remove(tmp)
    im = bpy.data.images.new('sheet', cols * W, rows * H); im.pixels.foreach_set(sheet.ravel()); im.filepath_raw = path; im.file_format = 'PNG'; im.save(); print('PICTURE', path)
    for o in [o for o in sc.objects if o.name.startswith('pv')]: bpy.data.objects.remove(o)
    for o in show: o.data.materials.clear()
