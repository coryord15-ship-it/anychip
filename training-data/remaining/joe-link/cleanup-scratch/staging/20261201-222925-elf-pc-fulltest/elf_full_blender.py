#!/usr/bin/env python3
"""Coded build: elf warrior from Cory's reference painting (single front view).
The code is the asset -- every dimension is a named parameter below.
Run: blender --background --python build.py -- <mode> [params.json]
Modes: silhouette | look | export
"""
import bpy, json, math, sys
from mathutils import Vector

# ---------------- parameters (meters; character 1.80 m, faces -Y, +X = image right)
P = dict(
    height=1.80,
    head_c=(0.0, 0.0, 1.665), head_r=(0.105, 0.100, 0.125),
    neck_z=(1.50, 1.58), neck_r=0.050,
    torso_rings=[  # (z, rx) cuirass profile; ry = rx * torso_depth
        (0.94, 0.175), (1.02, 0.160), (1.15, 0.148), (1.26, 0.180),
        (1.36, 0.195), (1.46, 0.170), (1.53, 0.085), (1.56, 0.062)],
    torso_depth=0.74,
    pauldron_c=(0.262, 1.462), pauldron_r=(0.150, 0.135, 0.120),
    shoulder=(0.235, 1.455),
    elbow_R=(-0.315, 1.13), wrist_R=(-0.335, 0.80),
    elbow_L=(0.315, 1.15),  wrist_L=(0.300, 0.86),
    hip_x=0.098, hip_z=0.99, knee_x=0.108, knee_z=0.52, ankle_x=0.112, ankle_z=0.10,
    skirt_rings=[  # (z, rx); ry = rx * skirt_depth
        (1.04, 0.190), (0.86, 0.335), (0.68, 0.460), (0.46, 0.505),
        (0.26, 0.530), (0.10, 0.545), (0.045, 0.550)],
    skirt_depth=0.80, skirt_open_deg=64.0, skirt_ripple=0.030,
    panel_w=0.170, panel_top=1.00, panel_bot=0.14,
    sword_hand=(-0.335, -0.185, 0.78), sword_tip=(-0.851, -0.185, 0.108),
    shield_c=(0.445, -0.150, 0.905), shield_w=0.470, shield_h_top=0.50, shield_h_bot=0.52,
    hair_back_c=(0.0, 0.058, 1.455), hair_back_r=(0.128, 0.088, 0.335),
    ear_base=(0.108, 1.685), ear_tip=(0.168, 1.775),
    cam=(0.023, -3.0, 0.984), ortho=1.967,
)

def load_params():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    mode = argv[0] if argv else 'silhouette'
    if len(argv) > 1:
        with open(argv[1]) as f:
            P.update(json.load(f))
    return mode

# ---------------- material helpers
MATS = {}
def mat(name, color, metallic=0.0, rough=0.6, emit=None, emit_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = rough
    if emit is not None:
        bsdf.inputs['Emission Color'].default_value = (*emit, 1.0)
        bsdf.inputs['Emission Strength'].default_value = emit_str
    MATS[name] = m
    return m

def build_materials():
    mat('armor', (0.115, 0.125, 0.105), metallic=0.75, rough=0.42)
    mat('armor_edge', (0.30, 0.27, 0.16), metallic=0.9, rough=0.35)
    mat('cloth', (0.030, 0.115, 0.055), metallic=0.0, rough=0.9)
    mat('leather', (0.10, 0.07, 0.045), metallic=0.0, rough=0.8)
    mat('skin', (0.80, 0.60, 0.46), metallic=0.0, rough=0.65)
    mat('hair', (0.78, 0.80, 0.84), metallic=0.25, rough=0.5)
    mat('gem', (0.05, 0.9, 0.3), metallic=0.0, rough=0.2, emit=(0.1, 1.0, 0.35), emit_str=2.4)
    mat('blade', (0.35, 0.95, 0.55), metallic=0.4, rough=0.25, emit=(0.25, 1.0, 0.45), emit_str=1.6)
    mat('shield_face', (0.13, 0.115, 0.095), metallic=0.6, rough=0.5)
    mat('white', (1, 1, 1), emit=(1, 1, 1), emit_str=1.0)

# ---------------- geometry helpers
def assign(obj, material):
    if material:
        obj.data.materials.append(MATS[material])
    return obj

def ball(name, c, r, material):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, location=c)
    o = bpy.context.object; o.name = name; o.scale = r
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for p in o.data.polygons: p.use_smooth = True
    return assign(o, material)

def limb(name, a, b, r1, r2, material, verts=14):
    """Tapered cylinder from point a to point b (3-tuples)."""
    a, b = Vector(a), Vector(b)
    d = b - a; L = d.length
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2,
                                    depth=L, location=(a + b) / 2)
    o = bpy.context.object; o.name = name
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    for p in o.data.polygons: p.use_smooth = True
    return assign(o, material)

def lathe(name, rings, depth_ratio, material, segments=28,
          phi_lo=0.0, phi_hi=2 * math.pi, ripple=0.0, cx=0.0):
    """Surface of revolution with elliptical rings. rings=[(z, rx)...]."""
    import bmesh
    verts, faces = [], []
    n = len(rings)
    full = abs((phi_hi - phi_lo) - 2 * math.pi) < 1e-6
    cols = segments if full else segments + 1
    for i, ring in enumerate(rings):
        z, rx = ring[0], ring[1]
        rcx = ring[2] if len(ring) > 2 else cx
        ry = rx * depth_ratio
        for j in range(cols):
            t = j / segments
            phi = phi_lo + (phi_hi - phi_lo) * t
            r = rx * (1.0 + ripple * math.sin(phi * 7.0)) if ripple else rx
            verts.append((rcx + r * math.cos(phi), r * 0 + ry * math.sin(phi), z))
    for i in range(n - 1):
        for j in range(segments):
            j2 = (j + 1) % cols if full else j + 1
            if not full and j == segments - 1 + 1: continue
            a = i * cols + j; b = i * cols + j2
            c = (i + 1) * cols + j2; d = (i + 1) * cols + j
            if full or j < segments:
                faces.append((a, b, c, d))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces); me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    for p in me.polygons: p.use_smooth = True
    return assign(o, material)

def gem(name, c, r, sy=0.55):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=c)
    o = bpy.context.object; o.name = name; o.scale = (1.0, sy, 1.35)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return assign(o, 'gem')

def box(name, c, dims, material, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=c)
    o = bpy.context.object; o.name = name; o.dimensions = dims; o.rotation_euler = rot
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return assign(o, material)

# ---------------- build
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_materials()

    # torso / cuirass
    lathe('cuirass', P['torso_rings'], P['torso_depth'], 'armor')
    limb('neck', (0, 0, P['neck_z'][0]), (0, 0, P['neck_z'][1]), P['neck_r'], P['neck_r'] * 0.9, 'skin')
    # collar
    bpy.ops.mesh.primitive_torus_add(major_radius=0.085, minor_radius=0.020,
                                     major_segments=24, minor_segments=10, location=(0, 0, 1.545))
    collar = bpy.context.object; collar.name = 'collar'; collar.scale = (1, 0.8, 0.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign(collar, 'armor_edge')
    gem('chest_gem', (0, -0.148, 1.285), 0.030)

    # head, ears, hair
    ball('head', P['head_c'], P['head_r'], 'skin')
    ball('jaw', (0, -0.018, 1.585), (0.082, 0.082, 0.075), 'skin')
    ex, ez = P['ear_base']; tx, tz = P['ear_tip']
    limb('ear_R', (-ex, 0, ez), (-tx, 0, tz), 0.020, 0.001, 'skin')
    limb('ear_L', (ex, 0, ez), (tx, 0, tz), 0.020, 0.001, 'skin')
    ball('hair_cap', (0, 0.014, 1.678), (0.118, 0.108, 0.120), 'hair')
    ball('hair_back', P['hair_back_c'], P['hair_back_r'], 'hair')
    for s in (-1, 1):
        limb(f'hair_strand_{s}', (s * 0.098, -0.070, 1.60), (s * 0.105, -0.080, 1.28),
             0.030, 0.015, 'hair')
    # long hair falling beside the arms (fills the silhouette wedges)
    limb('hair_fall_R', (-0.145, -0.020, 1.54), (-0.190, -0.020, 1.02), 0.060, 0.048, 'hair')
    limb('hair_fall_L', (0.150, 0.055, 1.54), (0.232, 0.045, 1.04), 0.058, 0.044, 'hair')

    # pauldrons + spikes
    for s, tag in ((-1, 'R'), (1, 'L')):
        cx, cz = s * P['pauldron_c'][0], P['pauldron_c'][1]
        ball(f'pauldron_{tag}', (cx, 0, cz), P['pauldron_r'], 'armor')
        gem(f'pauldron_gem_{tag}', (s * 0.205, -0.105, 1.475), 0.024)
        for k, (dx, dz, tl) in enumerate([(0.0, 0.06, 0.038), (0.05, 0.045, 0.032), (0.095, 0.015, 0.026)]):
            limb(f'spike_{tag}_{k}', (cx + s * dx, 0, cz + dz),
                 (cx + s * (dx + 0.02), 0, cz + dz + tl), 0.016, 0.001, 'armor_edge')

    # arms
    sx, sz = P['shoulder']
    for s, tag, elb, wri in ((-1, 'R', P['elbow_R'], P['wrist_R']), (1, 'L', P['elbow_L'], P['wrist_L'])):
        limb(f'upperarm_{tag}', (s * sx, 0, sz), (elb[0], -0.01, elb[1]), 0.054, 0.046, 'armor')
        limb(f'forearm_{tag}', (elb[0], -0.01, elb[1]), (wri[0], -0.03, wri[1]), 0.046, 0.038, 'armor')
        limb(f'gauntlet_{tag}', (wri[0], -0.03, wri[1] + 0.07), (wri[0], -0.035, wri[1] - 0.015),
             0.040, 0.048, 'armor_edge')
        ball(f'hand_{tag}', (wri[0], -0.04, wri[1] - 0.03), (0.042, 0.040, 0.052), 'leather')

    # legs + boots
    for s, tag in ((-1, 'R'), (1, 'L')):
        limb(f'thigh_{tag}', (s * P['hip_x'], 0, P['hip_z']), (s * P['knee_x'], -0.01, P['knee_z']),
             0.088, 0.062, 'armor')
        limb(f'shin_{tag}', (s * P['knee_x'], -0.01, P['knee_z']), (s * P['ankle_x'], -0.01, P['ankle_z']),
             0.060, 0.040, 'armor')
        gem(f'knee_gem_{tag}', (s * P['knee_x'], -0.062, P['knee_z']), 0.020)
        box(f'boot_{tag}', (s * P['ankle_x'], -0.055, 0.045), (0.105, 0.27, 0.09), 'leather')

    # skirt: lathe with front opening (front = -Y, phi=-90deg)
    op = math.radians(P['skirt_open_deg']) / 2
    lathe('skirt', P['skirt_rings'], P['skirt_depth'], 'cloth', segments=40,
          phi_lo=-math.pi / 2 + op, phi_hi=3 * math.pi / 2 - op, ripple=P['skirt_ripple'])
    # hem shaping: sides ride up, back/center hang low (torn walking hem)
    skirt_obj = bpy.context.scene.objects['skirt']
    zmin = min(v.co.z for v in skirt_obj.data.vertices)
    for v in skirt_obj.data.vertices:
        if v.co.z < zmin + 0.02:
            phi = math.atan2(v.co.y / max(P['skirt_depth'], 0.01), v.co.x)
            v.co.z += 0.030 * abs(math.cos(phi)) ** 1.5
    # center front hanging panel
    box('front_panel', (0, -0.205, (P['panel_top'] + P['panel_bot']) / 2),
        (P['panel_w'], 0.016, P['panel_top'] - P['panel_bot']), 'cloth', rot=(math.radians(4), 0, 0))
    # waistband
    bpy.ops.mesh.primitive_torus_add(major_radius=0.180, minor_radius=0.024,
                                     major_segments=28, minor_segments=10, location=(0, 0, 1.035))
    wb = bpy.context.object; wb.name = 'waistband'; wb.scale = (1, P['skirt_depth'], 0.7)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign(wb, 'armor_edge')
    gem('waist_gem', (0, -0.165, 1.02), 0.026)

    build_sword()
    build_shield()

def build_sword():
    h = Vector(P['sword_hand']); t = Vector(P['sword_tip'])
    d = t - h; L = d.length; dn = d.normalized()
    # blade: tapered spike from guard to tip (grip end at hand, guard 0.12 along)
    guard_c = h + dn * 0.105
    mid = h + dn * (0.105 + L * 0.38)
    blade1 = limb('blade_a', tuple(guard_c), tuple(mid), 0.040, 0.032, 'blade', verts=4)
    blade2 = limb('blade', tuple(mid), tuple(t), 0.032, 0.001, 'blade', verts=4)
    for b in (blade1, blade2):
        for v in b.data.vertices:
            v.co.y *= 0.16
    limb('grip', tuple(h - dn * 0.10), tuple(guard_c), 0.016, 0.016, 'leather')
    # crossguard: horizontal bar perpendicular-ish (along X, slight sweep)
    gc = guard_c
    box('guard', tuple(gc), (0.14, 0.026, 0.036), 'armor_edge',
        rot=(0, math.atan2(d.x, d.z) * 0.0, math.atan2(-d.x, -d.z) * 0.15))
    gem('guard_gem', tuple(h - dn * 0.115), 0.022)

def build_shield():
    import bmesh
    cx, cy, cz = P['shield_c']
    hw = P['shield_w'] / 2; top = P['shield_h_top']; bot = P['shield_h_bot']
    outline = [(-hw * 0.68, top), (hw * 0.68, top), (hw * 0.86, top * 0.82), (hw * 0.97, top * 0.55), (hw * 0.85, -bot * 0.15),
               (hw * 0.62, -bot * 0.62), (0.0, -bot), (-hw * 0.62, -bot * 0.62),
               (-hw * 0.85, -bot * 0.15), (-hw * 0.97, top * 0.55), (-hw * 0.86, top * 0.82)]
    def make_shield(name, scale, depth, y_off, material):
        verts = [(x * scale, 0.0, z * scale) for x, z in outline]
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], [list(range(len(verts)))]); me.update()
        o = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(o)
        # bend: front bulges toward -Y at center
        for v in me.vertices:
            v.co.y = -0.045 * (1 - (v.co.x / (hw * scale)) ** 2) + y_off
        bpy.context.view_layer.objects.active = o; o.select_set(True)
        sol = o.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = depth
        bpy.ops.object.modifier_apply(modifier='sol')
        o.select_set(False)
        o.location = (cx, cy, cz)
        o.rotation_euler = (math.radians(-4), math.radians(-11), 0)
        return assign(o, material)
    make_shield('shield_rim', 1.05, 0.020, 0.012, 'armor_edge')
    make_shield('shield', 1.0, 0.030, 0.0, 'shield_face')
    gem('shield_gem', (cx - 0.01, cy - 0.075, cz + 0.02), 0.052)

# ---------------- render / export
def setup_camera():
    cam_data = bpy.data.cameras.new('cam'); cam_data.type = 'ORTHO'
    cam_data.ortho_scale = P['ortho']
    cam = bpy.data.objects.new('cam', cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = P['cam']
    cam.rotation_euler = (math.pi / 2, 0, 0)  # look along +Y
    bpy.context.scene.camera = cam
    return cam

def render_silhouette(path):
    white = MATS['white']
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            o.data.materials.clear(); o.data.materials.append(white)
    sc = bpy.context.scene
    try: sc.render.engine = 'BLENDER_EEVEE_NEXT'
    except Exception: sc.render.engine = 'BLENDER_EEVEE'
    sc.render.film_transparent = True
    sc.render.resolution_x = 1024; sc.render.resolution_y = 1024
    sc.render.filepath = path
    sc.world = bpy.data.worlds.new('w'); sc.world.use_nodes = True
    bpy.ops.render.render(write_still=True)

def render_look(path):
    sc = bpy.context.scene
    try: sc.render.engine = 'BLENDER_EEVEE_NEXT'
    except Exception: sc.render.engine = 'BLENDER_EEVEE'
    sc.render.film_transparent = False
    sc.render.resolution_x = 1024; sc.render.resolution_y = 1024
    w = bpy.data.worlds.new('w'); w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (0.05, 0.07, 0.05, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = 0.7
    sc.world = w
    sun_d = bpy.data.lights.new('sun', 'SUN'); sun_d.energy = 3.0
    sun = bpy.data.objects.new('sun', sun_d); bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    fill_d = bpy.data.lights.new('fill', 'AREA'); fill_d.energy = 500; fill_d.shape = 'DISK'; fill_d.size = 3
    fill = bpy.data.objects.new('fill', fill_d); bpy.context.collection.objects.link(fill)
    fill.location = (2.5, -2.0, 1.6); fill.rotation_euler = (math.radians(70), 0, math.radians(40))
    cam = bpy.context.scene.camera
    cam.location = (0.55, -3.1, 1.05); cam.rotation_euler = (math.radians(88), 0, math.radians(10))
    cam.data.type = 'PERSP'; cam.data.lens = 55
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)



# ================= PC full-test main =================
import os, sys, json, time, traceback
from collections import Counter


def topo(obj):
    c = Counter(len(p.vertices) for p in obj.data.polygons)
    return {'faces': sum(c.values()), 'quads': c.get(4, 0),
            'tris': c.get(3, 0),
            'ngons': sum(v for k, v in c.items() if k > 4)}


def totals():
    t = Counter()
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            t.update(topo(o))
    return dict(t)


def find_qremeshify():
    mods, ops = [], []
    try:
        import addon_utils
        for m in addon_utils.modules():
            if 'qremesh' in m.__name__.lower():
                mods.append(m.__name__)
    except Exception:
        pass
    for cat in dir(bpy.ops):
        try:
            for op in dir(getattr(bpy.ops, cat)):
                if 'qremesh' in op.lower():
                    ops.append((cat, op))
        except Exception:
            pass
    return mods, ops


def try_install_qremeshify(zip_path):
    """Install + enable from the release zip. Returns status dict."""
    st = {'zip': zip_path, 'installed': False, 'enabled': False,
          'error': None}
    if not zip_path or not os.path.exists(zip_path):
        st['error'] = 'zip missing'
        return st
    try:
        r = bpy.ops.preferences.addon_install(filepath=zip_path)
        st['installed'] = 'FINISHED' in r
    except Exception as e:
        st['error'] = 'install: ' + str(e)[:300]
        return st
    # enable every module whose name smells like qremeshify
    try:
        import addon_utils
        cands = [m.__name__ for m in addon_utils.modules()
                 if 'qremesh' in m.__name__.lower()
                 or 'remeshify' in m.__name__.lower()]
        st['candidates'] = cands
        for name in cands:
            try:
                addon_utils.enable(name, default_set=False)
            except Exception as e:
                st['error'] = 'enable %s: %s' % (name, str(e)[:200])
        mods, ops = find_qremeshify()
        st['enabled'] = bool(ops)
        st['ops'] = ['%s.%s' % o for o in ops]
    except Exception as e:
        st['error'] = 'introspect: ' + str(e)[:300]
    return st


def remesh_qremeshify(obj, cat_op):
    cat, op = cat_op
    before = {o.name for o in bpy.context.scene.objects}
    topo_pre = topo(obj)
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    getattr(getattr(bpy.ops, cat), op)()
    new = [o for o in bpy.context.scene.objects
           if o.name not in before and o.type == 'MESH']
    if not new:
        if topo(obj) != topo_pre:
            return obj, 'inplace'
        return None, None
    r = new[0]
    name = obj.name
    mats = list(obj.data.materials)
    bpy.data.objects.remove(obj, do_unlink=True)
    r.name = name
    if mats and not r.data.materials:
        for m in mats:
            r.data.materials.append(m)
    return r, 'new'


def drape_skirt():
    """Same drape as the VM lane: GarmentCode-pattern profile cloth,
    pinned waist, floor collision, 60 frames, baked."""
    import math as _math
    lathe = bpy.context.scene.objects.get('skirt')
    if lathe:
        bpy.data.objects.remove(lathe, do_unlink=True)
    rings = [(1.045, 0.196), (0.95, 0.252), (0.86, 0.346),
             (0.77, 0.402), (0.68, 0.475), (0.59, 0.494),
             (0.50, 0.512), (0.41, 0.524), (0.32, 0.535),
             (0.23, 0.543), (0.14, 0.550), (0.05, 0.557)]
    depth = P['skirt_depth']
    op = _math.radians(P['skirt_open_deg']) / 2
    SEG = 56
    verts, faces = [], []
    for ri, (z, rx) in enumerate(rings):
        for si in range(SEG):
            phi = (-_math.pi / 2 + op) + (2 * _math.pi - 2 * op) \
                * si / (SEG - 1)
            verts.append((rx * _math.cos(phi),
                          depth * rx * _math.sin(phi), z))
    for ri in range(len(rings) - 1):
        for si in range(SEG - 1):
            a = ri * SEG + si
            faces.append((a, a + 1, a + SEG + 1, a + SEG))
    me = bpy.data.meshes.new('skirt_cloth')
    me.from_pydata(verts, [], faces)
    me.update()
    cloth = bpy.data.objects.new('skirt', me)
    bpy.context.collection.objects.link(cloth)
    mat = bpy.data.materials.get('cloth')
    if mat:
        me.materials.append(mat)
    vg = cloth.vertex_groups.new(name='pin')
    vg.add(list(range(SEG)), 1.0, 'REPLACE')
    for name in ('cuirass', 'thigh_R', 'thigh_L', 'shin_R', 'shin_L',
                 'front_panel'):
        o = bpy.context.scene.objects.get(name)
        if o and o.type == 'MESH':
            bpy.context.view_layer.objects.active = o
            m = o.modifiers.new('coll', 'COLLISION')
            m.settings.thickness_outer = 0.008
            m.settings.cloth_friction = 8.0
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = 'floor_collider'
    fm = floor.modifiers.new('coll', 'COLLISION')
    fm.settings.thickness_outer = 0.004
    bpy.context.view_layer.objects.active = cloth
    cm = cloth.modifiers.new('cloth', 'CLOTH')
    s = cm.settings
    s.quality = 10
    s.mass = 0.35
    s.tension_stiffness = 22.0
    s.compression_stiffness = 22.0
    s.shear_stiffness = 8.0
    s.bending_stiffness = 2.0
    s.vertex_group_mass = 'pin'
    s.pin_stiffness = 1.0
    cs = cm.collision_settings
    cs.use_collision = True
    cs.collision_quality = 4
    cs.distance_min = 0.012
    cs.use_self_collision = False
    cm.point_cache.frame_start = 1
    cm.point_cache.frame_end = 60
    for f in range(1, 61):
        bpy.context.scene.frame_set(f)
    bpy.context.scene.frame_set(60)
    bpy.context.view_layer.objects.active = cloth
    bpy.ops.object.modifier_apply(modifier='cloth')
    bpy.data.objects.remove(floor, do_unlink=True)
    zs = [v.co.z for v in cloth.data.vertices]
    return {'verts': len(cloth.data.vertices),
            'z_min': round(min(zs), 3), 'z_max': round(max(zs), 3)}


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    base, params_path = argv[0], argv[1]
    zip_path = argv[2] if len(argv) > 2 else ''
    with open(params_path) as f:
        P.update(json.load(f))
    results = {'blender_version': bpy.app.version_string, 'stages': {}}
    t00 = time.time()

    # build() does its own factory reset + materials + sword + shield;
    # the addon install MUST come after it or the reset unloads the addon.
    t = time.time()
    build()
    results['stages']['build_s'] = round(time.time() - t, 1)
    results['topo_before'] = totals()

    t = time.time()
    results['drape'] = drape_skirt()
    results['stages']['drape_s'] = round(time.time() - t, 1)
    results['topo_draped'] = totals()

    t = time.time()
    results['qremeshify_install'] = try_install_qremeshify(zip_path)
    results['stages']['install_s'] = round(time.time() - t, 1)
    mods, ops = find_qremeshify()
    # prefer the actual remesh operator over settings/variant ops
    ops.sort(key=lambda o: 0 if o[1] in ('remesh', 'qremeshify')
             else 1)
    results['qremeshify_modules'] = mods
    results['qremeshify_ops'] = ['%s.%s' % o for o in ops]
    qr_ops = ops

    setup_camera()
    t = time.time()
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(base, 'elf_full.glb'),
        export_format='GLB')
    render_look(os.path.join(base, 'look_full.png'))
    results['stages']['export_look_s'] = round(time.time() - t, 1)

    render_silhouette(os.path.join(base, 'silhouette_full_pre.png'))

    targets = {'cuirass': 1200, 'skirt': 1600, 'pauldron_R': 600,
               'pauldron_L': 600, 'head': 900, 'hair_back': 600,
               'shield': 500}
    routes, rtopo = {}, {}
    t = time.time()
    for name, target in targets.items():
        obj = bpy.context.scene.objects.get(name)
        if obj is None:
            routes[name] = 'missing'
            continue
        done = None
        if qr_ops:
            try:
                r, how = remesh_qremeshify(obj, qr_ops[0])
                if r is not None:
                    done = ('qremeshify' if how == 'new'
                            else 'qremeshify_inplace', topo(r))
            except Exception as e:
                print('qremeshify failed on', name, str(e)[:200])
        if done is None:
            try:
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.quadriflow_remesh(
                    mode='FACES', target_faces=target,
                    use_mesh_symmetry=False, use_preserve_sharp=False,
                    use_preserve_boundary=False)
                done = ('quadriflow', topo(obj))
            except Exception as e:
                done = ('failed', str(e)[:160])
        routes[name], rtopo[name] = done[0], done[1]
    results['remesh_route'] = routes
    results['remesh_topo'] = rtopo
    results['stages']['remesh_s'] = round(time.time() - t, 1)
    results['topo_after'] = totals()

    render_silhouette(os.path.join(base, 'silhouette_full_post.png'))
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(base, 'elf_full_remesh.blend'))
    results['total_s'] = round(time.time() - t00, 1)
    with open(os.path.join(base, 'full_results.json'), 'w') as f:
        json.dump(results, f, indent=1)
    print('FULL_RESULTS: ' + json.dumps(results))


try:
    main()
except Exception:
    traceback.print_exc()
    raise
