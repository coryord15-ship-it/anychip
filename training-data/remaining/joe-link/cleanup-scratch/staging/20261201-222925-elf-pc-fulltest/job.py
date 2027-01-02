#!/usr/bin/env python3
"""Joe Link job: elf FULL test on the PC lane -- QRemeshify install
attempt, coded build, cloth drape, QRemeshify-first remesh, export.
Self-contained; writes only inside its own job folder (plus Blender's
own user addon dir if the QRemeshify install succeeds)."""
import ctypes, glob, hashlib, json, os, shutil, subprocess, sys, time
import urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
START = time.time()
PARAMS = {'ear_base': [0.105, 1.69], 'ear_tip': [0.148, 1.738], 'elbow_L': [0.335, 1.15], 'elbow_R': [-0.29, 1.13], 'hair_back_r': [0.145, 0.088, 0.335], 'pauldron_c': [0.205, 1.445], 'pauldron_r': [0.105, 0.115, 0.068], 'shield_c': [0.38, -0.15, 0.77], 'shield_h_bot': 0.495, 'shield_h_top': 0.485, 'shield_w': 0.44, 'skirt_rings': [[1.04, 0.205, 0], [0.86, 0.375, 0], [0.68, 0.435, 0], [0.46, 0.475, 0.005], [0.26, 0.545, 0.035], [0.1, 0.55, 0.01], [0.015, 0.535, 0.01], [0.0, 0.555, 0.01]], 'skirt_ripple': 0.05, 'sword_hand': [-0.32, -0.185, 0.78], 'sword_tip': [-0.851, -0.185, 0.125], 'torso_rings': [[0.94, 0.175], [1.02, 0.168], [1.15, 0.158], [1.26, 0.18], [1.36, 0.195], [1.46, 0.17], [1.53, 0.085], [1.56, 0.062]], 'wrist_R': [-0.32, 0.8]}
BLENDER_SCRIPT = '#!/usr/bin/env python3\n"""Coded build: elf warrior from Cory\'s reference painting (single front view).\nThe code is the asset -- every dimension is a named parameter below.\nRun: blender --background --python build.py -- <mode> [params.json]\nModes: silhouette | look | export\n"""\nimport bpy, json, math, sys\nfrom mathutils import Vector\n\n# ---------------- parameters (meters; character 1.80 m, faces -Y, +X = image right)\nP = dict(\n    height=1.80,\n    head_c=(0.0, 0.0, 1.665), head_r=(0.105, 0.100, 0.125),\n    neck_z=(1.50, 1.58), neck_r=0.050,\n    torso_rings=[  # (z, rx) cuirass profile; ry = rx * torso_depth\n        (0.94, 0.175), (1.02, 0.160), (1.15, 0.148), (1.26, 0.180),\n        (1.36, 0.195), (1.46, 0.170), (1.53, 0.085), (1.56, 0.062)],\n    torso_depth=0.74,\n    pauldron_c=(0.262, 1.462), pauldron_r=(0.150, 0.135, 0.120),\n    shoulder=(0.235, 1.455),\n    elbow_R=(-0.315, 1.13), wrist_R=(-0.335, 0.80),\n    elbow_L=(0.315, 1.15),  wrist_L=(0.300, 0.86),\n    hip_x=0.098, hip_z=0.99, knee_x=0.108, knee_z=0.52, ankle_x=0.112, ankle_z=0.10,\n    skirt_rings=[  # (z, rx); ry = rx * skirt_depth\n        (1.04, 0.190), (0.86, 0.335), (0.68, 0.460), (0.46, 0.505),\n        (0.26, 0.530), (0.10, 0.545), (0.045, 0.550)],\n    skirt_depth=0.80, skirt_open_deg=64.0, skirt_ripple=0.030,\n    panel_w=0.170, panel_top=1.00, panel_bot=0.14,\n    sword_hand=(-0.335, -0.185, 0.78), sword_tip=(-0.851, -0.185, 0.108),\n    shield_c=(0.445, -0.150, 0.905), shield_w=0.470, shield_h_top=0.50, shield_h_bot=0.52,\n    hair_back_c=(0.0, 0.058, 1.455), hair_back_r=(0.128, 0.088, 0.335),\n    ear_base=(0.108, 1.685), ear_tip=(0.168, 1.775),\n    cam=(0.023, -3.0, 0.984), ortho=1.967,\n)\n\ndef load_params():\n    argv = sys.argv[sys.argv.index(\'--\') + 1:] if \'--\' in sys.argv else []\n    mode = argv[0] if argv else \'silhouette\'\n    if len(argv) > 1:\n        with open(argv[1]) as f:\n            P.update(json.load(f))\n    return mode\n\n# ---------------- material helpers\nMATS = {}\ndef mat(name, color, metallic=0.0, rough=0.6, emit=None, emit_str=0.0):\n    m = bpy.data.materials.new(name)\n    m.use_nodes = True\n    bsdf = m.node_tree.nodes[\'Principled BSDF\']\n    bsdf.inputs[\'Base Color\'].default_value = (*color, 1.0)\n    bsdf.inputs[\'Metallic\'].default_value = metallic\n    bsdf.inputs[\'Roughness\'].default_value = rough\n    if emit is not None:\n        bsdf.inputs[\'Emission Color\'].default_value = (*emit, 1.0)\n        bsdf.inputs[\'Emission Strength\'].default_value = emit_str\n    MATS[name] = m\n    return m\n\ndef build_materials():\n    mat(\'armor\', (0.115, 0.125, 0.105), metallic=0.75, rough=0.42)\n    mat(\'armor_edge\', (0.30, 0.27, 0.16), metallic=0.9, rough=0.35)\n    mat(\'cloth\', (0.030, 0.115, 0.055), metallic=0.0, rough=0.9)\n    mat(\'leather\', (0.10, 0.07, 0.045), metallic=0.0, rough=0.8)\n    mat(\'skin\', (0.80, 0.60, 0.46), metallic=0.0, rough=0.65)\n    mat(\'hair\', (0.78, 0.80, 0.84), metallic=0.25, rough=0.5)\n    mat(\'gem\', (0.05, 0.9, 0.3), metallic=0.0, rough=0.2, emit=(0.1, 1.0, 0.35), emit_str=2.4)\n    mat(\'blade\', (0.35, 0.95, 0.55), metallic=0.4, rough=0.25, emit=(0.25, 1.0, 0.45), emit_str=1.6)\n    mat(\'shield_face\', (0.13, 0.115, 0.095), metallic=0.6, rough=0.5)\n    mat(\'white\', (1, 1, 1), emit=(1, 1, 1), emit_str=1.0)\n\n# ---------------- geometry helpers\ndef assign(obj, material):\n    if material:\n        obj.data.materials.append(MATS[material])\n    return obj\n\ndef ball(name, c, r, material):\n    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, location=c)\n    o = bpy.context.object; o.name = name; o.scale = r\n    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n    for p in o.data.polygons: p.use_smooth = True\n    return assign(o, material)\n\ndef limb(name, a, b, r1, r2, material, verts=14):\n    """Tapered cylinder from point a to point b (3-tuples)."""\n    a, b = Vector(a), Vector(b)\n    d = b - a; L = d.length\n    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2,\n                                    depth=L, location=(a + b) / 2)\n    o = bpy.context.object; o.name = name\n    o.rotation_mode = \'QUATERNION\'\n    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())\n    for p in o.data.polygons: p.use_smooth = True\n    return assign(o, material)\n\ndef lathe(name, rings, depth_ratio, material, segments=28,\n          phi_lo=0.0, phi_hi=2 * math.pi, ripple=0.0, cx=0.0):\n    """Surface of revolution with elliptical rings. rings=[(z, rx)...]."""\n    import bmesh\n    verts, faces = [], []\n    n = len(rings)\n    full = abs((phi_hi - phi_lo) - 2 * math.pi) < 1e-6\n    cols = segments if full else segments + 1\n    for i, ring in enumerate(rings):\n        z, rx = ring[0], ring[1]\n        rcx = ring[2] if len(ring) > 2 else cx\n        ry = rx * depth_ratio\n        for j in range(cols):\n            t = j / segments\n            phi = phi_lo + (phi_hi - phi_lo) * t\n            r = rx * (1.0 + ripple * math.sin(phi * 7.0)) if ripple else rx\n            verts.append((rcx + r * math.cos(phi), r * 0 + ry * math.sin(phi), z))\n    for i in range(n - 1):\n        for j in range(segments):\n            j2 = (j + 1) % cols if full else j + 1\n            if not full and j == segments - 1 + 1: continue\n            a = i * cols + j; b = i * cols + j2\n            c = (i + 1) * cols + j2; d = (i + 1) * cols + j\n            if full or j < segments:\n                faces.append((a, b, c, d))\n    me = bpy.data.meshes.new(name)\n    me.from_pydata(verts, [], faces); me.update()\n    o = bpy.data.objects.new(name, me)\n    bpy.context.collection.objects.link(o)\n    for p in me.polygons: p.use_smooth = True\n    return assign(o, material)\n\ndef gem(name, c, r, sy=0.55):\n    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=c)\n    o = bpy.context.object; o.name = name; o.scale = (1.0, sy, 1.35)\n    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n    return assign(o, \'gem\')\n\ndef box(name, c, dims, material, rot=(0, 0, 0)):\n    bpy.ops.mesh.primitive_cube_add(location=c)\n    o = bpy.context.object; o.name = name; o.dimensions = dims; o.rotation_euler = rot\n    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n    return assign(o, material)\n\n# ---------------- build\ndef build():\n    bpy.ops.wm.read_factory_settings(use_empty=True)\n    build_materials()\n\n    # torso / cuirass\n    lathe(\'cuirass\', P[\'torso_rings\'], P[\'torso_depth\'], \'armor\')\n    limb(\'neck\', (0, 0, P[\'neck_z\'][0]), (0, 0, P[\'neck_z\'][1]), P[\'neck_r\'], P[\'neck_r\'] * 0.9, \'skin\')\n    # collar\n    bpy.ops.mesh.primitive_torus_add(major_radius=0.085, minor_radius=0.020,\n                                     major_segments=24, minor_segments=10, location=(0, 0, 1.545))\n    collar = bpy.context.object; collar.name = \'collar\'; collar.scale = (1, 0.8, 0.6)\n    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n    assign(collar, \'armor_edge\')\n    gem(\'chest_gem\', (0, -0.148, 1.285), 0.030)\n\n    # head, ears, hair\n    ball(\'head\', P[\'head_c\'], P[\'head_r\'], \'skin\')\n    ball(\'jaw\', (0, -0.018, 1.585), (0.082, 0.082, 0.075), \'skin\')\n    ex, ez = P[\'ear_base\']; tx, tz = P[\'ear_tip\']\n    limb(\'ear_R\', (-ex, 0, ez), (-tx, 0, tz), 0.020, 0.001, \'skin\')\n    limb(\'ear_L\', (ex, 0, ez), (tx, 0, tz), 0.020, 0.001, \'skin\')\n    ball(\'hair_cap\', (0, 0.014, 1.678), (0.118, 0.108, 0.120), \'hair\')\n    ball(\'hair_back\', P[\'hair_back_c\'], P[\'hair_back_r\'], \'hair\')\n    for s in (-1, 1):\n        limb(f\'hair_strand_{s}\', (s * 0.098, -0.070, 1.60), (s * 0.105, -0.080, 1.28),\n             0.030, 0.015, \'hair\')\n    # long hair falling beside the arms (fills the silhouette wedges)\n    limb(\'hair_fall_R\', (-0.145, -0.020, 1.54), (-0.190, -0.020, 1.02), 0.060, 0.048, \'hair\')\n    limb(\'hair_fall_L\', (0.150, 0.055, 1.54), (0.232, 0.045, 1.04), 0.058, 0.044, \'hair\')\n\n    # pauldrons + spikes\n    for s, tag in ((-1, \'R\'), (1, \'L\')):\n        cx, cz = s * P[\'pauldron_c\'][0], P[\'pauldron_c\'][1]\n        ball(f\'pauldron_{tag}\', (cx, 0, cz), P[\'pauldron_r\'], \'armor\')\n        gem(f\'pauldron_gem_{tag}\', (s * 0.205, -0.105, 1.475), 0.024)\n        for k, (dx, dz, tl) in enumerate([(0.0, 0.06, 0.038), (0.05, 0.045, 0.032), (0.095, 0.015, 0.026)]):\n            limb(f\'spike_{tag}_{k}\', (cx + s * dx, 0, cz + dz),\n                 (cx + s * (dx + 0.02), 0, cz + dz + tl), 0.016, 0.001, \'armor_edge\')\n\n    # arms\n    sx, sz = P[\'shoulder\']\n    for s, tag, elb, wri in ((-1, \'R\', P[\'elbow_R\'], P[\'wrist_R\']), (1, \'L\', P[\'elbow_L\'], P[\'wrist_L\'])):\n        limb(f\'upperarm_{tag}\', (s * sx, 0, sz), (elb[0], -0.01, elb[1]), 0.054, 0.046, \'armor\')\n        limb(f\'forearm_{tag}\', (elb[0], -0.01, elb[1]), (wri[0], -0.03, wri[1]), 0.046, 0.038, \'armor\')\n        limb(f\'gauntlet_{tag}\', (wri[0], -0.03, wri[1] + 0.07), (wri[0], -0.035, wri[1] - 0.015),\n             0.040, 0.048, \'armor_edge\')\n        ball(f\'hand_{tag}\', (wri[0], -0.04, wri[1] - 0.03), (0.042, 0.040, 0.052), \'leather\')\n\n    # legs + boots\n    for s, tag in ((-1, \'R\'), (1, \'L\')):\n        limb(f\'thigh_{tag}\', (s * P[\'hip_x\'], 0, P[\'hip_z\']), (s * P[\'knee_x\'], -0.01, P[\'knee_z\']),\n             0.088, 0.062, \'armor\')\n        limb(f\'shin_{tag}\', (s * P[\'knee_x\'], -0.01, P[\'knee_z\']), (s * P[\'ankle_x\'], -0.01, P[\'ankle_z\']),\n             0.060, 0.040, \'armor\')\n        gem(f\'knee_gem_{tag}\', (s * P[\'knee_x\'], -0.062, P[\'knee_z\']), 0.020)\n        box(f\'boot_{tag}\', (s * P[\'ankle_x\'], -0.055, 0.045), (0.105, 0.27, 0.09), \'leather\')\n\n    # skirt: lathe with front opening (front = -Y, phi=-90deg)\n    op = math.radians(P[\'skirt_open_deg\']) / 2\n    lathe(\'skirt\', P[\'skirt_rings\'], P[\'skirt_depth\'], \'cloth\', segments=40,\n          phi_lo=-math.pi / 2 + op, phi_hi=3 * math.pi / 2 - op, ripple=P[\'skirt_ripple\'])\n    # hem shaping: sides ride up, back/center hang low (torn walking hem)\n    skirt_obj = bpy.context.scene.objects[\'skirt\']\n    zmin = min(v.co.z for v in skirt_obj.data.vertices)\n    for v in skirt_obj.data.vertices:\n        if v.co.z < zmin + 0.02:\n            phi = math.atan2(v.co.y / max(P[\'skirt_depth\'], 0.01), v.co.x)\n            v.co.z += 0.030 * abs(math.cos(phi)) ** 1.5\n    # center front hanging panel\n    box(\'front_panel\', (0, -0.205, (P[\'panel_top\'] + P[\'panel_bot\']) / 2),\n        (P[\'panel_w\'], 0.016, P[\'panel_top\'] - P[\'panel_bot\']), \'cloth\', rot=(math.radians(4), 0, 0))\n    # waistband\n    bpy.ops.mesh.primitive_torus_add(major_radius=0.180, minor_radius=0.024,\n                                     major_segments=28, minor_segments=10, location=(0, 0, 1.035))\n    wb = bpy.context.object; wb.name = \'waistband\'; wb.scale = (1, P[\'skirt_depth\'], 0.7)\n    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n    assign(wb, \'armor_edge\')\n    gem(\'waist_gem\', (0, -0.165, 1.02), 0.026)\n\n    build_sword()\n    build_shield()\n\ndef build_sword():\n    h = Vector(P[\'sword_hand\']); t = Vector(P[\'sword_tip\'])\n    d = t - h; L = d.length; dn = d.normalized()\n    # blade: tapered spike from guard to tip (grip end at hand, guard 0.12 along)\n    guard_c = h + dn * 0.105\n    mid = h + dn * (0.105 + L * 0.38)\n    blade1 = limb(\'blade_a\', tuple(guard_c), tuple(mid), 0.040, 0.032, \'blade\', verts=4)\n    blade2 = limb(\'blade\', tuple(mid), tuple(t), 0.032, 0.001, \'blade\', verts=4)\n    for b in (blade1, blade2):\n        for v in b.data.vertices:\n            v.co.y *= 0.16\n    limb(\'grip\', tuple(h - dn * 0.10), tuple(guard_c), 0.016, 0.016, \'leather\')\n    # crossguard: horizontal bar perpendicular-ish (along X, slight sweep)\n    gc = guard_c\n    box(\'guard\', tuple(gc), (0.14, 0.026, 0.036), \'armor_edge\',\n        rot=(0, math.atan2(d.x, d.z) * 0.0, math.atan2(-d.x, -d.z) * 0.15))\n    gem(\'guard_gem\', tuple(h - dn * 0.115), 0.022)\n\ndef build_shield():\n    import bmesh\n    cx, cy, cz = P[\'shield_c\']\n    hw = P[\'shield_w\'] / 2; top = P[\'shield_h_top\']; bot = P[\'shield_h_bot\']\n    outline = [(-hw * 0.68, top), (hw * 0.68, top), (hw * 0.86, top * 0.82), (hw * 0.97, top * 0.55), (hw * 0.85, -bot * 0.15),\n               (hw * 0.62, -bot * 0.62), (0.0, -bot), (-hw * 0.62, -bot * 0.62),\n               (-hw * 0.85, -bot * 0.15), (-hw * 0.97, top * 0.55), (-hw * 0.86, top * 0.82)]\n    def make_shield(name, scale, depth, y_off, material):\n        verts = [(x * scale, 0.0, z * scale) for x, z in outline]\n        me = bpy.data.meshes.new(name)\n        me.from_pydata(verts, [], [list(range(len(verts)))]); me.update()\n        o = bpy.data.objects.new(name, me)\n        bpy.context.collection.objects.link(o)\n        # bend: front bulges toward -Y at center\n        for v in me.vertices:\n            v.co.y = -0.045 * (1 - (v.co.x / (hw * scale)) ** 2) + y_off\n        bpy.context.view_layer.objects.active = o; o.select_set(True)\n        sol = o.modifiers.new(\'sol\', \'SOLIDIFY\'); sol.thickness = depth\n        bpy.ops.object.modifier_apply(modifier=\'sol\')\n        o.select_set(False)\n        o.location = (cx, cy, cz)\n        o.rotation_euler = (math.radians(-4), math.radians(-11), 0)\n        return assign(o, material)\n    make_shield(\'shield_rim\', 1.05, 0.020, 0.012, \'armor_edge\')\n    make_shield(\'shield\', 1.0, 0.030, 0.0, \'shield_face\')\n    gem(\'shield_gem\', (cx - 0.01, cy - 0.075, cz + 0.02), 0.052)\n\n# ---------------- render / export\ndef setup_camera():\n    cam_data = bpy.data.cameras.new(\'cam\'); cam_data.type = \'ORTHO\'\n    cam_data.ortho_scale = P[\'ortho\']\n    cam = bpy.data.objects.new(\'cam\', cam_data)\n    bpy.context.collection.objects.link(cam)\n    cam.location = P[\'cam\']\n    cam.rotation_euler = (math.pi / 2, 0, 0)  # look along +Y\n    bpy.context.scene.camera = cam\n    return cam\n\ndef render_silhouette(path):\n    white = MATS[\'white\']\n    for o in bpy.context.scene.objects:\n        if o.type == \'MESH\':\n            o.data.materials.clear(); o.data.materials.append(white)\n    sc = bpy.context.scene\n    try: sc.render.engine = \'BLENDER_EEVEE_NEXT\'\n    except Exception: sc.render.engine = \'BLENDER_EEVEE\'\n    sc.render.film_transparent = True\n    sc.render.resolution_x = 1024; sc.render.resolution_y = 1024\n    sc.render.filepath = path\n    sc.world = bpy.data.worlds.new(\'w\'); sc.world.use_nodes = True\n    bpy.ops.render.render(write_still=True)\n\ndef render_look(path):\n    sc = bpy.context.scene\n    try: sc.render.engine = \'BLENDER_EEVEE_NEXT\'\n    except Exception: sc.render.engine = \'BLENDER_EEVEE\'\n    sc.render.film_transparent = False\n    sc.render.resolution_x = 1024; sc.render.resolution_y = 1024\n    w = bpy.data.worlds.new(\'w\'); w.use_nodes = True\n    w.node_tree.nodes[\'Background\'].inputs[0].default_value = (0.05, 0.07, 0.05, 1)\n    w.node_tree.nodes[\'Background\'].inputs[1].default_value = 0.7\n    sc.world = w\n    sun_d = bpy.data.lights.new(\'sun\', \'SUN\'); sun_d.energy = 3.0\n    sun = bpy.data.objects.new(\'sun\', sun_d); bpy.context.collection.objects.link(sun)\n    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))\n    fill_d = bpy.data.lights.new(\'fill\', \'AREA\'); fill_d.energy = 500; fill_d.shape = \'DISK\'; fill_d.size = 3\n    fill = bpy.data.objects.new(\'fill\', fill_d); bpy.context.collection.objects.link(fill)\n    fill.location = (2.5, -2.0, 1.6); fill.rotation_euler = (math.radians(70), 0, math.radians(40))\n    cam = bpy.context.scene.camera\n    cam.location = (0.55, -3.1, 1.05); cam.rotation_euler = (math.radians(88), 0, math.radians(10))\n    cam.data.type = \'PERSP\'; cam.data.lens = 55\n    sc.render.filepath = path\n    bpy.ops.render.render(write_still=True)\n\n\n\n# ================= PC full-test main =================\nimport os, sys, json, time, traceback\nfrom collections import Counter\n\n\ndef topo(obj):\n    c = Counter(len(p.vertices) for p in obj.data.polygons)\n    return {\'faces\': sum(c.values()), \'quads\': c.get(4, 0),\n            \'tris\': c.get(3, 0),\n            \'ngons\': sum(v for k, v in c.items() if k > 4)}\n\n\ndef totals():\n    t = Counter()\n    for o in bpy.context.scene.objects:\n        if o.type == \'MESH\':\n            t.update(topo(o))\n    return dict(t)\n\n\ndef find_qremeshify():\n    mods, ops = [], []\n    try:\n        import addon_utils\n        for m in addon_utils.modules():\n            if \'qremesh\' in m.__name__.lower():\n                mods.append(m.__name__)\n    except Exception:\n        pass\n    for cat in dir(bpy.ops):\n        try:\n            for op in dir(getattr(bpy.ops, cat)):\n                if \'qremesh\' in op.lower():\n                    ops.append((cat, op))\n        except Exception:\n            pass\n    return mods, ops\n\n\ndef try_install_qremeshify(zip_path):\n    """Install + enable from the release zip. Returns status dict."""\n    st = {\'zip\': zip_path, \'installed\': False, \'enabled\': False,\n          \'error\': None}\n    if not zip_path or not os.path.exists(zip_path):\n        st[\'error\'] = \'zip missing\'\n        return st\n    try:\n        r = bpy.ops.preferences.addon_install(filepath=zip_path)\n        st[\'installed\'] = \'FINISHED\' in r\n    except Exception as e:\n        st[\'error\'] = \'install: \' + str(e)[:300]\n        return st\n    # enable every module whose name smells like qremeshify\n    try:\n        import addon_utils\n        cands = [m.__name__ for m in addon_utils.modules()\n                 if \'qremesh\' in m.__name__.lower()\n                 or \'remeshify\' in m.__name__.lower()]\n        st[\'candidates\'] = cands\n        for name in cands:\n            try:\n                addon_utils.enable(name, default_set=False)\n            except Exception as e:\n                st[\'error\'] = \'enable %s: %s\' % (name, str(e)[:200])\n        mods, ops = find_qremeshify()\n        st[\'enabled\'] = bool(ops)\n        st[\'ops\'] = [\'%s.%s\' % o for o in ops]\n    except Exception as e:\n        st[\'error\'] = \'introspect: \' + str(e)[:300]\n    return st\n\n\ndef remesh_qremeshify(obj, cat_op):\n    cat, op = cat_op\n    before = {o.name for o in bpy.context.scene.objects}\n    topo_pre = topo(obj)\n    bpy.ops.object.select_all(action=\'DESELECT\')\n    obj.select_set(True)\n    bpy.context.view_layer.objects.active = obj\n    getattr(getattr(bpy.ops, cat), op)()\n    new = [o for o in bpy.context.scene.objects\n           if o.name not in before and o.type == \'MESH\']\n    if not new:\n        if topo(obj) != topo_pre:\n            return obj, \'inplace\'\n        return None, None\n    r = new[0]\n    name = obj.name\n    mats = list(obj.data.materials)\n    bpy.data.objects.remove(obj, do_unlink=True)\n    r.name = name\n    if mats and not r.data.materials:\n        for m in mats:\n            r.data.materials.append(m)\n    return r, \'new\'\n\n\ndef drape_skirt():\n    """Same drape as the VM lane: GarmentCode-pattern profile cloth,\n    pinned waist, floor collision, 60 frames, baked."""\n    import math as _math\n    lathe = bpy.context.scene.objects.get(\'skirt\')\n    if lathe:\n        bpy.data.objects.remove(lathe, do_unlink=True)\n    rings = [(1.045, 0.196), (0.95, 0.252), (0.86, 0.346),\n             (0.77, 0.402), (0.68, 0.475), (0.59, 0.494),\n             (0.50, 0.512), (0.41, 0.524), (0.32, 0.535),\n             (0.23, 0.543), (0.14, 0.550), (0.05, 0.557)]\n    depth = P[\'skirt_depth\']\n    op = _math.radians(P[\'skirt_open_deg\']) / 2\n    SEG = 56\n    verts, faces = [], []\n    for ri, (z, rx) in enumerate(rings):\n        for si in range(SEG):\n            phi = (-_math.pi / 2 + op) + (2 * _math.pi - 2 * op) \\\n                * si / (SEG - 1)\n            verts.append((rx * _math.cos(phi),\n                          depth * rx * _math.sin(phi), z))\n    for ri in range(len(rings) - 1):\n        for si in range(SEG - 1):\n            a = ri * SEG + si\n            faces.append((a, a + 1, a + SEG + 1, a + SEG))\n    me = bpy.data.meshes.new(\'skirt_cloth\')\n    me.from_pydata(verts, [], faces)\n    me.update()\n    cloth = bpy.data.objects.new(\'skirt\', me)\n    bpy.context.collection.objects.link(cloth)\n    mat = bpy.data.materials.get(\'cloth\')\n    if mat:\n        me.materials.append(mat)\n    vg = cloth.vertex_groups.new(name=\'pin\')\n    vg.add(list(range(SEG)), 1.0, \'REPLACE\')\n    for name in (\'cuirass\', \'thigh_R\', \'thigh_L\', \'shin_R\', \'shin_L\',\n                 \'front_panel\'):\n        o = bpy.context.scene.objects.get(name)\n        if o and o.type == \'MESH\':\n            bpy.context.view_layer.objects.active = o\n            m = o.modifiers.new(\'coll\', \'COLLISION\')\n            m.settings.thickness_outer = 0.008\n            m.settings.cloth_friction = 8.0\n    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))\n    floor = bpy.context.object\n    floor.name = \'floor_collider\'\n    fm = floor.modifiers.new(\'coll\', \'COLLISION\')\n    fm.settings.thickness_outer = 0.004\n    bpy.context.view_layer.objects.active = cloth\n    cm = cloth.modifiers.new(\'cloth\', \'CLOTH\')\n    s = cm.settings\n    s.quality = 10\n    s.mass = 0.35\n    s.tension_stiffness = 22.0\n    s.compression_stiffness = 22.0\n    s.shear_stiffness = 8.0\n    s.bending_stiffness = 2.0\n    s.vertex_group_mass = \'pin\'\n    s.pin_stiffness = 1.0\n    cs = cm.collision_settings\n    cs.use_collision = True\n    cs.collision_quality = 4\n    cs.distance_min = 0.012\n    cs.use_self_collision = False\n    cm.point_cache.frame_start = 1\n    cm.point_cache.frame_end = 60\n    for f in range(1, 61):\n        bpy.context.scene.frame_set(f)\n    bpy.context.scene.frame_set(60)\n    bpy.context.view_layer.objects.active = cloth\n    bpy.ops.object.modifier_apply(modifier=\'cloth\')\n    bpy.data.objects.remove(floor, do_unlink=True)\n    zs = [v.co.z for v in cloth.data.vertices]\n    return {\'verts\': len(cloth.data.vertices),\n            \'z_min\': round(min(zs), 3), \'z_max\': round(max(zs), 3)}\n\n\ndef main():\n    argv = sys.argv[sys.argv.index(\'--\') + 1:]\n    base, params_path = argv[0], argv[1]\n    zip_path = argv[2] if len(argv) > 2 else \'\'\n    with open(params_path) as f:\n        P.update(json.load(f))\n    results = {\'blender_version\': bpy.app.version_string, \'stages\': {}}\n    t00 = time.time()\n\n    # build() does its own factory reset + materials + sword + shield;\n    # the addon install MUST come after it or the reset unloads the addon.\n    t = time.time()\n    build()\n    results[\'stages\'][\'build_s\'] = round(time.time() - t, 1)\n    results[\'topo_before\'] = totals()\n\n    t = time.time()\n    results[\'drape\'] = drape_skirt()\n    results[\'stages\'][\'drape_s\'] = round(time.time() - t, 1)\n    results[\'topo_draped\'] = totals()\n\n    t = time.time()\n    results[\'qremeshify_install\'] = try_install_qremeshify(zip_path)\n    results[\'stages\'][\'install_s\'] = round(time.time() - t, 1)\n    mods, ops = find_qremeshify()\n    # prefer the actual remesh operator over settings/variant ops\n    ops.sort(key=lambda o: 0 if o[1] in (\'remesh\', \'qremeshify\')\n             else 1)\n    results[\'qremeshify_modules\'] = mods\n    results[\'qremeshify_ops\'] = [\'%s.%s\' % o for o in ops]\n    qr_ops = ops\n\n    setup_camera()\n    t = time.time()\n    bpy.ops.export_scene.gltf(\n        filepath=os.path.join(base, \'elf_full.glb\'),\n        export_format=\'GLB\')\n    render_look(os.path.join(base, \'look_full.png\'))\n    results[\'stages\'][\'export_look_s\'] = round(time.time() - t, 1)\n\n    render_silhouette(os.path.join(base, \'silhouette_full_pre.png\'))\n\n    targets = {\'cuirass\': 1200, \'skirt\': 1600, \'pauldron_R\': 600,\n               \'pauldron_L\': 600, \'head\': 900, \'hair_back\': 600,\n               \'shield\': 500}\n    routes, rtopo = {}, {}\n    t = time.time()\n    for name, target in targets.items():\n        obj = bpy.context.scene.objects.get(name)\n        if obj is None:\n            routes[name] = \'missing\'\n            continue\n        done = None\n        if qr_ops:\n            try:\n                r, how = remesh_qremeshify(obj, qr_ops[0])\n                if r is not None:\n                    done = (\'qremeshify\' if how == \'new\'\n                            else \'qremeshify_inplace\', topo(r))\n            except Exception as e:\n                print(\'qremeshify failed on\', name, str(e)[:200])\n        if done is None:\n            try:\n                bpy.ops.object.select_all(action=\'DESELECT\')\n                obj.select_set(True)\n                bpy.context.view_layer.objects.active = obj\n                bpy.ops.object.quadriflow_remesh(\n                    mode=\'FACES\', target_faces=target,\n                    use_mesh_symmetry=False, use_preserve_sharp=False,\n                    use_preserve_boundary=False)\n                done = (\'quadriflow\', topo(obj))\n            except Exception as e:\n                done = (\'failed\', str(e)[:160])\n        routes[name], rtopo[name] = done[0], done[1]\n    results[\'remesh_route\'] = routes\n    results[\'remesh_topo\'] = rtopo\n    results[\'stages\'][\'remesh_s\'] = round(time.time() - t, 1)\n    results[\'topo_after\'] = totals()\n\n    render_silhouette(os.path.join(base, \'silhouette_full_post.png\'))\n    bpy.ops.wm.save_as_mainfile(\n        filepath=os.path.join(base, \'elf_full_remesh.blend\'))\n    results[\'total_s\'] = round(time.time() - t00, 1)\n    with open(os.path.join(base, \'full_results.json\'), \'w\') as f:\n        json.dump(results, f, indent=1)\n    print(\'FULL_RESULTS: \' + json.dumps(results))\n\n\ntry:\n    main()\nexcept Exception:\n    traceback.print_exc()\n    raise\n'
QR_URL = ("https://github.com/ksami/QRemeshify/releases/download/"
          "1.1.0/QRemeshify-1.1.0-windows.zip")
QR_SHA256 = ("e7e1460371e5dc989ad34690b8c4cf7ddc2c0cc754e25c9aafba751"
             "f5dbcbfd9")


def log(msg):
    print(msg, flush=True)


def free_ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1e9, m.ullTotalPhys / 1e9


def find_blenders():
    pats = [r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
            r"D:\Blender*\blender.exe", r"D:\blender*\blender.exe",
            r"D:\Joe\Blender*\blender.exe"]
    found = []
    for p in pats:
        found += glob.glob(p)
    w = shutil.which("blender")
    if w:
        found.append(w)
    out = []
    for exe in sorted(set(found)):
        ver, vkey = "unknown", (0, 0)
        try:
            r = subprocess.run([exe, "--version"], capture_output=True,
                               text=True, timeout=20)
            line = (r.stdout or "").splitlines()
            if line:
                ver = line[0].strip()
                nums = ver.replace("Blender", "").strip().split(".")
                vkey = tuple(int(x) for x in nums[:2] if x.isdigit())
        except Exception as e:
            ver = f"version check failed: {e}"
        out.append((vkey, exe, ver))
        log(f"blender candidate: {exe} :: {ver}")
    out.sort(reverse=True)
    return out


def download_qremeshify():
    dst = os.path.join(HERE, "QRemeshify-1.1.0-windows.zip")
    try:
        req = urllib.request.Request(QR_URL,
                                     headers={"User-Agent": "joe-link"})
        with urllib.request.urlopen(req, timeout=120) as r, \
                open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
        ok = zipfile.is_zipfile(dst)
        digest = ""
        if ok:
            h = hashlib.sha256()
            with open(dst, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            ok = digest == QR_SHA256
        log(f"qremeshify zip: {os.path.getsize(dst)} bytes, "
            f"sha256={digest[:16]}..., verified={ok}")
        return dst if ok else ""
    except Exception as e:
        log(f"qremeshify download failed: {e}")
        return ""


def main():
    log(f"elf-pc-fulltest start; folder={HERE}")
    avail, total = free_ram_gb()
    log(f"RAM free {avail:.1f} GB of {total:.1f} GB")
    cands = find_blenders()
    if not cands:
        log("RESULT=NO_BLENDER")
        return 0
    _, exe, ver = cands[0]
    log(f"using: {exe} :: {ver}")
    zip_path = download_qremeshify()
    script_path = os.path.join(HERE, "elf_full_blender.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(BLENDER_SCRIPT)
    params_path = os.path.join(HERE, "params.json")
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(PARAMS, f)
    log_path = os.path.join(HERE, "blender_log.txt")
    cmd = [exe, "--background", "--python-exit-code", "1",
           "--python", script_path, "--", HERE, params_path, zip_path]
    log("running: " + " ".join(cmd))
    try:
        with open(log_path, "w", encoding="utf-8",
                  errors="replace") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                               timeout=3000)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        log("blender hit the 3000s timeout")
        log("RESULT=BLENDER_TIMEOUT")
        return 0
    except OSError as e:
        log(f"blender failed to launch: {e}")
        log("RESULT=BLENDER_LAUNCH_FAIL")
        return 0
    log(f"blender exit={rc}")
    with open(log_path, encoding="utf-8", errors="replace") as lf:
        tail = lf.read().splitlines()
    for line in tail:
        if line.startswith("FULL_RESULTS:"):
            log(line[:2400])
    present = {}
    for name in ("elf_full.glb", "look_full.png",
                 "silhouette_full_pre.png", "silhouette_full_post.png",
                 "full_results.json", "elf_full_remesh.blend"):
        p = os.path.join(HERE, name)
        present[name] = os.path.exists(p) and os.path.getsize(p) > 0
        if present[name]:
            log(f"output ok: {name} {os.path.getsize(p)} bytes")
        else:
            log(f"output MISSING: {name}")
    log(f"elapsed {time.time() - START:.0f}s")
    # Verdict rides on evidence: exit code, the results file (written
    # only at the very end), the GLB, AND every remesh route having
    # actually succeeded by one route or the other.
    routes_ok = False
    rp = os.path.join(HERE, "full_results.json")
    if present["full_results.json"]:
        try:
            with open(rp, encoding="utf-8") as f:
                routes = json.load(f).get("remesh_route", {})
            good = {"qremeshify", "qremeshify_inplace", "quadriflow"}
            routes_ok = (len(routes) == 7
                         and all(v in good for v in routes.values()))
            log(f"remesh routes ok: {routes_ok} :: {routes}")
        except Exception as e:
            log(f"could not parse full_results.json: {e}")
    ok = (rc == 0 and present["full_results.json"]
          and present["elf_full.glb"] and routes_ok)
    log("RESULT=" + ("OK" if ok else "BLENDER_FAIL"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
