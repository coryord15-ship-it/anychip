# 9070 XT speed-story video — procedural 3D cartoon build (Blender 4.0.2, Eevee)
# Usage: blender -b --python build_scenes.py -- <scene_no> <outdir>
import bpy, math, sys, os, random
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index('--') + 1:]
SCENE = int(argv[0]); OUT = argv[1]
FPS = 24
DUR = {1: 180, 2: 233, 3: 161, 4: 195, 5: 214, 6: 161, 7: 211, 8: 231, 9: 200}
NFRAMES = DUR[SCENE]

def F(sec):  # seconds -> frame
    return max(1, int(round(sec * FPS)) + 1)

# ---------- scene reset / render setup ----------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.render.resolution_x = 540
    sc.render.resolution_y = 960
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = NFRAMES
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = os.path.join(OUT, 'frame_')
    sc.eevee.taa_render_samples = int(os.environ.get('SAMPLES', '16'))
    sc.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new('W')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (0.045, 0.055, 0.085, 1)
    world.node_tree.nodes['Background'].inputs[1].default_value = 1.0
    sc.world = world
    # lights
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 2.6; sun.use_shadow = False
    so = bpy.data.objects.new('sun', sun); bpy.context.collection.objects.link(so)
    so.rotation_euler = (math.radians(55), 0, math.radians(-25))
    for name, loc, energy, size in (('fill', (-6, 6, 7), 500, 6), ('rim', (5, 4, -6), 400, 5)):
        li = bpy.data.lights.new(name, 'AREA'); li.energy = energy; li.shape = 'DISK'; li.size = size; li.use_shadow = False
        lo = bpy.data.objects.new(name, li); bpy.context.collection.objects.link(lo); lo.location = loc
        lo.rotation_euler = (Vector((0, 1.4, 0)) - lo.location).to_track_quat('-Z', 'Y').to_euler()
    cam = bpy.data.cameras.new('cam'); cam.lens = 42
    co = bpy.data.objects.new('cam', cam); bpy.context.collection.objects.link(co)
    sc.camera = co
    return sc, co

# ---------- materials ----------
_MATS = {}
def mat(name, color, rough=0.55, metal=0.0, alpha=None, emission=None, estr=0.0):
    if name in _MATS: return _MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Metallic'].default_value = metal
    if alpha is not None:
        bsdf.inputs['Alpha'].default_value = alpha
        m.blend_method = 'BLEND'
    if emission is not None:
        bsdf.inputs['Emission Color'].default_value = (*emission, 1)
        bsdf.inputs['Emission Strength'].default_value = estr
    _MATS[name] = m
    return m

def RED_M():    return mat('red', (0.72, 0.06, 0.08), 0.42)
def RED_LT():   return mat('redlt', (0.85, 0.16, 0.16), 0.42)
def DARK():     return mat('dark', (0.09, 0.09, 0.11), 0.6)
def GREY():     return mat('grey', (0.45, 0.47, 0.52), 0.5, 0.35)
def STEEL():    return mat('steel', (0.72, 0.75, 0.8), 0.28, 0.85)
def GOLD():     return mat('gold', (0.95, 0.72, 0.18), 0.3, 0.8)
def WHITE():    return mat('white', (0.95, 0.95, 0.97), 0.6)
def BLACK():    return mat('black', (0.02, 0.02, 0.03), 0.7)
def SKIN():     return mat('skin', (0.96, 0.76, 0.6), 0.65)
def BLUE():     return mat('blue', (0.15, 0.3, 0.65), 0.6)
def TEAL():     return mat('teal', (0.1, 0.55, 0.55), 0.55)
def PINK():     return mat('pink', (0.95, 0.55, 0.62), 0.6)
def PURPLE():   return mat('purple', (0.5, 0.25, 0.75), 0.5)
def YELLOW():   return mat('yellow', (0.98, 0.85, 0.25), 0.6)
def GREEN_E():  return mat('greenE', (0.1, 0.9, 0.25), 0.5, 0, None, (0.1, 0.9, 0.25), 1.6)
def AMBER_E():  return mat('amberE', (0.95, 0.6, 0.1), 0.5, 0, None, (0.95, 0.6, 0.1), 1.6)
def BURNT():    return mat('burnt', (0.12, 0.05, 0.03), 0.8, 0, None, (0.9, 0.3, 0.05), 0.7)
def SHADOW_M(): return mat('blob', (0, 0, 0), 1, 0, 0.32)

# ---------- primitive helpers ----------
def _fin(ob, material, parent=None, name=None):
    if material: ob.data.materials.append(material)
    if name: ob.name = name
    if parent: ob.parent = parent
    return ob

def box(name, dims, loc, material, parent=None, bevel=0.0, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
    ob = bpy.context.object; ob.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = ob.modifiers.new('bev', 'BEVEL'); mod.width = bevel; mod.segments = 2
    return _fin(ob, material, parent, name)

def cyl(name, r, depth, loc, material, parent=None, rot=(0, 0, 0), verts=28):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, location=loc, rotation=rot, vertices=verts)
    return _fin(bpy.context.object, material, parent, name)

def sph(name, r, loc, material, parent=None, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=24, ring_count=16)
    ob = bpy.context.object; ob.scale = scale
    for p in ob.data.polygons: p.use_smooth = True
    return _fin(ob, material, parent, name)

def cone(name, r, h, loc, material, parent=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cone_add(radius1=r, depth=h, location=loc, rotation=rot, vertices=24)
    return _fin(bpy.context.object, material, parent, name)

def torus(name, R, r, loc, material, parent=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, location=loc, rotation=rot, major_segments=32, minor_segments=10)
    return _fin(bpy.context.object, material, parent, name)

def empty(name, loc, parent=None):
    ob = bpy.data.objects.new(name, None); bpy.context.collection.objects.link(ob)
    ob.location = loc
    if parent: ob.parent = parent
    return ob

def blob(parent, loc, scale=1.0):
    bpy.ops.mesh.primitive_circle_add(radius=0.9 * scale, location=loc, fill_type='NGON')
    ob = bpy.context.object; ob.rotation_euler = (math.radians(90), 0, 0)
    return _fin(ob, SHADOW_M(), parent, 'blob')

def K(ob, frame, loc=None, rot=None, scale=None):
    if loc is not None: ob.location = loc; ob.keyframe_insert('location', frame=frame)
    if rot is not None: ob.rotation_euler = rot; ob.keyframe_insert('rotation_euler', frame=frame)
    if scale is not None: ob.scale = scale; ob.keyframe_insert('scale', frame=frame)

def look(cam, target):
    # explicit basis construction: level camera, no roll, deterministic
    z = (Vector(cam.location) - Vector(target)).normalized()
    x = Vector((0, 1, 0)).cross(z).normalized()
    y = z.cross(x)
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = Matrix((x, y, z)).transposed().to_quaternion()

def text3d(name, body, loc, size, material, parent=None, rot=(0, 0, 0)):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = body; cu.size = size
    cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    ob = bpy.data.objects.new(name, cu); bpy.context.collection.objects.link(ob)
    ob.location = loc; ob.rotation_euler = rot
    if material: cu.materials.append(material)
    if parent: ob.parent = parent
    return ob

# ---------- set ----------
def workshop(cam_pos=(0, 2.1, 10.5), cam_tgt=(0, 1.5, 0)):
    floor = box('floor', (26, 0.2, 18), (0, -0.1, -1), mat('floorM', (0.13, 0.15, 0.2), 0.9))
    wall = box('wall', (26, 9, 0.2), (0, 4.5, -5.5), mat('wallM', (0.09, 0.11, 0.16), 0.95))
    # background shelves with chip-boxes (warehouse memory shelves)
    for sx in (-6.5, 6.5):
        for lvl in range(3):
            box('shelf', (4.6, 0.12, 0.9), (sx, 1.1 + lvl * 1.5, -5.1), GREY())
            for i in range(4):
                box('chipbox', (0.85, 0.62, 0.7), (sx - 1.7 + i * 1.13, 1.47 + lvl * 1.5, -5.1),
                    mat(f'chip{(sx>0)*4+i+lvl}', (0.2 + 0.1 * ((i + lvl) % 3), 0.35, 0.3 + 0.12 * ((i * lvl) % 3)), 0.6))
    cam = bpy.context.scene.camera
    cam.location = cam_pos; look(cam, cam_tgt)
    return cam

# ---------- RED ----------
def make_red(pos=(0, 0, 0)):
    root = empty('RED', pos)
    legs = {}
    for s in (-1, 1):
        leg = cyl('leg', 0.11, 0.75, (0.5 * s, 0.38, 0), DARK(), root)
        shoe = box('shoe', (0.34, 0.16, 0.62), (0.5 * s, 0.08, 0.08), RED_LT(), root, bevel=0.05)
        legs[s] = (leg, shoe)
    body = box('body', (2.3, 2.5, 0.75), (0, 2.0, 0), RED_M(), root, bevel=0.14)
    plate = box('plate', (2.0, 2.2, 0.1), (0, 2.0, 0.4), RED_LT(), root, bevel=0.06)
    fans = {}
    for s in (-1, 1):
        fc = empty(f'fanC{s}', (0.56 * s, 2.35, 0.47), root)
        cyl('rim', 0.6, 0.16, (0, 0, 0), DARK(), fc)
        spin = empty(f'spin{s}', (0, 0, 0.02), fc)
        for i in range(7):
            a = i * 2 * math.pi / 7
            bl = box('blade', (0.16, 0.44, 0.05), (0.3 * math.cos(a), 0.3 * math.sin(a), 0), GREY(), spin)
            bl.rotation_euler = (0, 0, a + 0.6)
        cyl('hub', 0.21, 0.2, (0, 0, 0.02), DARK(), spin)
        eye = empty(f'eye{s}', (0, 0, 0.14), fc)
        cyl('white', 0.155, 0.04, (0, 0, 0), WHITE(), eye)
        pupil = cyl('pupil', 0.075, 0.05, (0, 0, 0.01), BLACK(), eye)
        fans[s] = (fc, spin, eye)
    arms = {}
    for s in (-1, 1):
        sh = empty(f'sh{s}', (1.2 * s, 2.9, 0), root)
        cyl('arm', 0.09, 0.95, (0.12 * s, -0.42, 0), RED_M(), sh)
        sph('hand', 0.15, (0.24 * s, -0.88, 0), RED_LT(), sh)
        arms[s] = sh
    # embarrassment meter on top of the shroud
    meter = empty('meter', (0.75, 3.32, 0.3), root)
    box('mbody', (0.55, 0.3, 0.08), (0, 0, 0), WHITE(), meter, bevel=0.03)
    needle = box('needle', (0.045, 0.24, 0.03), (0, -0.02, 0.06), mat('ndl', (0.9, 0.1, 0.1), 0.5), meter)
    needle.data.transform(__import__('mathutils').Matrix.Translation((0, 0.1, 0)))
    # sticky note on the forehead
    note = box('note', (0.42, 0.42, 0.02), (-0.45, 3.05, 0.46), YELLOW(), root)
    note.rotation_euler = (0, 0, 0.18)
    blob(root, (0, 0.02, 0), 1.5)
    return {'root': root, 'fans': fans, 'arms': arms, 'legs': legs, 'meter': needle, 'note': note, 'body': body}

# ---------- TUNER ----------
def make_tuner(pos=(3.4, 0, 0.6), flip=False):
    root = empty('TUNER', pos)
    s = -1 if flip else 1
    cyl('legs', 0.34, 0.8, (0, 0.4, 0), DARK(), root)
    cyl('torso', 0.46, 1.05, (0, 1.3, 0), BLUE(), root)
    head = sph('head', 0.37, (0, 2.25, 0), SKIN(), root)
    cap = sph('cap', 0.39, (0, 2.38, 0), GREY(), root, scale=(1, 0.55, 1))
    box('brim', (0.5, 0.06, 0.3), (0, 2.36, 0.36 * s), GREY(), root)
    armL = empty('armL', (-0.5, 1.75, 0), root)
    cyl('arm', 0.085, 0.8, (0, -0.3, 0.1), BLUE(), armL)
    armR = empty('armR', (0.5, 1.75, 0), root)
    cyl('arm', 0.085, 0.8, (0, -0.3, 0.1), BLUE(), armR)
    # laptop in front
    lap = empty('laptop', (0, 1.05, 0.55 * s), root)
    box('lapbase', (0.85, 0.05, 0.55), (0, 0, 0), DARK(), lap)
    scr = box('lapscr', (0.85, 0.55, 0.04), (0, 0.26, -0.26 * s), DARK(), lap)
    scr.rotation_euler = (math.radians(-12 * s), 0, 0)
    box('screen', (0.75, 0.45, 0.02), (0, 0.26, -0.235 * s), mat('scrM', (0.35, 0.75, 0.95), 0.4, 0, None, (0.35, 0.75, 0.95), 0.8), lap).rotation_euler = (math.radians(-12 * s), 0, 0)
    # coffee mug
    cyl('mug', 0.09, 0.2, (0.62, 0.95, 0.3), WHITE(), root)
    coffee = cyl('coffee', 0.075, 0.02, (0.62, 1.05, 0.3), mat('cof', (0.25, 0.12, 0.05), 0.35), root)
    blob(root, (0, 0.02, 0), 1.0)
    return {'root': root, 'head': head, 'armL': armL, 'armR': armR, 'coffee': coffee}

def make_checklist(pos=(-3.6, 0, 0.4)):
    root = empty('CHECKLIST', pos)
    box('post', (0.12, 2.6, 0.12), (0, 1.3, -0.1), GREY(), root)
    board = box('board', (1.7, 2.2, 0.07), (0, 2.2, 0), WHITE(), root, bevel=0.03)
    for i in range(5):
        box('line', (1.3, 0.07, 0.02), (-0.05, 2.95 - i * 0.36, 0.05), mat('lineM', (0.6, 0.65, 0.72), 0.7), root)
    tick = empty('tick', (0.62, 2.95, 0.06), root)
    box('tickA', (0.09, 0.3, 0.03), (-0.09, -0.03, 0), GREEN_E(), tick).rotation_euler = (0, 0, math.radians(-35))
    box('tickB', (0.09, 0.48, 0.03), (0.1, 0.03, 0), GREEN_E(), tick).rotation_euler = (0, 0, math.radians(35))
    blob(root, (0, 0.02, 0), 1.1)
    return {'root': root, 'tick': tick, 'board': board}

# ---------- props ----------
def make_brain(r=0.85, color=None, seed=7, pos=(0, 0, 0)):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=r, location=pos)
    ob = bpy.context.object
    for v in ob.data.vertices:
        n = v.co.normalized()
        d = 1 + 0.13 * math.sin(5 * n.x + seed) * math.sin(4 * n.y + seed * 2) * math.sin(6 * n.z + seed)
        v.co = n * r * d
    for p in ob.data.polygons: p.use_smooth = True
    ob.data.materials.append(color or PINK())
    return ob

def make_gear(r, teeth, material, pos=(0, 0, 0), depth=0.28):
    root = empty('gear', pos)
    cyl('gdisc', r * 0.78, depth, (0, 0, 0), material, root)
    for i in range(teeth):
        a = i * 2 * math.pi / teeth
        t = box('tooth', (r * 0.34, r * 0.3, depth), (r * 0.88 * math.cos(a), r * 0.88 * math.sin(a), 0), material, root)
        t.rotation_euler = (0, 0, a)
    cyl('ghole', r * 0.26, depth + 0.04, (0, 0, 0), DARK(), root)
    return root

def make_speedo(pos=(3.2, 0, 0)):
    root = empty('SPEEDO', pos)
    cyl('pole', 0.07, 1.5, (0, 0.75, 0), GREY(), root)
    face = empty('face', (0, 1.85, 0), root)
    cyl('rim', 0.62, 0.14, (0, 0, 0), DARK(), face)
    cyl('dial', 0.54, 0.16, (0, 0, 0.01), WHITE(), face)
    for i in range(7):
        a = math.radians(-120 + i * 40)
        box('tick', (0.05, 0.14, 0.02), (0.42 * math.sin(a), 0.42 * math.cos(a), 0.1), DARK(), face).rotation_euler = (0, 0, -a)
    needle = box('needle', (0.06, 0.5, 0.03), (0, 0, 0.12), mat('ndl2', (0.9, 0.1, 0.1), 0.5), face)
    needle.data.transform(__import__('mathutils').Matrix.Translation((0, 0.2, 0)))
    blob(root, (0, 0.02, 0), 0.9)
    return {'root': root, 'needle': needle, 'face': face}

def make_treadmill(pos=(0, 0, 0), length=3.4):
    root = empty('TREADMILL', pos)
    box('base', (length, 0.28, 1.7), (0, 0.14, 0), DARK(), root, bevel=0.06)
    belt = box('belt', (length - 0.5, 0.06, 1.3), (0, 0.3, 0), mat('beltM', (0.16, 0.16, 0.19), 0.8), root)
    stripes = []
    for i in range(6):
        stripes.append(box('stripe', (0.1, 0.02, 1.3), (-length / 2 + 0.4 + i * (length - 0.8) / 5, 0.34, 0), GREY(), root))
    return {'root': root, 'stripes': stripes, 'belt': belt}

def make_card(pos=(0, 0, 0), material=None):
    c = box('card', (0.62, 0.85, 0.04), pos, material or WHITE(), bevel=0.02)
    return c

def spin_keys(spin, f0, f1, turns=6):
    K(spin, f0, rot=(0, 0, 0))
    K(spin, f1, rot=(0, 0, turns * 2 * math.pi))

def bob_keys(root, f0, f1, amp=0.06, cycles=8, y0=0.0, x0=None, x1=None, z0=None):
    if x0 is None: x0 = root.location.x
    if x1 is None: x1 = x0
    if z0 is None: z0 = root.location.z
    steps = cycles * 2
    for i in range(steps + 1):
        f = f0 + (f1 - f0) * i / steps
        x = x0 + (x1 - x0) * i / steps
        K(root, int(f), loc=(x, y0 + (amp if i % 2 else 0.0), z0))
# scenes 1-5 (appended into build_scenes.py)
def camkey(cam, frame, pos, tgt):
    cam.location = pos; look(cam, tgt)
    cam.keyframe_insert('location', frame=frame)
    cam.keyframe_insert('rotation_euler', frame=frame)

def scene1():
    sc, cam = reset(); workshop()
    tm = make_treadmill((0, 0, 0))
    red = make_red((0, 0.36, 0))
    sp = make_speedo((2.7, 0, -0.3))
    tuner = make_tuner((-3.1, 0, 1.2), flip=True)
    # camera: smash zoom then settle
    camkey(cam, 1, (0, 3.4, 17.5), (0, 1.8, 0))
    camkey(cam, F(0.45), (0, 2.35, 6.4), (0, 2.1, 0))
    camkey(cam, F(2.2), (0, 2.15, 13.8), (0, 1.6, 0))
    camkey(cam, NFRAMES, (0, 2.15, 13.8), (0, 1.6, 0))
    # RED straining on treadmill: fast shallow bob, fans spinning, going nowhere
    bob_keys(red['root'], 1, NFRAMES, amp=0.045, cycles=26, y0=0.36)
    for s in (-1, 1):
        spin_keys(red['fans'][s][1], 1, NFRAMES, turns=9)
        K(red['fans'][s][2], 1, loc=(0, 0, 0.14))
        K(red['fans'][s][2], F(0.5), loc=(0, 0.02, 0.14))  # eyes snap to camera
    for st in tm['stripes']:
        x0 = st.location.x
        K(st, 1, loc=(x0, 0.34, 0)); K(st, NFRAMES, loc=(x0 - 1.1, 0.34, 0))
    # speedometer asleep at the bottom
    K(sp['needle'], 1, rot=(0, 0, -1.85)); K(sp['needle'], NFRAMES, rot=(0, 0, -1.8))
    z1 = text3d('z1', 'Z', (3.45, 3.1, 0), 0.34, mat('zM', (0.7, 0.8, 1.0), 0.5))
    z2 = text3d('z2', 'Z', (3.75, 3.45, 0), 0.26, mat('zM', (0.7, 0.8, 1.0), 0.5))
    K(z1, 1, loc=(3.45, 3.05, 0)); K(z1, NFRAMES, loc=(3.55, 3.35, 0))
    K(z2, 1, loc=(3.75, 3.4, 0)); K(z2, NFRAMES, loc=(3.9, 3.75, 0))
    # answer-card stack: one card quietly scrambles mid-scene
    for i in range(4):
        make_card((-2.45 + i * 0.05, 0.55 + i * 0.09, 1.1))
    glyph = make_card((-2.25, 0.95, 1.12), mat('glyph', (0.05, 0.25, 0.08), 0.5, 0, None, (0.2, 0.9, 0.3), 0.9))
    glyph.scale = (0, 0, 0); K(glyph, 1, scale=(0, 0, 0))
    K(glyph, F(3.6), scale=(0, 0, 0)); K(glyph, F(3.75), scale=(1, 1, 1))
    K(glyph, F(4.7), scale=(1, 1, 1)); K(glyph, F(4.85), scale=(0, 0, 0))
    # embarrassment meter creeps up at the end
    K(red['meter'], 1, rot=(0, 0, -0.95)); K(red['meter'], F(6.8), rot=(0, 0, -0.95)); K(red['meter'], NFRAMES, rot=(0, 0, -0.25))

def scene2():
    sc, cam = reset(); workshop((0, 2.3, 12.6), (0, 1.5, 0))
    tuner = make_tuner((-1.6, 0, 0.9))
    chk = make_checklist((-2.75, 0, 0.3))
    K(chk['tick'], 1, scale=(0, 0, 0)); K(chk['tick'], F(8.6), scale=(0, 0, 0)); K(chk['tick'], F(8.85), scale=(1, 1, 1))
    # endless scroll of gears unrolling across the floor and out the door
    scroll = box('scroll', (1, 0.04, 1.1), (-0.6, 0.06, 1.6), mat('scrollM', (0.92, 0.88, 0.75), 0.8))
    scroll.data.transform(__import__('mathutils').Matrix.Translation((0.5, 0, 0)))
    K(scroll, 1, scale=(0.5, 1, 1)); K(scroll, F(3.2), scale=(13.5, 1, 1)); K(scroll, NFRAMES, scale=(13.5, 1, 1))
    for i in range(9):
        g = make_gear(0.16, 8, GREY(), pos=(-0.1 + i * 0.75, 0.3, 1.6))
        K(g, 1, loc=(-0.1 + i * 0.75, 0.3, 1.6))
    # dyno with a gear being graded
    box('dyno', (1.1, 1.0, 1.1), (2.4, 0.5, 0.6), DARK(), bevel=0.05)
    dg = make_gear(0.5, 9, STEEL(), pos=(2.4, 1.55, 0.6))
    spin_keys(dg, 1, NFRAMES, turns=10)
    # trophy gear arrives famous, leaves deflated
    trophy = make_gear(0.55, 10, GOLD(), pos=(7.5, 2.3, -0.5))
    sg1 = cyl('sg', 0.17, 0.05, (-0.21, 0.1, 0.2), BLACK(), trophy)
    sg2 = cyl('sg', 0.17, 0.05, (0.21, 0.1, 0.2), BLACK(), trophy)
    K(trophy, 1, loc=(7.5, 2.3, -0.5)); K(trophy, F(3.4), loc=(7.5, 2.3, -0.5))
    K(trophy, F(4.6), loc=(2.95, 2.35, 0.4)); K(trophy, F(6.6), loc=(2.95, 2.35, 0.4))
    K(trophy, F(7.3), loc=(3.05, 1.7, 0.5), scale=(1, 0.45, 1))
    K(trophy, F(8.6), loc=(3.4, 1.15, 0.6), scale=(1, 0.4, 1), rot=(0, 0, 0.7))

def scene3():
    sc, cam = reset(); workshop()
    # --- gearbox interior set (left) ---
    shelf = empty('SHELF', (-0.6, 0, -1.2))
    for lvl in (1.15, 2.75):
        box('lvl', (6.4, 0.14, 1.3), (0, lvl, 0), GREY(), shelf)
    box('back', (6.4, 4.4, 0.12), (0, 2.2, -0.75), mat('gbM', (0.16, 0.13, 0.2), 0.8), shelf)
    smalls = []
    for i, gx in enumerate((-2.5, -1.6)):
        smalls.append(make_gear(0.34, 8, GREY(), pos=(gx - 0.6, 1.62, -1.2)))
        smalls.append(make_gear(0.34, 8, GREY(), pos=(gx - 0.6, 3.22, -1.2)))
    bigs = []
    for gx in (0.6, 2.1):
        bigs.append(make_gear(0.62, 10, STEEL(), pos=(gx - 0.6, 1.85, -1.75)))
        bigs.append(make_gear(0.62, 10, GOLD(), pos=(gx - 0.6, 3.45, -1.75)))
    label = box('label', (5.6, 0.5, 0.04), (-0.6, 0.62, -0.45), YELLOW())
    label.scale = (1, 0, 1); K(label, 1, scale=(1, 0, 1)); K(label, F(1.9), scale=(1, 0, 1)); K(label, F(2.1), scale=(1, 1, 1))
    # robot arm with a bow tie
    arm = empty('ARM', (-3.3, 0.35, 0.2))
    box('abase', (0.7, 0.35, 0.7), (0, 0, 0), DARK(), arm, bevel=0.05)
    seg1 = empty('seg1', (0, 0.2, 0), arm)
    cyl('seg1m', 0.11, 1.7, (0, 0.85, 0), STEEL(), seg1)
    seg2 = empty('seg2', (0, 1.7, 0), seg1)
    cyl('seg2m', 0.09, 1.4, (0, 0.7, 0), STEEL(), seg2)
    cone('bowtie', 0.16, 0.22, (0, 1.95, 0.15), RED_LT(), seg1).rotation_euler = (math.radians(90), 0, 0)
    box('claw', (0.3, 0.22, 0.3), (0, 1.5, 0), DARK(), seg2)
    K(seg1, 1, rot=(0, 0, -0.55)); K(seg1, F(1.7), rot=(0, 0, -0.55))
    K(seg1, F(2.5), rot=(0, 0, 0.42)); K(seg1, NFRAMES, rot=(0, 0, 0.42))
    K(seg2, 1, rot=(0, 0, 0.5)); K(seg2, F(1.7), rot=(0, 0, 0.5)); K(seg2, F(2.5), rot=(0, 0, -0.3))
    hero = bigs[0]
    K(hero, 1, loc=(0.0, 1.85, -1.75)); K(hero, F(2.7), loc=(0.0, 1.85, -1.75))
    K(hero, F(3.15), loc=(-0.6, 2.2, 0.6))
    # --- treadmill set (right, camera jumps) ---
    tm = make_treadmill((14, 0, 0))
    red = make_red((14, 0.36, 0))
    sp = make_speedo((16.4, 0, -0.3))
    camkey(cam, 1, (0, 2.2, 13.2), (-0.6, 1.9, -0.8))
    camkey(cam, F(3.18), (0, 2.2, 13.2), (-0.6, 1.9, -0.8))
    camkey(cam, F(3.3), (14, 2.15, 11.5), (14, 1.6, 0))
    camkey(cam, NFRAMES, (14, 2.15, 11.5), (14, 1.6, 0))
    for s in (-1, 1):
        K(red['fans'][s][1], 1, rot=(0, 0, 0))
        K(red['fans'][s][1], F(3.3), rot=(0, 0, 0))
        spin_keys(red['fans'][s][1], F(3.3), NFRAMES, turns=11)
    K(sp['needle'], 1, rot=(0, 0, -1.9)); K(sp['needle'], F(3.5), rot=(0, 0, -1.9))
    K(sp['needle'], F(4.3), rot=(0, 0, 2.5)); K(sp['needle'], F(4.7), rot=(0, 0, 1.85)); K(sp['needle'], NFRAMES, rot=(0, 0, 1.9))
    # muscle pose at the end, embarrassment meter drops
    K(red['arms'][-1], F(5.0), rot=(0, 0, 0)); K(red['arms'][-1], F(5.5), rot=(0, 0, -2.25)); K(red['arms'][-1], NFRAMES, rot=(0, 0, -2.25))
    K(red['arms'][1], F(5.0), rot=(0, 0, 0)); K(red['arms'][1], F(5.5), rot=(0, 0, 2.25)); K(red['arms'][1], NFRAMES, rot=(0, 0, 2.25))
    K(red['meter'], 1, rot=(0, 0, -0.2)); K(red['meter'], F(5.2), rot=(0, 0, -0.2)); K(red['meter'], F(6.0), rot=(0, 0, -1.05)); K(red['meter'], NFRAMES, rot=(0, 0, -1.05))

def scene4():
    sc, cam = reset(); workshop((0, 2.2, 13.8), (0.4, 1.5, 0))
    red = make_red((-1.6, 0, 0.6))
    box('visor', (1.5, 0.1, 0.5), (0, 3.28, 0.62), TEAL(), red['root'], bevel=0.03)
    tuner = make_tuner((3.0, 0, 0.9))
    sp = make_speedo((-2.9, 0, -0.3))
    K(sp['needle'], 1, rot=(0, 0, 0.15)); K(sp['needle'], F(4.4), rot=(0, 0, 0.3)); K(sp['needle'], F(4.8), rot=(0, 0, 0.18)); K(sp['needle'], NFRAMES, rot=(0, 0, 0.18))
    # conveyor
    box('conv', (4.6, 0.5, 1.15), (0.9, 0.75, 0.6), DARK(), bevel=0.04)
    # guard switch on a post at the conveyor end
    box('gpost', (0.22, 2.4, 0.22), (3.1, 1.2, -0.7), GREY())
    box('gbox', (0.62, 0.8, 0.3), (3.1, 2.55, -0.7), mat('gboxM', (0.75, 0.15, 0.12), 0.5), bevel=0.04)
    lever = box('lever', (0.1, 0.62, 0.08), (3.1, 2.62, -0.5), STEEL())
    lever.data.transform(__import__('mathutils').Matrix.Translation((0, 0.26, 0)))
    K(lever, 1, rot=(0.6, 0, 0)); K(lever, F(4.55), rot=(0.6, 0, 0)); K(lever, F(4.8), rot=(-0.6, 0, 0)); K(lever, NFRAMES, rot=(-0.6, 0, 0))
    lamp_r = sph('lampR', 0.09, (3.1, 3.1, -0.52), mat('lampR', (1, 0.15, 0.1), 0.4, 0, None, (1, 0.15, 0.1), 2.0))
    lamp_g = sph('lampG', 0.09, (3.1, 3.1, -0.52), GREEN_E())
    lamp_g.scale = (0, 0, 0); K(lamp_g, 1, scale=(0, 0, 0)); K(lamp_g, F(4.7), scale=(0, 0, 0)); K(lamp_g, F(4.85), scale=(1, 1, 1))
    K(lamp_r, F(4.7), scale=(1, 1, 1)); K(lamp_r, F(4.85), scale=(0, 0, 0))
    # cards ride the conveyor; two early ones come out burnt, later ones stay clean
    for i in range(6):
        t0 = 0.5 + i * 1.15
        c = make_card((-0.5, 1.45, 0.6))
        K(c, F(t0), loc=(-0.5, 1.45, 0.6)); K(c, F(t0 + 2.6), loc=(3.0, 1.45, 0.6)); K(c, NFRAMES, loc=(3.0, 1.45, 0.6))
        if i in (1, 3):
            b = make_card((-0.5, 1.45, 0.62), BURNT())
            b.scale = (0, 0, 0); K(b, 1, scale=(0, 0, 0))
            tb = t0 + 0.8
            K(b, F(tb), loc=(-0.5 + 3.5 * 0.31, 1.45, 0.62), scale=(0, 0, 0))
            K(b, F(tb + 0.05), loc=(-0.5 + 3.5 * 0.31, 1.45, 0.62), scale=(1, 1, 1))
            K(b, F(t0 + 2.6), loc=(3.0, 1.45, 0.62), scale=(1, 1, 1)); K(b, NFRAMES, loc=(3.0, 1.45, 0.62))
            K(c, F(tb + 0.05), scale=(0, 0, 0))
    # tuner slaps the switch; RED's meter pegs at the first burnt card, then falls
    K(tuner['armR'], 1, rot=(0, 0, 0)); K(tuner['armR'], F(4.3), rot=(0, 0, 0)); K(tuner['armR'], F(4.6), rot=(-0.9, 0, -0.4)); K(tuner['armR'], F(5.2), rot=(0, 0, 0))
    K(red['meter'], 1, rot=(0, 0, -0.5)); K(red['meter'], F(2.2), rot=(0, 0, -0.5)); K(red['meter'], F(2.6), rot=(0, 0, 1.15))
    K(red['meter'], F(6.2), rot=(0, 0, 1.15)); K(red['meter'], F(7.4), rot=(0, 0, -0.4)); K(red['meter'], NFRAMES, rot=(0, 0, -0.4))

def scene5():
    sc, cam = reset(); workshop((0, 2.4, 16.2), (0, 1.7, 0))
    red = make_red((0.9, 0, 0.4))
    pack = box('pack', (1.7, 1.9, 0.75), (0, 2.05, -0.78), TEAL(), red['root'], bevel=0.08)
    brain = make_brain(1.02, PINK(), 7, (0.9, 4.35, -0.35))
    # brain strains to squeeze in
    for i, tt in enumerate((0.4, 1.0, 1.6, 2.2)):
        K(brain, F(tt), loc=(0.9, 4.3 - i * 0.12, -0.35), scale=(1, 1, 1))
        K(brain, F(tt + 0.3), loc=(0.9, 4.22 - i * 0.12, -0.35), scale=(1.1, 0.8, 1.1))
    K(brain, F(2.5), loc=(0.9, 3.95, -0.35), scale=(1, 1, 1))
    # CPU workshop across the conveyor bridge
    box('cpuplat', (2.4, 0.9, 2.6), (-3.5, 0.45, -0.9), GREY())
    box('cpubld', (1.8, 1.7, 1.8), (-3.5, 1.75, -1.1), mat('cpuM', (0.25, 0.35, 0.55), 0.6), bevel=0.06)
    cone('cpuroof', 1.5, 0.8, (-3.5, 3.0, -1.1), RED_LT()).rotation_euler = (0, 0, 0)
    box('bridge', (3.4, 0.18, 1.0), (-1.4, 1.02, -0.2), DARK())
    # the big DIAL
    dial = empty('DIAL', (2.9, 0, 0.7))
    box('dpost', (0.24, 1.6, 0.24), (0, 0.8, 0), GREY(), dial)
    wheel = empty('wheel', (0, 2.15, 0), dial)
    torus('rim', 0.88, 0.11, (0, 0, 0), RED_LT(), wheel)
    for a in (0, math.pi / 3, 2 * math.pi / 3):
        sp2 = box('spoke', (1.6, 0.1, 0.08), (0, 0, 0), RED_LT(), wheel); sp2.rotation_euler = (0, 0, a)
    cyl('dhub', 0.2, 0.16, (0, 0, 0), DARK(), wheel)
    K(wheel, 1, rot=(0, 0, 0)); K(wheel, F(2.6), rot=(0, 0, 0)); K(wheel, F(4.4), rot=(0, 0, -1.1))
    K(wheel, F(6.6), rot=(0, 0, -2.6)); K(wheel, F(7.6), rot=(0, 0, -1.85)); K(wheel, NFRAMES, rot=(0, 0, -1.85))
    # brain slices: 30 small brains in 3 groups of 10
    slices = []
    for i in range(30):
        sl = make_brain(0.27, PINK(), 20 + i, (0, -3, 0))
        sl.scale = (0, 0, 0); K(sl, 1, scale=(0, 0, 0))
        slices.append(sl)
    def hop(sl, t0, x_from, x_to, y=1.45):
        K(sl, F(t0), loc=(x_from, y, -0.2), scale=(0, 0, 0))
        K(sl, F(t0 + 0.08), loc=(x_from, y, -0.2), scale=(1, 1, 1))
        K(sl, F(t0 + 0.45), loc=((x_from + x_to) / 2, y + 0.55, -0.2), scale=(1, 1, 1))
        K(sl, F(t0 + 0.9), loc=(x_to, y, -0.2), scale=(1, 1, 1))
        K(sl, NFRAMES, loc=(x_to, y, -0.2))
    # beat 1 (dial 10): ten slices cross to the CPU side
    for i in range(10):
        hop(slices[i], 2.7 + i * 0.16, 0.2 - (i % 3) * 0.3, -3.3 - (i % 4) * 0.3)
    # backpack bursts + party hat at the end of beat 1
    K(pack, F(4.35), scale=(1, 1, 1)); K(pack, F(4.5), scale=(1.3, 1.2, 1.3)); K(pack, F(4.75), scale=(1, 1, 1))
    hat = cone('hat', 0.42, 0.8, (0.9, 5.15, -0.35), YELLOW())
    hat.scale = (0, 0, 0); K(hat, 1, scale=(0, 0, 0)); K(hat, F(4.5), scale=(0, 0, 0)); K(hat, F(4.65), scale=(1, 1, 1))
    K(brain, F(4.5), loc=(0.9, 3.95, -0.35)); K(brain, F(4.7), loc=(0.9, 4.35, -0.35)); K(brain, NFRAMES, loc=(0.9, 4.35, -0.35))
    # beat 2 (dial 30): ten more slices crowd in; RED crawls through syrup
    for i in range(10, 20):
        hop(slices[i], 5.0 + (i - 10) * 0.13, 0.2 - (i % 3) * 0.3, -2.5 - (i % 5) * 0.3)
    syrup = cyl('syrup', 1.5, 0.16, (0.9, 0.1, 0.4), mat('syr', (0.85, 0.55, 0.1), 0.25, 0, 0.55), verts=32)
    syrup.scale = (0, 0, 0); K(syrup, 1, scale=(0, 0, 0)); K(syrup, F(5.1), scale=(0, 0, 0)); K(syrup, F(5.5), scale=(1, 1, 1))
    K(syrup, F(6.9), scale=(1, 1, 1)); K(syrup, F(7.2), scale=(0, 0, 0))
    K(red['root'], F(4.9), loc=(0.9, 0, 0.4), rot=(0, 0, 0)); K(red['root'], F(5.3), loc=(0.9, -0.18, 0.4), rot=(0.3, 0, 0))
    K(red['root'], F(6.9), loc=(0.9, -0.18, 0.4), rot=(0.3, 0, 0)); K(red['root'], F(7.4), loc=(0.9, 0, 0.4), rot=(0, 0, 0))
    # beat 3 (dial 20): the extra ten slices hop back; RED strides smooth, thumbs up
    for i in range(10, 20):
        sl = slices[i]
        K(sl, F(7.3 + (i - 10) * 0.1), loc=(-2.5 - (i % 5) * 0.3, 2.0, -0.2), scale=(1, 1, 1))
        K(sl, F(7.75 + (i - 10) * 0.1), loc=(0.1, 1.45, -0.2), scale=(0, 0, 0))
    bob_keys(red['root'], F(7.5), NFRAMES, amp=0.05, cycles=5, y0=0.0)
    K(red['arms'][-1], F(7.6), rot=(0, 0, 0)); K(red['arms'][-1], F(8.0), rot=(0, 0, -2.5)); K(red['arms'][-1], NFRAMES, rot=(0, 0, -2.5))
# scenes 6-9 + main (appended into build_scenes.py)
def scene6():
    sc, cam = reset(); workshop((0, 2.2, 14.5), (0, 1.5, 0))
    box('track', (11, 0.25, 2.4), (0, 0.12, 0), mat('trackM', (0.2, 0.22, 0.28), 0.8), bevel=0.05)
    red = make_red((-3.0, 0.25, 0))
    pack = box('pack', (1.7, 1.9, 0.75), (0, 2.05, -0.78), TEAL(), red['root'], bevel=0.08)
    flap = box('flap', (1.7, 0.08, 0.8), (0, 3.0, -0.78), TEAL(), red['root'])
    flap.data.transform(__import__('mathutils').Matrix.Translation((0, 0, -0.4)))
    K(flap, 1, rot=(0.9, 0, 0)); K(flap, F(1.9), rot=(0.9, 0, 0)); K(flap, F(2.2), rot=(0, 0, 0))
    brain = make_brain(0.55, PINK(), 11, (-3.0, 4.6, -0.4))
    K(brain, 1, loc=(-3.0, 4.6, -0.4)); K(brain, F(1.0), loc=(-3.0, 4.9, -0.4))
    K(brain, F(1.9), loc=(-3.0, 3.6, -0.4)); K(brain, NFRAMES, loc=(-3.0, 3.6, -0.4))
    # brain rides in the pack: parent its motion to RED's sprint by matching keys
    tuner = make_tuner((3.3, 0, 1.9))
    chk = make_checklist((-3.4, 0, 0.6))
    K(chk['tick'], 1, scale=(0, 0, 0)); K(chk['tick'], F(6.2), scale=(0, 0, 0)); K(chk['tick'], F(6.45), scale=(1, 1, 1))
    # sprint: RED crosses the workshop, brain follows in the pack
    K(red['root'], 1, loc=(-3.0, 0.25, 0)); K(red['root'], F(2.2), loc=(-3.0, 0.25, 0))
    K(brain, F(2.2), loc=(-3.0, 3.6, -0.4)); K(brain, F(5.2), loc=(1.0, 3.6, -0.4)); K(brain, F(6.7), loc=(3.0, 3.6, -0.4))
    bob_keys(red['root'], F(2.2), F(6.7), amp=0.05, cycles=12, y0=0.25, x0=-3.0, x1=3.0, z0=0)
    for s in (-1, 1):
        spin_keys(red['fans'][s][1], F(2.2), F(6.7), turns=14)
    # speed lines streaking past
    for i in range(7):
        ln = box('speedline', (1.6, 0.05, 0.05), (8, 1 + i * 0.45, 0.9), mat('slM', (0.9, 0.95, 1.0), 0.4, 0, 0.45))
        K(ln, F(2.4 + i * 0.3), loc=(8, 1 + i * 0.45, 0.9))
        K(ln, F(3.1 + i * 0.3), loc=(-8, 1 + i * 0.45, 0.9))
        K(ln, F(4.6 + i * 0.3), loc=(8, 1 + i * 0.45, 0.9))
        K(ln, F(5.3 + i * 0.3), loc=(-8, 1 + i * 0.45, 0.9))
    # coffee ripples as she passes
    K(tuner['coffee'], F(5.1), scale=(1, 1, 1)); K(tuner['coffee'], F(5.35), scale=(1.25, 1, 1.25))
    K(tuner['coffee'], F(5.6), scale=(1, 1, 1)); K(tuner['coffee'], F(5.85), scale=(1.18, 1, 1.18)); K(tuner['coffee'], NFRAMES, scale=(1, 1, 1))

def scene7():
    sc, cam = reset(); workshop((-0.8, 2.3, 13.4), (-0.8, 1.7, 0))
    # camera pans right to follow the challenger, then returns
    camkey(cam, 1, (-0.8, 2.3, 13.4), (-0.8, 1.7, 0))
    camkey(cam, F(2.0), (-0.8, 2.3, 13.4), (-0.8, 1.7, 0))
    camkey(cam, F(3.4), (2.2, 2.3, 13.4), (2.2, 1.7, 0))
    camkey(cam, F(6.8), (2.2, 2.3, 13.4), (2.2, 1.7, 0))
    camkey(cam, F(8.2), (-0.8, 2.3, 13.4), (-0.8, 1.7, 0))
    camkey(cam, NFRAMES, (-0.8, 2.3, 13.4), (-0.8, 1.7, 0))
    red = make_red((-1.4, 0, 0.4))
    pack = box('pack', (1.7, 1.9, 0.75), (0, 2.05, -0.78), TEAL(), red['root'], bevel=0.08)
    brain = make_brain(1.02, PINK(), 7, (-1.4, 4.0, -0.35))
    bob_keys(red['root'], 1, NFRAMES, amp=0.04, cycles=10, y0=0.0)
    # 128K scroll unrolling behind her
    scroll = box('scroll128', (1, 0.04, 0.8), (-3.4, 0.35, -1.9), mat('scrollM', (0.92, 0.88, 0.75), 0.8))
    scroll.data.transform(__import__('mathutils').Matrix.Translation((0.5, 0, 0)))
    K(scroll, 1, scale=(0.4, 1, 1)); K(scroll, F(5.5), scale=(7.5, 1, 1)); K(scroll, NFRAMES, scale=(7.5, 1, 1))
    # conveyor + CPU platform (left), slices cycling
    box('cpuplat', (2.6, 0.9, 2.4), (-3.9, 0.45, -0.9), GREY())
    box('cpubld', (1.8, 1.6, 1.7), (-3.9, 1.7, -1.1), mat('cpuM', (0.25, 0.35, 0.55), 0.6), bevel=0.06)
    box('bridge', (2.8, 0.18, 1.0), (-2.6, 1.02, -0.2), DARK())
    for i in range(5):
        sl = make_brain(0.26, PINK(), 40 + i, (0, -3, 0))
        sl.scale = (0, 0, 0); K(sl, 1, scale=(0, 0, 0))
        for cyc in range(2):
            t0 = 0.6 + cyc * 3.9 + i * 0.35
            K(sl, F(t0), loc=(-1.9, 1.45, -0.2), scale=(1, 1, 1))
            K(sl, F(t0 + 1.1), loc=(-3.6, 1.45, -0.2), scale=(1, 1, 1))
            K(sl, F(t0 + 1.25), loc=(-3.6, 1.45, -0.2), scale=(0, 0, 0))
    # dial at 20, static
    dial = empty('DIAL', (2.8, 0, 0.9))
    box('dpost', (0.24, 1.6, 0.24), (0, 0.8, 0), GREY(), dial)
    wheel = empty('wheel', (0, 2.15, 0), dial)
    torus('rim', 0.88, 0.11, (0, 0, 0), RED_LT(), wheel)
    for a in (0, math.pi / 3, 2 * math.pi / 3):
        sp2 = box('spoke', (1.6, 0.1, 0.08), (0, 0, 0), RED_LT(), wheel); sp2.rotation_euler = (0, 0, a)
    wheel.rotation_euler = (0, 0, -1.85)
    # door frame the challenger gets stuck in
    box('postL', (0.28, 3.6, 0.28), (3.4, 1.8, -0.9), GREY())
    box('postR', (0.28, 3.6, 0.28), (5.4, 1.8, -0.9), GREY())
    box('lintel', (2.3, 0.3, 0.28), (4.4, 3.65, -0.9), GREY())
    # TRUNKMIX challenger: big purple brain + cape
    chal = empty('CHAL', (8.2, 0, -0.9))
    cb = make_brain(1.12, PURPLE(), 33, (0, 2.2, 0)); cb.parent = chal
    cape = box('cape', (1.9, 2.4, 0.06), (0.85, 1.7, -0.35), mat('capeM', (0.35, 0.1, 0.5), 0.6), chal, bevel=0.02)
    cape.rotation_euler = (0, 0.25, 0.12)
    blob(chal, (0, 0.03, 0), 1.3)
    K(chal, 1, loc=(8.2, 0, -0.9)); K(chal, F(2.0), loc=(8.2, 0, -0.9))
    K(chal, F(3.2), loc=(4.4, 0, -0.9))
    for j in range(5):
        K(chal, F(3.5 + j * 0.36), loc=(4.4 - 0.14 * (j % 2), 0, -0.9), rot=(0, 0, 0.1 if j % 2 else -0.1))
    K(chal, F(5.4), loc=(4.4, 0, -0.9), rot=(0, 0, 0))
    K(chal, F(8.6), loc=(9.0, 0, -0.9))
    # sticky note flies from RED's forehead onto the challenger
    K(red['note'], F(6.5), scale=(1, 1, 1)); K(red['note'], F(6.6), scale=(0, 0, 0))
    fly = box('flynote', (0.42, 0.42, 0.02), (-1.85, 3.05, 0.86), YELLOW())
    fly.scale = (0, 0, 0); K(fly, 1, scale=(0, 0, 0)); K(fly, F(6.6), scale=(0, 0, 0))
    K(fly, F(6.7), loc=(-1.85, 3.05, 0.86), scale=(1, 1, 1), rot=(0, 0, 0.4))
    K(fly, F(7.15), loc=(1.6, 3.9, 0.2), rot=(0, 0, 2.2))
    K(fly, F(7.7), loc=(5.15, 2.9, 0.15), rot=(0, 0, 0.15)); K(fly, NFRAMES, loc=(9.75, 2.9, 0.15))

def scene8():
    sc, cam = reset(); workshop((0, 2.25, 12.8), (0, 1.6, 0))
    red = make_red((-2.2, 0, 0.3))
    tuner = make_tuner((3.1, 0, 1.1))
    # goggles pushed up on the tuner's head
    torus('gog1', 0.13, 0.035, (2.92, 2.52, 1.42), DARK())
    torus('gog2', 0.13, 0.035, (3.28, 2.52, 1.42), DARK())
    chk = make_checklist((-2.95, 0, -0.9))
    K(chk['tick'], 1, scale=(0, 0, 0)); K(chk['tick'], F(9.0), scale=(0, 0, 0)); K(chk['tick'], F(9.25), scale=(1, 1, 1))
    # the from-scratch gearbox on a cart
    cart = empty('CART', (6.4, 0, 0.6))
    box('cartbed', (2.9, 0.18, 1.7), (0, 0.62, 0), DARK(), cart, bevel=0.04)
    for wx in (-1.15, 1.15):
        for wz in (-0.65, 0.65):
            cyl('cwheel', 0.3, 0.12, (wx, 0.3, wz), GREY(), cart, rot=(math.radians(90), 0, 0))
    gears = []
    gpos = [(-0.95, 1.45, 0.25, 0.52, STEEL()), (-0.1, 1.6, -0.3, 0.66, GOLD()), (0.85, 1.4, 0.3, 0.48, STEEL()),
            (-0.55, 2.35, -0.2, 0.44, GOLD()), (0.45, 2.3, 0.15, 0.4, STEEL())]
    for (gx, gy, gz, gr, gm) in gpos:
        gears.append(make_gear(gr, 9, gm, pos=(gx, gy, gz)))
        gears[-1].parent = cart
    amber = make_gear(0.3, 8, AMBER_E(), pos=(1.25, 2.15, -0.25)); amber.parent = cart
    K(cart, 1, loc=(6.4, 0, 0.6)); K(cart, F(1.9), loc=(1.2, 0, 0.6)); K(cart, F(6.7), loc=(1.2, 0, 0.6))
    K(cart, F(8.3), loc=(3.9, 0, -2.2))
    for g in gears: spin_keys(g, F(2.4), F(6.1), turns=3)
    spin_keys(amber, F(2.4), F(6.1), turns=2)
    # green FASTER flashes, one per gear
    for i, (gx, gy, gz, gr, gm) in enumerate(gpos):
        fl = cyl('flash', gr + 0.12, 0.05, (gx, gy, gz + 0.22), GREEN_E(), cart)
        fl.scale = (0, 0, 0); K(fl, 1, scale=(0, 0, 0))
        t0 = 2.6 + i * 0.62
        K(fl, F(t0), scale=(0, 0, 0)); K(fl, F(t0 + 0.15), scale=(1, 1, 1)); K(fl, F(t0 + 0.5), scale=(0, 0, 0))
    # RED's victory dance, frozen by the amber gear
    bob_keys(red['root'], F(3.1), F(6.05), amp=0.13, cycles=7, y0=0.0)
    K(red['root'], F(6.05), loc=(-2.2, 0.13, 0.3)); K(red['root'], NFRAMES, loc=(-2.2, 0.13, 0.3))
    K(red['arms'][-1], F(3.1), rot=(0, 0, 0)); K(red['arms'][-1], F(3.5), rot=(0, 0, -2.4)); K(red['arms'][-1], F(6.05), rot=(0, 0, -2.4)); K(red['arms'][-1], NFRAMES, rot=(0, 0, -2.4))
    K(red['arms'][1], F(3.1), rot=(0, 0, 0)); K(red['arms'][1], F(3.5), rot=(0, 0, 1.6)); K(red['arms'][1], F(6.05), rot=(0, 0, 1.6)); K(red['arms'][1], NFRAMES, rot=(0, 0, 1.6))
    # tag on the shelf + dust bunny, shelved not forgotten
    tag = text3d('tag', '16 OF 17', (3.9, 1.15, -1.45), 0.42, YELLOW())
    K(tag, 1, scale=(0, 0, 0)); K(tag, F(8.3), scale=(0, 0, 0)); K(tag, F(8.55), scale=(1, 1, 1))
    bunny = sph('bunny', 0.17, (3.3, 0.85, -2.4), mat('bun', (0.6, 0.6, 0.65), 0.95), scale=(1, 0.75, 1))
    bunny.scale = (0, 0, 0); K(bunny, 1, scale=(0, 0, 0)); K(bunny, F(8.9), scale=(0, 0, 0)); K(bunny, F(9.05), scale=(1, 0.75, 1))
    K(bunny, F(9.45), loc=(3.3, 0.85, -2.4)); K(bunny, F(9.62), loc=(4.6, 1.15, -2.6))

def scene9():
    sc, cam = reset(); workshop((0, 2.6, 13.8), (0, 1.55, 0))
    box('track', (12, 0.25, 2.4), (0, 0.12, 0.2), mat('trackM', (0.2, 0.22, 0.28), 0.8), bevel=0.05)
    red = make_red((-2.9, 0.25, 0.2))
    red['note'].scale = (0, 0, 0)
    bob_keys(red['root'], 1, NFRAMES, amp=0.04, cycles=14, y0=0.25, x0=-2.9, x1=2.9, z0=0.2)
    for s in (-1, 1):
        spin_keys(red['fans'][s][1], 1, NFRAMES, turns=10)
    # guard switch glowing green, back right
    box('gpost', (0.22, 2.4, 0.22), (3.2, 1.2, -2.6), GREY())
    box('gbox', (0.62, 0.8, 0.3), (3.2, 2.55, -2.6), mat('gboxM', (0.75, 0.15, 0.12), 0.5), bevel=0.04)
    sph('lampG', 0.1, (3.2, 3.12, -2.42), GREEN_E())
    # shelved gearbox in the background
    cart = empty('CART9', (3.6, 0, -3.2))
    box('cartbed', (2.6, 0.18, 1.5), (0, 0.62, 0), DARK(), cart, bevel=0.04)
    g1 = make_gear(0.55, 9, STEEL(), pos=(-0.6, 1.4, 0)); g1.parent = cart
    g2 = make_gear(0.45, 9, GOLD(), pos=(0.5, 1.5, 0)); g2.parent = cart
    text3d('tag9', '16 OF 17', (3.6, 0.95, -2.35), 0.4, YELLOW())
    # conveyor humming in the background left
    box('bridge', (3.0, 0.18, 1.0), (-3.4, 1.02, -1.6), DARK())
    for i in range(3):
        sl = make_brain(0.24, PINK(), 60 + i, (0, -3, 0))
        for cyc in range(3):
            t0 = 0.4 + cyc * 2.7 + i * 0.5
            K(sl, F(t0), loc=(-2.2, 1.4, -1.6)); K(sl, F(t0 + 1.3), loc=(-4.6, 1.4, -1.6))
            K(sl, F(t0 + 1.45), loc=(-4.6, 1.4, -1.6), scale=(0, 0, 0))
            K(sl, F(t0), scale=(1, 1, 1))
    tuner = make_tuner((3.0, 0, 1.6))
    chk = make_checklist((-3.3, 0, 0.8))
    K(chk['tick'], 1, scale=(1, 1, 1))
    # tuner closes the checklist and nods; RED winks on the final beat
    K(chk['board'], F(6.6), rot=(0, 0, 0)); K(chk['board'], F(7.1), rot=(-1.15, 0, 0))
    K(tuner['head'], F(7.3), rot=(0, 0, 0)); K(tuner['head'], F(7.6), rot=(0.28, 0, 0)); K(tuner['head'], F(8.0), rot=(0, 0, 0))
    eye = red['fans'][1][2]
    K(eye, F(7.85), scale=(1, 1, 1)); K(eye, F(7.98), scale=(1, 0.12, 1)); K(eye, F(8.25), scale=(1, 1, 1))

BUILDERS = {1: scene1, 2: scene2, 3: scene3, 4: scene4, 5: scene5, 6: scene6, 7: scene7, 8: scene8, 9: scene9}
BUILDERS[SCENE]()
_still = os.environ.get('STILL')
if _still:
    bpy.context.scene.frame_start = bpy.context.scene.frame_end = int(_still)
bpy.ops.render.render(animation=True)
print('RENDER DONE scene', SCENE)
