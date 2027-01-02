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
