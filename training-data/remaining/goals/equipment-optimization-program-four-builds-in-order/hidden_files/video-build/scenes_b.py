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
