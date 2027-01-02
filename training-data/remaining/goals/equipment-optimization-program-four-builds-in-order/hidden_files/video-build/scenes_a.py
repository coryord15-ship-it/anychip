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
