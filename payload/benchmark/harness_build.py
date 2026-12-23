"""Easy Scene Optimizer benchmark: build the kill cases (1, 2, 4, 6, 7) by code (SPEC "Tuning set").

Textures: CC0 Poly Haven sets pinned in assets.json (URL + md5 + size), fetched by this CI harness only, never by the
add-on. Run inside Blender. build(case, folder) -> path of the saved .blend.
Counts follow SPEC except Ruling R1 (case 2: 20 images, runner RAM). Lighting: world grey + one sun, max bounces 4
(harness choice, same for every route).
"""
import bpy, bmesh, hashlib, json, math, os, random, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = json.load(open(os.path.join(HERE, "assets.json")))
CACHE = os.path.abspath(os.environ.get("ESO_ASSET_CACHE", "eso_assets"))
FETCHED = {}


def fetch(set_id, m):
    e = ASSETS["sets"][set_id][m]
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, os.path.basename(e["url"]))
    if not (os.path.exists(f) and os.path.getsize(f) == e["size"]):
        for k in range(5):
            try:
                req = urllib.request.Request(e["url"], headers={"User-Agent": "brightstep-blender-bench"})
                with urllib.request.urlopen(req, timeout=180) as r, open(f + ".part", "wb") as w:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        w.write(b)
                os.replace(f + ".part", f)
                break
            except Exception as ex:  # noqa: BLE001
                print("fetch retry", e["url"], ex, flush=True)
    data = open(f, "rb").read()
    if hashlib.md5(data).hexdigest() != e["md5"]:
        raise RuntimeError("md5 mismatch " + f)
    FETCHED[os.path.basename(f)] = hashlib.sha256(data).hexdigest()
    return f


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = 64
    s.cycles.seed = 7001
    s.cycles.use_denoising = False
    s.cycles.use_adaptive_sampling = False
    s.cycles.max_bounces = 4
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1920, 1080, 100
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.color_depth = "8"
    s.frame_start = s.frame_end = s.frame_current = 1
    w = bpy.data.worlds.new("World")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.65, 0.7, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    s.world = w
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))
    s.collection.objects.link(sun)
    return s


def material(set_id, maps=("Diffuse", "Rough", "nor_gl")):
    m = bpy.data.materials.new(set_id.split("@")[0])
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    for i, k in enumerate(maps):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.location = (-600, -300 * i)
        t.image = bpy.data.images.load(fetch(set_id, k))
        if k == "Diffuse":
            nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        elif k == "Rough":
            t.image.colorspace_settings.name = "Non-Color"
            nt.links.new(t.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            t.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(t.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def box_mesh(name, sx, sy, sz, tile, cell):
    """Box of size sx, sy, sz (origin at bottom centre), faces cut into cells <= `cell` m, UV = world metres / tile."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z = (v.co.z + 0.5) * sz
    cuts = max(0, int(max(sx, sy, sz) / cell) - 1)
    if cuts:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=min(cuts, 40), use_grid_fill=True)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        a, b = [i for i in range(3) if i != ax]
        for lp in f.loops:
            lp[uv].uv = (lp.vert.co[a] / tile, lp.vert.co[b] / tile)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def sphere_mesh(name, r, tile):
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r, calc_uvs=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for d in me.uv_layers[0].data:
        d.uv = (d.uv[0] * 2 * math.pi * r / tile, d.uv[1] * math.pi * r / tile)
    return me


def obj(name, me, loc, mat=None, coll=None, rot=(0, 0, 0)):
    o = bpy.data.objects.new(name, me)
    o.location = loc
    o.rotation_euler = rot
    if mat is not None:
        o.data.materials.clear()
        o.data.materials.append(mat)
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def camera(loc, target, lens=24):
    s = bpy.context.scene
    c = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    c.data.lens = lens
    c.data.clip_end = 2000
    s.collection.objects.link(c)
    c.location = loc
    t = bpy.data.objects.new("CamTarget", None)
    t.location = target
    s.collection.objects.link(t)
    k = c.constraints.new("TRACK_TO")
    k.target = t
    k.track_axis, k.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    s.camera = c
    return c


def room(sets, rng, size=(12, 10, 3.2)):
    """Archviz interior: walls, floor, ceiling and furniture boxes, one material per set."""
    mats = [material(s + "@4k") for s in sets]
    X, Y, Z = size
    parts = [("Floor", (X, Y, 0.05), (0, 0, -0.05)), ("Ceiling", (X, Y, 0.05), (0, 0, Z)),
             ("WallN", (X, 0.1, Z), (0, Y / 2, 0)), ("WallS", (X, 0.1, Z), (0, -Y / 2, 0)),
             ("WallE", (0.1, Y, Z), (X / 2, 0, 0)), ("WallW", (0.1, Y, Z), (-X / 2, 0, 0))]
    for i, (n, sz, loc) in enumerate(parts):
        obj(n, box_mesh(n, *sz, tile=2.0, cell=0.4), loc, mats[i])
    for i in range(len(parts), len(mats)):
        sx, sy, sz = rng.uniform(0.4, 2.0), rng.uniform(0.4, 2.0), rng.uniform(0.3, 2.2)
        loc = (rng.uniform(-X / 2 + 1, X / 2 - 1), rng.uniform(-Y / 2 + 1, Y / 2 - 1), 0)
        obj("Furn%02d" % i, box_mesh("Furn%02d" % i, sx, sy, sz, tile=1.0, cell=0.15), loc, mats[i],
            rot=(0, 0, rng.uniform(0, math.pi)))
    lt = bpy.data.objects.new("Area", bpy.data.lights.new("Area", "AREA"))
    lt.data.energy, lt.data.size = 2000, 4
    lt.location = (0, 0, Z - 0.1)
    bpy.context.scene.collection.objects.link(lt)
    camera((-X / 2 + 1.2, -Y / 2 + 1.2, 1.6), (X / 4, Y / 4, 0.9), lens=20)


def case1():
    room(ASSETS["lists"]["interior"][:40], random.Random(1))


def case7():
    room(ASSETS["lists"]["interior"][:20], random.Random(7))
    for im in bpy.data.images:
        if im.source == "FILE":
            im.pack()


def case2():
    rng = random.Random(2)
    sets = ASSETS["lists"]["facade"][:10]
    mats = [material(s + "@8k", ("Diffuse", "nor_gl")) for s in sets]
    ground = box_mesh("Street", 40, 1700, 0.1, tile=4, cell=20)
    gm = bpy.data.materials.new("Asphalt")
    gm.diffuse_color = (0.08, 0.08, 0.08, 1)
    obj("Street", ground, (0, 800, -0.1), gm)
    for i in range(200):
        side = -1 if i % 2 else 1
        y = 5 + (i // 2) * 8.0
        sx, sy, sz = rng.uniform(8, 16), 7.6, rng.uniform(10, 60)
        x = side * (10 + sx / 2)
        obj("Bld%03d" % i, box_mesh("Bld%03d" % i, sx, sy, sz, tile=10.0, cell=2.0), (x, y, 0), mats[i % 10])
    camera((0, -2, 1.7), (0, 200, 8), lens=24)


def case4():
    rng = random.Random(4)
    sets = ASSETS["lists"]["bark"][:4]
    mats = [material(s + "@4k", ("Diffuse", "nor_gl")) for s in sets]
    lib = bpy.data.collections.new("TreeLib")
    bpy.context.scene.collection.children.link(lib)
    trees = []
    for t in range(4):
        c = bpy.data.collections.new("Tree%d" % t)
        lib.children.link(c)
        h = 6 + 2 * t
        obj("Trunk%d" % t, box_mesh("Trunk%d" % t, 0.5, 0.5, h, tile=1.0, cell=0.25), (0, 0, 0), mats[t], c)
        obj("Crown%d" % t, sphere_mesh("Crown%d" % t, 2.0 + 0.4 * t, tile=2.0), (0, 0, h), mats[t], c)
        trees.append(c)
    lib.hide_render = True
    vl = bpy.context.view_layer.layer_collection.children["TreeLib"]
    vl.exclude = True
    gm = bpy.data.materials.new("Ground")
    gm.diffuse_color = (0.15, 0.2, 0.08, 1)
    obj("Ground", box_mesh("Ground", 400, 400, 0.1, tile=4, cell=50), (0, 150, -0.1), gm)
    for i in range(500):
        e = bpy.data.objects.new("TreeInst%03d" % i, None)
        e.instance_type = "COLLECTION"
        e.instance_collection = trees[i % 4]
        e.location = (rng.uniform(-150, 150), rng.uniform(4, 300), 0)
        e.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        bpy.context.scene.collection.objects.link(e)
    camera((0, -3, 1.7), (0, 60, 4), lens=28)


def case6():
    rng = random.Random(6)
    sets = ASSETS["lists"]["interior"][:20]
    mats = [material(s + "@4k") for s in sets]
    obj("Hero", box_mesh("Hero", 1.0, 1.0, 1.0, tile=1.0, cell=0.05), (0, 0, 0), mats[0])
    for i in range(1, 20):
        sx, sy, sz = rng.uniform(1, 6), rng.uniform(1, 6), rng.uniform(1, 8)
        loc = (rng.choice([-1, 1]) * rng.uniform(3, 25), rng.uniform(-190, 20), 0)
        obj("Obj%02d" % i, box_mesh("Obj%02d" % i, sx, sy, sz, tile=2.0, cell=0.5), loc, mats[i])
    gm = bpy.data.materials.new("Ground")
    gm.diffuse_color = (0.3, 0.3, 0.3, 1)
    obj("Ground", box_mesh("Ground", 80, 260, 0.1, tile=4, cell=20), (0, -90, -0.1), gm)
    s = bpy.context.scene
    s.frame_start, s.frame_end = 1, 120
    c = camera((0, -200.5, 0.5), (0, 0, 0.5), lens=35)
    t = bpy.data.objects["CamTarget"]
    t.location = (0, 10, 0.5)
    c.location = (0, -200.5, 0.5)
    c.keyframe_insert("location", frame=1)
    c.location = (0, -1.0, 0.5)  # 0.5 m from the hero's front face (y = -0.5)
    c.keyframe_insert("location", frame=120)
    try:  # linear dolly; on 5.x layered actions the legacy list may be missing (then Bezier, still 200 m -> 0.5 m)
        for fc in c.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    except Exception:  # noqa: BLE001
        pass
    s.frame_set(1)


CASES = {1: case1, 2: case2, 4: case4, 6: case6, 7: case7}


def build(case, folder):
    os.makedirs(folder, exist_ok=True)
    reset()
    CASES[case]()
    p = os.path.join(os.path.abspath(folder), "case%02d.blend" % case)
    bpy.ops.wm.save_as_mainfile(filepath=p)
    return p
