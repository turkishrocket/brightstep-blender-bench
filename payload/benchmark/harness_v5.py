# SPDX-License-Identifier: GPL-3.0-or-later
"""Easy Volumetric Clouds kill step 0.2, V5 only (SPEC Ruling R1, 23 Dec 2026): free Easy Clouds 2.2.0 through its
own three buttons, rendered in Cycles (128 spp, OIDN off) and EEVEE (64 samples), 960x540, Film Transparent,
sun 30 deg + Sky Texture world, view transform Standard. V5 = IoU of the alpha >= 0.1 masks, EEVEE never empty.
Outer (CI case, blender -b): re-runs itself under xvfb-run (EEVEE needs a GL context) and copies the JSON.
    blender -b --factory-startup --python benchmark/harness_v5.py -- <route> <case> <out.json>
route: easyclouds | selftest (a plain Principled Volume cube: Cycles vs Cycles must give IoU 1.0)"""
import json, math, os, subprocess, sys, tempfile, time, traceback, zipfile
import bpy
import numpy as np

A = sys.argv[sys.argv.index("--") + 1:]
ROUTE, CASE, OUT = A[0], int(A[1]), os.path.abspath(A[2])
HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(os.path.dirname(HERE), "ext", "easy_clouds-2.2.0.zip")
V5_IOU = 0.85

# case -> (button, scale, azimuth deg, extra). Ruling R1 maps the SPEC case groups onto Easy Clouds' own buttons.
CASES = {
    1: ("cloud", 1, 0, ""), 2: ("cloud", 1, 90, ""), 3: ("cloud", 1, 180, ""), 4: ("cloud", 1, 270, ""),
    5: ("cloud", 1, 30, "guide"), 6: ("cloud", 1, 120, "guide"), 7: ("cloud", 1, 210, "guide"),
    8: ("cloud", 1, 300, "guide"),
    9: ("cloud", 1, 45, "drift"), 10: ("cloud", 1, 135, "drift"), 11: ("cloud", 1, 225, "drift"),
    12: ("cloud", 1, 315, "keys"), 13: ("sphere", 1, 15, "keys"),
    14: ("layer", 1, 0, "low"), 15: ("layer", 1, 60, "mid"), 16: ("layer", 1, 200, "high"),
    17: ("cloud", 10, 75, "scaled"), 18: ("cloud", 1, 160, "two"), 19: ("sphere", 1, 250, "eevee"),
    20: ("cloud", 1, 330, "save"),
}


def outer():
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, EVC_INNER="1", BLENDER_USER_RESOURCES=tmp)
    inner_out = OUT + ".inner.json"
    cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x800x24", bpy.app.binary_path, "-b", "--factory-startup",
           "-t", "4", "--python", os.path.abspath(__file__), "--", ROUTE, str(CASE), inner_out]
    r = {"route": ROUTE, "case": CASE, "blender": bpy.app.version_string}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1300)
        r["rc"] = p.returncode
        open(OUT + ".log", "w").write(p.stdout[-60000:] + "\n---\n" + p.stderr[-20000:])
    except Exception as e:  # noqa: BLE001
        r["error"] = str(e)
    r["seconds"] = round(time.time() - t0, 1)
    r["inner"] = json.load(open(inner_out)) if os.path.exists(inner_out) else None
    r["ok"] = bool(r["inner"] and r["inner"].get("done"))
    json.dump(r, open(OUT, "w"), indent=1)
    print("EVC", ROUTE, CASE, "ok", r["ok"], (r["inner"] or {}).get("V5"))


def load_easyclouds():
    d = tempfile.mkdtemp()
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(os.path.join(d, "easy_clouds"))
    sys.path.insert(0, d)
    import easy_clouds  # noqa: F401
    easy_clouds.register()


def build(case):
    button, scale, az, extra = CASES[case]
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    objs = []
    if ROUTE == "selftest":
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object
        m = bpy.data.materials.new("vol")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.remove(nt.nodes.get("Principled BSDF"))
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        nt.links.new(pv.outputs[0], nt.nodes.get("Material Output").inputs["Volume"])
        o.data.materials.append(m)
        objs.append(o)
    else:
        n = 2 if extra == "two" else 1
        for k in range(n):
            getattr(bpy.ops.easyclouds, "create_" + button)()
            o = [x for x in bpy.data.objects if x not in objs][-1]
            o.location.x = 0.5 * k
            objs.append(o)
    for o in objs:
        o.scale = (scale, scale, scale)
        if extra == "drift":   # Ruling R1: the only documented way to move a cloud is moving the object
            o.keyframe_insert("location", frame=1)
            o.location.x += 0.5
            o.keyframe_insert("location", frame=100)
    bpy.context.view_layer.update()
    # frame: camera on a circle around the bbox centre
    pts = np.array([o.matrix_world @ v.co for o in objs for v in o.data.vertices])
    c = pts.mean(0)
    size = float(np.max(pts.max(0) - pts.min(0)))
    alt = {"low": -0.3, "mid": 0.15, "high": 0.6}.get(extra, 0.25)
    d = 2.0 * size
    cam_d = bpy.data.cameras.new("cam")
    cam_d.lens = 35
    cam_d.clip_end = 10 * d
    cam = bpy.data.objects.new("cam", cam_d)
    bpy.context.collection.objects.link(cam)
    a = math.radians(az)
    cam.location = (c[0] + d * math.sin(a), c[1] - d * math.cos(a), c[2] + d * alt)
    from mathutils import Vector
    cam.rotation_euler = (Vector(c) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    sun_d = bpy.data.lights.new("sun", "SUN")
    sun_d.energy = 3.0
    sun = bpy.data.objects.new("sun", sun_d)
    sun.rotation_euler = (math.radians(60), 0, math.radians(40))
    bpy.context.collection.objects.link(sun)
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    try:
        sky.sun_elevation = math.radians(30)
    except Exception:  # noqa: BLE001
        pass
    w.node_tree.links.new(sky.outputs[0], w.node_tree.nodes["Background"].inputs[0])
    bpy.context.scene.world = w
    return 50 if extra == "drift" else 1


def render(engine, frame):
    sc = bpy.context.scene
    sc.frame_set(frame)
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 960, 540, 100
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    if engine == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = 128
        sc.cycles.use_denoising = False
        sc.cycles.seed = 0
    else:
        sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [
            e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
        sc.eevee.taa_render_samples = 64
    path = os.path.join(tempfile.gettempdir(), f"evc_{ROUTE}_{CASE}_{engine}.png")
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    a = np.empty(im.size[0] * im.size[1] * 4, dtype=np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(-1, 4)[:, 3], round(time.time() - t0, 1)


def main():
    R = {"route": ROUTE, "case": CASE, "blender": bpy.app.version_string, "done": False}
    try:
        if ROUTE == "easyclouds":
            load_easyclouds()
        frame = build(CASE)
        ac, tc = render("CYCLES", frame)
        if ROUTE == "selftest":
            ae, te = render("CYCLES", frame)
        else:
            ae, te = render("EEVEE", frame)
        mc, me = ac >= 0.1, ae >= 0.1
        inter, union = int((mc & me).sum()), int((mc | me).sum())
        iou = inter / union if union else 0.0
        R.update(cycles_px=int(mc.sum()), eevee_px=int(me.sum()), iou=round(iou, 4), t_cycles=tc, t_eevee=te,
                 V5={"pass": bool(iou >= V5_IOU and me.sum() > 0 and mc.sum() > 0), "iou": round(iou, 4)})
        R["done"] = True
    except Exception:  # noqa: BLE001
        R["error"] = traceback.format_exc()
    json.dump(R, open(OUT, "w"), indent=1)


if os.environ.get("EVC_INNER") == "1":
    main()
else:
    outer()
