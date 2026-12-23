# harness_run.py: kill test step 0 for Easy Ground Projection (slot 76). Run in Blender (CI only):
#   blender -b --factory-startup --python benchmark/harness_run.py -- <mode> <case> <out.json>
# modes: world (self-test: plain world render vs R), selftest (ideal route G1-G5 Cycles), mut-h | mut-rot | mut-sun |
#        mut-mask | mut-shadow (one-defect mutants, Cycles), setside (smoke: Set-Side installs and runs; no score),
#        kill (0.2 free routes F1-F3, Cycles: G1, G2, G3, G4), ideal (0.3 ideal route Cycles: G1-G5),
#        ideal-e (0.3 ideal route EEVEE: G1, G2, G3 + shadow IoU vs Cycles).
import hashlib
import json
import math
import os
import sys
import time
import traceback
import urllib.request
import zipfile

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hdrispec as S  # noqa: E402
import ideal_route as IR  # noqa: E402
import synth_hdri as SY  # noqa: E402

WORK = os.path.abspath("work76")
os.makedirs(WORK, exist_ok=True)
CFG = S.CFG
R = CFG["radius"]
SETSIDE = ("https://extensions.blender.org/download/sha256:a66fc55a0aab35ed944fc1fbb3b4beb266d38ccdd5d11ca1e48d9a5eca6ef143/"
           "add-on-setside-hdri-to-lights-v1.0.2.zip",
           "a66fc55a0aab35ed944fc1fbb3b4beb266d38ccdd5d11ca1e48d9a5eca6ef143")


def fetch(url, sha, path):
    if not os.path.exists(path) or hashlib.sha256(open(path, "rb").read()).hexdigest() != sha:
        for i in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "bench-ci"})
                data = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception:
                if i == 3:
                    raise
                time.sleep(5)
        open(path, "wb").write(data)
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert got == sha, "sha256 mismatch %s %s" % (path, got)
    return path


def hdri_path(case):
    c = S.CASES[case]
    if c["kind"] == "synthetic":
        p = os.path.join(WORK, "S%02d.exr" % case)
        if not os.path.exists(p):
            SY.build(case, p)
        return p
    return fetch(c["url"], c["sha256"], os.path.join(WORK, c["name"] + ".hdr"))


def load_np(path):
    im = bpy.data.images.load(path, check_existing=False)
    W, H = im.size
    a = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(H, W, 4)[..., :3].astype(np.float64)


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = CFG["res"]
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGB"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 256
    sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 1.0
    return sc


def eevee_id():
    for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            bpy.context.scene.render.engine = e
            return e
        except TypeError:
            pass
    raise RuntimeError("no EEVEE")


def add_camera(cam):
    cd = bpy.data.cameras.new("Cam")
    cd.lens = cam["lens"]
    cd.sensor_width = 36
    cd.sensor_fit = "AUTO"
    cd.clip_end = 1000
    ob = bpy.data.objects.new("Cam", cd)
    bpy.context.scene.collection.objects.link(ob)
    import mathutils
    ob.matrix_world = mathutils.Matrix([list(r) for r in S.cam_matrix(cam)])
    bpy.context.scene.camera = ob
    return ob


def render(cam, tag, engine="CYCLES", samples=256):
    sc = bpy.context.scene
    for o in [o for o in sc.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(o)
    add_camera(cam)
    if engine == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = samples
    else:
        eevee_id()
        sc.eevee.taa_render_samples = 64
    path = os.path.join(WORK, tag + ".exr")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return load_np(path)


def add_cube():
    c = CFG["cube"]
    me = bpy.data.meshes.new("Cube")
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=c["size"])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("TestCube", me)
    ob.location = c["center"]
    m = bpy.data.materials.new("Grey")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def sunny(case):
    c = S.CASES[case]
    return c["sun"] is not None if c["kind"] == "synthetic" else c["class"] == "sunny"


def truth_sun(case, img):
    c = S.CASES[case]
    if c["kind"] == "synthetic":
        return None if c["sun"] is None else S.sun_dir(c["sun"]).tolist(), None
    r = S.sun_rule(img)
    return (None if r.get("none") else r["dir"]), r


def suns_in_scene():
    out = []
    for o in bpy.context.scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            z = np.array(o.matrix_world.col[2][:3])
            out.append((o.data.energy * max(o.data.color), (z / np.linalg.norm(z)).tolist(), o.name))
    out.sort(reverse=True)
    return out


def g4(case, img, sunlist):
    t, rule = truth_sun(case, img)
    if t is None:
        return dict(ok=len(sunlist) == 0, truth=None, n_sun=len(sunlist))
    if not sunlist:
        return dict(ok=False, why="no sun lamp", truth=t)
    a = S.angle_deg(t, sunlist[0][1])
    return dict(ok=bool(a <= 2.0), deg=round(a, 3), truth=t, n_sun=len(sunlist))


def grade_route(case, img, setup, engine="CYCLES", cams=(0, 1, 2), tag="r", h_ref=None, rot_ref=0.0, want_masks=False):
    """setup() builds the route in a fresh scene and returns its sun dir (or None). Renders G1 (no cube) and G3 (cube)."""
    c = S.CASES[case]
    res = dict(G1=[], G2=[], G3=[])
    masks = []
    sdir = setup()
    sl = suns_in_scene()
    res["G4"] = g4(case, img, sl)
    for k in cams:
        cam = CFG["cameras"][k]
        ref, floor = S.reference(img, case, cam, h=h_ref, rot_deg=rot_ref)
        r1 = render(cam, "%s_c%d_%s_g1" % (tag, k, engine[:2]), engine)
        res["G1"].append(S.g1(r1, ref, floor))
        if c["kind"] == "synthetic":
            res["G2"].append(S.g2(r1, ref, floor))
        if sunny(case):
            if not sl:
                res["G3"].append(dict(ok=False, why="no sun lamp"))
                masks.append(None)
                continue
            cube = add_cube()
            r3 = render(cam, "%s_c%d_%s_g3" % (tag, k, engine[:2]), engine)
            bpy.data.objects.remove(cube)
            g, m = S.g3(r3, ref, cam, sl[0][1], CFG["cube"], R)
            res["G3"].append(g)
            masks.append(m)
    return (res, masks) if want_masks else res


def allok(lst):
    v = [x.get("ok") for x in lst if x.get("ok") is not None]
    return all(v) if v else None


def summary(res):
    s = {k: allok(res[k]) for k in ("G1", "G2", "G3") if k in res}
    s["G4"] = res["G4"]["ok"]
    if "G5" in res:
        s["G5"] = res["G5"]["ok"]
    return s


# ---------------------------------------------------------------- routes
def setup_ideal(case, img, path, **kw):
    def f():
        fresh()
        im = bpy.data.images.load(path, check_existing=True)
        rule = S.sun_rule(img)
        if kw.get("sun_azim_off"):
            d = np.array(rule["dir"])
            a = math.radians(kw["sun_azim_off"])
            rule = dict(rule, dir=[d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a), d[2]])
        IR.build(im, img, S.CASES[case]["h"], rule, R=R, rot_deg=kw.get("rot", 0.0), mask=kw.get("mask", True),
                 shadow=kw.get("shadow", True), ground_rot=kw.get("ground_rot"), h_off=kw.get("h_off", 0.0))
        return rule
    return f


def install_setside():
    z = fetch(SETSIDE[0], SETSIDE[1], os.path.join(WORK, "setside.zip"))
    if hasattr(bpy.ops.setside, "h2l_setup") and "setside" in dir(bpy.ops):
        try:
            bpy.ops.setside.h2l_setup.get_rna_type()
            return "already"
        except Exception:
            pass
    mod = "bl_ext.user_default.setside_hdri_to_lights"
    try:
        bpy.ops.preferences.addon_enable(module=mod)
        bpy.ops.setside.h2l_setup.get_rna_type()
        return "re-enabled"
    except Exception:
        pass
    try:
        bpy.ops.extensions.package_install_files(filepath=z, repo="user_default", enable_on_install=True)
        bpy.ops.setside.h2l_setup.get_rna_type()
        return "extension"
    except Exception as e:
        d = os.path.join(WORK, "ss_pkg")
        zipfile.ZipFile(z).extractall(os.path.join(d, "setside_hdri_to_lights"))
        sys.path.insert(0, d)
        import setside_hdri_to_lights as M
        M.register()
        return "module (%s)" % e


def world_plain(path):
    im = bpy.data.images.load(path, check_existing=True)
    w = IR.world(im, 0.0, None, name="World")
    bpy.context.scene.world = w
    return im


def run_setside():
    with bpy.context.temp_override(scene=bpy.context.scene):
        r = bpy.ops.setside.h2l_setup()
    return r


def setup_free(case, img, path, route):
    """F1 = BSE q518 shadow catcher disc + Set-Side; F2 = BSE q164909 projected disc (emission) + shadow catcher +
    Set-Side; F3 = projected disc without shadow catcher + Set-Side."""
    def f():
        fresh()
        install_setside()
        im = world_plain(path)
        g = IR.disc("Ground", R)
        if route in ("F2", "F3"):
            emp = bpy.data.objects.new("Center", None)
            emp.location = (0, 0, S.CASES[case]["h"])
            bpy.context.scene.collection.objects.link(emp)
            g.data.materials.append(IR.ground_material(im, emp, emission=True, name="Projection"))
        if route in ("F1", "F2"):
            g.is_shadow_catcher = True
        run_setside()
        return None
    return f


def g5(case, img, path, mask=True):
    """white diffuse 2 m plane, Cycles 1024 spp, ortho top-down 32x32: ours (masked world + lamp) vs plain world."""
    def scene_mean(build):
        fresh()
        sc = bpy.context.scene
        sc.render.resolution_x = sc.render.resolution_y = 32
        build()
        bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, 0.01))
        m = bpy.data.materials.new("White")
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        df = nt.nodes.new("ShaderNodeBsdfDiffuse")
        df.inputs["Color"].default_value = (1, 1, 1, 1)
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(df.outputs[0], o.inputs[0])
        bpy.context.active_object.data.materials.append(m)
        cd = bpy.data.cameras.new("O")
        cd.type = "ORTHO"
        cd.ortho_scale = 1.5
        ob = bpy.data.objects.new("O", cd)
        ob.location = (0, 0, 5)
        sc.collection.objects.link(ob)
        sc.camera = ob
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1024
        sc.render.filepath = os.path.join(WORK, "g5_%d.exr" % len(os.listdir(WORK)))
        bpy.ops.render.render(write_still=True)
        return load_np(sc.render.filepath).reshape(-1, 3).mean(0)

    def plain():
        world_plain(path)

    def ours():
        im = bpy.data.images.load(path, check_existing=True)
        rule = S.sun_rule(img)
        sun = not rule.get("none")
        cone = (rule["dir"], rule["radius_deg"] + 1.0, rule["ring"]) if (sun and mask) else None
        bpy.context.scene.world = IR.world(im, 0.0, cone)
        if sun:
            IR.sun_lamp(rule)

    a, b = scene_mean(plain), scene_mean(ours)
    ra = float(b @ S.LUM / max(a @ S.LUM, 1e-9))
    return dict(ok=bool(abs(ra - 1) <= 0.10), ratio=round(ra, 4))


# ---------------------------------------------------------------- main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    mode, case, out = argv[0], int(argv[1]), argv[2]
    t0 = time.time()
    rep = dict(mode=mode, case=case, blender=bpy.app.version_string)
    try:
        fresh()
        path = hdri_path(case)
        img = load_np(path)
        rep["hdri"] = dict(path=os.path.basename(path), shape=list(img.shape), max=float(img.max()))
        if mode in ("world", "world-e"):
            # plain world, camera at C looking along camera 1's direction, all pixels vs R without projection
            fresh()
            world_plain(path)
            h = S.CASES[case]["h"]
            res = []
            for k, cam in enumerate(CFG["cameras"]):
                d = np.array(cam["target"]) - np.array(cam["loc"])
                cc = dict(lens=cam["lens"], loc=[0, 0, h], target=(np.array([0, 0, h]) + d).tolist())
                r = render(cc, "world_c%d" % k, "CYCLES" if mode == "world" else "EEVEE", samples=16)
                ref, _ = S.reference(img, case, cc, project=False)
                e = S.dE(r, ref)
                res.append(dict(mean=round(float(e.mean()), 4), p99=round(float(np.percentile(e, 99)), 4)))
            rep["world"] = res
            rep["pass"] = all(x["mean"] <= 1.0 for x in res)
            if mode == "world-e":
                rep["engine"] = eevee_id()
        elif mode in ("selftest", "ideal"):
            res = grade_route(case, img, setup_ideal(case, img, path), tag="ideal")
            res["G5"] = g5(case, img, path)
            rep["ideal"] = res
            rep["sum"] = summary(res)
        elif mode == "ideal-e":
            rc, mc = grade_route(case, img, setup_ideal(case, img, path), tag="ic", cams=(0, 1, 2), want_masks=True) \
                if sunny(case) else (None, [])
            re_, me = grade_route(case, img, setup_ideal(case, img, path), engine="EEVEE", tag="ie", want_masks=True)
            re_["iou"] = [round(S.iou(a, b), 4) if (a is not None and b is not None) else None for a, b in zip(mc, me)]
            rep["engine"] = eevee_id()
            rep["ideal_eevee"] = re_
            rep["sum"] = summary(re_)
            rep["sum"]["IoU"] = (min(x for x in re_["iou"] if x is not None) >= 0.85) if any(
                x is not None for x in re_["iou"]) else None
        elif mode.startswith("mut-"):
            kw = {"mut-h": dict(h_off=0.2), "mut-rot": dict(rot=90.0, ground_rot=0.0),
                  "mut-sun": dict(sun_azim_off=3.0), "mut-shadow": dict(shadow=False)}.get(mode, {})
            if mode == "mut-mask":
                rep["G5"] = g5(case, img, path, mask=False)
                rep["fails_clause"] = rep["G5"]["ok"] is False
            else:
                res = grade_route(case, img, setup_ideal(case, img, path, **kw), tag=mode, cams=(0,),
                                  rot_ref=90.0 if mode == "mut-rot" else 0.0)
                rep["res"] = res
                rep["sum"] = summary(res)
                clause = {"mut-h": "G2", "mut-rot": "G1", "mut-sun": "G4", "mut-shadow": "G3"}[mode]
                rep["fails_clause"] = rep["sum"][clause] is False
        elif mode == "setside":
            fresh()
            rep["install"] = install_setside()
            world_plain(path)
            rep["ran"] = list(run_setside())
        elif mode == "kill":
            rep["routes"] = {}
            for rt in ("F1", "F2", "F3"):
                res = grade_route(case, img, setup_free(case, img, path, rt), tag=rt)
                rep["routes"][rt] = dict(res=res, sum=summary(res))
        rep["ok"] = True
    except Exception:
        rep["ok"] = False
        rep["error"] = traceback.format_exc()[-3000:]
    rep["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, default=str)
    print("RESULT", json.dumps({k: rep.get(k) for k in ("mode", "case", "ok", "sum", "pass", "fails_clause", "seconds")}))


main()
