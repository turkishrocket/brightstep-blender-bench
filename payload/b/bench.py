# SPDX-License-Identifier: GPL-3.0-or-later
# Easy Impostors tuning benchmark, run inside Blender:
#   blender -b --factory-startup --python bench.py -- <out.json> <model idx,idx,...> [frames,frames]
# Bakes with the installed add-on's operator (timed, undo + source checks), renders truth for 50 held views,
# reconstructs base + ours from the shipped PNG atlases (recon.py), scores (score.py).
import hashlib
import json
import os
import sys
import time
import traceback

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models  # noqa: E402
import recon  # noqa: E402
import score  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]
IDX = [int(x) for x in argv[1].split(",")]
FRAMES = [int(x) for x in argv[2].split(",")] if len(argv) > 2 else [12, 8]
MATCHECK = len(argv) > 3 and argv[3] == "mat"  # EEVEE may abort headless: own CI case
ATLAS = 2048
MOD = "bl_ext.user_default.easy_impostors"


def src_hash(ob):
    me = ob.data
    co = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    h = hashlib.sha256(co.tobytes())
    h.update(repr([tuple(ob.matrix_world.col[k]) for k in range(4)]).encode())
    for m in me.materials:
        h.update(m.name.encode())
        h.update(repr(sorted((n.name, n.bl_idname) for n in m.node_tree.nodes)).encode())
        h.update(repr(sorted((l.from_node.name, l.to_node.name, l.to_socket.identifier)
                             for l in m.node_tree.links)).encode())
    sc = bpy.context.scene
    h.update(repr((sc.render.engine, sc.render.resolution_x, sc.render.film_transparent,
                   sc.view_settings.view_transform, sc.camera.name if sc.camera else None)).encode())
    return h.hexdigest()


def load_png(path):
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        a = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(a)
    finally:
        bpy.data.images.remove(im)
    return a.reshape(h, w, 4)


def material_render_check(ob):
    """Render the impostor card once in Cycles and EEVEE (64 px) to show its material works."""
    out = {}
    sc = bpy.context.scene
    cd = bpy.data.cameras.new("bench_cam")
    cam = bpy.data.objects.new("bench_cam", cd)
    sc.collection.objects.link(cam)
    r = ob["easy_impostors"]["radius"]
    cam.location = (ob.location[0], ob.location[1] - 6 * r, ob.location[2] + 1.0 * r)
    cam.rotation_euler = (1.4, 0, 0)
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = 64
    for eng in ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
        except Exception:
            continue
        if eng == "CYCLES":
            sc.cycles.samples = 4
            sc.cycles.device = "CPU"
        try:
            sc.render.filepath = os.path.join(os.path.dirname(OUT) or ".", "matcheck_%s.png" % eng)
            bpy.ops.render.render(write_still=True)
            out[eng] = "ok"
        except Exception as e:
            out[eng] = "error: %s" % str(e)[:200]
        if eng != "CYCLES":
            break
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.cameras.remove(cd)
    return out


def run_model(i):
    r = {"idx": i, "name": models.NAMES[i]}
    objs = models.build(i)
    src = objs[0]
    r["verts"] = len(src.data.vertices)
    h0 = src_hash(src)
    ex = __import__(MOD + ".bake", fromlist=["bake"])
    metas = {}
    for k, F in enumerate(FRAMES):
        names0 = set(o.name for o in bpy.data.objects)
        bpy.ops.ed.undo_push(message="bench: before bake")
        t0 = time.perf_counter()
        res = bpy.ops.easy_impostors.bake(atlas_px=ATLAS, frames=F)
        t = time.perf_counter() - t0
        new = [o for o in bpy.data.objects if o.name not in names0]
        r["bake_s_%d" % F] = round(t, 3)
        r["op_%d" % F] = list(res)
        ob = new[0] if new else None
        outdir = os.path.join(__import__("tempfile").gettempdir(), "easy_impostors", src.name)
        meta = json.load(open(os.path.join(outdir, "%s_impostor.json" % src.name)))
        meta["alb"] = load_png(os.path.join(outdir, meta["files"]["albedo"]))
        meta["nd"] = load_png(os.path.join(outdir, meta["files"]["normal_depth"]))
        r["files_%d" % F] = sorted(os.listdir(outdir))
        r["godot_%d" % F] = os.path.isfile(os.path.join(outdir, meta["files"]["godot"]))
        metas[F] = meta
        if k == 0 and ob is not None:
            r["new_objects"] = len(new)
            if MATCHECK and i == IDX[0]:
                try:
                    r["material_render"] = material_render_check(ob)
                except Exception as e:
                    r["material_render"] = {"error": str(e)[:300]}
            bpy.ops.ed.undo_push(message="bench: after bake")
            bpy.ops.ed.undo()
            src = bpy.data.objects[models.NAMES[i]]
            gone = not any(o.name not in names0 for o in bpy.data.objects)
            r["undo_ok"] = bool(gone)
            r["source_unchanged"] = src_hash(src) == h0
            tmp_left = [x.name for x in list(bpy.data.objects) + list(bpy.data.meshes) + list(bpy.data.materials)
                        + list(bpy.data.scenes) if x.name.startswith("EI_tmp")]
            r["tmp_left"] = tmp_left
            for o in bpy.context.scene.objects:
                o.select_set(o == src)
            bpy.context.view_layer.objects.active = src
    if MATCHECK:
        return r
    # truth: same framing as the bake (sphere of the atlas), 512 px, 16 spp
    vs = score.views()
    m0 = metas[FRAMES[0]]
    t0 = time.perf_counter()
    with ex.Session([src], samples=16, center=m0["center"], radius=m0["radius"]) as s:
        tr = s.render_views(vs, cell=512, max_side=2048)
    r["truth_s"] = round(time.perf_counter() - t0, 2)
    truth = [(c, a, n, p @ v) for (c, a, p, n), v in zip(tr, vs)]
    for F in FRAMES:
        at = recon.Atlas(metas[F]["alb"], metas[F]["nd"], metas[F])
        for meth in ("base", "ours"):
            errs, ious, ders = [], [], []
            for v, t in zip(vs, truth):
                e, iou, de = score.compare(t, recon.reconstruct(at, v, meth))
                errs.append(e)
                ious.append(iou)
                ders.append(de)
            key = "%s_%d" % (meth, F)
            r[key] = {"err": float(np.mean(errs)), "iou": float(np.mean(ious)), "depth": float(np.mean(ders)),
                      "pop": score.popping(vs, errs), "err_views": [round(x, 5) for x in errs]}
    return r


def main():
    mod = MOD
    bpy.ops.preferences.addon_enable(module=mod)  # this session only (factory startup, never saved)
    out = {"ok": True, "blender": bpy.app.version_string, "models": []}
    for i in IDX:
        try:
            out["models"].append(run_model(i))
        except Exception:
            out["ok"] = False
            out["models"].append({"idx": i, "error": traceback.format_exc()[-2000:]})
        print("BENCH", i, json.dumps({k: v for k, v in out["models"][-1].items()
                                     if k in ("name", "bake_s_12", "bake_s_8", "undo_ok", "error")}), flush=True)
        os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
        json.dump(out, open(OUT, "w"), indent=1)
    sys.exit(0)


main()
