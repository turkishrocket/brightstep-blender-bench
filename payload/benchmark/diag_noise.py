"""DIAGNOSTIC (not graded): noise floor of the SPEC render. R0 (seed 7001) vs the untouched scene at seeds 7002 and 7003,
and 7001 vs 7002 at 256 samples.
blender -b --factory-startup --python benchmark/diag_noise.py -- <case> <out.json>"""
import bpy, json, os, sys, shutil, traceback
sys.path.insert(0, os.path.join(os.getcwd(), "benchmark"))
import harness_build as hb, harness_dump as hd, optimizerspec as osp  # noqa: E401,E402
a = sys.argv[sys.argv.index("--") + 1:]
CASE, OUT = int(a[0]), a[1]
WORK = os.path.abspath("work/n%02d" % CASE)
RES = {"case": CASE, "blender": bpy.app.version_string, "ok": False, "rows": []}
try:
    blend = hb.build(CASE, WORK)
    bpy.ops.wm.open_mainfile(filepath=blend)
    f = bpy.context.scene.frame_current
    P0, R0, _ = hd.render(os.path.join(WORK, "r0.png"), f)
    for seed in (7002, 7003):
        bpy.ops.wm.open_mainfile(filepath=blend)
        bpy.context.scene.cycles.seed = seed
        P, R, _ = hd.render(os.path.join(WORK, "s%d.png" % seed), f)
        c = osp.compare([R0], [R])
        c.update({"kind": "seed", "v": seed, "P": P})
        RES["rows"].append(c)
        json.dump(RES, open(OUT, "w"), indent=1, default=str)
    for spp in (256,):
        for seed in (7001, 7002):
            bpy.ops.wm.open_mainfile(filepath=blend)
            bpy.context.scene.cycles.seed = seed
            P, R, _ = hd.render(os.path.join(WORK, "h%d_%d.png" % (spp, seed)), f, spp)
            RES.setdefault("hi", []).append(R)
        c = osp.compare([RES["hi"][0]], [RES["hi"][1]])
        c.update({"kind": "seed_at_%dspp" % spp, "v": "7001 vs 7002", "P": P})
        RES["rows"].append(c)
        RES.pop("hi")
    RES["ok"] = True
except Exception:
    RES["error"] = traceback.format_exc()
finally:
    RES.pop("hi", None)
    json.dump(RES, open(OUT, "w"), indent=1, default=str)
    shutil.rmtree(WORK, ignore_errors=True)
