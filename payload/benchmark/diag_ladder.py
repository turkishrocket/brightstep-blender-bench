"""DIAGNOSTIC (not graded, not part of the frozen kill test): SSIM vs texture size ladder for one case.
Renders R0, then uniform Texture Limit 2048/1024/512 at 64 samples, then the ideal route at margins 3 and 6,
and (5.x) R0 with use_texture_cache off. Shows whether any texture reduction keeps SSIM >= 0.990 under SPEC renders.
blender -b --factory-startup --python benchmark/diag_ladder.py -- <case> <out.json>"""
import bpy, json, os, sys, shutil, time, traceback
sys.path.insert(0, os.path.join(os.getcwd(), "benchmark"))
import harness_build as hb, harness_dump as hd, ideal_route as ir, optimizerspec as osp  # noqa: E401,E402
a = sys.argv[sys.argv.index("--") + 1:]
CASE, OUT = int(a[0]), a[1]
WORK = os.path.abspath("work/d%02d" % CASE)
RES = {"case": CASE, "blender": bpy.app.version_string, "ok": False, "rows": []}


def save():
    json.dump(RES, open(OUT, "w"), indent=1, default=str)


def frames():
    s = bpy.context.scene
    return [s.frame_start, (s.frame_start + s.frame_end) // 2, s.frame_end] if s.frame_end > s.frame_start else [s.frame_current]


def rend(tag):
    ps, px = [], []
    for f in frames():
        p, x, _ = hd.render(os.path.join(WORK, "%s_%d.png" % (tag, f)), f)
        ps.append(p)
        px.append(x)
    return max(ps), px


try:
    blend = hb.build(CASE, WORK)
    bpy.ops.wm.open_mainfile(filepath=blend)
    P0, R0 = rend("r0")
    RES["P0"] = P0
    steps = [("TL", L) for L in (2048, 1024, 512)] + [("ideal_margin", m) for m in (3.0, 6.0)]
    if hasattr(bpy.context.scene.render, "use_texture_cache"):
        steps.append(("cache_off", 0))
    for kind, v in steps:
        bpy.ops.wm.open_mainfile(filepath=blend)
        s = bpy.context.scene
        if kind == "TL":
            s.render.use_simplify = True
            s.cycles.texture_limit_render = str(v)
        elif kind == "ideal_margin":
            ir.apply(s, "SAFE", margin=v, out_dir="diag_m%d" % v)
        else:
            s.render.use_texture_cache = False
        P, R = rend("%s_%s" % (kind, v))
        c = osp.compare(R0, R)
        c.update({"kind": kind, "v": v, "P": P, "cut": osp.cut(P0, P)})
        RES["rows"].append(c)
        save()
    RES["ok"] = True
except Exception:
    RES["error"] = traceback.format_exc()
finally:
    save()
    shutil.rmtree(WORK, ignore_errors=True)
