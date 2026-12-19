# SPDX-License-Identifier: GPL-3.0-or-later
# One Easy Mocap Cleanup benchmark case (SPEC.md):
#   blender -b --factory-startup --python bench/bench_mc.py -- <out.json> <rig>:<motion> [seed=N] [base=1]
# motion "speed" = 60 s clip on a 70-bone rig (ours only). Grading reads Blender's evaluated pose and never imports
# the add-on's code.
import json, math, os, platform, sys, time, traceback, zlib
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clips  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
OUT, CASE = argv[0], argv[1]
opts = dict(a.split("=", 1) for a in argv[2:])
STYLE, MOTION = CASE.split(":")
SEED = int(opts.get("seed", zlib.crc32(CASE.encode()) % 100000))
BASE = opts.get("base", "1") == "1"
TOL_MM, TOL_DEG = 1.0, 0.5
r = {"ok": False, "case": CASE, "blender": bpy.app.version_string, "cpu": platform.processor() or platform.machine(),
     "seed": SEED}


def assign(ob, act):
    ad = ob.animation_data or ob.animation_data_create()
    ad.action = act
    if hasattr(ad, "action_slot") and ad.action_slot is None and len(getattr(act, "slots", [])):
        ad.action_slot = act.slots[0]


def fcurves(ob, act):
    return clips.action_fcurves(ob, act)


def keys(ob, act):
    return sum(len(fc.keyframe_points) for fc in fcurves(ob, act) if fc.data_path.startswith("pose.bones"))


def fingerprint(ob, act):
    out = []
    for fc in fcurves(ob, act):
        co = np.zeros(2 * len(fc.keyframe_points))
        fc.keyframe_points.foreach_get("co", co)
        out.append((fc.data_path, fc.array_index, zlib.crc32(np.round(co, 9).tobytes())))
    return sorted(out)


def evaluate(ob, act, F):
    """World joints (F, 2B, 3) in mm and bone basis quaternions (F, B, 4)."""
    assign(ob, act)
    sc = bpy.context.scene
    mw = np.array(ob.matrix_world)
    bones = list(ob.pose.bones)
    P = np.zeros((F, 2 * len(bones), 3))
    Q = np.zeros((F, len(bones), 4))
    for f in range(F):
        sc.frame_set(f + 1)
        for i, pb in enumerate(bones):
            P[f, i] = pb.head
            P[f, len(bones) + i] = pb.tail
            Q[f, i] = pb.matrix_basis.to_quaternion()
    P = (P @ mw[:3, :3].T + mw[:3, 3]) * 1000.0
    return P, Q


def ang_deg(Q1, Q2):
    d = np.abs(np.sum(Q1 * Q2, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(d, -1, 1)))


def jitter(P):
    return float(np.sqrt(np.mean(np.diff(P, n=3, axis=0) ** 2)))


def rms(P, T):
    return float(np.sqrt(np.mean(np.sum((P - T) ** 2, axis=2))))


def change(P, Q, P0, Q0):
    return float(np.linalg.norm(P - P0, axis=2).max()), float(ang_deg(Q, Q0).max())


def feet(P, T, info, contacts):
    """Foot slip (mm) and pop (mm/frame) per SPEC."""
    nb = len(info["ob"].pose.bones)
    names = [pb.name for pb in info["ob"].pose.bones]
    slip, pop = 0.0, 0.0
    F = len(P)
    for s in "LR":
        j = names.index(info["keys"]["ft." + s])  # head of foot = ankle
        a = P[:, j]
        t = T[:, j]
        va = np.linalg.norm(np.diff(a, axis=0) - np.diff(t, axis=0), axis=1)
        for c0, c1 in contacts[s]:
            lo, hi = c0 + 3, c1 - 3
            if hi > lo:
                seg = a[lo:hi + 1, :2]
                d = np.linalg.norm(seg[:, None] - seg[None], axis=2).max()
                slip = max(slip, float(d))
            for e in (c0, c1):
                lo_ = max(0, e - 12)
                w = va[lo_:min(F - 1, e + 12)]
                if len(w) and float(w.max()) > pop:
                    pop = float(w.max())
                    POPAT[:] = [s, e, int(lo_ + np.argmax(w)) - e, e == c0]
    return slip, pop


POPAT = []


def graph_op(ob, act, name, **kw):
    """Run a Graph Editor operator on every key of the action (Blender's own tool, as a user would)."""
    assign(ob, act)
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    for fc in fcurves(ob, act):
        fc.select = True
        fc.hide = False
        n = len(fc.keyframe_points)
        fc.keyframe_points.foreach_set("select_control_point", [True] * n)
    wm = bpy.context.window_manager
    win = wm.windows[0]
    area = max(win.screen.areas, key=lambda a: a.width * a.height)
    old = area.type
    area.type = "GRAPH_EDITOR"
    try:
        region = next(rg for rg in area.regions if rg.type == "WINDOW")
        with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region,
                                       active_object=ob, object=ob, selected_objects=[ob]):
            sp = area.spaces.active
            if hasattr(sp, "dopesheet"):
                sp.dopesheet.show_only_selected = False
                sp.dopesheet.show_hidden = True
            getattr(bpy.ops.graph, name)(**kw)
    finally:
        area.type = old


def copy_of(act, name):
    c = act.copy()
    c.name = name
    return c


def run():
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = clips.FPS, 1.0
    if "dev" in opts:
        sc["emc_dev"] = opts["dev"].replace("'", '"')
    if not hasattr(bpy.ops, "easy_mocap_cleanup") or not hasattr(bpy.types, "EMC_OT_cleanup"):
        bpy.ops.preferences.addon_enable(module="bl_ext.user_default.easy_mocap_cleanup")
    speed = MOTION == "speed"
    secs = 60.0 if speed else 10.0
    motion = "walk" if speed else MOTION
    rig = clips.build(STYLE, extra=speed)
    clean = clips.generate(STYLE, motion, secs, noisy=False, seed=SEED, rig=rig)
    noisy = clips.generate(STYLE, motion, secs, noisy=True, seed=SEED, rig=rig)
    ob, F = rig["ob"], clean["F"]
    obname = ob.name
    sc.frame_start, sc.frame_end = 1, F
    r.update({"frames": F, "bones": len(ob.pose.bones), "rot_sig_deg": noisy["rot_sig_deg"],
              "loc_sig_mm": noisy["loc_sig_mm"],
              "contacts": {s: len(v) for s, v in clean["contacts"].items()}})
    N = noisy["action"]
    N.use_fake_user = True
    clean["action"].use_fake_user = True
    fp0 = fingerprint(ob, N)
    nname = N.name
    T, TQ = (None, None) if speed else evaluate(ob, clean["action"], F)
    # ---- ours, full (defaults)
    assign(ob, N)
    bpy.ops.ed.undo_push(message="bench: before cleanup")
    t0 = time.perf_counter()
    res = bpy.ops.easy_mocap_cleanup.cleanup()
    dt = time.perf_counter() - t0
    ob = bpy.data.objects[obname]
    rig["ob"] = ob
    R = ob.animation_data.action
    rep = json.loads(R.get("emc_report", "{}"))
    o = {"result": sorted(res), "time_s": round(dt, 3), "report": rep, "keys": keys(ob, R),
         "new_action": R.name != N.name, "original_unchanged": fingerprint(ob, bpy.data.actions[N.name]) == fp0}
    r["methods"] = {"ours": o}
    # undo check: one undo restores the original assignment
    rname = R.name
    bpy.ops.ed.undo_push(message="bench: after cleanup")
    bpy.ops.ed.undo()
    ob = bpy.data.objects[obname]
    rig["ob"] = ob
    cur = ob.animation_data.action
    o["undo_restores"] = cur is not None and cur.name == nname and rname not in bpy.data.actions
    N = bpy.data.actions[nname]
    o["original_unchanged"] = o["original_unchanged"] and fingerprint(ob, N) == fp0
    if speed:
        r["ok"] = True
        return
    # redo ours (after undo) to evaluate, then the pre-reduction (C) and no-lock (C0) variants
    assign(ob, N)
    bpy.ops.easy_mocap_cleanup.cleanup()
    R = ob.animation_data.action
    PR, QR = evaluate(ob, R, F)
    assign(ob, N)
    bpy.ops.easy_mocap_cleanup.cleanup(fewer_keys=False)
    C = ob.animation_data.action
    PC, QC = evaluate(ob, C, F)
    assign(ob, N)
    bpy.ops.easy_mocap_cleanup.cleanup(fewer_keys=False, lock_feet=False)
    C0 = ob.animation_data.action
    PC0, _ = evaluate(ob, C0, F)
    PN, QN = evaluate(ob, N, F)
    names = [pb.name for pb in ob.pose.bones]
    leg = {rig["keys"][k + "." + s] for k in ("th", "sn", "ft", "toe") for s in "LR"}
    keep = [i for i, n in enumerate(names) if n not in leg]
    keep = keep + [i + len(names) for i in keep]
    emm, edeg = change(PR, QR, PC, QC)
    slip, pop = feet(PR, T, rig, clean["contacts"])
    o.update({"keys_pre": keys(ob, C), "max_change_mm": emm, "max_change_deg": edeg, "err_rms_mm": rms(PR, T),
              "jitter": jitter(PR), "slip_mm": slip, "pop_mm": pop,
              "untouched_mm": float(np.linalg.norm(PC[:, keep] - PC0[:, keep], axis=2).max()),
              "err_rms_pre_mm": rms(PC, T), "slip_pop_pre": feet(PC, T, rig, clean["contacts"]),
              "truth_contacts": clean["contacts"]})
    feet(PR, T, rig, clean["contacts"])
    o["pop_at"] = list(POPAT)
    o["pop_nolock"] = feet(PC0, T, rig, clean["contacts"])[1]
    r["input"] = {"keys": keys(ob, N), "err_rms_mm": rms(PN, T), "jitter": jitter(PN),
                  "slip_mm": feet(PN, T, rig, clean["contacts"])[0],
                  "pop_mm": feet(PN, T, rig, clean["contacts"])[1], "truth_jitter": jitter(T),
                  "truth_slip_pop": feet(T, T, rig, clean["contacts"])}
    if not BASE:
        r["ok"] = True
        return
    # ---- (a) Decimate, (b) Clean Keyframes on a copy of C: largest margin inside the same bound
    for meth, op, arg, lo, hi in (("decimate", "decimate", "remove_error_margin", 1e-7, 1.0),
                                  ("clean", "clean", "threshold", 1e-7, 1.0)):
        b = {"tries": []}
        best = None
        llo, lhi = math.log(lo), math.log(hi)
        for it in range(14):
            mid = math.exp((llo + lhi) / 2) if it else hi
            X = copy_of(C, "%s_%d" % (meth, it))
            try:
                kw = {arg: mid}
                if op == "decimate":
                    kw["mode"] = "ERROR"
                else:
                    kw["channels"] = False
                graph_op(ob, X, op, **kw)
            except Exception as e:  # noqa: BLE001
                b["error"] = repr(e)[-300:]
                break
            PX, QX = evaluate(ob, X, F)
            cm, cd = change(PX, QX, PC, QC)
            k = keys(ob, X)
            ok = cm <= TOL_MM and cd <= TOL_DEG
            b["tries"].append([mid, k, round(cm, 4), round(cd, 4), ok])
            if ok and (best is None or k < best[0]):
                best = (k, mid, cm, cd)
            if it == 0 and ok:
                break
            if it:
                if ok:
                    llo = math.log(mid)
                else:
                    lhi = math.log(mid)
            bpy.data.actions.remove(X)
        if best:
            b.update({"keys": best[0], "margin": best[1], "max_change_mm": best[2], "max_change_deg": best[3]})
        r["methods"][meth] = b
    # ---- (c) best built-in smooth on a copy of N (oracle choice by error to truth)
    sm = {"tries": []}
    grid = [("gaussian_smooth", {"filter_width": w, "sigma": 0.33}) for w in (2, 4, 6, 10, 16)] + \
           [("butterworth_smooth", {"cutoff_frequency": c, "filter_order": 4}) for c in (2.0, 4.0, 6.0, 10.0, 16.0)]
    best = None
    for op, kw in grid:
        X = copy_of(N, "smooth")
        try:
            graph_op(ob, X, op, **kw)
        except Exception as e:  # noqa: BLE001
            sm["tries"].append([op, kw, "error " + repr(e)[-200:]])
            bpy.data.actions.remove(X)
            continue
        PX, _ = evaluate(ob, X, F)
        e = rms(PX, T)
        sl, pp = feet(PX, T, rig, clean["contacts"])
        sm["tries"].append([op, kw, round(e, 4)])
        if best is None or e < best["err_rms_mm"]:
            best = {"op": op, "kw": kw, "err_rms_mm": e, "jitter": jitter(PX), "slip_mm": sl, "pop_mm": pp,
                    "keys": keys(ob, X)}
        bpy.data.actions.remove(X)
    if best:
        sm.update(best)
    r["methods"]["smooth"] = sm
    r["ok"] = True


try:
    run()
except Exception:  # noqa: BLE001
    r["error"] = traceback.format_exc()[-3000:]
    r["ok"] = False
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(r, open(OUT, "w"), indent=1, default=str)
print("RESULT", json.dumps({k: v for k, v in r.items() if k != "methods"}, default=str)[:2000])
print("OURS", json.dumps(r.get("methods", {}).get("ours", {}), default=str)[:2000])
sys.exit(0)
