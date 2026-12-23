# harness_run.py: kill test step 0 for Easy Set Driven Key (slot 78). Run in Blender:
#   blender -b --factory-startup --python benchmark/harness_run.py -- kill <case> <out.json>     (0.2: N, E)
#   ... -- ideal <case> <out.json>      (0.3: SPEC "How" as plain bpy, no add-on)
#   ... -- selftest <case> <out.json>   (positive control + the one-defect mutants that apply to the case)
# Graded clauses (Ruling R1): D1, D2, D3, D6, D8. Raw values go to the JSON; grade.py summarises.
import json
import math
import os
import sys
import traceback

import bpy
from mathutils import Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sdkspec as S  # noqa: E402
import ideal_route as IR  # noqa: E402

CFG = S.load()
CASES = {c["id"]: c for c in CFG["cases"]}
FRAMES = CFG["frames"]
WORK = os.path.abspath("work78")


# ---------------- scene ----------------
def build(case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, FRAMES
    arm = bpy.data.armatures.new("RigData")
    ob = bpy.data.objects.new("Rig", arm)
    sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    for name, head in (("Drv", (0, 0, 1)), ("Drv2", (1, 0, 1)), ("Out", (0, 1, 1))):
        b = arm.edit_bones.new(name)
        b.head, b.tail = head, (head[0], head[1], head[2] + 1)
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    me = bpy.data.meshes.new("BodyMesh")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    body = bpy.data.objects.new("Body", me)
    sc.collection.objects.link(body)
    body.parent = ob
    body.modifiers.new("Armature", "ARMATURE").object = ob
    body.shape_key_add(name="Basis")
    names = ["Fix%d" % i for i in range(1, 6)] + ["Foreign%d" % i for i in range(case.get("foreign", 0))]
    for n in names:
        kb = body.shape_key_add(name=n)
        kb.slider_min, kb.slider_max = -10, 10
        for i, v in enumerate(kb.data):
            v.co = (v.co[0], v.co[1], 0.1 * (i + 1))
    key = me.shape_keys
    # foreign drivers (someone else's): on Foreign<i>, and on the refuse target
    targets = ['key_blocks["Foreign%d"].value' % i for i in range(case.get("foreign", 0))]
    if case.get("refuse"):
        targets = ['key_blocks["%s"].value' % case["refuse"]] + targets[1:]
    for i, path in enumerate(targets):
        fc = key.driver_add(path)
        fc.driver.type = "SCRIPTED"
        v = fc.driver.variables.new()
        v.name = "var"
        v.type = "SINGLE_PROP"
        v.targets[0].id = ob
        v.targets[0].data_path = "location[0]"
        fc.driver.expression = "var*0.5+%s" % ("%.3f" % (0.01 * i))
    return ob, key, body


def set_pose(case, ob, pose):
    if case["mode"] == "1d":
        pb = ob.pose.bones[case["drivers"][0]]
        if case.get("channel") == "LOC_Y":
            pb.location = (0, pose, 0)
        else:
            pb.rotation_quaternion = Quaternion((1, 0, 0), pose)
    else:
        for b, q in zip(case["drivers"], pose):
            ob.pose.bones[b].rotation_quaternion = q


def read(case, ob, key):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    oe = ob.evaluated_get(dg)
    try:
        ke = key.evaluated_get(dg)
    except Exception:
        ke = key
    out = []
    for dv in case["driven"]:
        if dv["kind"] == "shape":
            out.append(float(ke.key_blocks[dv["name"]].value))
        else:
            out.append(float(getattr(oe.pose.bones[dv["bone"]], dv["path"])[dv["index"]]))
    return out


def run_samples(case, ob, key, smp):
    vals = [[] for _ in case["driven"]]
    for s in smp:
        set_pose(case, ob, s["pose"])
        for d, v in enumerate(read(case, ob, key)):
            vals[d].append(v)
    return vals


def reg_paths(idb):
    return set(json.loads(idb.get("easy_sdk", "{}")).keys())


def snapshot_foreign(ob, key):
    """every driver not in our registry: expression, variables, targets, keys."""
    snap = {}
    for idb in (ob, key):
        if not idb.animation_data:
            continue
        reg = reg_paths(idb)
        for fc in idb.animation_data.drivers:
            k = "%s|%d" % (fc.data_path, fc.array_index)
            if k in reg:
                continue
            d = fc.driver
            vs = [(v.name, v.type, [(t.id.name if t.id else None, t.data_path, t.bone_target, t.transform_type,
                                     t.transform_space, t.rotation_mode) for t in v.targets]) for v in d.variables]
            snap[idb.name + ":" + k] = [d.type, d.expression, vs, [tuple(p.co) for p in fc.keyframe_points],
                                        fc.mute]
    return snap


def our_drivers(ob, key):
    out = []
    for idb in (ob, key):
        if not idb.animation_data:
            continue
        reg = reg_paths(idb)
        for fc in idb.animation_data.drivers:
            if "%s|%d" % (fc.data_path, fc.array_index) in reg or not reg:
                out.append(fc)
    return out


def drv_state(ob, key, ours_only=True):
    simple, invalid, n = True, 0, 0
    for idb in (ob, key):
        if not idb.animation_data:
            continue
        reg = reg_paths(idb)
        for fc in idb.animation_data.drivers:
            mine = "%s|%d" % (fc.data_path, fc.array_index) in reg
            if ours_only and reg and not mine:
                continue
            if fc.data_path.startswith("key_blocks[\"Foreign"):
                continue
            n += 1
            simple = simple and bool(fc.driver.is_simple_expression)
            invalid += 0 if fc.driver.is_valid else 1
    return {"all_simple": simple, "invalid": invalid, "n": n}


# ---------------- D6: FBX round trip ----------------
def anim_path(case):
    """driver animation over FRAMES frames through the key poses in order (1D: sorted values)."""
    K = len(case["keys"])
    seq = []
    if case["mode"] == "1d":
        xs = sorted(S.key_x(case, k) for k in range(K))
        pts = xs + xs[-2::-1]
        for fr in range(FRAMES):
            u = fr / (FRAMES - 1) * (len(pts) - 1)
            i = min(int(u), len(pts) - 2)
            t = u - i
            seq.append(pts[i] + t * (pts[i + 1] - pts[i]))
        return seq
    order = list(range(K)) + [0]
    for fr in range(FRAMES):
        u = fr / (FRAMES - 1) * (len(order) - 1)
        i = min(int(u), len(order) - 2)
        t = u - i
        a, b = case["keys"][order[i]], case["keys"][order[i + 1]]
        seq.append([list(S.slerp(qa, qb, t)) for qa, qb in zip(a, b)])
    return seq


def d6(case, ob, key, tag):
    sc = bpy.context.scene
    seq = anim_path(case)
    for fr, pose in enumerate(seq, start=1):
        set_pose(case, ob, pose)
        for b in case["drivers"]:
            pb = ob.pose.bones[b]
            pb.keyframe_insert("location", frame=fr)
            pb.keyframe_insert("rotation_quaternion", frame=fr)
    ref = []
    for fr in range(1, FRAMES + 1):
        sc.frame_set(fr)
        dg = bpy.context.evaluated_depsgraph_get()
        oe = ob.evaluated_get(dg)
        ke = key.evaluated_get(dg)
        row = []
        for d, dv in enumerate(case["driven"]):
            if dv["kind"] == "shape":
                row.append(float(ke.key_blocks[dv["name"]].value))
            else:
                row.append(list(oe.matrix_world @ oe.pose.bones[dv["bone"]].head))
        ref.append(row)
    path = os.path.join(WORK, "%s_%02d.fbx" % (tag, case["id"]))
    try:
        bpy.ops.export_scene.fbx(filepath=path, use_selection=False, bake_anim=True, bake_anim_use_all_bones=True,
                                 bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
                                 bake_anim_force_startend_keying=True, bake_anim_step=1.0,
                                 bake_anim_simplify_factor=0.0, add_leaf_bones=False)
    except Exception as e:
        return {"ok": False, "err": None, "error": "export: %s" % e}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.fbx(filepath=path)
    except Exception as e:
        return {"ok": False, "err": None, "error": "import: %s" % e}
    sc = bpy.context.scene
    arm = next((o for o in sc.objects if o.type == "ARMATURE"), None)
    mesh = next((o for o in sc.objects if o.type == "MESH"), None)
    worst = 0.0
    missing = []
    for fr in range(1, FRAMES + 1):
        sc.frame_set(fr)
        dg = bpy.context.evaluated_depsgraph_get()
        for d, dv in enumerate(case["driven"]):
            if dv["kind"] == "shape":
                kb = mesh.data.shape_keys.key_blocks.get(dv["name"]) if mesh and mesh.data.shape_keys else None
                if kb is None:
                    missing.append(dv["name"])
                    continue
                worst = max(worst, abs(kb.value - ref[fr - 1][d]))
            else:
                ae = arm.evaluated_get(dg)
                pb = ae.pose.bones.get(dv["bone"])
                if pb is None:
                    missing.append(dv["bone"])
                    continue
                h = ae.matrix_world @ pb.head
                worst = max(worst, max(abs(h[i] - ref[fr - 1][d][i]) for i in range(3)))
    ok = not missing and worst <= S.TOL_D6
    return {"ok": ok, "err": worst, "missing": sorted(set(missing))}


# ---------------- one route on one case ----------------
def run_route(case, route, mutant=None, do_d6=True):
    ob, key, body = build(case)
    before = snapshot_foreign(ob, key)
    if route == "ideal":
        info = IR.ideal(case, ob, key, mutant=mutant)
    elif route == "N":
        info = IR.native(case, ob, key)
    elif route == "E":
        info = IR.native(case, ob, key, easy_driver=True)
    else:
        raise ValueError(route)
    after = snapshot_foreign(ob, key)
    smp = S.samples(case)
    vals = run_samples(case, ob, key, smp)
    ok1, e1 = S.grade_d1(case, smp, vals)
    ok2, e2, ov = S.grade_d2(case, smp, vals)
    st0 = drv_state(ob, key)
    os.makedirs(WORK, exist_ok=True)
    fp = os.path.join(WORK, "%s_%s_%02d.blend" % (route, mutant or "", case["id"]))
    bpy.ops.wm.save_as_mainfile(filepath=fp)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.wm.open_mainfile(filepath=fp, load_ui=False, use_scripts=False)
    ob, key = bpy.data.objects["Rig"], bpy.data.objects["Body"].data.shape_keys
    vals3 = run_samples(case, ob, key, smp)
    e3 = max(abs(a - b) for d in range(len(vals)) for a, b in zip(vals[d], vals3[d]))
    st = drv_state(ob, key)
    ok3 = e3 <= S.TOL_D3 and st["all_simple"] and st["invalid"] == 0
    r = {"D1": [ok1, e1], "D2": [ok2, e2, ov], "D3": [ok3, e3, st, st0], "D8": [before == after],
         "info": info, "scripts_auto_exec": bpy.context.preferences.filepaths.use_scripts_auto_execute}
    if before != after:
        r["D8"].append(sorted(set(before) ^ set(after)) or "changed")
    if do_d6:
        r["D6"] = d6(case, ob, key, "%s%s" % (route, mutant or ""))
    return r


def probe_expr_len():
    build(CASES[1])
    ob = bpy.data.objects["Rig"]
    ob["p"] = 0.0
    fc = ob.driver_add('["p"]')
    fc.driver.type = "SCRIPTED"
    e = "+".join(["1"] * 150)  # 299 chars
    fc.driver.expression = e
    return {"set": len(e), "stored": len(fc.driver.expression)}


MUTANTS = {
    "autoclamp": lambda c: c["mode"] == "1d" and c["interp"] == "SMOOTH",   # expect D2 fail
    "pyfunc": lambda c: c["mode"] == "1d",                                  # expect D3 fail
    "euler": lambda c: c["mode"] == "rbf",                                  # expect D2 fail (BRIEF: 5-8)
    "overwrite": lambda c: bool(c.get("refuse")),                           # expect D8 fail
}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    mode, cid, out = argv[0], int(argv[1]), argv[2]
    case = CASES[cid]
    res = {"mode": mode, "case": cid, "blender": bpy.app.version_string, "ok": True, "routes": {}}
    try:
        if mode == "kill":
            for r in ("N", "E"):
                if r == "E" and case["mode"] != "1d":
                    res["routes"]["E"] = {"cannot_express": "multi-axis key poses (min/max on one axis)"}
                    continue
                res["routes"][r] = run_route(case, r)
        elif mode == "ideal":
            res["routes"]["ideal"] = run_route(case, "ideal")
        elif mode == "selftest":
            res["routes"]["ideal"] = run_route(case, "ideal", do_d6=(cid in (1, 5, 18)))
            if cid == 1:
                res["routes"]["control_native_linear"] = run_route(case, "N", do_d6=False)
                res["expr_probe"] = probe_expr_len()
            for m, applies in MUTANTS.items():
                if applies(case):
                    res["routes"]["mut_" + m] = run_route(case, "ideal", mutant=m, do_d6=False)
    except Exception:
        res["ok"] = False
        res["error"] = traceback.format_exc()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps(res, default=str)[:3000])


main()
