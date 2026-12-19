# SPDX-License-Identifier: GPL-3.0-or-later
# One Easy Full Body IK benchmark case:
#   blender -b --factory-startup --python bench/bench_ik.py -- <out.json> <rig>:<case> [methods=ours,ikc]
# case: reach | upper | step | hold | poles. Ground truth by construction (SPEC.md): start S sampled in limits,
# truth T = S with the case's chains resampled; targets = T's handle points. Grading reads Blender's evaluated pose
# and never imports the add-on's solver.
import json, math, os, platform, random, statistics, sys, time, traceback, zlib
import bpy
from mathutils import Matrix, Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigs  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
OUT, CASE = argv[0], argv[1]
opts = dict(a.split("=", 1) for a in argv[2:])
RIG, KIND = CASE.split(":")
METHODS = opts.get("methods", "ours,ikc").split(",")
MOD = "bl_ext.user_default.easy_full_body_ik"
DEG = math.pi / 180
TOL_LIMIT = 0.5 * DEG
HOLD_FRAMES = 12
# dev tuning profiles (stiffness per role; tuning set only, SPEC: the tuning set may tune the solver)
PROFILES = {"ours": {}, "ours_p1": {"stage": False},
            "ours_p2": {"hips": 0.05, "hips_loc": 0.05, "spine": 0.2, "neck": 0.2, "shoulder": 0.2},
            "ours_p3": {"twist": 0.5},
            "ours_p4": {"twist": 0.5, "hips": 0.05, "hips_loc": 0.05, "spine": 0.2, "neck": 0.2, "shoulder": 0.2}}
r = {"ok": False, "case": CASE, "blender": bpy.app.version_string, "cpu": platform.processor() or platform.machine(),
     "methods": {}}


# ------------------------------------------------------------------------------------------- pose sampling

def _last_report():
    """The add-on's last report: on the "FBIK Handles" collection from 0.0.5, on the scene before."""
    c = bpy.data.collections.get("FBIK Handles")
    if c is not None and "fbik_last_report" in c:
        return c["fbik_last_report"]
    return bpy.context.scene.get("fbik_last_report", "{}")

def chains(info):
    n = info["names"]
    g = lambda k: n[k] if k in n else None  # noqa: E731
    sp = [g(k) for k in ("sp1", "sp2", "chest") if g(k)]
    out = {"spine": sp, "neck": [g("neck"), g("head")]}
    for s in "LR":
        out["arm." + s] = [x for x in (g("sh." + s), g("ua." + s), g("fa." + s), g("hand." + s)) if x]
        out["leg." + s] = [g("th." + s), g("sn." + s), g("ft." + s)]
    out["hips"] = [n["hips"]]
    return out


def sample_rot(info, name, rng):
    role = info["roles"][name]
    if role in ("elbow", "knee"):
        lo, hi = rigs.SAMPLE_HINGE[role]
        ax = Vector(info["hinge_axis"][name])
        return Matrix.Rotation(rng.uniform(lo, hi) * DEG, 3, ax)
    rng3 = rigs.SAMPLE[role]
    e = Euler([rng.uniform(-a, a) * DEG for a in rng3], 'XYZ')
    return e.to_matrix()


def set_rot(pb, R):
    m = pb.rotation_mode
    if m == 'QUATERNION':
        pb.rotation_quaternion = R.to_quaternion()
    elif m == 'AXIS_ANGLE':
        ax, a = R.to_quaternion().to_axis_angle()
        pb.rotation_axis_angle = (a, ax.x, ax.y, ax.z)
    else:
        pb.rotation_euler = R.to_euler(m)


def sample_pose(info, names, rng, base=None):
    """Returns {bone: (R 3x3, loc)} for the given bones (others from base)."""
    pose = dict(base or {})
    hips = info["names"]["hips"]
    for n in names:
        R = sample_rot(info, n, rng)
        loc = Vector((0, 0, 0))
        if n == hips:
            sc = 0.03 * rigs.STYLE[info["style"]]["units"]
            loc = Vector([rng.uniform(-sc, sc) for _ in range(3)])
        pose[n] = (R, loc)
    return pose


def apply_pose(info, pose):
    arm = info["arm"]
    for pb in arm.pose.bones:
        R, loc = pose.get(pb.name, (Matrix.Identity(3), Vector((0, 0, 0))))
        set_rot(pb, R)
        pb.location = loc
    bpy.context.view_layer.update()


def handle_bone(info, role):
    n = info["names"]
    return {"hand.L": n["hand.L"], "hand.R": n["hand.R"], "foot.L": n["ft.L"], "foot.R": n["ft.R"],
            "head": n["head"], "hips": n["hips"]}[role]


def world_head(info, bone):
    arm = info["arm"]
    return arm.matrix_world @ arm.pose.bones[bone].head


def world_tail(info, bone):
    arm = info["arm"]
    return arm.matrix_world @ arm.pose.bones[bone].tail


# ------------------------------------------------------------------------------------------- scoring
def local_rot(arm, name):
    """Evaluated local rotation (pose space -> basis), constraints included."""
    pb = arm.pose.bones[name]
    b = pb.bone
    if b.parent:
        frame = arm.pose.bones[b.parent.name].matrix @ b.parent.matrix_local.inverted() @ b.matrix_local
    else:
        frame = b.matrix_local
    m = frame.inverted() @ pb.matrix
    return m.to_3x3().normalized()


def limit_violations(info):
    arm = info["arm"]
    bad = []
    boxes = info.get("box", {})
    for name, role in info["roles"].items():
        if role in ("finger", "twist", "face", "toe"):
            continue
        R = local_rot(arm, name)
        if boxes:
            if name not in boxes:
                continue
            box = boxes[name]
            e1 = R.to_euler('XYZ')
            e2 = (e1.x + math.pi, math.pi - e1.y, e1.z + math.pi)
            ok = False
            for e in (tuple(e1), e2):
                if all(box[k][0] - TOL_LIMIT <= _wrap(e[k], box[k]) <= box[k][1] + TOL_LIMIT for k in range(3)):
                    ok = True
            if not ok:
                bad.append(name)
        else:
            if role == "hips":
                continue
            ang = R.to_quaternion().angle
            if ang > 150 * DEG + TOL_LIMIT:
                bad.append(name)
            elif role in ("elbow", "knee"):
                ax = Vector(info["hinge_axis"][name])
                q = R.to_quaternion()
                # signed bend about the anatomical hinge
                v = Vector((q.x, q.y, q.z))
                s = 2 * math.atan2(v.dot(ax), q.w)
                if s < -5 * DEG:
                    bad.append(name)
    return bad


def _wrap(a, box):
    lo, hi = box
    mid = 0.5 * (lo + hi)
    while a - mid > math.pi:
        a -= 2 * math.pi
    while a - mid < -math.pi:
        a += 2 * math.pi
    return a


def bend_side(info, truth_mid, limb):
    """Mid joint on the same side of the root-end line as in the truth."""
    ch = info["chains"][limb]
    if limb.startswith("arm"):
        root, mid, end = ch[-3], ch[-2], ch[-1]
    else:
        root, mid, end = ch[0], ch[1], ch[2]
    a, m, e = world_head(info, root), world_head(info, mid), world_head(info, end)
    ta, tm, te = truth_mid[limb]
    ax = (e - a).normalized()
    p = (m - a) - (m - a).dot(ax) * ax
    tax = (te - ta).normalized()
    tp = (tm - ta) - (tm - ta).dot(tax) * tax
    return p.dot(tp) > 0


def fingerprint(info):
    arm = info["arm"]
    bones = {b.name: ([round(x, 6) for row in b.matrix_local for x in row], b.parent.name if b.parent else None,
                      round(b.length, 6)) for b in arm.data.bones}
    cons = {pb.name: [c.type for c in pb.constraints] for pb in arm.pose.bones}
    modes = {pb.name: pb.rotation_mode for pb in arm.pose.bones}
    return bones, cons, modes


def pose_state(arm):
    return {pb.name: [round(x, 7) for row in pb.matrix_basis for x in row] for pb in arm.pose.bones}


def score(info, ctx):
    arm = info["arm"]
    bpy.context.view_layer.update()
    sc = arm.matrix_world.to_scale()[0]
    errs = {}
    for role, tgt in ctx["targets"].items():
        errs[role] = (world_head(info, handle_bone(info, role)) - tgt).length * 1000
    drift = {}
    for role, (h0, t0) in ctx["pins"].items():
        b = handle_bone(info, role)
        drift[role] = max((world_head(info, b) - h0).length, (world_tail(info, b) - t0).length) * 1000
    viol = limit_violations(info)
    sides = {limb: bend_side(info, ctx["truth_mid"], limb) for limb in ctx["limbs"]}
    angs = []
    for n in ctx["moved_bones"]:
        R = local_rot(arm, n)
        angs.append(math.degrees((R.to_quaternion().rotation_difference(ctx["truth_local"][n].to_quaternion())).angle))
    return {"reach_mm": max(errs.values()) if errs else 0.0, "reach_by_role": errs,
            "pin_drift_mm": max(drift.values()) if drift else 0.0, "limit_violations": viol,
            "bend_side_ok": all(sides.values()), "bend_sides": sides,
            "angle_to_truth_deg": statistics.mean(angs) if angs else 0.0, "units_scale": sc}


# ------------------------------------------------------------------------------------------- cases
CASES = {  # moved chains, target roles, pinned roles
    "reach": (["arm.{A}", "spine"], ["hand.{A}"], ["foot.L", "foot.R"]),
    "upper": (["arm.L", "arm.R", "spine", "neck"], ["hand.L", "hand.R", "head"], ["foot.L", "foot.R"]),
    "step": (["leg.{A}"], ["foot.{A}"], ["foot.{B}"]),
    "hold": (["arm.{A}", "spine"], ["hand.{A}"], ["foot.L", "foot.R"]),
    "poles": (["arm.L", "arm.R", "spine", "neck"], ["hand.L", "hand.R", "head"], ["foot.L", "foot.R"]),
}


def setup():
    info = rigs.build(RIG)
    info["chains"] = chains(info)
    rng = random.Random(zlib.crc32(CASE.encode()))
    A = rng.choice("LR")
    B = "R" if A == "L" else "L"
    moved, tgts, pins = [[x.replace("{A}", A).replace("{B}", B) for x in l] for l in CASES[KIND]]
    ch = info["chains"]
    every = [b for k, v in ch.items() for b in v]
    # hand / foot end bones are sampled too (their rotation does not move the handle point)
    S = sample_pose(info, every, rng)
    moved_bones = [b for c in moved for b in ch[c]]
    # the end bone of a moved chain keeps S (its rotation never changes a handle point)
    ends = {ch["arm.L"][-1], ch["arm.R"][-1], ch["leg.L"][-1], ch["leg.R"][-1], ch["neck"][-1]}
    T = sample_pose(info, [b for b in moved_bones if b not in ends], rng, base=S)
    info.update(A=A, S=S, T=T, moved=moved, tgt_roles=tgts, pin_roles=pins,
                moved_bones=[b for b in moved_bones if b not in ends])
    return info


def truth_ctx(info, frac=1.0):
    """Targets and truth from T (or the blend S->T at frac for hold)."""
    S, T = info["S"], info["T"]
    if frac < 1.0:
        P = {}
        for n in S:
            Rs, ls = S[n]
            Rt, lt = T[n]
            P[n] = (Rs.to_quaternion().slerp(Rt.to_quaternion(), frac).to_matrix(), ls.lerp(lt, frac))
    else:
        P = T
    apply_pose(info, P)
    targets = {role: world_head(info, handle_bone(info, role)).copy() for role in info["tgt_roles"]}
    limbs = [c for c in info["moved"] if c.startswith(("arm", "leg"))]
    if KIND == "poles":
        limbs = ["arm.L", "arm.R", "leg.L", "leg.R"]
    truth_mid = {}
    for limb in ["arm.L", "arm.R", "leg.L", "leg.R"]:
        ch = info["chains"][limb]
        trio = (ch[-3], ch[-2], ch[-1]) if limb.startswith("arm") else (ch[0], ch[1], ch[2])
        truth_mid[limb] = tuple(world_head(info, b).copy() for b in trio)
    truth_local = {n: local_rot(info["arm"], n) for n in info["moved_bones"]}
    apply_pose(info, S)
    pins = {role: (world_head(info, handle_bone(info, role)).copy(), world_tail(info, handle_bone(info, role)).copy())
            for role in info["pin_roles"]}
    return {"targets": targets, "pins": pins, "truth_mid": truth_mid, "truth_local": truth_local, "limbs": limbs,
            "moved_bones": info["moved_bones"]}


def select_arm(arm):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    if bpy.context.object.mode != 'POSE':
        bpy.ops.object.mode_set(mode='POSE')


def handles(arm):
    return {o["fbik_role"]: o for o in bpy.data.objects if o.get("fbik_arm") == arm.name and o.get("fbik_role")}


def run_ours(info, ctx, poles=False):
    arm = info["arm"]
    an = arm.name
    select_arm(arm)
    bpy.ops.easy_fbik.add_handles()
    hs = handles(arm)
    found = sorted(hs)
    for role, h in hs.items():
        h["fbik_pin"] = role in ctx["pins"]
    for role, p in ctx["targets"].items():
        hs[role].location = p
    if poles:
        bpy.ops.easy_fbik.add_poles()
        for o in bpy.data.objects:
            role = o.get("fbik_pole")
            if o.get("fbik_arm") == arm.name and role:
                limb = ("arm." if role.startswith("hand") else "leg.") + role[-1]
                ta, tm, te = ctx["truth_mid"][limb]
                ax = (te - ta).normalized()
                perp = (tm - ta) - (tm - ta).dot(ax) * ax
                o.location = tm + perp.normalized() * 0.3 * arm.matrix_world.to_scale()[0] * \
                    rigs.STYLE[info["style"]]["units"]
    bpy.context.view_layer.update()
    before = fingerprint(info)
    p0 = pose_state(arm)
    bpy.ops.ed.undo_push(message="bench: before solve")
    t = time.perf_counter()
    res = bpy.ops.easy_fbik.solve()
    dt = time.perf_counter() - t
    rep = json.loads(_last_report())
    arm = bpy.data.objects[an]
    info["arm"] = arm
    out = score(info, ctx)
    out.update({"result": sorted(res), "time_s": round(dt, 4), "handles_found": found, "solver": rep,
                "file_unchanged": fingerprint(info) == before})
    bpy.ops.ed.undo_push(message="bench: after solve")
    bpy.ops.ed.undo()
    arm = bpy.data.objects[an]
    info["arm"] = arm
    bpy.context.view_layer.update()
    out["undo_restores"] = pose_state(arm) == p0
    return out


def run_ours_hold(info):
    arm = info["arm"]
    sc = bpy.context.scene
    role = info["tgt_roles"][0]
    ctxs = [truth_ctx(info, f / (HOLD_FRAMES - 1)) for f in range(HOLD_FRAMES)]
    prop = bpy.data.objects.new("held_prop", None)
    sc.collection.objects.link(prop)
    for f, c in enumerate(ctxs):
        prop.location = c["targets"][role]
        prop.keyframe_insert("location", frame=f + 1)
    sc.frame_start, sc.frame_end = 1, HOLD_FRAMES
    sc.frame_set(1)
    apply_pose(info, info["S"])
    select_arm(arm)
    bpy.ops.easy_fbik.add_handles()
    for rl, h in handles(arm).items():
        h["fbik_pin"] = rl in ctxs[0]["pins"]
    sc.fbik_hold_object = prop
    sc.fbik_hold_role = role
    before = fingerprint(info)
    t = time.perf_counter()
    res = bpy.ops.easy_fbik.bake_hold()
    dt = time.perf_counter() - t
    rep = json.loads(_last_report())
    frames = []
    for f, c in enumerate(ctxs):
        sc.frame_set(f + 1)
        frames.append(score(info, c))
    ft = rep.get("frame_times_s", [])
    return {"result": sorted(res), "time_s": round(dt, 4), "frame_median_s": statistics.median(ft) if ft else None,
            "reach_mm": max(x["reach_mm"] for x in frames), "pin_drift_mm": max(x["pin_drift_mm"] for x in frames),
            "limit_violations": sorted({v for x in frames for v in x["limit_violations"]}),
            "bend_side_ok": all(x["bend_side_ok"] for x in frames),
            "angle_to_truth_deg": statistics.mean(x["angle_to_truth_deg"] for x in frames),
            "file_unchanged": fingerprint(info) == before, "frames": frames, "solver": rep,
            "handles_found": sorted(handles(arm))}


def run_ikc(info, ctx):
    """(a) Blender IK constraints: one per target/pin on the chain that ends at the handle point; IK limits on."""
    arm = info["arm"]
    ch = info["chains"]
    hips = info["names"]["hips"]
    boxes = info.get("box", {})
    for name, box in boxes.items():  # rigs with limits: give Blender's IK the same limits (stronger baseline)
        pb = arm.pose.bones[name]
        for k, a in enumerate("xyz"):
            if box[k][0] == box[k][1] == 0.0:
                setattr(pb, "lock_ik_" + a, True)
            else:
                setattr(pb, "use_ik_limit_" + a, True)
                setattr(pb, "ik_min_" + a, box[k][0])
                setattr(pb, "ik_max_" + a, box[k][1])
    roles = dict(ctx["targets"])
    for role, (h0, t0) in ctx["pins"].items():
        roles[role] = h0
    for role, p in roles.items():
        hb = arm.data.bones[handle_bone(info, role)]
        eff = hb.parent
        n, b = 0, eff
        while b is not None and b.name != hips:
            n += 1
            b = b.parent
        e = bpy.data.objects.new("ikc_" + role, None)
        bpy.context.scene.collection.objects.link(e)
        e.location = p
        c = arm.pose.bones[eff.name].constraints.new('IK')
        c.target = e
        c.chain_count = n if role.startswith("hand") or role == "head" else 2
        c.use_tail = True
    t = time.perf_counter()
    bpy.context.view_layer.update()
    dt = time.perf_counter() - t
    out = score(info, ctx)
    out["time_s"] = round(dt, 4)
    return out


try:
    if any(m.startswith("ours") for m in METHODS):
        bpy.ops.preferences.addon_enable(module=MOD)
    for m in METHODS:
        try:
            info = setup()
            if m.startswith("ours"):
                bpy.context.scene["fbik_tune"] = json.dumps(PROFILES[m])
            if KIND == "hold":
                if m.startswith("ours"):
                    res = run_ours_hold(info)
                else:
                    ctx = truth_ctx(info)
                    res = run_ikc(info, ctx)
            else:
                ctx = truth_ctx(info)
                if m.startswith("ours"):
                    res = run_ours(info, ctx, poles=(KIND == "poles"))
                else:
                    res = run_ikc(info, ctx)
            r["methods"][m] = res
        except Exception:
            r["methods"][m] = {"error": traceback.format_exc()[-2000:]}
    r["truth"] = {"moved": info["moved"], "targets": info["tgt_roles"], "pins": info["pin_roles"],
                  "side": info["A"], "bones": len(info["arm"].data.bones)}
    r["ok"] = "error" not in r["methods"].get("ours", {"error": 1}) or "ours" not in METHODS
except Exception:
    r["error"] = traceback.format_exc()[-3000:]


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return round(o, 5)
    return o


json.dump(_clean(r), open(OUT, "w"), indent=1)
print(json.dumps({m: {k: v for k, v in d.items() if k in ("reach_mm", "pin_drift_mm", "limit_violations",
                                                           "bend_side_ok", "angle_to_truth_deg", "time_s",
                                                           "frame_median_s", "error", "undo_restores")}
                  for m, d in r["methods"].items()}, default=str))
if "error" in r:
    print(r["error"])
