# SPDX-License-Identifier: GPL-3.0-or-later
# Scripted rigs + clean/noisy mocap-like clips for the Easy Mocap Cleanup tuning set (SPEC.md). GPL test code.
# Clean clip: hips path + foot plants, legs by exact two-bone IK (planted ankle moves 0 mm), upper body from smooth
# curves, keyed every frame at 120 fps. Noisy: known foot slide (ankle target drifts through its true place during
# each contact, zero mean, faded in/out over 8 frames, legs re-solved) + white jitter on every channel.
import math
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector, Euler, Quaternion

FPS = 120
MOTIONS = ["walk", "walk_fast", "run", "walk_back", "turn", "sidestep", "jump", "idle", "dance", "stop_start"]
RIGS = {"metric": dict(units=1.0, scale=1.0, mode="QUATERNION", pre=""),
        "mixamo": dict(units=100.0, scale=0.01, mode="XYZ", pre="mixamorig:")}
NAMES = {
    "metric": dict(hips="spine", sp1="spine.001", sp2="spine.002", chest="spine.003", neck="spine.004",
                   head="spine.005", sh="shoulder.{S}", ua="upper_arm.{S}", fa="forearm.{S}", hand="hand.{S}",
                   th="thigh.{S}", sn="shin.{S}", ft="foot.{S}", toe="toe.{S}", f1="thumb.{S}", f2="index.{S}",
                   sfx=("L", "R")),
    "mixamo": dict(hips="mixamorig:Hips", sp1="mixamorig:Spine", sp2="mixamorig:Spine1", chest="mixamorig:Spine2",
                   neck="mixamorig:Neck", head="mixamorig:Head", sh="mixamorig:{S}Shoulder", ua="mixamorig:{S}Arm",
                   fa="mixamorig:{S}ForeArm", hand="mixamorig:{S}Hand", th="mixamorig:{S}UpLeg",
                   sn="mixamorig:{S}Leg", ft="mixamorig:{S}Foot", toe="mixamorig:{S}ToeBase",
                   f1="mixamorig:{S}HandThumb1", f2="mixamorig:{S}HandIndex1", sfx=("Left", "Right")),
}
HIP_Z, ANKLE_Z = 0.95, 0.10


def skeleton(extra=False):
    """(key, head, tail, parent) in metres, Z up, facing -Y, +X = character's left."""
    s = [("hips", (0, 0, HIP_Z), (0, 0, 1.05), None), ("sp1", (0, 0, 1.05), (0, 0, 1.2), "hips"),
         ("sp2", (0, 0, 1.2), (0, 0, 1.35), "sp1"), ("chest", (0, 0, 1.35), (0, 0, 1.5), "sp2"),
         ("neck", (0, 0, 1.5), (0, 0, 1.6), "chest"), ("head", (0, 0, 1.6), (0, 0, 1.8), "neck")]
    for side, x in (("L", 1), ("R", -1)):
        s += [("sh." + side, (0.02 * x, 0, 1.45), (0.17 * x, 0, 1.45), "chest"),
              ("ua." + side, (0.17 * x, 0, 1.45), (0.19 * x, 0, 1.17), "sh." + side),
              ("fa." + side, (0.19 * x, 0, 1.17), (0.2 * x, -0.02, 0.92), "ua." + side),
              ("hand." + side, (0.2 * x, -0.02, 0.92), (0.2 * x, -0.03, 0.82), "fa." + side),
              ("f1." + side, (0.2 * x, -0.05, 0.9), (0.2 * x, -0.07, 0.85), "hand." + side),
              ("f2." + side, (0.2 * x, -0.03, 0.82), (0.2 * x, -0.03, 0.77), "hand." + side),
              ("th." + side, (0.1 * x, 0, HIP_Z), (0.1 * x, -0.005, 0.52), "hips"),
              ("sn." + side, (0.1 * x, -0.005, 0.52), (0.1 * x, 0, ANKLE_Z), "th." + side),
              ("ft." + side, (0.1 * x, 0, ANKLE_Z), (0.1 * x, -0.12, 0.02), "sn." + side),
              ("toe." + side, (0.1 * x, -0.12, 0.02), (0.1 * x, -0.2, 0.02), "ft." + side)]
        if extra:  # 70-bone speed rig: 3 more fingers x 3 segments, plus face stubs
            for k in range(3):
                prev = "hand." + side
                for j in range(3):
                    key = "fx%d%d.%s" % (k, j, side)
                    y = -0.035 + 0.02 * k
                    s.append((key, (0.2 * x, y, 0.82 - 0.025 * j), (0.2 * x, y, 0.795 - 0.025 * j), prev))
                    prev = key
    if extra:
        for k in range(20):
            a = 2 * math.pi * k / 20
            s.append(("face%02d" % k, (0.05 * math.cos(a), -0.08, 1.7 + 0.05 * math.sin(a)),
                      (0.05 * math.cos(a), -0.1, 1.7 + 0.05 * math.sin(a)), "head"))
    return s


def name_of(style, key):
    nm = NAMES[style]
    if "." in key and key.split(".")[0] in nm:
        k, side = key.split(".")
        return nm[k].replace("{S}", nm["sfx"][0 if side == "L" else 1])
    if key in nm:
        return nm[key]
    return RIGS[style]["pre"] + key


def build(style, extra=False):
    st = RIGS[style]
    U = st["units"]
    arm = bpy.data.armatures.new(style + "_rig")
    ob = bpy.data.objects.new(style + "_rig", arm)
    bpy.context.scene.collection.objects.link(ob)
    ob.scale = (st["scale"],) * 3
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    keys = {}
    for key, h, t, p in skeleton(extra):
        eb = arm.edit_bones.new(name_of(style, key))
        eb.head, eb.tail = Vector(h) * U, Vector(t) * U
        eb.roll = 0
        if p:
            eb.parent = arm.edit_bones[keys[p]]
        keys[key] = eb.name
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in ob.pose.bones:
        pb.rotation_mode = st["mode"]
    return {"ob": ob, "style": style, "keys": keys, "U": U}


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


MOT = {  # v (m/s along path), Tc (s), duty, lift (m), bob (m), arm swing deg, path kind
    "walk": dict(v=0.9, Tc=0.95, duty=0.6, lift=0.08, bob=0.015, arms=18, path="line"),
    "walk_fast": dict(v=1.2, Tc=0.8, duty=0.55, lift=0.09, bob=0.02, arms=25, path="line"),
    "run": dict(v=2.0, Tc=0.62, duty=0.36, lift=0.16, bob=0.03, arms=35, path="line", low=0.1),
    "walk_back": dict(v=-0.6, Tc=1.0, duty=0.65, lift=0.06, bob=0.01, arms=10, path="line"),
    "turn": dict(v=0.8, Tc=0.95, duty=0.6, lift=0.08, bob=0.015, arms=15, path="circle"),
    "sidestep": dict(v=0.45, Tc=1.0, duty=0.65, lift=0.06, bob=0.01, arms=8, path="side"),
    "jump": dict(v=0.5, Tc=1.1, duty=0.55, lift=0.22, bob=0.0, arms=40, path="line", sync=True, low=0.08),
    "idle": dict(v=0.0, Tc=1.0, duty=1.0, lift=0.0, bob=0.01, arms=6, path="still"),
    "dance": dict(v=0.0, Tc=1.0, duty=0.6, lift=0.07, bob=0.03, arms=70, path="sway"),
    "stop_start": dict(v=0.9, Tc=1.0, duty=0.62, lift=0.08, bob=0.015, arms=18, path="line", pause=(4.0, 6.0)),
}


def tau_of(m, t):
    if "pause" in m:
        a, b = m["pause"]
        a += 0.05
        return t if t < a else (a if t < b else t - (b - a))
    return t


def path(m, tau):
    """Hips ground point (x, y) and heading yaw (rad, 0 = facing -Y) at phase time tau."""
    v = m["v"]
    if m["path"] == "line":
        return (0.0, -v * tau), 0.0
    if m["path"] == "circle":
        r = 2.0
        a = v * tau / r
        return (r - r * math.cos(a), -r * math.sin(a)), a
    if m["path"] == "side":
        return (v * tau, 0.0), 0.0
    if m["path"] == "sway":
        return (0.2 * math.sin(2 * math.pi * tau / 2.0), 0.0), 0.15 * math.sin(2 * math.pi * tau / 4.0)
    return (0.03 * math.sin(2 * math.pi * tau / 3.1), 0.02 * math.sin(2 * math.pi * tau / 4.3)), 0.0


def foot_state(m, tau, side):
    """Ankle target (x, y, z), foot yaw, in_contact for one foot at phase time tau (metres)."""
    x = 1 if side == "L" else -1
    if m["duty"] >= 1.0:
        (px, py), yaw = path(m, 0.0)
        return (px + 0.1 * x, py, ANKLE_Z), yaw, True
    Tc, duty = m["Tc"], m["duty"]
    ph = 0.0 if (side == "L" or m.get("sync")) else 0.5
    c = tau / Tc - ph
    k = math.floor(c)
    u = c - k  # 0..1 in the cycle; contact for u < duty

    def plant(kk):
        tm = (kk + ph + duty / 2) * Tc
        (px, py), yaw = path(m, max(tm, 0.0))
        return (px + 0.1 * x * math.cos(yaw), py + 0.1 * x * math.sin(yaw), ANKLE_Z), yaw
    if u < duty:
        p, yaw = plant(k)
        return p, yaw, True
    a, ya = plant(k)
    b, yb = plant(k + 1)
    s = (u - duty) / (1 - duty)
    w = smoothstep(s)
    p = (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, ANKLE_Z + m["lift"] * (1 - math.cos(2 * math.pi * s)) / 2)
    return p, ya + (yb - ya) * w, False


def generate(style, motion, seconds=10.0, noisy=False, seed=0, extra=False, rig=None):
    """Build (or reuse) the rig and key a clip. Returns dict with ob, action, truth contacts."""
    m = MOT[motion]
    rig = rig or build(style, extra)
    ob, U = rig["ob"], rig["U"]
    rng = random.Random(seed)
    F = int(round(seconds * FPS))
    arm = ob.data
    B = {k: arm.bones[n] for k, n in rig["keys"].items()}
    rest = {k: B[k].matrix_local.copy() for k in B}
    key_of = {n: k for k, n in rig["keys"].items()}
    par = {k: (key_of[B[k].parent.name] if B[k].parent else None) for k in B}
    rel = {k: (rest[k] if par[k] is None else rest[par[k]].inverted() @ rest[k]) for k in B}
    rot_sig = rng.uniform(0.3, 1.0) * math.pi / 180
    loc_sig = rng.uniform(0.5, 2.0) * 0.001 * U
    low = m.get("low", 0.08)
    # contact intervals (truth) per side, and drift per contact
    contact = {s: [] for s in "LR"}
    taus = [tau_of(m, f / FPS) for f in range(F)]
    states = {s: [foot_state(m, tau, s) for tau in taus] for s in "LR"}
    for s in "LR":
        cur = None
        for f in range(F):
            if states[s][f][2]:
                if cur is None:
                    cur = [f, f]
                cur[1] = f
            elif cur is not None:
                contact[s].append(cur)
                cur = None
        if cur is not None:
            contact[s].append(cur)
    drift = {s: np.zeros((F, 3)) for s in "LR"}
    if noisy:
        for s in "LR":
            for a, b in contact[s]:
                D = rng.uniform(0.005, 0.030)
                ang = rng.uniform(0, 2 * math.pi)
                d = np.array([math.cos(ang), math.sin(ang), 0.0]) * D
                n = b - a
                for f in range(max(0, a - 8), min(F, b + 9)):
                    if f < a:
                        w = -0.5 * smoothstep((f - (a - 8)) / 8.0)
                    elif f > b:
                        w = 0.5 * (1 - smoothstep((f - b) / 8.0))
                    else:
                        w = (f - a) / max(n, 1) - 0.5
                    drift[s][f] += d * w
    vals = {k: [] for k in B}  # per frame basis matrices (4x4)
    for f in range(F):
        t = f / FPS
        tau = taus[f]
        (px, py), yaw = path(m, tau)
        ph = 2 * math.pi * tau / m["Tc"]
        z = HIP_Z - low - m["bob"] * math.cos(2 * ph)
        if m.get("sync"):  # jump: hips rise in flight
            uu = (tau / m["Tc"]) % 1.0
            if uu >= m["duty"]:
                z += 0.8 * m["lift"] * math.sin(math.pi * (uu - m["duty"]) / (1 - m["duty"]))
            else:
                z -= 0.05 * math.sin(math.pi * uu / m["duty"])
        if m["path"] == "sway":
            z -= 0.04 * (1 - math.cos(2 * math.pi * t / 1.0)) / 2
        Rh = (Matrix.Rotation(yaw + 0.04 * math.sin(ph), 3, "Z") @ Matrix.Rotation(0.03 * math.sin(2 * ph), 3, "Y")
              @ Matrix.Rotation(0.05 + 0.02 * math.cos(2 * ph), 3, "X"))
        Mh = Matrix.Translation(Vector((px, py, z)) * U) @ Rh.to_4x4() @ Matrix(rest["hips"].to_3x3()).to_4x4()
        world = {"hips": Mh}
        vals["hips"].append(rest["hips"].inverted() @ Mh)
        # upper body: local Euler curves
        sw = m["arms"] * math.pi / 180
        loc_e = {
            "sp1": (0.05 * math.sin(ph + 0.3), 0.06 * math.sin(ph), 0.03 * math.sin(2 * ph)),
            "sp2": (0.04 * math.sin(ph + 0.6), 0.05 * math.sin(ph + 0.2), 0.02 * math.sin(2 * ph + 1)),
            "chest": (0.03 * math.sin(ph + 0.9), 0.04 * math.sin(ph + 0.4), 0.02 * math.sin(2 * ph + 2)),
            "neck": (0.1 * math.sin(2 * math.pi * t / 3.7), 0.15 * math.sin(2 * math.pi * t / 5.3), 0.0),
            "head": (0.08 * math.sin(2 * math.pi * t / 2.9), 0.2 * math.sin(2 * math.pi * t / 4.1), 0.0),
        }
        for s, sg in (("L", 1), ("R", -1)):
            a = sw * math.sin(ph + (0 if s == "L" else math.pi))
            if m["path"] == "sway":
                a = sw * math.sin(2 * math.pi * t / 1.0 + (0 if s == "L" else 1.3))
            loc_e["sh." + s] = (0.0, 0.0, 0.05 * math.sin(ph) * sg)
            loc_e["ua." + s] = (a, 0.1 * math.sin(ph), 0.0)
            loc_e["fa." + s] = (0.3 + 0.4 * abs(a) / max(sw, 1e-6) * min(sw, 0.6), 0.0, 0.0)
            loc_e["hand." + s] = (0.2 * math.sin(ph + 1), 0.0, 0.1 * math.sin(ph))
            loc_e["f1." + s] = (0.2 + 0.1 * math.sin(2 * math.pi * t / 2.3), 0.0, 0.0)
            loc_e["f2." + s] = (0.3 + 0.1 * math.sin(2 * math.pi * t / 2.7), 0.0, 0.0)
        for k in B:
            if k in loc_e:
                vals[k].append(Euler(loc_e[k], "XYZ").to_matrix().to_4x4())
            elif k.startswith(("fx", "face")):
                per = 1.5 + 0.1 * (sum(map(ord, k)) % 13)
                vals[k].append(Euler((0.1 * math.sin(2 * math.pi * t / per), 0, 0), "XYZ").to_matrix().to_4x4())
        # legs: exact two-bone IK to the (drifting) ankle target
        fwd = Rh @ Vector((0, -1, 0))
        for s in "LR":
            Mp = world["hips"] @ rest["hips"].inverted()
            H = (Mp @ rest["th." + s]).translation
            st_ = states[s][f]
            A = Vector(st_[0]) * U + Vector(drift[s][f].tolist()) * U
            l1 = B["th." + s].length
            l2 = B["sn." + s].length
            dv = A - H
            d = min(max(dv.length, abs(l1 - l2) + 1e-6), (l1 + l2) * 0.9995)
            u = dv.normalized()
            A = H + u * d
            w = fwd - u * fwd.dot(u)
            w.normalize()
            ca = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)
            K = H + l1 * (ca * u + math.sqrt(max(0.0, 1 - ca * ca)) * w)
            n = w.cross(u).normalized()

            def frame(y, nn):
                return Matrix((nn, y, nn.cross(y))).transposed()
            Fr_t = frame(Vector((0, -0.005, -0.43)).normalized(), Vector((1, 0, 0)))
            Fr_s = frame(Vector((0, 0.005, -0.42)).normalized(), Vector((1, 0, 0)))
            Wt = frame((K - H).normalized(), n) @ Fr_t.transposed() @ rest["th." + s].to_3x3()
            Ws = frame((A - K).normalized(), n) @ Fr_s.transposed() @ rest["sn." + s].to_3x3()
            Wf = Matrix.Rotation(st_[1] + 0 * yaw, 3, "Z") @ rest["ft." + s].to_3x3()
            Mt = Matrix.Translation(H) @ Wt.to_4x4()
            Ms = Matrix.Translation(K) @ Ws.to_4x4()
            Mf = Matrix.Translation(A) @ Wf.to_4x4()
            vals["th." + s].append((Mh @ rel["th." + s]).inverted() @ Mt)
            vals["sn." + s].append((Mt @ rel["sn." + s]).inverted() @ Ms)
            vals["ft." + s].append((Ms @ rel["ft." + s]).inverted() @ Mf)
            vals["toe." + s].append(Matrix.Identity(4))
    # key every frame
    act = bpy.data.actions.new("%s_%s_%s" % (style, motion, "noisy" if noisy else "clean"))
    ob.animation_data_create()
    ob.animation_data.action = act
    if hasattr(ob.animation_data, "action_slot") and ob.animation_data.action_slot is None and len(act.slots):
        ob.animation_data.action_slot = act.slots[0]
    mode = RIGS[style]["mode"]
    frames = np.arange(1, F + 1, dtype=float)
    for k, mats in vals.items():
        pb = ob.pose.bones[rig["keys"][k]]
        locs = np.array([list(M.translation) for M in mats])
        if mode == "QUATERNION":
            qs = []
            prev = None
            for M in mats:
                q = M.to_quaternion()
                if prev is not None and q.dot(prev) < 0:
                    q.negate()
                qs.append(list(q))
                prev = q
            rot = np.array(qs)
            path_r = "rotation_quaternion"
        else:
            es = []
            prev = None
            for M in mats:
                e = M.to_euler(mode, prev) if prev is not None else M.to_euler(mode)
                es.append(list(e))
                prev = e
            rot = np.array(es)
            path_r = "rotation_euler"
        if noisy:
            if mode == "QUATERNION":
                rot[:, 1:] += np.array([[rng.gauss(0, rot_sig / 2) for _ in range(3)] for _ in range(F)])
                rot /= np.linalg.norm(rot, axis=1, keepdims=True)
            else:
                rot += np.array([[rng.gauss(0, rot_sig) for _ in range(3)] for _ in range(F)])
            if k == "hips":
                locs += np.array([[rng.gauss(0, loc_sig) for _ in range(3)] for _ in range(F)])
        chans = [(path_r, rot)] + ([("location", locs)] if k == "hips" else [])
        for prop, arr in chans:
            setattr(pb, prop, arr[0].tolist())
            pb.keyframe_insert(prop, frame=1, group=pb.name)
        fcs = action_fcurves(ob, act)
        for prop, arr in chans:
            path_full = 'pose.bones["%s"].%s' % (bpy.utils.escape_identifier(pb.name), prop)
            for j in range(arr.shape[1]):
                fc = next(c for c in fcs if c.data_path == path_full and c.array_index == j)
                kp = fc.keyframe_points
                kp.clear()
                kp.add(F)
                co = np.stack([frames, arr[:, j]], 1).ravel()
                kp.foreach_set("co", co)
                kp.foreach_set("handle_left", co)
                kp.foreach_set("handle_right", co)
                fc.update()
    truth = {s: contact[s] for s in "LR"}
    return {"rig": rig, "action": act, "contacts": truth, "F": F, "rot_sig_deg": rot_sig * 180 / math.pi,
            "loc_sig_mm": loc_sig / U * 1000}


def action_fcurves(ob, act):
    """Every F-curve of the action (all layers, strips, channelbags on 4.4+ / 5.x; legacy on 4.2)."""
    if hasattr(act, "layers") and len(act.layers):
        out = []
        for lay in act.layers:
            for st in lay.strips:
                for bag in st.channelbags:
                    out += list(bag.fcurves)
        return out
    return list(act.fcurves)
