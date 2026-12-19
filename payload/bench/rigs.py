# SPDX-License-Identifier: GPL-3.0-or-later
# Scripted humanoid rigs for the Easy Full Body IK tuning set (GPL test code; no meshes needed: IK is bone-only).
# Five naming styles; ~66 bones each (body, 30 finger, 8 twist, face stubs). Limits per SPEC.md.
import math
import bpy
from mathutils import Matrix, Vector

DEG = math.pi / 180
FWD = Vector((0, -1, 0))  # characters face -Y; +X is the character's left

# rig limits (deg, local Euler XYZ, Y = twist) used where the rig carries limits
BOX = {"spine": ((-30, 30), (-25, 25), (-25, 25)), "neck": ((-40, 40), (-50, 50), (-30, 30)),
       "shoulder": ((-15, 15), (-10, 10), (-15, 15)), "upper_arm": ((-110, 110), (-80, 80), (-110, 110)),
       "thigh": ((-110, 110), (-50, 50), (-70, 70)), "hand": ((-70, 70), (-30, 30), (-70, 70)),
       "foot": ((-40, 40), (-20, 20), (-30, 30))}
HINGE = (0.0, 150.0)
# start / truth sampling ranges (deg), well inside every limit table
SAMPLE = {"spine": (8, 6, 6), "neck": (12, 15, 10), "shoulder": (6, 4, 6), "upper_arm": (40, 20, 40),
          "thigh": (25, 10, 12), "hand": (20, 10, 20), "foot": (10, 5, 10), "hips": (6, 6, 6)}
SAMPLE_HINGE = {"elbow": (10, 90), "knee": (5, 60)}

NAMES = {
    "rigify": dict(hips="spine", sp1="spine.001", sp2="spine.002", chest="spine.003", neck="spine.004",
                   head="spine.005", sh="shoulder.{S}", ua="upper_arm.{S}", fa="forearm.{S}", hand="hand.{S}",
                   th="thigh.{S}", sn="shin.{S}", ft="foot.{S}", toe="toe.{S}", sfx=("L", "R")),
    "mixamo": dict(hips="mixamorig:Hips", sp1="mixamorig:Spine", sp2="mixamorig:Spine1", chest="mixamorig:Spine2",
                   neck="mixamorig:Neck", head="mixamorig:Head", sh="mixamorig:{S}Shoulder", ua="mixamorig:{S}Arm",
                   fa="mixamorig:{S}ForeArm", hand="mixamorig:{S}Hand", th="mixamorig:{S}UpLeg",
                   sn="mixamorig:{S}Leg", ft="mixamorig:{S}Foot", toe="mixamorig:{S}ToeBase", sfx=("Left", "Right")),
    "arp": dict(hips="c_root.x", sp1="c_spine_01.x", sp2="c_spine_02.x", chest="c_spine_03.x", neck="c_neck.x",
                head="c_head.x", sh="c_shoulder.{S}", ua="c_arm_fk.{S}", fa="c_forearm_fk.{S}", hand="c_hand_fk.{S}",
                th="c_thigh_fk.{S}", sn="c_leg_fk.{S}", ft="c_foot_fk.{S}", toe="c_toes_fk.{S}", sfx=("l", "r")),
    "plain": dict(hips="Hips", sp1="Spine", sp2="Spine2", chest="Chest", neck="Neck", head="Head",
                  sh="Shoulder_{S}", ua="UpperArm_{S}", fa="LowerArm_{S}", hand="Hand_{S}", th="UpperLeg_{S}",
                  sn="Shin_{S}", ft="Foot_{S}", toe="Toes_{S}", sfx=("L", "R")),
    "stylized": None,  # Bone, Bone.001, ... assigned in build order
}
STYLE = {  # pose: arm drop (deg); scale: object scale; units: bone length unit; mode: rotation mode
    "rigify": dict(drop=40, units=1.0, scale=1.0, rotz=0, mode="QUATERNION", limits="ik", roll="x"),
    "mixamo": dict(drop=0, units=100.0, scale=0.01, rotz=0, mode="QUATERNION", limits="ik", roll="z"),
    "arp": dict(drop=35, units=1.0, scale=1.0, rotz=0, mode="XYZ", limits="constraint", roll="x"),
    "plain": dict(drop=30, units=1.0, scale=1.0, rotz=90, mode="QUATERNION", limits=None, roll=None),
    "stylized": dict(drop=0, units=1.0, scale=1.0, rotz=0, mode="YZX", limits=None, roll=None, short=True),
}
RIGS = list(STYLE)


def _skeleton(short=False):
    """Canonical joints (m), T-pose arms. Returns list of (key, head, tail, parent, role)."""
    leg, arm, headk = (0.6, 0.6, 1.8) if short else (1.0, 1.0, 1.0)
    hipz = 0.09 + 0.86 * leg
    out = [("hips", (0, 0, hipz), (0, 0, hipz + 0.1), None, "hips")]
    if short:
        out += [("sp1", (0, 0, hipz + 0.1), (0, 0, hipz + 0.28), "hips", "spine"),
                ("chest", (0, 0, hipz + 0.28), (0, 0, hipz + 0.45), "sp1", "spine")]
    else:
        out += [("sp1", (0, 0, hipz + 0.1), (0, 0, hipz + 0.22), "hips", "spine"),
                ("sp2", (0, 0, hipz + 0.22), (0, 0, hipz + 0.34), "sp1", "spine"),
                ("chest", (0, 0, hipz + 0.34), (0, 0, hipz + 0.47), "sp2", "spine")]
    ct = out[-1][2][2]
    out += [("neck", (0, 0, ct), (0, -0.01, ct + 0.1), "chest", "neck"),
            ("head", (0, -0.01, ct + 0.1), (0, -0.01, ct + 0.1 + 0.22 * headk), "neck", "neck")]
    hz = ct + 0.1 + 0.11 * headk
    out += [("jaw", (0, -0.02, hz - 0.05), (0, -0.04, hz - 0.06), "head", "face"),
            ("eye.L", (0.03, -0.08, hz), (0.03, -0.095, hz), "head", "face"),
            ("eye.R", (-0.03, -0.08, hz), (-0.03, -0.095, hz), "head", "face")]
    sz = ct - 0.04
    for sx, s in ((1, "L"), (-1, "R")):
        x0 = 0.17 if not short else 0.15
        if not short:
            out.append(("sh." + s, (sx * 0.02, -0.01, sz), (sx * x0, 0.0, sz), "chest", "shoulder"))
            par = "sh." + s
        else:
            par = "chest"
        ua, fa, hd = 0.28 * arm, 0.26 * arm, 0.09 * arm
        out += [("ua." + s, (sx * x0, 0, sz), (sx * (x0 + ua), 0, sz), par, "upper_arm"),
                ("fa." + s, (sx * (x0 + ua), 0, sz), (sx * (x0 + ua + fa), 0, sz), "ua." + s, "elbow"),
                ("hand." + s, (sx * (x0 + ua + fa), 0, sz), (sx * (x0 + ua + fa + hd), 0, sz), "fa." + s, "hand"),
                ("uat." + s, (sx * x0, 0, sz), (sx * (x0 + ua / 2), 0, sz), "ua." + s, "twist"),
                ("fat." + s, (sx * (x0 + ua), 0, sz), (sx * (x0 + ua + fa / 2), 0, sz), "fa." + s, "twist")]
        hx = x0 + ua + fa + hd
        for f, dy in enumerate((-0.035, -0.012, 0.01, 0.03, -0.04)):
            prev = "hand." + s
            x = hx if f < 4 else hx - 0.05
            for k in range(3):
                key = "f%d_%d.%s" % (f, k, s)
                out.append((key, (sx * x, dy, sz), (sx * (x + 0.03), dy, sz), prev, "finger"))
                prev, x = key, x + 0.03
        lx = 0.09
        th, sn = 0.43 * leg, 0.43 * leg
        out += [("th." + s, (sx * lx, 0, hipz), (sx * lx, -0.005, hipz - th), "hips", "thigh"),
                ("sn." + s, (sx * lx, -0.005, hipz - th), (sx * lx, 0, 0.09), "th." + s, "knee"),
                ("ft." + s, (sx * lx, 0, 0.09), (sx * lx, -0.13, 0.02), "sn." + s, "foot"),
                ("toe." + s, (sx * lx, -0.13, 0.02), (sx * lx, -0.2, 0.02), "ft." + s, "toe"),
                ("tht." + s, (sx * lx, 0, hipz), (sx * lx, -0.003, hipz - th / 2), "th." + s, "twist"),
                ("snt." + s, (sx * lx, -0.005, hipz - th), (sx * lx, -0.003, hipz - th - sn / 2), "sn." + s, "twist")]
    return out


def _name(style, key, counter):
    nm = NAMES[style]
    if nm is None:
        n = "Bone" if counter[0] == 0 else "Bone.%03d" % counter[0]
        counter[0] += 1
        return n
    base, _, side = key.partition(".")
    if base in nm:
        s = nm["sfx"][0] if side == "L" else nm["sfx"][1]
        return nm[base].replace("{S}", s)
    return {"rigify": "", "mixamo": "mixamorig:", "arp": "", "plain": ""}[style] + key.replace(".", "_" if style ==
                                                                                                 "plain" else ".")


def _rot_drop(p, s, drop, pivot):
    """A-pose: rotate an arm point down by drop deg about the shoulder pivot (Y axis)."""
    if not drop:
        return Vector(p)
    sx = 1 if s == "L" else -1
    R = Matrix.Rotation(sx * drop * DEG, 3, 'Y')
    return Vector(pivot) + R @ (Vector(p) - Vector(pivot))


def build(style):
    st = STYLE[style]
    for coll in (bpy.data.objects, bpy.data.armatures):
        for x in list(coll):
            coll.remove(x)
    sk = _skeleton(st.get("short", False))
    ad = bpy.data.armatures.new(style + "_rig")
    ob = bpy.data.objects.new(style + "_rig", ad)
    bpy.context.scene.collection.objects.link(ob)
    ob.scale = (st["scale"],) * 3
    ob.rotation_euler = (0, 0, st["rotz"] * DEG)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    u = st["units"]
    names, roles, counter = {}, {}, [0]
    pivot = {}
    for key, h, t, par, role in sk:
        if key.startswith("ua."):
            pivot[key[-1]] = h
    arm_keys = ("ua.", "fa.", "hand.", "uat.", "fat.", "f")
    if style == "arp":  # Auto-Rig Pro has a root bone on the floor above the hips
        tr = ad.edit_bones.new("c_traj")
        tr.head, tr.tail = (0, 0, 0), (0, 0.3, 0)
    for key, h, t, par, role in sk:
        n = _name(style, key, counter)
        names[key] = n
        roles[n] = role
        eb = ad.edit_bones.new(n)
        s = key[-1]
        if key.startswith(arm_keys) and s in "LR" and not key.startswith("ft"):
            h, t = _rot_drop(h, s, st["drop"], pivot[s]), _rot_drop(t, s, st["drop"], pivot[s])
        eb.head = Vector(h) * u
        eb.tail = Vector(t) * u
        if par is None and style == "arp":
            eb.parent = ad.edit_bones["c_traj"]
        if par:
            eb.parent = ad.edit_bones[names[par]]
            eb.use_connect = (Vector(eb.parent.tail) - Vector(eb.head)).length < 1e-6 and role not in ("twist",)
        if role in ("elbow", "knee") and st["roll"]:
            d = FWD if role == "elbow" else -FWD
            bd = (eb.tail - eb.head).normalized()
            dd = (d - d.dot(bd) * bd).normalized()
            if st["roll"] == "x":
                eb.align_roll(dd)           # local Z -> bend dir, local X = hinge
            else:
                eb.align_roll(bd.cross(dd))  # local Z = hinge
    bpy.ops.object.mode_set(mode='POSE')
    for pb in ob.pose.bones:
        pb.rotation_mode = st["mode"]
    info = {"arm": ob, "style": style, "names": names, "roles": roles, "hinge_axis": {}}
    # hinge axis (bone local) and rig limits
    for key, n in names.items():
        role = roles[n]
        b = ad.bones[n]
        pb = ob.pose.bones[n]
        if role in ("elbow", "knee"):
            d = FWD if role == "elbow" else -FWD
            bd = (b.tail_local - b.head_local).normalized()
            hw = bd.cross(d).normalized()
            hl = (b.matrix_local.to_3x3().transposed() @ hw).normalized()
            info["hinge_axis"][n] = tuple(hl)
        box = None
        if st["limits"] and role in BOX:
            box = [(a * DEG, b_ * DEG) for a, b_ in BOX[role]]
        elif st["limits"] and role in ("elbow", "knee"):
            hl = Vector(info["hinge_axis"][n])
            i = max(range(3), key=lambda k: abs(hl[k]))
            assert abs(hl[i]) > 0.999, (n, tuple(hl))
            box = [(0.0, 0.0)] * 3
            box[i] = (HINGE[0] * DEG, HINGE[1] * DEG) if hl[i] > 0 else (-HINGE[1] * DEG, -HINGE[0] * DEG)
        if box is None:
            continue
        if st["limits"] == "ik":
            for k, a in enumerate("xyz"):
                lo, hi = box[k]
                if lo == hi == 0.0:
                    setattr(pb, "lock_ik_" + a, True)
                else:
                    setattr(pb, "use_ik_limit_" + a, True)
                    setattr(pb, "ik_min_" + a, lo)
                    setattr(pb, "ik_max_" + a, hi)
        else:
            c = pb.constraints.new('LIMIT_ROTATION')
            c.owner_space = 'LOCAL'
            for k, a in enumerate("xyz"):
                setattr(c, "use_limit_" + a, True)
                setattr(c, "min_" + a, box[k][0])
                setattr(c, "max_" + a, box[k][1])
        info.setdefault("box", {})[n] = box
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    return info


def key_of(info, key):
    return info["names"][key]
