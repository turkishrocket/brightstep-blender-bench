# SPDX-License-Identifier: GPL-3.0-or-later
# Rig-coverage TUNING rigs for Easy Full Body IK 0.0.7 (19 Dec 2026). Scripted (GPL test code, no meshes), built
# from rigs.py's canonical body and reshaped to the bone layouts buyers' rigs really have:
#   ue5      Unreal 5 Mannequin naming: pelvis, spine_01..05, neck_01/02, twist leaves, root + ik_* helper bones
#   vroid    VRoid / VRM naming J_Bip_*, upper chest, J_Sec hair (one chain at the head tip), bust and skirt chains
#   daz      Daz Genesis 8 naming: hip -> pelvis -> thighs, in-chain ShldrBend/ShldrTwist, ForearmBend/Twist,
#            ThighBend/Twist, chestLower/Upper, a short neckLower
#   mpfbsim  MPFB `default` layout: upperarm01/02, lowerarm01/02, upperleg01/02, lowerleg01/02 in chain,
#            clavicle + shoulder01, pelvis.L/R, spine05..01, three short neck bones
#   noclav   KayKit-like glTF game rig: no clavicles, wrist + hand without fingers, lowercase .l/.r
# Only the bones the bench samples (hips, sp1, sp2, chest, neck, head, sh, ua, fa, hand, th, sn, ft) move in S/T;
# split pieces, helpers and secondary chains stay at rest (role "twist", skipped by the scorer). No rig limits
# (SPEC no-limit rule). Same API as rigs.py for bench_ik.py (bench_cov.py swaps the import).
import math
import bpy
from mathutils import Matrix, Vector
import rigs as base

DEG = math.pi / 180
FWD = base.FWD
BOX, HINGE, SAMPLE, SAMPLE_HINGE = base.BOX, base.HINGE, base.SAMPLE, base.SAMPLE_HINGE
STYLE = {
    "ue5": dict(drop=45, units=1.0, scale=1.0, rotz=0, mode="QUATERNION", limits=None, roll="z"),
    "vroid": dict(drop=0, units=1.0, scale=1.0, rotz=0, mode="QUATERNION", limits=None, roll=None),
    "daz": dict(drop=45, units=1.0, scale=1.0, rotz=0, mode="YZX", limits=None, roll="z"),
    "mpfbsim": dict(drop=45, units=1.0, scale=1.0, rotz=0, mode="QUATERNION", limits=None, roll="x"),
    "noclav": dict(drop=0, units=1.0, scale=1.0, rotz=0, mode="QUATERNION", limits=None, roll=None),
}
RIGS = list(STYLE)
NAMES = {k: None for k in STYLE}
ARMK = ("ua.", "fa.", "hand.", "uat.", "fat.", "f")
FINGERS = {
    "ue5": ("index_0{k}_{s}", "middle_0{k}_{s}", "ring_0{k}_{s}", "pinky_0{k}_{s}", "thumb_0{k}_{s}"),
    "vroid": ("J_Bip_{S}_Index{k}", "J_Bip_{S}_Middle{k}", "J_Bip_{S}_Ring{k}", "J_Bip_{S}_Little{k}",
              "J_Bip_{S}_Thumb{k}"),
    "daz": ("{s}Index{k}", "{s}Mid{k}", "{s}Ring{k}", "{s}Pinky{k}", "{s}Thumb{k}"),
    "mpfbsim": ("finger2-{k}.{S}", "finger3-{k}.{S}", "finger4-{k}.{S}", "finger5-{k}.{S}", "finger1-{k}.{S}"),
}
MAP = {
    "ue5": dict(hips="pelvis", sp1="spine_01", sp1b="spine_02", sp2="spine_03", sp2b="spine_04", chest="spine_05",
                neck="neck_01", neckb="neck_02", head="head", jaw="FACIAL_C_Jaw", eye="FACIAL_{S}_Eye",
                sh="clavicle_{s}", ua="upperarm_{s}", fa="lowerarm_{s}", hand="hand_{s}", uat="upperarm_twist_01_{s}",
                fat="lowerarm_twist_01_{s}", th="thigh_{s}", sn="calf_{s}", ft="foot_{s}", toe="ball_{s}",
                tht="thigh_twist_01_{s}", snt="calf_twist_01_{s}"),
    "vroid": dict(hips="J_Bip_C_Hips", sp1="J_Bip_C_Spine", sp2="J_Bip_C_Chest", chest="J_Bip_C_UpperChest",
                  neck="J_Bip_C_Neck", head="J_Bip_C_Head", jaw="J_Adj_C_FaceJaw", eye="J_Adj_{S}_FaceEye",
                  sh="J_Bip_{S}_Shoulder", ua="J_Bip_{S}_UpperArm", fa="J_Bip_{S}_LowerArm", hand="J_Bip_{S}_Hand",
                  th="J_Bip_{S}_UpperLeg", sn="J_Bip_{S}_LowerLeg", ft="J_Bip_{S}_Foot", toe="J_Bip_{S}_ToeBase"),
    "daz": dict(hips="hip", sp1="abdomenLower", sp2="abdomenUpper", chest="chestLower", chestb="chestUpper",
                neck="neckLower", neckb="neckUpper", head="head", jaw="lowerJaw", eye="{s}Eye", sh="{s}Collar",
                ua="{s}ShldrBend", uab="{s}ShldrTwist", fa="{s}ForearmBend", fab="{s}ForearmTwist", hand="{s}Hand",
                th="{s}ThighBend", thb="{s}ThighTwist", sn="{s}Shin", ft="{s}Foot", toe="{s}Toe"),
    "mpfbsim": dict(hips="root", sp1="spine05", sp1b="spine04", sp2="spine03", sp2b="spine02", chest="spine01",
                    neck="neck01", neckb="neck02", neckc="neck03", head="head", jaw="jaw", eye="eye.{S}",
                    sh="clavicle.{S}", shb="shoulder01.{S}", ua="upperarm01.{S}", uab="upperarm02.{S}",
                    fa="lowerarm01.{S}", fab="lowerarm02.{S}", hand="wrist.{S}", th="upperleg01.{S}",
                    thb="upperleg02.{S}", sn="lowerleg01.{S}", snb="lowerleg02.{S}", ft="foot.{S}", toe="toe1-1.{S}"),
    "noclav": dict(hips="hips", sp1="spine", sp2="spine1", chest="chest", neck="neck", head="head", jaw="jaw",
                   eye="eye.{s}", ua="upperarm.{s}", fa="lowerarm.{s}", hand="wrist.{s}", th="upperleg.{s}",
                   sn="lowerleg.{s}", ft="foot.{s}", toe="toes.{s}"),
}


class _E:
    __slots__ = ("key", "h", "t", "par", "role", "name")

    def __init__(self, key, h, t, par, role, name=None):
        self.key, self.h, self.t, self.par, self.role, self.name = key, Vector(h), Vector(t), par, role, name


def _split(E, key, fracs, newkeys):
    """Split bone `key` into consecutive in-chain pieces; children at its tail move to the last piece."""
    e = E[key]
    h, t = e.h.copy(), e.t.copy()
    keys = [key] + newkeys
    acc, pts = 0.0, [h]
    for f in fracs:
        acc += f
        pts.append(h + (t - h) * acc)
    order = list(E)
    i = order.index(key)
    for c in E.values():
        if c.par == key and (c.h - t).length < 1e-6:
            c.par = keys[-1]
    e.t = pts[1]
    new = []
    for k, nk in enumerate(newkeys, start=1):
        new.append(_E(nk, pts[k], pts[k + 1], keys[k - 1], "twist"))
    items = list(E.items())
    E.clear()
    for j, (k, v) in enumerate(items):
        E[k] = v
        if j == i:
            for n in new:
                E[n.key] = n


def _drop(E, keys):
    for k in keys:
        if k not in E:
            continue
        par = E[k].par
        for c in E.values():
            if c.par == k:
                c.par = par
        del E[k]


def _skeleton(style):
    st = STYLE[style]
    E = {}
    pivot = {}
    for key, h, t, par, role in base._skeleton(False):
        E[key] = _E(key, h, t, par, role)
        if key.startswith("ua."):
            pivot[key[-1]] = h
    for e in E.values():  # A-pose before any reshaping
        s = e.key[-1]
        if e.key.startswith(ARMK) and s in "LR" and not e.key.startswith("ft"):
            e.h, e.t = base._rot_drop(e.h, s, st["drop"], pivot[s]), base._rot_drop(e.t, s, st["drop"], pivot[s])
    sides = ("L", "R")
    twl = [k + "." + s for k in ("uat", "fat", "tht", "snt") for s in sides]
    hipz = E["hips"].h.z
    if style == "ue5":
        _split(E, "sp1", (0.5, 0.5), ["sp1b"])
        _split(E, "sp2", (0.5, 0.5), ["sp2b"])
        _split(E, "neck", (0.5, 0.5), ["neckb"])
        E["root"] = _E("root", (0, 0, 0), (0, 0.25, 0), None, "twist", "root")
        E["hips"].par = "root"
        E["ikfr"] = _E("ikfr", (0, 0, 0), (0, 0, 0.1), "root", "twist", "ik_foot_root")
        E["ikhr"] = _E("ikhr", (0, 0, 0), (0, 0, 0.1), "root", "twist", "ik_hand_root")
        hr = E["hand.R"].h
        E["ikhg"] = _E("ikhg", hr, hr + Vector((0, 0, 0.1)), "ikhr", "twist", "ik_hand_gun")
        for s in sides:
            fh, hh = E["ft." + s].h, E["hand." + s].h
            E["ikf." + s] = _E("ikf." + s, fh, fh + Vector((0, 0.1, 0)), "ikfr", "twist", "ik_foot_" + s.lower())
            E["ikh." + s] = _E("ikh." + s, hh, hh + Vector((0, 0.1, 0)), "ikhg", "twist", "ik_hand_" + s.lower())
    elif style == "vroid":
        _drop(E, twl)
        E["root"] = _E("root", (0, 0, 0), (0, 0, 0.1), None, "twist", "Root")
        E["hips"].par = "root"
        top = E["head"].t
        hm = (E["head"].h + E["head"].t) / 2
        hair = [("Hair1", top, Vector((0, 0.05, -0.07))), ("Hair2", hm + Vector((0, 0.09, 0)), Vector((0, 0.02, -0.08))),
                ("Hair3", hm + Vector((0.08, 0.02, 0.03)), Vector((0.01, 0, -0.09)))]
        for nm, p0, d in hair:
            par = "head"
            for k in range(3):
                key = "%s_%d" % (nm, k)
                E[key] = _E(key, p0 + d * k, p0 + d * (k + 1), par, "twist", "J_Sec_%s_0%d" % (nm, k + 1))
                par = key
        cz = E["chest"].h.z
        for s, sx in (("L", 1), ("R", -1)):
            b0 = Vector((sx * 0.08, -0.08, cz))
            E["bust1." + s] = _E("bust1." + s, b0, b0 + Vector((0, -0.04, 0)), "chest", "twist", "J_Sec_%s_Bust1" % s)
            E["bust2." + s] = _E("bust2." + s, b0 + Vector((0, -0.04, 0)), b0 + Vector((0, -0.07, 0)), "bust1." + s,
                                 "twist", "J_Sec_%s_Bust2" % s)
        for nm, x, y in (("L_SkirtFront", 0.08, -0.1), ("R_SkirtFront", -0.08, -0.1), ("L_SkirtBack", 0.08, 0.1),
                         ("R_SkirtBack", -0.08, 0.1)):
            p0 = Vector((x, y, hipz - 0.05))
            d = Vector((x * 0.3, y * 0.3, -0.14))
            E[nm + "0"] = _E(nm + "0", p0, p0 + d, "hips", "twist", "J_Sec_%s0_01" % nm)
            E[nm + "1"] = _E(nm + "1", p0 + d, p0 + 2 * d, nm + "0", "twist", "J_Sec_%s0_02" % nm)
    elif style == "daz":
        _drop(E, twl)
        for s in sides:
            _split(E, "ua." + s, (0.5, 0.5), ["uab." + s])
            _split(E, "fa." + s, (0.5, 0.5), ["fab." + s])
            _split(E, "th." + s, (0.5, 0.5), ["thb." + s])
        _split(E, "chest", (0.5, 0.5), ["chestb"])
        for s in sides:
            E["sh." + s].par = "chestb"  # lCollar hangs off chestUpper
        _split(E, "neck", (0.45, 0.55), ["neckb"])
        E["pelvis"] = _E("pelvis", (0, 0, hipz), (0, 0, hipz - 0.12), "hips", "twist", "pelvis")
        for s in sides:
            E["th." + s].par = "pelvis"
    elif style == "mpfbsim":
        _drop(E, twl)
        for s in sides:
            _split(E, "sh." + s, (0.8, 0.2), ["shb." + s])
            for k in ("ua", "fa", "th", "sn"):
                _split(E, k + "." + s, (0.5, 0.5), [k + "b." + s])
        _split(E, "sp1", (0.5, 0.5), ["sp1b"])
        _split(E, "sp2", (0.5, 0.5), ["sp2b"])
        _split(E, "neck", (1 / 3, 1 / 3, 1 / 3), ["neckb", "neckc"])
        for s in sides:
            th = E["th." + s].h
            E["pelvis." + s] = _E("pelvis." + s, (0, 0, hipz), th, "hips", "twist", "pelvis." + s)
            E["th." + s].par = "pelvis." + s
    elif style == "noclav":
        _drop(E, twl + ["sh." + s for s in sides] + [k for k in list(E) if k.startswith("f") and k[1].isdigit()])
        for s in sides:
            w = E["hand." + s]
            d = (w.t - w.h).normalized()
            w.t = w.h + d * 0.074
            E["hb." + s] = _E("hb." + s, w.t, w.t + d * 0.11, "hand." + s, "twist", "hand." + s.lower())
            E["hs." + s] = _E("hs." + s, w.t + d * 0.11, w.t + d * 0.12, "hb." + s, "twist", "handslot." + s.lower())
    # names
    nm = MAP[style]
    for e in E.values():
        if e.name:
            continue
        b, _, s = e.key.partition(".")
        if b.startswith("f") and b[1:2].isdigit():
            f, k = int(b[1]), int(b[3])
            e.name = FINGERS[style][f].format(k=k + 1, s=s.lower(), S=s)
            continue
        pat = nm.get("eye" if b == "eye" else b)
        if pat is None:
            raise KeyError((style, e.key))
        e.name = pat.format(s=s.lower(), S=s) if s else pat
    return E


def build(style):
    st = STYLE[style]
    for coll in (bpy.data.objects, bpy.data.armatures):
        for x in list(coll):
            coll.remove(x)
    E = _skeleton(style)
    ad = bpy.data.armatures.new(style + "_rig")
    ob = bpy.data.objects.new(style + "_rig", ad)
    bpy.context.scene.collection.objects.link(ob)
    ob.scale = (st["scale"],) * 3
    ob.rotation_euler = (0, 0, st["rotz"] * DEG)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    u = st["units"]
    names, roles = {}, {}
    for e in E.values():
        names[e.key] = e.name
        roles[e.name] = e.role
        eb = ad.edit_bones.new(e.name)
        eb.head, eb.tail = e.h * u, e.t * u
    for e in E.values():
        if e.par:
            eb = ad.edit_bones[e.name]
            eb.parent = ad.edit_bones[E[e.par].name]
            eb.use_connect = (Vector(eb.parent.tail) - Vector(eb.head)).length < 1e-6
        if e.role in ("elbow", "knee") and st["roll"]:
            eb = ad.edit_bones[e.name]
            d = FWD if e.role == "elbow" else -FWD
            bd = (eb.tail - eb.head).normalized()
            dd = (d - d.dot(bd) * bd).normalized()
            if st["roll"] == "x":
                eb.align_roll(dd)
            else:
                eb.align_roll(bd.cross(dd))
    bpy.ops.object.mode_set(mode='POSE')
    for pb in ob.pose.bones:
        pb.rotation_mode = st["mode"]
    info = {"arm": ob, "style": style, "names": names, "roles": roles, "hinge_axis": {}}
    for key, n in names.items():
        if roles[n] in ("elbow", "knee"):
            b = ad.bones[n]
            d = FWD if roles[n] == "elbow" else -FWD
            bd = (b.tail_local - b.head_local).normalized()
            hw = bd.cross(d).normalized()
            info["hinge_axis"][n] = tuple((b.matrix_local.to_3x3().transposed() @ hw).normalized())
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    return info


def key_of(info, key):
    return info["names"][key]
