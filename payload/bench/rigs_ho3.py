# SPDX-License-Identifier: GPL-3.0-or-later
# Held-out set 3 rigs for Easy Full Body IK: MPFB 2.0.18 humans (CC0 assets) with the `default` /
# `default_no_toes` skeletons (split twist bones: upperarm01/02, lowerarm01/02, upperleg01/02, lowerleg01/02; 5 spine
# and 3 neck bones), new body settings, posed from CMU mocap subjects 07, 49, 74, 111 (cmu_ho3_poses.json). Never used
# in full-body-ik tuning or held-out 1/2. Rows fixed 19 Dec 2026 before any held-out-3 result (copy of
# heldout2/rigs_ho2.py; only ROWS, name maps and the pose file changed):
#   mpfb_def_f: default skeleton, gender 0.0, height 0.3, weight 0.3
#   mpfb_dnt_m: default_no_toes skeleton, gender 1.0, muscle 1.0, weight 0.9, height 1.0
#   mpfb_def_teen: default skeleton, gender 0.5, age 0.25, proportions 0.0
# Unmapped twist bones (upperarm02, lowerarm02, upperleg02, lowerleg02, shoulder01, spine04/02, neck02/03) stay at
# rest in S and T. Dropped at freeze (see FROZEN.md): KayKit Barbarian (same skeleton as held-out 2 Knight), Kenney
# Survivors (same characterMedium skeleton), Kenney Mini/Blocky (7 bones or no skin), Quaternius itch packs (download
# refused).
# No rig carries joint limits, so the scorer uses SPEC's no-limit rule (rotation > 150 deg from rest, elbow/knee
# bent backwards > 5 deg).
import importlib, json, math, os
import bpy
from mathutils import Matrix, Vector
import heldout_rigs as hr

HERE = os.path.dirname(os.path.abspath(__file__))
DEG = math.pi / 180
MPFBDEF = dict(hips="root", sp1="spine05", sp2="spine03", chest="spine01", neck="neck01", head="head",
               sh="clavicle.{S}", ua="upperarm01.{S}", fa="lowerarm01.{S}", hand="wrist.{S}", th="upperleg01.{S}",
               sn="lowerleg01.{S}", ft="foot.{S}", sfx=("L", "R"))
ROWS = {"mpfb_def_f": ("mpfb", ("default", {"gender": 0.0, "height": 0.3, "weight": 0.3}), MPFBDEF),
        "mpfb_dnt_m": ("mpfb", ("default_no_toes", {"gender": 1.0, "muscle": 1.0, "weight": 0.9, "height": 1.0}),
                       MPFBDEF),
        "mpfb_def_teen": ("mpfb", ("default", {"gender": 0.5, "age": 0.25, "proportions": 0.0}), MPFBDEF)}
RIGS = list(ROWS)
STYLE = {}
ROLE = dict(hips="hips", sp1="spine", sp2="spine", chest="spine", neck="neck", head="neck", sh="shoulder",
            ua="upper_arm", fa="elbow", hand="hand", th="thigh", sn="knee", ft="foot")
# rig key -> CMU segment (direction = end - start); fa/sn are hinges (flex angle humerus->radius, femur->tibia)
CMU = {"sp1": "lowerback", "sp2": "upperback", "chest": "thorax", "neck": ("lowerneck", "upperneck"), "head": "head",
       "sh": "{s}clavicle", "ua": "{s}humerus", "hand": "{s}hand", "th": "{s}femur", "ft": "{s}foot"}
HINGE = {"fa": ("ua", "{s}humerus", "{s}radius"), "sn": ("th", "{s}femur", "{s}tibia")}
ORDER = ["sp1", "sp2", "chest", "neck", "head"] + [k + "." + s for s in "LR" for k in ("sh", "ua", "fa", "hand")] + \
        [k + "." + s for s in "LR" for k in ("th", "sn", "ft")]
_poses = None


def poses():
    global _poses
    if _poses is None:
        _poses = json.load(open(os.path.join(HERE, "cmu_ho3_poses.json")))["clips"]
    return _poses


def _clear():
    for coll in (bpy.data.objects, bpy.data.armatures, bpy.data.meshes):
        for x in list(coll):
            coll.remove(x)


def _load_mpfb_plain(skeleton, macros):
    hr.enable_mpfb()
    hs = importlib.import_module(hr.MPFB_MOD + ".services.humanservice").HumanService
    ts = importlib.import_module(hr.MPFB_MOD + ".services.targetservice").TargetService
    md = ts.get_default_macro_info_dict()
    md.update(macros)
    body = hs.create_human(mask_helpers=False, feet_on_ground=True, macro_detail_dict=md)
    if skeleton.startswith("rigify."):
        hr.enable_rigify()
    return hs.add_builtin_rig(body, skeleton)


def build(rig):
    _clear()
    kind, src, nm = ROWS[rig]
    if kind == "gltf":
        objs = hr.load_gltf(os.path.join(hr.ASSETS, src))
        arms = [o for o in objs if o.type == "ARMATURE"]
        arm = max(arms, key=lambda a: len(a.data.bones))
    else:
        arm = _load_mpfb_plain(*src)
    bpy.context.view_layer.update()
    bones = arm.data.bones
    names = {}
    for k, v in nm.items():
        if k == "sfx" or v is None:
            continue
        if "{S}" in v:
            for side, tag in zip("LR", nm["sfx"]):
                names[k + "." + side] = v.replace("{S}", tag)
        else:
            names[k] = v
    missing = [v for v in names.values() if v not in bones]
    if missing:
        raise RuntimeError("held-out rig %s: bones not found %s" % (rig, missing))
    roles = {names[k]: ROLE[k.split(".")[0]] for k in names}
    mw = arm.matrix_world.to_3x3()
    left = (arm.matrix_world @ bones[names["th.L"]].head_local) - (arm.matrix_world @ bones[names["th.R"]].head_local)
    left.z = 0
    left.normalize()
    fwd = left.cross(Vector((0, 0, 1))).normalized()
    hinge = {}
    for k in ("fa.L", "fa.R", "sn.L", "sn.R"):
        b = bones[names[k]]
        d = fwd if k.startswith("fa") else -fwd
        bd = (mw @ (b.tail_local - b.head_local)).normalized()
        hw = bd.cross(d).normalized()
        hinge[names[k]] = tuple(((mw @ b.matrix_local.to_3x3()).normalized().inverted() @ hw).normalized())
    STYLE[rig] = {"units": 1.0 / max(arm.matrix_world.to_scale()[0], 1e-9)}
    if arm.animation_data:
        arm.animation_data.action = None
    return {"arm": arm, "style": rig, "names": names, "roles": roles, "hinge_axis": hinge, "left": tuple(left),
            "keys": dict(names)}


def _seg(p, s):
    if isinstance(s, tuple):
        a, b = Vector(p["start"][s[0]]), Vector(p["end"][s[1]])
    else:
        a, b = Vector(p["start"][s]), Vector(p["end"][s])
    return (b - a).normalized()


def retarget(info, clip, frame):
    """{bone: (R local 3x3, loc)} that points every mapped bone along the CMU segment (yaw aligned to the rig),
    elbows/knees as hinge flex about the rig's hinge axis (0..150 deg), swings capped at 140 deg from rest."""
    arm = info["arm"]
    p = poses()[clip][frame]
    cl = Vector(p["end"]["lhipjoint"]) - Vector(p["end"]["rhipjoint"])
    cl.z = 0
    yaw = cl.normalized().rotation_difference(Vector(info["left"])).to_matrix()
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    n = info["names"]
    out = {n["hips"]: (Matrix.Identity(3), Vector((0, 0, 0)))}
    mwi = arm.matrix_world.to_3x3().inverted()
    for key in ORDER:
        if key not in n:  # optional bone the rig does not have
            continue
        base, _, side = key.partition(".")
        s = side.lower()
        name = n[key]
        pb = arm.pose.bones[name]
        b = pb.bone
        if base in HINGE:
            _, s1, s2 = HINGE[base]
            u, v = _seg(p, s1.format(s=s)), _seg(p, s2.format(s=s))
            th = min(max(math.acos(max(-1.0, min(1.0, u.dot(v)))), 0.0), 150 * DEG)
            R = Matrix.Rotation(th, 3, Vector(info["hinge_axis"][name]))
        else:
            seg = CMU[base]
            seg = seg if isinstance(seg, tuple) else seg.format(s=s)
            d = (mwi @ (yaw @ _seg(p, seg))).normalized()
            if b.parent:
                M0 = arm.pose.bones[b.parent.name].matrix @ b.parent.matrix_local.inverted() @ b.matrix_local
            else:
                M0 = b.matrix_local
            R0 = M0.to_3x3().normalized()
            y0 = R0.col[1].normalized()
            q = y0.rotation_difference(d)
            if q.angle > 140 * DEG:
                ax, _a = q.to_axis_angle()
                q = Matrix.Rotation(140 * DEG, 3, ax).to_quaternion()
            R = R0.inverted() @ q.to_matrix() @ R0
        out[name] = (R, Vector((0, 0, 0)))
        pb.matrix_basis = R.to_4x4()
        bpy.context.view_layer.update()
    return out
