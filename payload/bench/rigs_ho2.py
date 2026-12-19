# SPDX-License-Identifier: GPL-3.0-or-later
# Held-out set 2 rigs for Easy Full Body IK (HELDOUT2-PLAN.md): real CC0 rigs, posed from CMU mocap subjects 15, 86,
# 135, 143 (cmu_ho2_poses.json). Never used for tuning. Rows fixed 19 Dec 2026 before any held-out-2 result
# (copy of heldout1/rigs_ho.py; only ROWS, name maps, pose file and optional bones changed):
#   kaykit_adv: KayKit Adventurers 2.0 FREE, Knight.glb (CC0); no neck and no clavicle bones; hand = wrist.l/r
#   kenney_ac1: Kenney Animated Characters (Protagonists) 1.2, character-medium.glb (CC0)
#   mpfb_cmu: MPFB 2.0.18 human (CC0 assets) with the cmu_mb skeleton (CMU/MotionBuilder names)
#   (q_uacp dropped at freeze: Quaternius' Google Drive folder refused the download; see FROZEN.md)
# No rig carries joint limits, so the scorer uses SPEC's no-limit rule (rotation > 150 deg from rest, elbow/knee
# bent backwards > 5 deg).
import importlib, json, math, os
import bpy
from mathutils import Matrix, Vector
import heldout_rigs as hr

HERE = os.path.dirname(os.path.abspath(__file__))
DEG = math.pi / 180
UE = dict(hips="pelvis", sp1="spine_01", sp2="spine_02", chest="spine_03", neck="neck_01", head="Head",
          sh="clavicle_{S}", ua="upperarm_{S}", fa="lowerarm_{S}", hand="hand_{S}", th="thigh_{S}", sn="calf_{S}",
          ft="foot_{S}", sfx=("l", "r"))
RIGIFY = dict(hips="spine", sp1="spine.001", sp2="spine.002", chest="spine.003", neck="spine.004", head=None,
              sh="shoulder.{S}", ua="upper_arm.{S}", fa="forearm.{S}", hand="hand.{S}", th="thigh.{S}",
              sn="shin.{S}", ft="foot.{S}", sfx=("L", "R"))
KAYKIT = dict(hips="hips", sp1="spine", sp2=None, chest="chest", neck=None, head="head", sh=None,
              ua="upperarm.{S}", fa="lowerarm.{S}", hand="wrist.{S}", th="upperleg.{S}", sn="lowerleg.{S}",
              ft="foot.{S}", sfx=("l", "r"))
MB = dict(hips="Hips", sp1="Spine", sp2="Chest", chest="UpperChest", neck="Neck", head="Head", sh="{S}Shoulder",
          ua="{S}Arm", fa="{S}ForeArm", hand="{S}Hand", th="{S}UpLeg", sn="{S}Leg", ft="{S}Foot", sfx=("Left", "Right"))
CMUMB = dict(MB, sp1="LowerBack", sp2="Spine", chest="Spine1")
ROWS = {"kaykit_adv": ("gltf", "kaykit/Knight.glb", KAYKIT),
        "kenney_ac1": ("gltf", "kenney/character-medium.glb", MB),
        "mpfb_cmu": ("mpfb", ("cmu_mb", {"gender": 1.0}), CMUMB)}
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
        _poses = json.load(open(os.path.join(HERE, "cmu_ho2_poses.json")))["clips"]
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
        if key not in n:  # optional bone the rig does not have (kaykit: no neck, no clavicle, one spine bone)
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
