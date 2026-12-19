# SPDX-License-Identifier: GPL-3.0-or-later
# Held-out rigs for the Easy Finger Grip benchmark (real CC0 / CC BY characters; list and licences in MESHES.md).
# build(row_id) returns the same info dict shape as rigs.build (arm, skin, hand, chains, fingers, H, T, mirror, axes,
# rx, lx; plus ctrl / rigify_module / bbone on rigs whose deform bones follow controls). Never used for tuning.
# Row id = <rig>_<side>, side L or R ("both hands where the rig has two"). Assets: <this dir>/assets/<rig>/.
# Hand bone (SPEC rule, no hand picking): a bone whose name has the WORD "hand" and the side tag, deform bones first,
# then armature order (pre-scoring bug fix 18 Dec, 0.0.5: a substring match picked MCH-ear_handle.L.001 on the MPFB
# Rigify rig); if no bone has the word (MPFB default skeleton: wrist.L), the nearest common parent of the finger chains.
# Fingers: by name (thumb / index / middle / ring / pinky|little, or MakeHuman fingerN with 1 = thumb), deform bones
# with skin weight, the 3 most distal per finger (a metacarpal before them is skipped), proximal first.
# Canonical hand frame (rigs.py): fingers +Y, back of hand +Z, thumb on -X (a right hand); a left hand is mirrored.
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
KEY = {"thumb": r"thumb", "index": r"index|pointer", "middle": r"middle", "ring": r"ring",
       "pinky": r"pinky|pinkie|little|small"}
SKIP = re.compile(r"leaf|_end|\.end|end$|nub|tip|meta|palm|carpal", re.I)

# rig -> (kind, source, options)
RIGS = {
    "q_ubc_m": ("gltf", "q_ubc/Superhero_Male_FullBody.gltf", {}),
    "q_ubc_f": ("gltf", "q_ubc/Superhero_Female_FullBody.gltf", {}),
    "bs_rain": ("blend", "bs_rain/rain_v3.2.blend", {}),
    "mpfb_default_m": ("mpfb", "default", {"gender": 1.0}),
    "mpfb_default_f": ("mpfb", "default", {"gender": 0.0}),
    "mpfb_game_m": ("mpfb", "game_engine", {"gender": 1.0}),
    "mpfb_rigify_f": ("mpfb", "rigify.human", {"gender": 0.0}),
}
ROWS = {r + "_" + s: (r, s) for r in RIGS for s in ("L", "R")}
MPFB_ZIP = "add-on-mpfb-v2.0.18.zip"
MPFB_MOD = "bl_ext.user_default.mpfb"
# The MPFB zip (46 MB) is over the GitHub blob limit, so CI fetches it from its official URL; the sha256 below is
# checked before any MPFB code is installed, on every load (a mismatch raises: no row runs on an unverified zip).
MPFB_URL = ("https://extensions.blender.org/download/sha256:"
            "c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip")
MPFB_SHA256 = "c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad"


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_mpfb():
    """Return the path of the MPFB zip, downloading it (bench/CI only, never the add-on) if missing. Raises
    RuntimeError on a sha256 mismatch and deletes the bad file."""
    zp = os.path.join(ASSETS, "mpfb", MPFB_ZIP)
    if not os.path.exists(zp):
        import urllib.request
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        tmp = zp + ".part"
        req = urllib.request.Request(MPFB_URL, headers={"User-Agent": "blender-bench-ci"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                blk = r.read(1 << 20)
                if not blk:
                    break
                f.write(blk)
        os.replace(tmp, zp)
    got = _sha256(zp)
    if got != MPFB_SHA256:
        os.remove(zp)
        raise RuntimeError("MPFB zip sha256 mismatch: got %s want %s (file deleted)" % (got, MPFB_SHA256))
    return zp


def side_ok(name, side):
    if re.search(r"left" if side == "L" else r"right", name, re.I):
        return True
    return side.lower() in re.split(r"[._\-\s:]+", name.lower())


# ---------------------------------------------------------------- loading


def _new_objects(before):
    import bpy
    return [o for o in bpy.data.objects if o not in before]


def load_gltf(path):
    import bpy
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return _new_objects(before)


def load_blend(path):
    """Append every armature and mesh object (no scripts are run: --factory-startup keeps auto-exec off)."""
    import bpy
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = list(src.objects)
    objs = [o for o in dst.objects if o is not None and o.type in ("ARMATURE", "MESH")]
    for o in objs:
        bpy.context.scene.collection.objects.link(o)
    return objs


def enable_mpfb():
    import bpy
    import addon_utils
    if MPFB_MOD not in bpy.context.preferences.addons:
        zp = fetch_mpfb()
        bpy.ops.extensions.package_install_files(filepath=zp, repo="user_default", enable_on_install=True)
    addon_utils.enable(MPFB_MOD, default_set=True)
    import importlib
    return importlib.import_module(MPFB_MOD)


def enable_rigify():
    import addon_utils
    for mod in ("rigify", "bl_ext.blender_org.rigify", "bl_ext.system.rigify"):
        try:
            addon_utils.enable(mod, default_set=True, handle_error=None)
            import bpy
            if hasattr(bpy.ops.pose, "rigify_generate"):
                return mod
        except Exception:
            continue
    raise RuntimeError("Rigify not available in this Blender")


def load_mpfb(skeleton, macros):
    """MPFB human (CC0 base mesh, targets, rigs, weights; GPL add-on code), helper geometry removed so the
    evaluated skin has the same vertices as the mesh data."""
    import bpy
    import bmesh
    import importlib
    enable_mpfb()
    hs = importlib.import_module(MPFB_MOD + ".services.humanservice").HumanService
    ts = importlib.import_module(MPFB_MOD + ".services.targetservice").TargetService
    md = ts.get_default_macro_info_dict()
    md.update(macros)
    before = set(bpy.data.objects)
    body = hs.create_human(mask_helpers=False, feet_on_ground=True, macro_detail_dict=md)
    if skeleton.startswith("rigify."):
        enable_rigify()
    arm = hs.add_builtin_rig(body, skeleton)
    if skeleton.startswith("rigify."):
        rs = importlib.import_module(MPFB_MOD + ".services.rigservice").RigService
        gen = rs.generate_rigify_rig(arm, meta_rig_action="hide")
        arm.hide_set(True)
        arm = gen
    # drop helper geometry (verts outside the "body" group); bmesh keeps shape keys and weights
    me = body.data
    gi = body.vertex_groups["body"].index
    keep = {v.index for v in me.vertices if any(g.group == gi and g.weight > 0 for g in v.groups)}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep], context='VERTS')
    bm.to_mesh(me)
    bm.free()
    me.update()
    return [o for o in _new_objects(before) if o.type in ("ARMATURE", "MESH")] + [arm, body]


# ---------------------------------------------------------------- analysis


def _depth(b):
    d = 0
    while b.parent:
        b, d = b.parent, d + 1
    return d


def _desc(b):
    out = []
    st = list(b.children)
    while st:
        c = st.pop()
        out.append(c)
        st.extend(c.children)
    return out


def _finger_of(name):
    n = name.lower()
    for f in FINGERS:
        if re.search(KEY[f], n):
            return f
    m = re.search(r"finger[_\-\s]?(\d)", n)
    if m and 1 <= int(m.group(1)) <= 5:
        return FINGERS[int(m.group(1)) - 1]
    return None


def weighted_groups(me_obj, bones=None):
    """Names of vertex groups that are the largest weight of at least one vertex. With `bones`, only groups named
    after those bones compete (MPFB meshes carry non-bone groups "Left" / "Mid" / "Right" at weight 1.0 on every
    vertex, which otherwise hide every bone: 18 Dec CI efg-mpfbdbg)."""
    gname = {g.index: g.name for g in me_obj.vertex_groups}
    keep = None if bones is None else {i for i, n in gname.items() if n in bones}
    top = set()
    for v in me_obj.data.vertices:
        gs = v.groups if keep is None else [g for g in v.groups if g.group in keep]
        best = max(gs, key=lambda g: g.weight, default=None)
        if best is not None and best.weight > 0:
            top.add(gname.get(best.group))
    return top


def chains_under(arm, hand_bone, side, weighted):
    """Finger chains below `hand_bone`: deform bones with skin weight, named per finger, 3 most distal."""
    groups = {}
    for b in _desc(hand_bone):
        if not b.use_deform or b.name not in weighted or not side_ok(b.name, side):
            continue
        if SKIP.search(b.name.split("-", 1)[-1] if b.name.startswith(("DEF-", "DEF_")) else b.name):
            continue
        f = _finger_of(b.name)
        if f:
            groups.setdefault(f, []).append(b)
    out = {}
    for f, bs in groups.items():
        bs.sort(key=_depth)
        if len(bs) >= 3:
            out[f] = [b.name for b in bs[-3:]]
    return out


_SPLIT = re.compile(r"[._\-:\s]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")
_HAND_WORDS = {"hand", "lefthand", "righthand", "lhand", "rhand", "handl", "handr"}


def name_tokens(name):
    """Words of a bone name (same split as the add-on 0.0.5): . _ - : spaces, case and letter/digit changes."""
    out = []
    for part in _SPLIT.split(name):
        out += [t.lower() for t in _CAMEL.split(part) if t]
    return out


def is_hand_name(name):
    return bool(_HAND_WORDS & set(name_tokens(name)))


def pick_hand(arm, side):
    """First bone whose name has the word hand and the side tag; deform bones first, then armature order."""
    c = [b for b in arm.data.bones if is_hand_name(b.name) and side_ok(b.name, side)]
    c.sort(key=lambda b: 0 if b.use_deform else 1)  # stable: armature order inside each group
    return c[0].name if c else None


def resolve(arm, skin_names_weighted, side):
    """(picked hand per the SPEC rule or None, bone whose descendants hold the finger chains, chains)."""
    picked = pick_hand(arm, side)
    cands = []
    if picked:
        cands.append(arm.data.bones[picked])
    cands += [b for b in arm.data.bones if is_hand_name(b.name) and side_ok(b.name, side) and b.name != picked]
    best = (None, {})
    for b in cands:
        ch = chains_under(arm, b, side, skin_names_weighted)
        if len(ch) > len(best[1]) or (len(ch) == len(best[1]) and ch and b.use_deform and not best[0].use_deform):
            best = (b, ch)
    if len(best[1]) < 4:  # no "hand" bone holds the fingers: nearest common parent of named finger chains
        roots = [b for b in arm.data.bones if b.parent is None]
        for r in roots:
            ch = chains_under(arm, r, side, skin_names_weighted)
            if len(ch) >= 4:
                firsts = [arm.data.bones[c[0]] for c in ch.values()]
                anc = firsts[0].parent
                while anc and not all(anc in _ancestors(x) for x in firsts):
                    anc = anc.parent
                best = (anc, ch)
                break
    return picked, best[0], best[1]


def _ancestors(b):
    out = set()
    while b.parent:
        b = b.parent
        out.add(b)
    return out


def control_of(arm, bone_name):
    """The bone a user poses for this deform bone: Rigify / CloudRig DEF-x -> x / FK-x, else the bone itself."""
    pb = arm.pose.bones[bone_name]
    if not any(c.type in ("COPY_TRANSFORMS", "COPY_ROTATION", "ARMATURE", "CHILD_OF") for c in pb.constraints):
        return bone_name
    base = re.sub(r"^DEF[-_]", "", bone_name)
    for c in (base, "FK-" + base, "FK_" + base, "CTR-" + base, "CTR-FK-" + base):
        if c != bone_name and c in arm.pose.bones and not arm.pose.bones[c].constraints:
            return c
    for c in (base, "FK-" + base):
        if c != bone_name and c in arm.pose.bones:
            return c
    return bone_name


def build(row_id):
    import bpy
    from mathutils import Vector
    rig, side = ROWS[row_id]
    kind, src, opt = RIGS[rig]
    if kind == "gltf":
        objs = load_gltf(os.path.join(ASSETS, src))
    elif kind == "blend":
        objs = load_blend(os.path.join(ASSETS, src))
    else:
        objs = load_mpfb(src, opt)
    arms = [o for o in objs if o.type == "ARMATURE"]
    meshes = [o for o in objs if o.type == "MESH"]
    bpy.context.view_layer.update()
    # the armature whose bones deform the most mesh vertices; the hand-bearing mesh of it
    best = None
    for a in dict.fromkeys(arms):
        for m in meshes:
            if not any(md.type == "ARMATURE" and md.object == a for md in m.modifiers):
                continue
            w = weighted_groups(m, set(a.data.bones.keys()))
            picked, hb, ch = resolve(a, w, side)
            score = (len(ch), sum(1 for v in m.data.vertices))
            if ch and (best is None or score > best[0]):
                best = (score, a, m, picked, hb, ch)
    if best is None:
        raise RuntimeError("%s: no armature + skin with finger chains on side %s" % (row_id, side))
    _, arm, skin, picked, hb, chains = best
    dropped_mods = []
    for md in list(skin.modifiers):  # evaluated skin must keep the mesh's vertex order (bench owners())
        if md.type != "ARMATURE":
            dropped_mods.append(md.type)
            skin.modifiers.remove(md)
        else:
            md.object = arm
    for o in list(bpy.data.objects):  # keep the case light: other meshes of the character are not scored
        if o.type == "MESH" and o is not skin and o not in (arm,) and o.name in bpy.context.view_layer.objects:
            o.hide_set(True)  # Rigify widget meshes (WGT-*) are not in the view layer: hide_set would raise
    arm.name = row_id + "_rig"
    skin.name = row_id + "_skin"
    bpy.context.view_layer.update()
    fingers = [f for f in FINGERS if f in chains]
    mw = arm.matrix_world
    head = lambda b: np.array(mw @ arm.data.bones[b].head_local)
    tail = lambda b: np.array(mw @ arm.data.bones[b].tail_local)
    wrist = np.array(mw @ hb.head_local)
    ref = "middle" if "middle" in chains else fingers[len(fingers) // 2]
    mid = head(chains[ref][0])
    Y = mid - wrist
    Y /= np.linalg.norm(Y)
    a = head(chains["index"][0]) if "index" in chains else head(chains[fingers[1]][0])
    b = head(chains["pinky"][0]) if "pinky" in chains else head(chains[fingers[-1]][0])
    X = (b - a) - ((b - a) @ Y) * Y
    X /= np.linalg.norm(X)
    Z = np.cross(X, Y) * (1.0 if side == "R" else -1.0)  # canonical = right hand; left hand is the mirror
    H3 = np.column_stack([X, Y, Z])
    mirror = side == "L"
    T = mid - H3 @ np.array([-0.008, 0.090, 0.0])
    H = np.eye(4)
    H[:3, :3] = H3
    s = np.linalg.norm(mid - wrist) / 0.090
    # finger radius (median distance of the owned rest skin to the bone) and proximal length, as scale factors
    dg = bpy.context.evaluated_depsgraph_get()
    ev = skin.evaluated_get(dg)
    em = ev.to_mesh()
    co = np.array([skin.matrix_world @ v.co for v in em.vertices])
    ev.to_mesh_clear()
    gname = {g.index: g.name for g in skin.vertex_groups}
    p0 = chains[ref][0]
    idx = [v.index for v in skin.data.vertices
           if v.groups and gname.get(max(v.groups, key=lambda g: g.weight).group) == p0]
    h0, t0 = head(p0), tail(p0)
    ab = t0 - h0
    tt = np.clip((co[idx] - h0) @ ab / (ab @ ab), 0, 1)
    rad = float(np.median(np.linalg.norm(co[idx] - (h0 + tt[:, None] * ab), axis=1))) if idx else 0.0092
    lx = float(np.linalg.norm(ab)) / 0.050
    rx = rad / 0.0092
    axes = {}
    palm_c = 0.5 * (wrist + mid) - Z * 0.03 * s
    for f in fingers:
        h, t = head(chains[f][0]), tail(chains[f][-1])
        d = (t - h) / np.linalg.norm(t - h)
        down = -Z if f != "thumb" else palm_c - h
        q = down - (down @ d) * d
        n = np.cross(d, q)
        axes[f] = n / np.linalg.norm(n)
    info = {"arm": arm, "skin": skin, "hand": picked or hb.name, "chains": chains, "fingers": fingers, "H": H,
            "T": T, "mirror": mirror, "axes": axes, "rx": rx, "lx": lx,
            "heldout": {"row": row_id, "rig": rig, "side": side, "hand_rule": "name" if picked else "common_parent",
                        "hand_with_fingers": hb.name, "dropped_modifiers": dropped_mods,
                        "skin_verts": len(skin.data.vertices), "finger_radius_mm": round(rad * 1000, 2),
                        "scale_vs_canonical": round(float(s), 3)}}
    ctrl = {bn: control_of(arm, bn) for f in fingers for bn in chains[f]}
    ctrl = {k: v for k, v in ctrl.items() if v != k}
    if ctrl:
        info["ctrl"] = ctrl
        info["rigify_module"] = next((m for m in ("rigify", "bl_ext.blender_org.rigify", "bl_ext.system.rigify")
                                      if m in bpy.context.preferences.addons), None)
        info["bbone"] = {bn: arm.data.bones[bn].bbone_segments for f in fingers for bn in chains[f]}
    return info
