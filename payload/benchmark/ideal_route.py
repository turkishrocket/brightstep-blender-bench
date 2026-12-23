# ideal_route.py: SPEC "How" as plain bpy (no add-on), plus the self-test mutants and the free routes of Ruling R1.
# Each route: apply(case, ob, key) -> info dict. ob = armature "Rig", key = Body's shape-key datablock.
import json
import math

import bpy
from mathutils import Quaternion

import sdkspec as S

EXPR_MAX = 255  # measured in the self-test (selftest case 1 records the stored length of a 300-char expression)


def f(x):
    return "%.10g" % x


def driven_target(case, d, ob, key):
    dv = case["driven"][d]
    if dv["kind"] == "shape":
        return key, 'key_blocks["%s"].value' % dv["name"], -1
    return ob, 'pose.bones["%s"].%s' % (dv["bone"], dv["path"]), dv["index"]


def has_foreign(idb, path, index):
    ad = idb.animation_data
    if not ad:
        return False
    reg = json.loads(idb.get("easy_sdk", "{}"))
    for fc in ad.drivers:
        if fc.data_path == path and (index < 0 or fc.array_index == index):
            return "%s|%d" % (path, max(index, 0)) not in reg
    return False


def register(idb, path, index, data):
    reg = json.loads(idb.get("easy_sdk", "{}"))
    reg["%s|%d" % (path, max(index, 0))] = data
    idb["easy_sdk"] = json.dumps(reg)


def add_driver(idb, path, index):
    fc = idb.driver_add(path, index) if index >= 0 else idb.driver_add(path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    for v in list(drv.variables):
        drv.variables.remove(v)
    for m in list(fc.modifiers):
        fc.modifiers.remove(m)
    return fc


def var_transform(drv, name, ob, bone, ttype, rmode):
    v = drv.variables.new()
    v.name = name
    v.type = "TRANSFORMS"
    t = v.targets[0]
    t.id = ob
    t.bone_target = bone
    t.transform_type = ttype
    t.transform_space = "LOCAL_SPACE"
    t.rotation_mode = rmode
    return v


def var_prop(drv, name, idb, path):
    v = drv.variables.new()
    v.name = name
    v.type = "SINGLE_PROP"
    t = v.targets[0]
    t.id_type = "OBJECT"
    t.id = idb
    t.data_path = path
    return v


def set_keys_1d(fc, xs, ys, interp, handles="MONOTONE"):
    fc.keyframe_points.clear() if hasattr(fc.keyframe_points, "clear") else None
    while len(fc.keyframe_points):
        fc.keyframe_points.remove(fc.keyframe_points[0])
    o = sorted(range(len(xs)), key=lambda i: xs[i])
    xs, ys = [xs[i] for i in o], [ys[i] for i in o]
    fc.keyframe_points.add(len(xs))
    for k, kp in enumerate(fc.keyframe_points):
        kp.co = (xs[k], ys[k])
        kp.interpolation = "LINEAR" if interp == "LINEAR" else "BEZIER"
    fc.extrapolation = "CONSTANT"
    if interp != "LINEAR":
        if handles == "MONOTONE":
            hs = S.monotone_handles(xs, ys)
            for kp, (l, r) in zip(fc.keyframe_points, hs):
                kp.handle_left_type = "FREE"
                kp.handle_right_type = "FREE"
                kp.handle_left = l
                kp.handle_right = r
        else:  # AUTO_CLAMPED: Blender's default for inserted keys
            for kp in fc.keyframe_points:
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
            fc.update()


# ---------------- ideal route (SPEC How) ----------------
def apply_1d(case, ob, key, handles="MONOTONE", expr="var", rmode="SWING_TWIST_Y"):
    info = {"exprs": []}
    ch = case.get("channel", "ROT_X")
    xs = [S.key_x(case, k) for k in range(len(case["keys"]))]
    for d in range(len(case["driven"])):
        idb, path, idx = driven_target(case, d, ob, key)
        if has_foreign(idb, path, idx):
            info.setdefault("refused", []).append(path)
            continue
        fc = add_driver(idb, path, idx)
        fc.driver.expression = expr
        var_transform(fc.driver, "var", ob, case["drivers"][0], ch, rmode if ch.startswith("ROT") else "AUTO")
        set_keys_1d(fc, xs, case["driven"][d]["values"], case["interp"], handles)
        register(idb, path, idx, {"mode": "1d", "keys": case["keys"]})
        info["exprs"].append(len(fc.driver.expression))
    return info


def _dist_expr(case, k, prefix=""):
    """distance of the live pose to key pose k as a simple expression over vars w0 x0 y0 z0 (bone 0) ..."""
    parts = []
    for b, q in enumerate(case["keys"][k]):
        q = list(S.qnorm(q))
        dot = "%sw%d*%s+%sx%d*%s+%sy%d*%s+%sz%d*%s" % (prefix, b, f(q[0]), prefix, b, f(q[1]), prefix, b, f(q[2]),
                                                     prefix, b, f(q[3]))
        parts.append("2*acos(min(1,abs(%s)))" % dot)
    if len(parts) == 1:
        return parts[0]
    return "sqrt(" + "+".join("pow(%s,2)" % p for p in parts) + ")"


def _quat_vars(drv, case, ob, rmode="QUATERNION"):
    for b, bone in enumerate(case["drivers"]):
        for comp, tt in zip("wxyz", ("ROT_W", "ROT_X", "ROT_Y", "ROT_Z")):
            var_transform(drv, "%s%d" % (comp, b), ob, bone, tt, rmode)


def apply_rbf(case, ob, key, mutant=None):
    """weights on hidden custom properties (one simple driver per key pose), driven = one simple expression per
    driven property; the single-expression form is used when it fits EXPR_MAX (it never does for K >= 3)."""
    info = {"exprs": [], "form": None}
    K = len(case["keys"])
    s = S.rbf_falloff(case["keys"])
    if mutant == "euler":
        return apply_rbf_euler(case, ob, key)
    wnames = []
    single_ok = True
    for d in range(len(case["driven"])):
        idb, path, idx = driven_target(case, d, ob, key)
        coef, _ = S.rbf_solve(case["keys"], case["driven"][d]["values"], s)
        terms = ["exp(-pow(%s/%s,2))" % (_dist_expr(case, k), f(s)) for k in range(K)]
        single = "(" + "+".join("%s*%s" % (f(c), t) for c, t in zip(coef, terms)) + ")/(" + "+".join(terms) + ")"
        info["single_len"] = max(info.get("single_len", 0), len(single))
        single_ok = single_ok and len(single) <= EXPR_MAX
    info["form"] = "single" if single_ok else "weights"
    if not single_ok:
        for k in range(K):
            n = "sdk_w%d_%s" % (k, case["drivers"][0])
            ob[n] = 0.0
            fc = add_driver(ob, '["%s"]' % n, -1)
            _quat_vars(fc.driver, case, ob)
            fc.driver.expression = "exp(-pow(%s/%s,2))" % (_dist_expr(case, k), f(s))
            info["exprs"].append(len(fc.driver.expression))
            register(ob, '["%s"]' % n, -1, {"mode": "rbf-weight", "k": k})
            wnames.append(n)
    for d in range(len(case["driven"])):
        idb, path, idx = driven_target(case, d, ob, key)
        if has_foreign(idb, path, idx):
            info.setdefault("refused", []).append(path)
            continue
        coef, _ = S.rbf_solve(case["keys"], case["driven"][d]["values"], s)
        fc = add_driver(idb, path, idx)
        if single_ok:
            _quat_vars(fc.driver, case, ob)
            terms = ["exp(-pow(%s/%s,2))" % (_dist_expr(case, k), f(s)) for k in range(K)]
            fc.driver.expression = ("(" + "+".join("%s*%s" % (f(c), t) for c, t in zip(coef, terms)) + ")/(" +
                                    "+".join(terms) + ")")
        else:
            for k, n in enumerate(wnames):
                var_prop(fc.driver, "a%d" % k, ob, '["%s"]' % n)
            fc.driver.expression = ("(" + "+".join("%s*a%d" % (f(c), k) for k, c in enumerate(coef)) + ")/(" +
                                    "+".join("a%d" % k for k in range(K)) + ")")
        info["exprs"].append(len(fc.driver.expression))
        register(idb, path, idx, {"mode": "rbf", "coef": list(coef), "s": s})
    return info


def apply_rbf_euler(case, ob, key):
    """mutant: pose distance from XYZ Euler angles instead of quaternions (coefficients solved with that metric)."""
    K = len(case["keys"])
    eul = [[Quaternion(q).to_euler("XYZ") for q in pose] for pose in case["keys"]]

    def ed(a, b):
        return math.sqrt(sum((ea[i] - eb[i]) ** 2 for ea, eb in zip(a, b) for i in range(3)))
    m = min(ed(eul[i], eul[j]) for i in range(K) for j in range(i + 1, K))
    s = max(0.05, 0.5 * m)
    import numpy as np
    Phi = np.array([[math.exp(-(ed(eul[j], eul[i]) / s) ** 2) for i in range(K)] for j in range(K)])
    Phi = Phi / Phi.sum(axis=1, keepdims=True)
    info = {"exprs": [], "form": "weights-euler"}
    wn = []
    for k in range(K):
        n = "sdk_e%d" % k
        ob[n] = 0.0
        fc = add_driver(ob, '["%s"]' % n, -1)
        for b, bone in enumerate(case["drivers"]):
            for comp, tt in zip("abc", ("ROT_X", "ROT_Y", "ROT_Z")):
                var_transform(fc.driver, "%s%d" % (comp, b), ob, bone, tt, "XYZ")
        sq = "+".join("pow(%s%d-%s,2)" % (comp, b, f(eul[k][b][i])) for b in range(len(case["drivers"]))
                      for i, comp in enumerate("abc"))
        fc.driver.expression = "exp(-(%s)/%s)" % (sq, f(s * s))
        wn.append(n)
    for d in range(len(case["driven"])):
        idb, path, idx = driven_target(case, d, ob, key)
        coef = np.linalg.solve(Phi, np.asarray(case["driven"][d]["values"], float))
        fc = add_driver(idb, path, idx)
        for k, n in enumerate(wn):
            var_prop(fc.driver, "a%d" % k, ob, '["%s"]' % n)
        fc.driver.expression = ("(" + "+".join("%s*a%d" % (f(c), k) for k, c in enumerate(coef)) + ")/(" +
                                "+".join("a%d" % k for k in range(K)) + ")")
    return info


def ideal(case, ob, key, mutant=None):
    refused = []
    if case.get("refuse") and mutant != "overwrite":
        if has_foreign(key, 'key_blocks["%s"].value' % case["refuse"], -1):
            refused.append(case["refuse"])  # Key on a property with someone else's driver: refuse, touch nothing
    info = _ideal(case, ob, key, mutant)
    info["refused_target"] = refused
    return info


def _ideal(case, ob, key, mutant=None):
    if case["mode"] == "1d":
        if mutant == "autoclamp":
            return apply_1d(case, ob, key, handles="AUTO_CLAMPED")
        if mutant == "pyfunc":
            return apply_1d(case, ob, key, expr="float(var)")
        if mutant == "overwrite":
            return overwrite(case, ob, key, apply_1d)
        return apply_1d(case, ob, key)
    if mutant == "overwrite":
        return overwrite(case, ob, key, apply_rbf)
    return apply_rbf(case, ob, key, mutant=mutant)


def overwrite(case, ob, key, fn):
    """mutant: Key that overwrites a foreign driver: removes the foreign driver on the refuse target first."""
    if case.get("refuse"):
        key.driver_remove('key_blocks["%s"].value' % case["refuse"])
        fc = add_driver(key, 'key_blocks["%s"].value' % case["refuse"], -1)
        fc.driver.expression = "0"
    return fn(case, ob, key)


# ---------------- free routes (Ruling R1) ----------------
def native(case, ob, key, easy_driver=False):
    """N: Blender's native driver UI by the manual's steps: Add Driver on the driven property (SCRIPTED 'var'),
    variable type Transform Channel on the driver bone, Local Space, rotation mode Auto Euler; keys inserted on the
    driver F-curve in the Graph Editor (Bezier, Auto Clamped = defaults; Linear when the case asks for Linear);
    extrapolation Constant. One channel only: for a multi-axis pose the user picks the Euler channel with the
    largest spread over the key poses (2 driver bones: the first one). Two key poses with the same channel value
    keep the first (the second insert replaces it in the Graph Editor: we keep the first, the most generous order).
    E (easy_driver): Easy Driver's documented model, emulated from its page, not run: Record Min / Record Max on one
    axis, linear, clamped: keys = the lowest and the highest channel value."""
    info = {"exprs": []}
    if case["mode"] == "1d":
        ch = case.get("channel", "ROT_X")
        xs = [S.key_x(case, k) for k in range(len(case["keys"]))]
        rmode = "AUTO"
        interp = case["interp"]
    else:
        bone0 = 0
        eul = [Quaternion(pose[bone0]).to_euler("XYZ") for pose in case["keys"]]
        spread = [max(e[i] for e in eul) - min(e[i] for e in eul) for i in range(3)]
        ax = spread.index(max(spread))
        ch = ("ROT_X", "ROT_Y", "ROT_Z")[ax]
        xs = [e[ax] for e in eul]
        rmode = "AUTO"
        interp = "SMOOTH"
    for d in range(len(case["driven"])):
        idb, path, idx = driven_target(case, d, ob, key)
        if has_foreign(idb, path, idx):
            continue
        ys = case["driven"][d]["values"]
        px, py = [], []
        for x, y in zip(xs, ys):
            if all(abs(x - q) > 1e-6 for q in px):
                px.append(x)
                py.append(y)
        if easy_driver:
            lo = px.index(min(px))
            hi = px.index(max(px))
            px, py = [px[lo], px[hi]], [py[lo], py[hi]]
            it = "LINEAR"
        else:
            it = "LINEAR" if interp == "LINEAR" else "SMOOTH"
        fc = add_driver(idb, path, idx)
        fc.driver.expression = "var"
        var_transform(fc.driver, "var", ob, case["drivers"][0], ch, rmode)
        if len(px) == 1:
            px, py = [px[0], px[0] + 1], [py[0], py[0]]
        set_keys_1d(fc, px, py, it, handles="AUTO_CLAMPED")
        info["exprs"].append(len(fc.driver.expression))
    return info
