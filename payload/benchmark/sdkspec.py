# sdkspec.py: oracle for Easy Set Driven Key (slot 78). numpy only, no Blender.
# SPEC "Exact definitions": oracle value V*(pose), sample set, overshoot, RBF solve/eval, monotone cubic.
# `python3 sdkspec.py write` regenerates rigs20.json (synthetic cases, sdkspec.synthetic()).
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL_D1 = 1e-4
TOL_D2 = 1e-3
TOL_D3 = 1e-6
TOL_D6 = 1e-3
OVERSHOOT_RBF = 2.0   # percent
OVERSHOOT_1D = 0.0    # percent (float tolerance OVERSHOOT_EPS on the value)
OVERSHOOT_EPS = 1e-5


# ---------- quaternions ----------
def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def qaxis(axis, deg):
    a = math.radians(deg) / 2
    v = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis]
    return [math.cos(a)] + [math.sin(a) * c for c in v]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def slerp(a, b, t):
    a, b = qnorm(a), qnorm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9999995:
        return qnorm(a + t * (b - a))
    th = math.acos(min(1.0, d))
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def qdist(a, b):
    """SPEC: d = 2 acos(min(1, |q . q_i|)) radians."""
    return 2 * math.acos(min(1.0, abs(float(np.dot(qnorm(a), qnorm(b))))))


def pose_dist(p, k):
    """pose = list of quaternions (one per driver bone). Ruling R1: several bones = sqrt(sum d_b^2)."""
    return math.sqrt(sum(qdist(a, b) ** 2 for a, b in zip(p, k)))


# ---------- RBF ----------
def rbf_falloff(keys):
    m = min(pose_dist(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys)))
    return max(0.05, 0.5 * m)


def _weights(pose, keys, s):
    return np.array([math.exp(-(pose_dist(pose, k) / s) ** 2) for k in keys])


def rbf_solve(keys, ys, s=None):
    s = rbf_falloff(keys) if s is None else s
    Phi = np.array([_weights(k, keys, s) for k in keys])
    Phi = Phi / Phi.sum(axis=1, keepdims=True)
    return np.linalg.solve(Phi, np.asarray(ys, float)), s


def rbf_eval(pose, keys, coef, s):
    w = _weights(pose, keys, s)
    return float(np.dot(coef, w) / w.sum())


def rbf_dense_check(keys, ys):
    """independent route: normalised Gaussian matrix inverted with lstsq in long double-free float64, evaluated
    at the keys; returns max |value - y| of rbf_solve/rbf_eval vs it."""
    c1, s = rbf_solve(keys, ys)
    K = len(keys)
    D = np.array([[pose_dist(keys[j], keys[i]) for i in range(K)] for j in range(K)])
    G = np.exp(-(D / s) ** 2)
    G = G / G.sum(axis=1, keepdims=True)
    c2 = np.linalg.lstsq(G, np.asarray(ys, float), rcond=None)[0]
    return float(np.max(np.abs(c1 - c2)))


# ---------- 1D ----------
def monotone_slopes(xs, ys):
    """Fritsch-Carlson monotone tangents."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n = len(xs)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros(n)
    m[0], m[-1] = d[0], d[-1]
    for k in range(1, n - 1):
        m[k] = 0.0 if d[k - 1] * d[k] <= 0 else (d[k - 1] + d[k]) / 2
    for k in range(n - 1):
        if d[k] == 0:
            m[k] = m[k + 1] = 0.0
        else:
            a, b = m[k] / d[k], m[k + 1] / d[k]
            if a < 0:
                m[k], a = 0.0, 0.0
            if b < 0:
                m[k + 1], b = 0.0, 0.0
            r = a * a + b * b
            if r > 9:
                t = 3 / math.sqrt(r)
                m[k], m[k + 1] = t * a * d[k], t * b * d[k]
    return m


def monotone_handles(xs, ys):
    """Bezier handles that reproduce the Fritsch-Carlson cubic exactly (handles at 1/3 of each interval).
    returns [(left(x,y), right(x,y))] per key."""
    m = monotone_slopes(xs, ys)
    out = []
    n = len(xs)
    for k in range(n):
        hl = (xs[k] - xs[k - 1]) / 3 if k > 0 else (xs[1] - xs[0]) / 3
        hr = (xs[k + 1] - xs[k]) / 3 if k < n - 1 else (xs[-1] - xs[-2]) / 3
        out.append(((xs[k] - hl, ys[k] - m[k] * hl), (xs[k] + hr, ys[k] + m[k] * hr)))
    return out


def eval_1d(x, xs, ys, interp):
    xs, ys = list(xs), list(ys)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    k = max(i for i in range(len(xs) - 1) if xs[i] <= x)
    if interp == "LINEAR":
        return float(np.interp(x, xs, ys))
    m = monotone_slopes(xs, ys)
    h = xs[k + 1] - xs[k]
    t = (x - xs[k]) / h
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return float(h00 * ys[k] + h10 * h * m[k] + h01 * ys[k + 1] + h11 * h * m[k + 1])


# ---------- cases ----------
def key_x(case, k):
    """1D driver value of key pose k (radians for rotations, metres for the slider)."""
    v = case["keys"][k]
    return v if case.get("channel") == "LOC_Y" else math.radians(v)


def oracle(case, pose_or_x, d):
    """V* for driven index d. 1D: pose_or_x = driver value; RBF: pose = list of quaternions."""
    ys = case["driven"][d]["values"]
    if case["mode"] == "1d":
        xs = [key_x(case, k) for k in range(len(case["keys"]))]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        return eval_1d(pose_or_x, [xs[i] for i in order], [ys[i] for i in order], case["interp"])
    coef, s = rbf_solve(case["keys"], ys)
    return rbf_eval(pose_or_x, case["keys"], coef, s)


def neighbour_pairs(case):
    K = len(case["keys"])
    if case["mode"] == "1d":
        xs = [key_x(case, k) for k in range(K)]
        o = sorted(range(K), key=lambda i: xs[i])
        return [(o[i], o[i + 1]) for i in range(K - 1)]
    pairs = set()
    for i in range(K):
        j = min((j for j in range(K) if j != i), key=lambda j: pose_dist(case["keys"][i], case["keys"][j]))
        pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def samples(case):
    """200 driver poses: K keys, 100 on paths between neighbouring keys, rest random in the hull.
    returns list of dict(kind=key|path|rand, pair, t, pose) ; pose = driver value (1D) or quaternion list."""
    rnd = random.Random(7800 + case["id"])
    K = len(case["keys"])
    out = []
    if case["mode"] == "1d":
        xs = [key_x(case, k) for k in range(K)]
        for k in range(K):
            out.append({"kind": "key", "k": k, "pose": xs[k]})
        pairs = neighbour_pairs(case)
        per = 100 // len(pairs)
        for (i, j) in pairs:
            for n in range(per):
                t = (n + 1) / (per + 1)
                out.append({"kind": "path", "pair": [i, j], "t": t, "pose": xs[i] + t * (xs[j] - xs[i])})
        while len(out) < 200:
            out.append({"kind": "rand", "pose": rnd.uniform(min(xs), max(xs))})
        return out
    keys = case["keys"]
    for k in range(K):
        out.append({"kind": "key", "k": k, "pose": [list(q) for q in keys[k]]})
    pairs = neighbour_pairs(case)
    per = 100 // len(pairs)
    for (i, j) in pairs:
        for n in range(per):
            t = (n + 1) / (per + 1)
            out.append({"kind": "path", "pair": [i, j], "t": t,
                        "pose": [list(slerp(a, b, t)) for a, b in zip(keys[i], keys[j])]})
    while len(out) < 200:
        w = np.array([rnd.random() for _ in range(K)])
        w = w / w.sum()
        pose = []
        for b in range(len(keys[0])):
            ref = qnorm(keys[0][b])
            acc = np.zeros(4)
            for k in range(K):
                q = qnorm(keys[k][b])
                acc += w[k] * (q if np.dot(q, ref) >= 0 else -q)
            pose.append(list(qnorm(acc)))
        out.append({"kind": "rand", "pose": pose})
    return out


def overshoot(case, smp, vals, d):
    """max overshoot % over the path samples of driven d; vals aligned with smp."""
    ys = case["driven"][d]["values"]
    rng = max(ys) - min(ys) or 1.0
    worst = 0.0
    for s, v in zip(smp, vals):
        if s["kind"] != "path":
            continue
        i, j = s["pair"]
        lo, hi = min(ys[i], ys[j]), max(ys[i], ys[j])
        den = (hi - lo) or rng
        o = max(v - hi, lo - v, 0.0)
        if case["mode"] == "1d" and o <= OVERSHOOT_EPS:
            o = 0.0
        worst = max(worst, 100.0 * o / den)
    return worst


def grade_d1(case, smp, vals):
    """vals[d][i]: route value of driven d at sample i. returns (pass, max err)."""
    err = 0.0
    for d, dv in enumerate(case["driven"]):
        for s, v in zip(smp, vals[d]):
            if s["kind"] == "key":
                err = max(err, abs(v - dv["values"][s["k"]]))
    return err <= TOL_D1, err


def grade_d2(case, smp, vals):
    err, ov = 0.0, 0.0
    for d in range(len(case["driven"])):
        for s, v in zip(smp, vals[d]):
            err = max(err, abs(v - oracle(case, s["pose"], d)))
        ov = max(ov, overshoot(case, smp, vals[d], d))
    bar = OVERSHOOT_1D if case["mode"] == "1d" else OVERSHOOT_RBF
    return (err <= TOL_D2 and ov <= bar), err, ov


# ---------- the 20 cases (synthetic armatures) ----------
def synthetic():
    Q = qaxis
    R = [1, 0, 0, 0]

    def rb(*qs):
        return [list(q) for q in qs]

    S = lambda n, v: {"kind": "shape", "name": n, "values": v}  # noqa: E731
    B = lambda i, v: {"kind": "bone", "bone": "Out", "path": "location", "index": i, "values": v}  # noqa: E731
    c = []

    def one(i, name, keys, interp, driven, channel="ROT_X", **kw):
        d = {"id": i, "name": name, "mode": "1d", "drivers": ["Drv"], "channel": channel, "interp": interp,
             "keys": keys, "driven": driven}
        d.update(kw)
        c.append(d)

    def rbf(i, name, keys, driven, drivers=("Drv",), **kw):
        d = {"id": i, "name": name, "mode": "rbf", "drivers": list(drivers), "keys": keys, "driven": driven}
        d.update(kw)
        c.append(d)

    one(1, "elbow", [0, 90], "LINEAR", [S("Fix1", [0, 1])])
    one(2, "knee", [0, 60, 120], "SMOOTH", [S("Fix1", [0, 0.7, 1])])
    one(3, "finger curl", [0, 45, 100], "LINEAR", [B(2, [0, 0.05, 0.12])])
    one(4, "jaw", [0, 20, 35], "SMOOTH", [S("Fix1", [0, 1, 0.4])])
    rbf(5, "shoulder", [rb(R), rb(Q("X", 60)), rb(Q("X", -45)), rb(Q("Z", 60))],
        [S("Fix1", [0, 1, 0, 0]), S("Fix2", [0, 0, 1, 0]), S("Fix3", [0, 0, 0, 1])])
    rbf(6, "hip", [rb(R), rb(Q("X", 90)), rb(Q("X", -30)), rb(Q("Z", 45)), rb(Q("Z", -45))],
        [S("Fix1", [0, 1, 0.2, 0, 0]), B(0, [0, 0.03, 0, 0.02, -0.02])])
    rbf(7, "wrist", [rb(R), rb(Q("X", 70)), rb(Q("X", -70)), rb(Q("Z", 50)), rb(Q("Z", -50)), rb(Q("Y", 80))],
        [S("Fix1", [0, 1, 0, 0, 0, 0]), S("Fix2", [0, 0, 1, 0, 0, 0]), S("Fix3", [0, 0, 0, 0.5, 0.5, 1])])
    rbf(8, "neck near 180", [rb(R), rb(Q("X", 100)), rb(Q("X", 170)), rb(Q("Z", 60))],
        [S("Fix1", [0, 0.5, 1, 0]), S("Fix2", [0, 0, 0, 1])])
    rbf(9, "armour plate 2 bones", [rb(R, R), rb(Q("X", 60), R), rb(R, Q("X", 60)), rb(Q("X", 60), Q("X", 60))],
        [B(1, [0, 0.05, 0.05, 0.12]), B(2, [0, 0.02, -0.02, 0])], drivers=("Drv", "Drv2"))
    rbf(10, "armour plate 2 bones swing", [rb(R, R), rb(Q("Z", 45), R), rb(R, Q("Z", -45)), rb(Q("X", 50), Q("X", 50)),
                                          rb(Q("Z", 45), Q("Z", -45))],
        [B(0, [0, 0.04, -0.04, 0, 0]), S("Fix1", [0, 0, 0, 1, 0.5])], drivers=("Drv", "Drv2"))
    one(11, "face slider 3 shapes", [0, 0.5, 1], "SMOOTH",
        [S("Fix1", [0, 1, 0]), S("Fix2", [0, 0, 1]), S("Fix3", [0, 0.3, 1])], channel="LOC_Y")
    one(12, "face slider linear", [-1, 0, 0.4, 1], "LINEAR", [S("Fix1", [1, 0, 0.2, 0.9]), S("Fix2", [0, 0, 1, 1])],
        channel="LOC_Y")
    rbf(13, "two drivers one driven", [rb(R, R), rb(Q("X", 80), R), rb(R, Q("Z", 70)), rb(Q("X", 80), Q("Z", 70))],
        [S("Fix1", [0, 0.4, 0.4, 1])], drivers=("Drv", "Drv2"))
    one(14, "one driver five driven", [0, 45, 90], "SMOOTH",
        [S("Fix1", [0, 0.5, 1]), S("Fix2", [0, 0.5, 1]), S("Fix3", [1, 0.2, 0]), S("Fix4", [0, 1, 1]),
         B(1, [0, 0.01, 0.03])])
    rbf(15, "foreign driver on target", [rb(R), rb(Q("X", 60)), rb(Q("Z", 60)), rb(Q("X", -60))],
        [S("Fix2", [0, 1, 0.5, 0])], refuse="Fix1", foreign=1)
    one(16, "renames base", [0, 40, 80, 120], "SMOOTH", [S("Fix1", [0, 0.2, 0.9, 1])])
    rbf(17, "upgrade base", [rb(R), rb(Q("X", 45)), rb(Q("X", 90)), rb(Q("Z", 45)), rb(Q("Z", 90))],
        [S("Fix1", [0, 0.5, 1, 0, 0]), S("Fix2", [0, 0, 0, 0.5, 1])])
    one(18, "bake + fbx", [0, 30, 60, 110], "SMOOTH", [S("Fix1", [0, 0.6, 0.8, 1]), B(2, [0, 0.02, 0.06, 0.05])])
    one(19, "40 foreign drivers", [0, 50, 100], "LINEAR", [S("Fix1", [0, 1, 0.5])], foreign=40)
    rbf(20, "six poses three driven", [rb(R), rb(Q("X", 40)), rb(Q("X", 80)), rb(Q("Z", 40)), rb(Q("Z", -40)),
                                       rb(qmul(Q("X", 60), Q("Z", 40)))],
        [S("Fix1", [0, 0.5, 1, 0, 0, 0.6]), S("Fix2", [0, 0, 0, 1, 0, 0.6]), B(2, [0, 0, 0.02, 0, 0.02, 0.04])])
    return c


def load():
    return json.load(open(os.path.join(HERE, "rigs20.json")))


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        cases = synthetic()
        json.dump({"note": "R20 for the kill test: 20 synthetic armatures (Ruling R1). frames 1-100 for D6.",
                   "frames": 100, "cases": cases}, open(os.path.join(HERE, "rigs20.json"), "w"), indent=1)
        print("wrote", len(cases))
    elif sys.argv[1:] == ["check"]:
        worst = 0.0
        for c in load()["cases"]:
            smp = samples(c)
            assert len(smp) == 200, (c["id"], len(smp))
            if c["mode"] == "rbf":
                for d in c["driven"]:
                    worst = max(worst, rbf_dense_check(c["keys"], d["values"]))
            vals = [[oracle(c, s["pose"], d) for s in smp] for d in range(len(c["driven"]))]
            ok1, e1 = grade_d1(c, smp, vals)
            ok2, e2, ov = grade_d2(c, smp, vals)
            print(c["id"], c["mode"], "D1", ok1, "%.1e" % e1, "D2", ok2, "%.1e" % e2, "overshoot %.2f%%" % ov)
        print("rbf dense check max coef diff %.2e" % worst)
