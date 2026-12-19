# SPDX-License-Identifier: GPL-3.0-or-later
# Easy Impostors metrics (numpy, never imports the add-on). See addons/easy-impostors/SPEC.md "Metrics".
import numpy as np

L = np.array([0.4, -0.5, 0.75])
L = L / np.linalg.norm(L)


def views(count=50, seed=2912):
    rs = np.random.RandomState(seed)
    out = []
    for _ in range(count):
        z = rs.uniform(0.02, 1.0)
        ph = rs.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - z * z)
        out.append(np.array([s * np.cos(ph), s * np.sin(ph), z]))
    return out


def shade(cov, alb, nrm):
    lam = 0.25 + 0.75 * np.clip(nrm @ L, 0.0, None)
    return alb * lam[..., None] * cov[..., None]


def compare(truth, imp):
    """truth = (cov, alb, nrm, depth_v), imp = same. Returns error, iou, depth error."""
    ct, ci = truth[0], imp[0]
    mt, mi = ct > 0.5, ci > 0.5
    union = mt | mi
    inter = mt & mi
    st, si = shade(*truth[:3]), shade(*imp[:3])
    err = float(np.abs(st - si).mean(-1)[union].mean()) if union.any() else 0.0
    iou = float(inter.sum() / max(union.sum(), 1))
    derr = float(np.abs(truth[3] - imp[3])[inter].mean()) if inter.any() else 0.0
    return err, iou, derr


def popping(dirs, errs, pairs=10):
    D = np.array(dirs)
    cand = []
    for a in range(len(D)):
        for b in range(a + 1, len(D)):
            cand.append((float(D[a] @ D[b]), a, b))
    cand.sort(reverse=True)
    return float(np.mean([abs(errs[a] - errs[b]) for _, a, b in cand[:pairs]]))
