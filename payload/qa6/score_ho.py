# SPDX-License-Identifier: GPL-3.0-or-later
# QA-007 scorer for heldout-messy2 RULE.md (independent QA, 2026-12-19). Pure numpy; used inside Blender and locally.
# Input per image: objects = [{"splines": [[[x, y], ...], ...]}] in image pixels (x right, y down).
import numpy as np


def raster(polys, W, H):
    """Even-odd fill of closed polylines at pixel centres -> bool (H, W)."""
    acc = np.zeros((H, W + 1), np.int32)
    yc = np.arange(H) + 0.5
    for P in polys:
        P = np.asarray(P, np.float64)
        if len(P) < 3:
            continue
        x0, y0 = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for a, b, c, d in zip(x0, y0, x1, y1):
            if b == d:
                continue
            lo, hi = (b, d) if b < d else (d, b)
            r0 = int(np.ceil(lo - 0.5)); r1 = int(np.ceil(hi - 0.5))  # rows with lo <= yc < hi
            r0 = max(r0, 0); r1 = min(r1, H)
            if r1 <= r0:
                continue
            rows = np.arange(r0, r1)
            xi = a + (yc[rows] - b) * (c - a) / (d - b)
            k = np.clip(np.ceil(xi - 0.5), 0, W).astype(np.int64)  # pixels j < xi - 0.5 are left of the crossing
            np.add.at(acc, (rows, np.zeros_like(rows)), 1)
            np.add.at(acc, (rows, k), -1)
    return (np.cumsum(acc, 1)[:, :W] % 2) == 1


def point_in(P, x, y):
    P = np.asarray(P, np.float64)
    x0, y0 = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    m = (y0 > y) != (y1 > y)
    xi = x0[m] + (y - y0[m]) * (x1[m] - x0[m]) / (y1[m] - y0[m])
    return int(np.sum(xi > x)) % 2 == 1


def dilate(m, r=2):
    H, W = m.shape
    out = m.copy()
    p = np.pad(m, r)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= p[r + dy:r + dy + H, r + dx:r + dx + W]
    return out


def score(objects, truth, want_objects, layer_masks=()):
    H, W = truth.shape
    area = float(W * H)
    dil = dilate(truth, 2)
    ink = np.zeros((H, W), bool)
    bg = []
    fills = []
    for oi, ob in enumerate(objects):
        S = [np.asarray(s, np.float64) for s in ob["splines"] if len(s) >= 3]
        fill = raster(S, W, H)
        fills.append(fill)
        ink |= fill
        fa = fill.sum()
        if fa and (fill & ~dil).sum() / fa >= 0.8:
            bg.append("object %d: %.0f%% outside mask" % (oi, 100.0 * (fill & ~dil).sum() / fa))
        if fa >= 0.5 * area:
            bg.append("object %d covers %.0f%% of image" % (oi, 100.0 * fa / area))
        for si, P in enumerate(S):
            depth = sum(point_in(Q, P[0, 0], P[0, 1]) for j, Q in enumerate(S) if j != si)
            if depth % 2:
                continue  # a hole outline, not a shape
            R = raster([P], W, H)
            ra = R.sum()
            sh = R & fill
            sa = sh.sum()
            if ra > 0.005 * area and sa and (sh & ~dil).sum() / sa >= 0.8:
                bg.append("object %d spline %d: area %.1f%%, %.0f%% outside mask" % (oi, si, 100 * ra / area, 100.0 * (sh & ~dil).sum() / sa))
            if sa >= 0.5 * area:
                bg.append("object %d spline %d covers %.0f%% of image" % (oi, si, 100.0 * sa / area))
    inter = (ink & truth).sum(); uni = (ink | truth).sum()
    iou = float(inter) / float(uni) if uni else 1.0
    res = {"iou": round(iou, 4), "objects": len(objects), "want_objects": want_objects, "background": bg,
           "ink_px": int(ink.sum()), "truth_px": int(truth.sum()),
           "missed_px": int((truth & ~ink).sum()), "extra_px": int((ink & ~truth).sum())}
    if layer_masks:
        li = []
        for lm in layer_masks:
            best = 0.0
            for f in fills:
                u = (f | lm).sum()
                best = max(best, float((f & lm).sum()) / u if u else 0.0)
            li.append(round(best, 4))
        res["layer_iou"] = li
    res["right"] = bool(iou >= 0.90 and len(objects) == want_objects and not bg)
    return res, ink
