# SPDX-License-Identifier: GPL-3.0-or-later
# Easy Image Trace benchmark generator: known outlines -> rendered, damaged image + exact truth.
# Pure numpy (file writing is done by bench.py through bpy). Seeded: same image on every OS.
# Truth: layers -> loops (dense polylines, < 0.02 px chord error, image px, y down) + corners (pos, turn deg).
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK = (0.05, 0.05, 0.07)
TUNING = [  # (content, size, damage); content: ("glyph", key) | ("shape", name) | ("two", key1, key2, col1, col2)
    (("glyph", "anton_B"), 512, "clean"),
    (("glyph", "anton_BRIGHT"), 1024, "jpeg40"),
    (("glyph", "bask_Rag"), 1024, "blur1"),
    (("glyph", "bask_amp"), 2048, "clean"),
    (("glyph", "pac_Script"), 1024, "clean"),
    (("glyph", "pac_g"), 512, "salt2"),
    (("glyph", "sten_OPEN"), 1024, "paper"),
    (("glyph", "sten_A8"), 768, "persp"),
    (("glyph", "tb_heart"), 256, "clean"),
    (("glyph", "tb_home"), 512, "jpeg40"),
    (("glyph", "tb_camera"), 1024, "salt2"),
    (("glyph", "tb_scissors"), 768, "persp"),
    (("shape", "circle_in_square"), 1024, "clean"),
    (("shape", "thin_ring"), 1024, "jpeg40"),
    (("shape", "star5"), 512, "blur1"),
    (("shape", "spiral"), 2048, "persp"),
    (("two", "anton_Go", "tb_bell", (0.10, 0.15, 0.40), (0.95, 0.55, 0.10)), 1024, "clean"),
    (("two", "pac_Hi", "tb_heart", (0.10, 0.50, 0.20), (0.85, 0.10, 0.15)), 1024, "jpeg40"),
    (("two", "sten_7", "tb_star", (0.05, 0.05, 0.07), (0.85, 0.65, 0.10)), 1024, "paper"),
    (("two", "bask_e", "tb_settings", (0.45, 0.15, 0.60), (0.10, 0.55, 0.55)), 1024, "blur1"),
]


# ---------------------------------------------------------------- outlines

def _flat_seg(kind, pts, tol=0.02, scale=1.0):
    P = np.array(pts, float)
    if kind == "L":
        return P[:1], P[1] - P[0], P[1] - P[0]
    if kind == "Q":
        p0, p1, p2 = P
        L = (np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1)) * scale
        n = int(max(2, math.ceil(math.sqrt(L * 0.25 / tol)))) if L > 0 else 2
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2
        tin = p1 - p0 if np.linalg.norm(p1 - p0) > 1e-9 else p2 - p0
        tout = p2 - p1 if np.linalg.norm(p2 - p1) > 1e-9 else p2 - p0
        return q, tin, tout
    p0, p1, p2, p3 = P
    L = (np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2)) * scale
    n = int(max(2, math.ceil(math.sqrt(L * 0.75 / tol)))) if L > 0 else 2
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    q = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
    tin = next((v for v in (p1 - p0, p2 - p0, p3 - p0) if np.linalg.norm(v) > 1e-9), p3 - p0)
    tout = next((v for v in (p3 - p2, p3 - p1, p3 - p0) if np.linalg.norm(v) > 1e-9), p3 - p0)
    return q, tin, tout


def _ang(a, b):
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def glyph_loops(item, box, flipy=True):
    """Font outline (font units, y up) fitted into box (x0, y0, x1, y1) in image px -> loops, corners."""
    cs = item["contours"]
    allp = np.array([p for c in cs for s in c for p in s[1]], float)
    mn, mx = allp.min(0), allp.max(0)
    bw, bh = box[2] - box[0], box[3] - box[1]
    sc = min(bw / (mx[0] - mn[0]), bh / (mx[1] - mn[1]))
    ox = box[0] + (bw - sc * (mx[0] - mn[0])) / 2
    oy = box[1] + (bh - sc * (mx[1] - mn[1])) / 2

    def tf(p):
        p = np.asarray(p, float)
        x = ox + (p[..., 0] - mn[0]) * sc
        y = oy + (mx[1] - p[..., 1]) * sc
        return np.stack([x, y], -1)

    loops, corners = [], []
    for c in cs:
        segs = [(k, tf(np.array(pts, float))) for k, pts in c]
        segs = [s for s in segs if np.linalg.norm(s[1][-1] - s[1][0]) > 1e-9 or s[0] != "L"]
        pts, tins, touts, starts = [], [], [], []
        for k, P in segs:
            q, ti, to = _flat_seg(k, P)
            starts.append(sum(len(x) for x in pts))
            pts.append(q)
            tins.append(ti)
            touts.append(to)
        if not pts:
            continue
        loop = np.vstack(pts)
        for i in range(len(segs)):
            tprev = touts[i - 1]
            tnext = tins[i]
            a = _ang(tprev, tnext)
            if a > 30.0:
                corners.append((loop[starts[i]].tolist(), a, (tprev / np.linalg.norm(tprev)).tolist(),
                                (tnext / np.linalg.norm(tnext)).tolist()))
        loops.append(loop)
    return loops, corners


def shape_loops(name, S):
    loops, corners = [], []

    def poly_corners(P):
        n = len(P)
        for i in range(n):
            a, b = P[i] - P[i - 1], P[(i + 1) % n] - P[i]
            corners.append((P[i].tolist(), _ang(a, b), (a / np.linalg.norm(a)).tolist(),
                            (b / np.linalg.norm(b)).tolist()))

    def dense_poly(P, step=0.25):
        out = []
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            n = max(1, int(np.linalg.norm(b - a) / step))
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            out.append(a + (b - a) * t)
        return np.vstack(out)

    def circle(c, r, ccw=True):
        n = int(max(64, math.ceil(math.pi / math.acos(1 - 0.02 / r))))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        if not ccw:
            t = -t
        return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)

    c = (S / 2, S / 2)
    if name == "circle_in_square":
        P = np.array([[0.2 * S, 0.2 * S], [0.8 * S, 0.2 * S], [0.8 * S, 0.8 * S], [0.2 * S, 0.8 * S]])
        loops.append(dense_poly(P))
        poly_corners(P)
        loops.append(circle(c, 0.2 * S, False))
    elif name == "thin_ring":
        loops.append(circle(c, 0.35 * S))
        loops.append(circle(c, 0.335 * S, False))
    elif name == "star5":
        P = []
        for i in range(10):
            r = 0.4 * S if i % 2 == 0 else 0.16 * S
            a = -math.pi / 2 + i * math.pi / 5
            P.append([c[0] + r * math.cos(a), c[1] + r * math.sin(a)])
        P = np.array(P)
        loops.append(dense_poly(P))
        poly_corners(P)
    elif name == "spiral":
        w = 0.035 * S
        th = np.linspace(0.8, 6 * math.pi, 6000)
        rr = 0.05 * S + (0.30 * S / (6 * math.pi)) * th
        o = np.stack([c[0] + (rr + w / 2) * np.cos(th), c[1] + (rr + w / 2) * np.sin(th)], 1)
        inn = np.stack([c[0] + (rr - w / 2) * np.cos(th), c[1] + (rr - w / 2) * np.sin(th)], 1)[::-1]
        loop = np.vstack([o, inn])
        loops.append(loop)
        for i0 in (0, len(o) - 1, len(o), len(loop) - 1):
            a = loop[i0] - loop[i0 - 1]
            b = loop[(i0 + 1) % len(loop)] - loop[i0]
            corners.append((loop[i0].tolist(), _ang(a, b), (a / np.linalg.norm(a)).tolist(),
                            (b / np.linalg.norm(b)).tolist()))
    return loops, corners


# ---------------------------------------------------------------- raster

def raster(loops, H, W, sub=16):
    """Exact horizontal coverage on `sub` sub-rows per pixel row, nonzero winding. Returns HxW in [0,1]."""
    xs0, ys0, xs1, ys1 = [], [], [], []
    for L in loops:
        a = L
        b = np.roll(L, -1, 0)
        xs0.append(a[:, 0]); ys0.append(a[:, 1]); xs1.append(b[:, 0]); ys1.append(b[:, 1])
    x0, y0, x1, y1 = map(np.concatenate, (xs0, ys0, xs1, ys1))
    dirn = np.where(y1 > y0, 1, -1)
    ylo, yhi = np.minimum(y0, y1), np.maximum(y0, y1)
    # sub-row k at y = (k + 0.5) / sub; crossing if ylo <= y < yhi
    k0 = np.ceil(ylo * sub - 0.5).astype(np.int64)
    k1 = np.ceil(yhi * sub - 0.5).astype(np.int64)  # exclusive
    cnt = np.maximum(k1 - k0, 0)
    sel = cnt > 0
    idx = np.repeat(np.nonzero(sel)[0], cnt[sel])
    off = np.arange(len(idx)) - np.repeat(np.cumsum(cnt[sel]) - cnt[sel], cnt[sel])
    k = k0[idx] + off
    ys = (k + 0.5) / sub
    t = (ys - y0[idx]) / (y1[idx] - y0[idx])
    xs = x0[idx] + t * (x1[idx] - x0[idx])
    d = dirn[idx]
    ok = (k >= 0) & (k < H * sub)
    k, xs, d = k[ok], xs[ok], d[ok]
    o = np.lexsort((xs, k))
    k, xs, d = k[o], xs[o], d[o]
    # winding within each sub-row
    cs = np.cumsum(d)
    rowstart = np.r_[True, k[1:] != k[:-1]]
    rs = np.maximum.accumulate(np.where(rowstart, np.arange(len(k)), 0))
    wnd = cs - (cs[rs] - d[rs])
    inside = wnd != 0
    # spans: from crossing i (inside after) to crossing i+1 in the same row
    nxt_same = np.r_[k[1:] == k[:-1], False]
    sp = np.nonzero(inside & nxt_same)[0]
    sx0 = np.clip(xs[sp], 0, W)
    sx1 = np.clip(xs[sp + 1], 0, W)
    row = k[sp] // sub
    cov = np.zeros((H, W + 2))
    f0, f1 = np.floor(sx0).astype(int), np.floor(sx1).astype(int)
    same = f0 == f1
    np.add.at(cov, (row[same], f0[same]), (sx1 - sx0)[same])
    r2, a0, a1, g0, g1 = row[~same], sx0[~same], sx1[~same], f0[~same], f1[~same]
    np.add.at(cov, (r2, g0), (g0 + 1) - a0)
    np.add.at(cov, (r2, g1), a1 - g1)
    full = np.zeros((H, W + 3))
    np.add.at(full, (r2, g0 + 1), 1.0)
    np.add.at(full, (r2, g1), -1.0)
    cov += np.cumsum(full, 1)[:, :W + 2]
    return np.clip(cov[:, :W] / sub, 0, 1)


# ---------------------------------------------------------------- damage

def _homography(S, rng, amt=0.06):
    src = np.array([[0, 0], [S, 0], [S, S], [0, S]], float)
    dst = src + rng.uniform(-amt * S, amt * S, src.shape)
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(A))
    Hm = vt[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def _apply_h(Hm, P):
    P = np.asarray(P, float)
    q = np.c_[P, np.ones(len(P))] @ Hm.T
    return q[:, :2] / q[:, 2:3]


def _blur(img, sigma):
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = img
    for ax in (0, 1):
        p = np.pad(out, [(r, r) if a == ax else (0, 0) for a in range(img.ndim)], mode="edge")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * img.ndim
            sl[ax] = slice(i, i + out.shape[ax])
            acc += w * p[tuple(sl)]
        out = acc
    return out


def build(i, set_=None):
    """Image i of the set -> dict(rgb HxWx3 float, damage, truth=layers[{loops, corners}], size)."""
    content, S, damage = (set_ or TUNING)[i]
    rng = np.random.default_rng(1000 + i)
    items = json.load(open(os.path.join(HERE, "outlines.json")))
    layers = []  # (colour, loops, corners)
    if content[0] == "glyph":
        lp, cn = glyph_loops(items[content[1]], (0.12 * S, 0.15 * S, 0.88 * S, 0.85 * S))
        layers.append((INK, lp, cn))
    elif content[0] == "shape":
        lp, cn = shape_loops(content[1], S)
        layers.append((INK, lp, cn))
    else:
        _, k1, k2, c1, c2 = content
        lp, cn = glyph_loops(items[k1], (0.06 * S, 0.22 * S, 0.54 * S, 0.78 * S))
        layers.append((c1, lp, cn))
        lp, cn = glyph_loops(items[k2], (0.62 * S, 0.25 * S, 0.94 * S, 0.75 * S))
        layers.append((c2, lp, cn))
    if damage == "persp":
        Hm = _homography(S, rng)
        nl = []
        for col, lp, cn in layers:
            lp2 = [_apply_h(Hm, L) for L in lp]
            cn2 = []
            for pos, a, tin, tout in cn:
                p = np.array(pos)
                e = 0.05
                q = _apply_h(Hm, [p - e * np.array(tin), p, p + e * np.array(tout)])
                ti, to = q[1] - q[0], q[2] - q[1]
                cn2.append((q[1].tolist(), _ang(ti, to), (ti / np.linalg.norm(ti)).tolist(),
                            (to / np.linalg.norm(to)).tolist()))
            nl.append((col, lp2, cn2))
        layers = nl
    bg = np.ones(3)
    rgb = np.ones((S, S, 3)) * bg
    for col, lp, cn in layers:
        a = raster(lp, S, S)[..., None]
        rgb = rgb * (1 - a) + np.array(col) * a
    if damage == "blur1":
        rgb = _blur(rgb, 1.0)
    elif damage == "salt2":
        m = rng.random((S, S)) < 0.02
        v = (rng.random((S, S)) < 0.5).astype(float)
        rgb[m] = v[m][:, None]
    elif damage == "paper":
        paper = np.array([0.93, 0.90, 0.84])
        yy, xx = np.mgrid[0:S, 0:S] / S
        illum = 0.78 + 0.22 * (0.6 * xx + 0.4 * (1 - yy))
        blot = _blur(rng.normal(0, 1, (S // 8, S // 8)), 2.0)
        blot = np.kron(blot, np.ones((8, 8)))[:S, :S]
        rgb = (rgb * 0.6 + 0.4) * paper  # contrast down to ~60%, off-white paper
        rgb = rgb * (illum * (1 + 0.04 * blot))[..., None]
        rgb = rgb + rng.normal(0, 0.025, (S, S, 1))
    rgb = np.clip(rgb, 0, 1)
    truth = [{"colour": list(col), "loops": [L.tolist() for L in lp], "corners": cn} for col, lp, cn in layers]
    return {"rgb": rgb, "damage": damage, "truth": truth, "size": S, "content": [str(c) for c in content]}
