# SPDX-License-Identifier: GPL-3.0-or-later
# Reference impostor reconstruction (numpy, no bpy, never imports the add-on). Two lookups on the SAME atlas:
#   "base": standard octahedral impostor, nearest frame, ray hits the frame plane (Brucks' layout).
#   "ours": 3 frames of the grid triangle, each at its depth-corrected (parallax) position, barycentric blend.
# Arrays: row 0 = bottom (Blender pixel order). Atlas inputs are the shipped 8-bit PNGs as floats 0..1.
import numpy as np


def basis(d):
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
    r = np.cross(ref, d)
    r /= np.linalg.norm(r)
    return r, np.cross(d, r)


def grid_dir(i, j, n):
    u, w = -1.0 + 2.0 * i / (n - 1), -1.0 + 2.0 * j / (n - 1)
    x, y = (u + w) * 0.5, (u - w) * 0.5
    v = np.array([x, y, 1.0 - abs(x) - abs(y)])
    return v / np.linalg.norm(v)


def view_grid(v, n):
    z = max(v[2], 0.0)
    s = abs(v[0]) + abs(v[1]) + z
    x, y = v[0] / s, v[1] / s
    return ((x + y) + 1.0) * 0.5 * (n - 1), ((x - y) + 1.0) * 0.5 * (n - 1)


def srgb_decode(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Atlas:
    def __init__(self, alb_png, nd_png, meta):
        self.n, self.cell, self.r = meta["frames"], meta["cell_px"], meta["radius"]
        a = alb_png[..., 3:4]
        # premultiplied planes for bilinear sampling without colour bleeding
        self.planes = np.concatenate([srgb_decode(alb_png[..., :3]) * a, a,
                                      (nd_png[..., :3] * 2.0 - 1.0) * a, ((nd_png[..., 3:4] - 0.5) * 2.0 * self.r) * a],
                                     axis=-1).astype(np.float32)  # 0-2 col, 3 a, 4-6 nrm, 7 depth
        self.ad = np.ascontiguousarray(self.planes[..., [3, 7]])

    def sample(self, i, j, uv, ch=None):
        """Bilinear sample of frame (i, j) at local uv (..., 2) in 0..1; clamped inside the cell."""
        c = self.cell
        x = np.clip(uv[..., 0] * c, 0.5, c - 0.5) + (i * c - 0.5)
        y = np.clip(uv[..., 1] * c, 0.5, c - 0.5) + (j * c - 0.5)
        x0, y0 = x.astype(np.int32), y.astype(np.int32)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        P = self.planes if ch is None else self.planes[..., ch]
        a, b = P[y0, x0], P[y0, x0 + 1]
        top = a + (b - a) * fx
        a, b = P[y0 + 1, x0], P[y0 + 1, x0 + 1]
        bot = a + (b - a) * fx
        return top + (bot - top) * fy


def _sample_ad(self, i, j, uv):
    c = self.cell
    x = np.clip(uv[..., 0] * c, 0.5, c - 0.5) + (i * c - 0.5)
    y = np.clip(uv[..., 1] * c, 0.5, c - 0.5) + (j * c - 0.5)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    P = self.ad
    a, b = P[y0, x0], P[y0, x0 + 1]
    top = a + (b - a) * fx
    a, b = P[y0 + 1, x0], P[y0 + 1, x0 + 1]
    bot = a + (b - a) * fx
    return top + (bot - top) * fy


Atlas.sample_ad = _sample_ad


def reconstruct(atlas, v, method, px=512, iters=3):
    """Impostor image for view direction v (unit, toward the camera). Returns cov, albedo, normal, depth_v."""
    n, r = atlas.n, atlas.r
    rv, uv_ = basis(v)
    t = (np.arange(px) + 0.5) / px * 2.0 * r - r
    X, Y = np.meshgrid(t, t)  # [row=y, col=x]
    P = (X[..., None] * rv + Y[..., None] * uv_).astype(np.float32)
    v = np.asarray(v, dtype=np.float32)
    gi, gj = view_grid(v, n)
    if method == "base":
        frames = [(int(np.clip(np.round(gi), 0, n - 1)), int(np.clip(np.round(gj), 0, n - 1)), 1.0)]
        iters = 0
    else:
        i0, j0 = int(np.floor(gi)), int(np.floor(gj))
        i0, j0 = min(max(i0, 0), n - 2), min(max(j0, 0), n - 2)
        fx, fy = gi - i0, gj - j0
        if fx + fy < 1.0:
            frames = [(i0, j0, 1.0 - fx - fy), (i0 + 1, j0, fx), (i0, j0 + 1, fy)]
        else:
            frames = [(i0 + 1, j0 + 1, fx + fy - 1.0), (i0, j0 + 1, 1.0 - fx), (i0 + 1, j0, 1.0 - fy)]
    acc = np.zeros(P.shape[:2] + (8,), dtype=np.float32)
    tacc = np.zeros(P.shape[:2])
    for i, j, w in frames:
        if w <= 1e-6:
            continue
        d = grid_dir(i, j, n)
        rk, uk = basis(d)
        d, rk, uk = d.astype(np.float32), rk.astype(np.float32), uk.astype(np.float32)
        vd = max(float(v @ d), 0.05)
        Pd = P @ d
        h = np.zeros(P.shape[:2], dtype=np.float32)
        for _ in range(iters):
            tt = (Pd - h) / vd
            Q = P - tt[..., None] * v
            uv = np.stack([Q @ rk, Q @ uk], -1) * (0.5 / r) + 0.5
            ad = atlas.sample_ad(i, j, uv)
            h = np.where(ad[..., 0] > 1e-3, ad[..., 1] / np.maximum(ad[..., 0], 1e-3), 0.0).astype(np.float32)
        tt = (Pd - h) / vd
        Q = P - tt[..., None] * v
        s = atlas.sample(i, j, np.stack([Q @ rk, Q @ uk], -1) * (0.5 / r) + 0.5)
        a = s[..., 3]
        acc += w * s
        tacc += w * a * (-tt)
    a = acc[..., 3]
    inv = np.where(a > 1e-4, 1.0 / np.maximum(a, 1e-4), 0.0)
    alb = acc[..., 0:3] * inv[..., None]
    nrm = acc[..., 4:7]
    nn = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nn > 1e-6, nrm / np.maximum(nn, 1e-6), 0.0)
    return np.clip(a, 0, 1), alb, nrm, tacc * inv
