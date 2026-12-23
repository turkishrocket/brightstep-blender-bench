"""Easy Scene Optimizer grader (frozen with SPEC.sha256 by Ruling R1). Pure numpy; runs inside Blender's Python.

ssim(a, b): SPEC "SSIM" (luma 0.2126/0.7152/0.0722 of 8-bit sRGB in [0,1], Gaussian 11x11 sigma 1.5, K1 0.01,
K2 0.03, mean over valid windows; Wang et al. 2004).
de2000(a, b): CIEDE2000 per pixel (sRGB D65 -> Lab) -> (p99.9, max).
Kill-test rules (SPEC "Kill test", PROGRESS step 0): kill_01, kill_02u, kill_02t.
"""
import numpy as np

SSIM_BAR, CUT_BAR, U_P, T_P = 0.990, 0.40, 1.05, 1.10
TL_LEVELS = [8192, 4096, 2048, 1024, 512, 256, 128]
TR_LEVELS = [75.0, 50.0, 25.0, 12.5]  # 100 % = off


def _gauss(sig=1.5, n=11):
    x = np.arange(n) - (n - 1) / 2.0
    g = np.exp(-x * x / (2 * sig * sig))
    return g / g.sum()


def _filt(x, g):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    y = sw(x, len(g), axis=1) @ g
    return sw(y, len(g), axis=0) @ g


def luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def ssim(a, b):
    x, y = luma(a), luma(b)
    g = _gauss()
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    mx, my = _filt(x, g), _filt(y, g)
    sxx = _filt(x * x, g) - mx * mx
    syy = _filt(y * y, g) - my * my
    sxy = _filt(x * y, g) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def _lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    e = 216 / 24389
    f = np.where(xyz > e, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(a, b):
    L1, a1, b1 = np.moveaxis(_lab(a), -1, 0)
    L2, a2, b2 = np.moveaxis(_lab(b), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm, Cmp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2,
                                               np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    dth = 30 * np.exp(-(((hm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cmp ** 7 / (Cmp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cmp, 1 + 0.015 * Cmp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    d = np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))
    return float(np.percentile(d, 99.9)), float(d.max())


def compare(r0, r1):
    """r0, r1: lists of frames (h, w, 3). SSIM = min over frames; dE = worst frame."""
    ss = [ssim(a, b) for a, b in zip(r0, r1)]
    de = [de2000(a, b) for a, b in zip(r0, r1)]
    return {"ssim": min(ss), "ssim_frames": ss, "de_p999": max(d[0] for d in de), "de_max": max(d[1] for d in de),
            "maxdiff": float(max(np.abs(a - b).max() for a, b in zip(r0, r1)))}


def cut(p0, p1):
    return 1.0 - p1 / p0


def pass_route(p0, p, ssim_v):
    """A case passes the kill test for a route when Cut >= 40 % and SSIM >= 0.990 (SPEC clauses, last line)."""
    return p0 is not None and p is not None and cut(p0, p) >= CUT_BAR and ssim_v >= SSIM_BAR


def u_ok(p_u, p1):
    return p_u <= U_P * p1


def t_match(p_t, ssim_t, p1):
    return ssim_t >= SSIM_BAR and p_t <= T_P * p1


def verdict(rows):
    """rows: one dict per kill case and version with keys version, case, p0, p1, ssim1, u_best_ssim (None = free
    uniform route cannot reach), p_t, ssim_t (5.x only). Returns the step-0 verdict per PROGRESS."""
    out = {}
    for v in sorted({r["version"] for r in rows}):
        rs = [r for r in rows if r["version"] == v]
        n01 = sum(pass_route(r["p0"], r["p1"], r["ssim1"]) for r in rs)
        nu = sum(r.get("u_best_ssim") is not None and r["u_best_ssim"] >= SSIM_BAR for r in rs)
        tr = [r for r in rs if r.get("p_t") is not None]
        nt = sum(t_match(r["p_t"], r["ssim_t"], r["p1"]) for r in tr)
        out[v] = {"cases": len(rs), "ideal_pass": n01, "u_match": nu, "t_match": nt if tr else None,
                  "kill_01": n01 < 4, "kill_02u": nu >= 4, "kill_02t": bool(tr) and nt >= 4}
    kill = any(o["kill_01"] or o["kill_02u"] or o["kill_02t"] for o in out.values())
    full = all(o["cases"] == 5 for o in out.values()) and len(out) == 2
    out["verdict"] = "KILLED" if kill else ("ALIVE" if full else "PENDING")
    return out
