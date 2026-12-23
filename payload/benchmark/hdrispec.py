# hdrispec.py: oracle for Easy Ground Projection (slot 76). numpy only (runs inside Blender's Python or plain Python).
# Equirect convention = Blender's (and Set-Side's analysis.py): u = 0.5 - atan2(y, x) / 2pi, v = elev / pi + 0.5,
# arrays stored bottom row first (Blender pixel order), texel centres at (i + 0.5) / W.
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "hdri20.json")))
CASES = {c["id"]: c for c in CFG["cases"]}
TUNING = list(range(1, 21))
LUM = np.array([0.2126, 0.7152, 0.0722])


# ---------------------------------------------------------------- equirect
def dirs_of(h, w):
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    phi = (0.5 - u) * 2 * np.pi
    th = (v - 0.5) * np.pi
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
    return np.stack([np.cos(phi)[None, :] * ct, np.sin(phi)[None, :] * ct, np.broadcast_to(st, (h, w))], -1)


def solid_angle(h, w):
    th = ((np.arange(h) + 0.5) / h - 0.5) * np.pi
    return np.broadcast_to(((2 * np.pi / w) * (np.pi / h) * np.cos(th))[:, None], (h, w))


def env(img, d):
    """bilinear lookup of equirect img (H, W, 3) along directions d (..., 3); u wraps, v clamps."""
    H, W = img.shape[:2]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    u = (0.5 - np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi)) % 1.0
    v = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])) / np.pi + 0.5
    x = u * W - 0.5
    y = np.clip(v * H - 0.5, 0, H - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    x0 %= W
    x1 = (x0 + 1) % W
    y1 = np.minimum(y0 + 1, H - 1)
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


# ---------------------------------------------------------------- synthetic HDRI (analytic)
def sun_dir(s):
    e, a = math.radians(s["elev"]), math.radians(s["azim"])
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def sky(d, sunny):
    z = np.clip(d[..., 2], 0, 1)[..., None]
    if sunny:
        return np.array([0.35, 0.5, 0.85]) * (0.5 + 0.5 * (1 - z))
    return np.array([0.75, 0.75, 0.78]) * (0.8 + 0.2 * z)


def floor_albedo(P, markers):
    cx = np.floor(P[..., 0]).astype(np.int64)
    cy = np.floor(P[..., 1]).astype(np.int64)
    white = ((cx + cy) % 2 == 0)[..., None]
    a = np.where(white, np.array([0.8, 0.8, 0.8]), np.array([0.05, 0.05, 0.05]))
    red = np.zeros(P.shape[:-1], bool)
    for m in markers:
        red |= (P[..., 0] - m[0]) ** 2 + (P[..., 1] - m[1]) ** 2 <= 0.1 ** 2
    return np.where(red[..., None], np.array([0.8, 0.03, 0.03]), a)


def synth(case, w=None, h=None, ss=2):
    """synthetic HDRI as seen from C = (0, 0, h): floor z = 0 (checker + markers) lit by sun + sky, sky, sun disc."""
    c = CASES[case]
    W, H = w or CFG["width"], h or CFG["height"]
    sunny = c["sun"] is not None
    s = sun_dir(c["sun"]) if sunny else None
    Es = CFG["sun_E"]
    rs = math.radians(CFG["sun_radius_deg"])
    # sky irradiance on the floor (horizontal), numerically on a coarse grid
    dg = dirs_of(256, 512)
    Esky = (sky(dg, sunny) * np.clip(dg[..., 2], 0, None)[..., None] * solid_angle(256, 512)[..., None]).reshape(-1, 3).sum(0)
    Efl = Esky + (Es * s[2] if sunny else 0.0)
    out = np.zeros((H, W, 3), np.float32)
    hh = c["h"]
    for r0 in range(0, H, 128):
        rows = np.arange(r0, min(H, r0 + 128))
        acc = np.zeros((len(rows), W, 3))
        for sy in range(ss):
            for sx in range(ss):
                u = (np.arange(W) + (sx + 0.5) / ss) / W
                v = (rows + (sy + 0.5) / ss) / H
                phi = (0.5 - u) * 2 * np.pi
                th = (v - 0.5) * np.pi
                d = np.stack([np.cos(phi)[None, :] * np.cos(th)[:, None], np.sin(phi)[None, :] * np.cos(th)[:, None],
                              np.broadcast_to(np.sin(th)[:, None], (len(rows), W))], -1)
                col = sky(d, sunny)
                down = d[..., 2] < -1e-6
                t = np.where(down, hh / np.maximum(-d[..., 2], 1e-6), 0)
                P = d * t[..., None]
                P[..., 2] = 0
                fl = floor_albedo(P, c["markers"]) * Efl / np.pi
                col = np.where(down[..., None], fl, col)
                if sunny:
                    ang = np.arccos(np.clip(d @ s, -1, 1))
                    col = col + (ang <= rs)[..., None] * (Es / (2 * np.pi * (1 - math.cos(rs))))
                acc += col
        out[rows] = acc / (ss * ss)
    return out


# ---------------------------------------------------------------- cameras and the reference image
def cam_matrix(cam):
    O = np.array(cam["loc"], float)
    f = np.array(cam["target"], float) - O
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, O
    return M


def cam_rays(cam, res=None, ss=1):
    """(H, W, ss*ss, 3) world ray directions; row 0 = bottom (Blender order). Sensor 36 mm across the width."""
    W, H = res or CFG["res"]
    M = cam_matrix(cam)
    k = 36.0 / cam["lens"]
    offs = (np.arange(ss) + 0.5) / ss
    xs = ((np.arange(W)[:, None] + offs[None, :]).reshape(-1) / W - 0.5) * k
    ys = ((np.arange(H)[:, None] + offs[None, :]).reshape(-1) / H - 0.5) * k * H / W
    X = xs.reshape(W, ss)[None, :, None, :]
    Y = ys.reshape(H, ss)[:, None, :, None]
    X, Y = np.broadcast_arrays(X, Y)
    d = np.stack([X, Y, -np.ones_like(X)], -1).reshape(H, W, ss * ss, 3)
    return d @ M[:3, :3].T


def floor_hit(O, d, R):
    t = np.where(d[..., 2] < -1e-9, -O[2] / np.minimum(d[..., 2], -1e-9), -1)
    P = O + d * t[..., None]
    ok = (t > 0) & (np.hypot(P[..., 0], P[..., 1]) <= R)
    return ok, P


def reference(img, case, cam, h=None, R=None, ss=3, rot_deg=0.0, project=True):
    """R(case, camera): exact plane reprojection of the HDRI (box-filtered over ss x ss subpixels). Linear RGB."""
    h = CASES[case]["h"] if h is None else h
    R = R or CFG["radius"]
    O = np.array(cam["loc"], float)
    C = np.array([0, 0, h])
    W, Hh = CFG["res"]
    D = cam_rays(cam, ss=ss)
    ok, P = floor_hit(O, D, R)
    look = np.where(ok[..., None] & project, P - C, D)
    look = rotz(look, rot_deg)
    col = env(img, look)
    out = col.mean(2)
    floor = ok.mean(2)
    return out, floor


def rotz(d, deg):
    if not deg:
        return d
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    # = Blender Mapping node (POINT) rotation Z by deg on the lookup vector
    return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)


def project_point(cam, P):
    W, H = CFG["res"]
    M = cam_matrix(cam)
    q = np.linalg.inv(M) @ np.array([P[0], P[1], P[2], 1.0])
    k = 36.0 / cam["lens"]
    x = (q[0] / -q[2]) / k
    y = (q[1] / -q[2]) / (k * H / W)
    return (x + 0.5) * W, (y + 0.5) * H, -q[2]


# ---------------------------------------------------------------- colour
def srgb8(lin):
    x = np.clip(lin, 0, 1)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.round(s * 255)


def lab(s8):
    c = s8 / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(l1, l2):
    L1, a1, b1 = l1[..., 0], l1[..., 1], l1[..., 2]
    L2, a2, b2 = l2[..., 0], l2[..., 1], l2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    hs = h1p + h2p
    hbp = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2,
                                               np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def dE(lin_a, lin_b):
    return de2000(lab(srgb8(lin_a)), lab(srgb8(lin_b)))


# ---------------------------------------------------------------- sun rule (oracle-shared)
def sun_rule(img):
    """returns None (no sun) or dict(dir, radius_deg, E_h (3,), share, ring (3,))."""
    H, W = img.shape[:2]
    L = img @ LUM
    Lp = np.pad(L, ((1, 1), (0, 0)), mode="edge")
    Lb = sum(np.roll(Lp, dx, 1)[1 + dy:H + 1 + dy] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    thr = np.quantile(Lb, 0.999)
    mask = Lb >= thr
    # connected component (8-neighbour, u wraps) of the brightest blurred pixel
    y0, x0 = np.unravel_index(np.argmax(Lb), Lb.shape)
    comp = np.zeros_like(mask)
    stack = [(y0, x0)]
    comp[y0, x0] = True
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, (x + dx) % W
                if 0 <= yy < H and mask[yy, xx] and not comp[yy, xx]:
                    comp[yy, xx] = True
                    stack.append((yy, xx))
    D = dirs_of(H, W)
    dw = solid_angle(H, W)
    cz = np.clip(D[..., 2], 0, None)
    Eh_all = (img * (cz * dw)[..., None]).reshape(-1, 3).sum(0)
    Eh = (img * (cz * dw * comp)[..., None]).reshape(-1, 3).sum(0)
    share = float(Eh @ LUM / max(Eh_all @ LUM, 1e-12))
    cen = (D * (dw * comp)[..., None]).reshape(-1, 3).sum(0)
    cen /= np.linalg.norm(cen)
    ang = np.degrees(np.arccos(np.clip(D @ cen, -1, 1)))
    rad = float(min(ang[comp].max(), 10.0))
    ring = (ang > rad + 1) & (ang <= rad + 3)
    ringc = (img * (dw * ring)[..., None]).reshape(-1, 3).sum(0) / max((dw * ring).sum(), 1e-12)
    out = dict(dir=cen.tolist(), radius_deg=rad, E_h=Eh.tolist(), share=share, ring=ringc.tolist(), npx=int(comp.sum()))
    return out if share >= 0.15 and cen[2] > 0 else dict(out, none=True)


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def irradiance_h(img, cone=None):
    """horizontal irradiance of an equirect world (upper hemisphere); cone = (dir, radius_deg, fill) masks a region."""
    H, W = img.shape[:2]
    D = dirs_of(H, W)
    w = np.clip(D[..., 2], 0, None) * solid_angle(H, W)
    im = img
    if cone is not None:
        m = D @ np.asarray(cone[0]) >= math.cos(math.radians(cone[1]))
        im = np.where(m[..., None], np.asarray(cone[2]), img)
    return (im * w[..., None]).reshape(-1, 3).sum(0)


# ---------------------------------------------------------------- grading helpers
def components(mask, min_px=4):
    H, W = mask.shape
    seen = np.zeros_like(mask)
    out = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        st = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        while st:
            y, x = st.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        st.append((yy, xx))
        if len(pts) >= min_px:
            p = np.array(pts, float)
            out.append((p[:, 1].mean() + 0.5, p[:, 0].mean() + 0.5, len(pts)))
    return out


def red_mask(lin):
    s = srgb8(lin)
    return (s[..., 0] > 90) & (s[..., 1] < 0.45 * s[..., 0]) & (s[..., 2] < 0.45 * s[..., 0])


def g1(render, ref, mask):
    m = mask > 0.999
    if m.sum() < 100:
        return dict(ok=False, why="floor mask < 100 px", n=int(m.sum()))
    e = dE(render[m], ref[m])
    mean, p99 = float(e.mean()), float(np.percentile(e, 99))
    return dict(ok=bool(mean <= 2.0 and p99 <= 8.0), mean=round(mean, 3), p99=round(p99, 3), n=int(m.sum()))


def g2(render, ref, floor):
    rc = components(red_mask(ref) & (floor > 0.999))
    if not rc:
        return dict(ok=None, why="no marker visible")
    gc = components(red_mask(render))
    offs = []
    for x, y, n in rc:
        if not gc:
            offs.append(1e9)
            continue
        offs.append(min(math.hypot(x - a, y - b) for a, b, _ in gc))
    return dict(ok=bool(max(offs) <= 2.0), max_px=round(max(offs), 3), n=len(rc))


def footprint(sdir, cube):
    c = np.array(cube["center"], float)
    hs = cube["size"] / 2
    pts = []
    for dx in (-hs, hs):
        for dy in (-hs, hs):
            for dz in (-hs, hs):
                p = c + [dx, dy, dz]
                pts.append(p[:2] - p[2] * np.asarray(sdir[:2]) / sdir[2])
    pts = np.array(pts)
    # convex hull (monotone chain)
    P = sorted(map(tuple, pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])


def poly_dist(P, hull):
    """signed distance (negative inside) of points P (..., 2) to a convex polygon."""
    n = len(hull)
    d = np.full(P.shape[:-1], -np.inf)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        d = np.maximum(d, (P - a) @ nrm)
    return d


def cube_hit(O, D, cube):
    c = np.array(cube["center"], float)
    hs = cube["size"] / 2
    lo, hi = c - hs, c + hs
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - O) / D
        t2 = (hi - O) / D
    tn = np.nanmax(np.minimum(t1, t2), -1)
    tf = np.nanmin(np.maximum(t1, t2), -1)
    return (tf >= np.maximum(tn, 0))


def shadow_masks(cam, sdir, cube, R):
    """per pixel (pixel-centre ray): inside footprint, ring (0.1-0.6 m outside), clean floor (> 0.6 m), cube."""
    O = np.array(cam["loc"], float)
    D = cam_rays(cam, ss=1)[:, :, 0]
    ok, P = floor_hit(O, D, R)
    cub = cube_hit(O, D, cube)
    hull = footprint(sdir, cube)
    sd = poly_dist(P[..., :2], hull)
    inside = ok & ~cub & (sd < -0.05)
    ring = ok & ~cub & (sd > 0.1) & (sd < 0.6)
    clean = ok & ~cub & (sd >= 0.6)
    return inside, ring, clean, cub


def g3(render, ref, cam, sdir, cube, R):
    inside, ring, clean, cub = shadow_masks(cam, sdir, cube, R)
    if inside.sum() < 20 or ring.sum() < 20:
        return dict(ok=None, why="footprint not in view", nin=int(inside.sum())), None
    lr, lR = render @ LUM, np.maximum(ref @ LUM, 1e-6)
    ratio = float((lr[inside].sum() / lR[inside].sum()) / max(lr[ring].sum() / lR[ring].sum(), 1e-9))
    out = g1(render, ref, clean.astype(float))
    smask = (~cub) & (lr / lR < 0.75) & ((inside | ring))
    return dict(ok=bool(ratio <= 0.6 and out["ok"]), ratio=round(ratio, 3), outside_g1=out), smask


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0
