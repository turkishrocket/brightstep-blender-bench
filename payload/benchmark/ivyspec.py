"""ivyspec.py: frozen oracle for Easy Ivy (slot 66). numpy only; never imports bpy or any add-on.

- TUNING: 20 host cases built by code (vertex/face arrays, object matrix, target faces, seed point).
- grade(case, route): C1 adhesion (inside + gap), C2 coverage, C3 leaf facing (info), size facts.
  route = {"stems": [[x, y, z, r], ...] world space, "leaves": [[[x,y,z] x 4], ...] world space}.
- selftest: ideal ivy passes, one-defect mutants fail.

Definitions (SPEC.md "Exact definitions" and "Freeze notes" win on conflict):
  L      = median leaf edge = median sqrt(quad area) over all leaves (route-independent leaf size).
  gap_i  = (distance of stem point i to the host surface) - r_i (stem radius at that point), floored at 0.
  inside = generalised winding number |w| > 0.5 and distance > 1e-5 x host bbox diagonal.
  C1     = 0 stem points inside AND >= 95% of stem points with gap <= 0.1 L.
  C2     = L <= 0.15 m AND >= 90% of 4,000 area-uniform target samples within 0.75 L of a leaf centre.
  C3     = >= 95% of leaves with |leaf normal . host normal at the nearest surface point| >= 0.7 (info only).
Stem points are graded on a seeded subsample of at most 20,000 (seed 6601) when there are more.
"""
import json, math, sys
import numpy as np

SUB_STEMS = 20000
N_COVER = 4000
GAP_K = 0.1        # gap bar in leaf sizes
ATTACH_FRAC = 0.95
COVER_FRAC = 0.90
COVER_K = 0.75     # covered = within 0.75 L of a leaf centre
L_MAX = 0.15
FACE_DOT = 0.7
FACE_FRAC = 0.95
INSIDE_TOL = 1e-5  # x host bbox diagonal

# ---------------------------------------------------------------- primitives (closed, outward, triangles)

def _box(c, s):
    c = np.asarray(c, float); h = np.asarray(s, float) / 2
    v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * h + c
    q = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = []
    for a, b, cc, d in q:
        f += [(a, b, cc), (a, cc, d)]
    return v, np.array(f, int)


def _cyl(c, r0, h, n=32, rings=8, r1=None, noise=0.0, seed=0):
    """Closed (optionally tapered / noisy) cylinder, base at c, axis +Z."""
    r1 = r0 if r1 is None else r1
    rng = np.random.default_rng(seed)
    c = np.asarray(c, float); vs = []
    for k in range(rings + 1):
        t = k / rings; r = r0 + (r1 - r0) * t
        for i in range(n):
            a = 2 * math.pi * i / n
            rr = r * (1 + noise * (rng.random() - 0.5)) if 0 < k < rings or noise else r
            vs.append([c[0] + rr * math.cos(a), c[1] + rr * math.sin(a), c[2] + h * t])
    vs.append([c[0], c[1], c[2]]); vs.append([c[0], c[1], c[2] + h])
    b, tp = len(vs) - 2, len(vs) - 1
    f = []
    for k in range(rings):
        for i in range(n):
            a0 = k * n + i; a1 = k * n + (i + 1) % n; b0 = a0 + n; b1 = a1 + n
            f += [(a0, a1, b1), (a0, b1, b0)]
    for i in range(n):
        f.append((b, (i + 1) % n, i)); f.append((tp, rings * n + i, rings * n + (i + 1) % n))
    return np.array(vs, float), np.array(f, int)


def _cone(c, r, h, n=32, rings=6):
    return _cyl(c, r, h, n, rings, r1=r * 0.02)


def _ico(c, r, sub=2, noise=0.0, seed=0):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        mid = {}; nf = []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = v[a] + v[b]; v.append(p / np.linalg.norm(p)); mid[k] = len(v) - 1
            return mid[k]
        for a, b, cc in f:
            ab, bc, ca = m(a, b), m(b, cc), m(cc, a)
            nf += [(a, ab, ca), (b, bc, ab), (cc, ca, bc), (ab, bc, ca)]
        f = nf
    v = np.array(v)
    if noise:
        rng = np.random.default_rng(seed)
        v = v * (1 + noise * (rng.random(len(v)) - 0.5))[:, None]
    return v * r + np.asarray(c, float), np.array(f, int)


def _torus(c, R, rt, n=48, m=16):
    vs = []
    for i in range(n):
        a = 2 * math.pi * i / n
        for j in range(m):
            b = 2 * math.pi * j / m
            # ring in the XZ plane (standing torus)
            x = (R + rt * math.cos(b)) * math.cos(a); z = (R + rt * math.cos(b)) * math.sin(a); y = rt * math.sin(b)
            vs.append([c[0] + x, c[1] + y, c[2] + z])
    f = []
    for i in range(n):
        for j in range(m):
            a0 = i * m + j; a1 = ((i + 1) % n) * m + j; b0 = i * m + (j + 1) % m; b1 = ((i + 1) % n) * m + (j + 1) % m
            f += [(a0, a1, b1), (a0, b1, b0)]
    v, f = np.array(vs, float), np.array(f, int)
    return _orient(v, f)


def _orient(v, f):
    """Flip all faces if the signed volume is negative (closed component)."""
    a, b, cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, cc)).sum() < 0:
        f = f[:, ::-1]
    return v, f


def _join(parts):
    vs, fs, off = [], [], 0
    for v, f in parts:
        v, f = _orient(v, f)
        vs.append(v); fs.append(f + off); off += len(v)
    return np.vstack(vs), np.vstack(fs)

# ---------------------------------------------------------------- cases

def _rotz(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)


def _case(cid, name, v, f, target_pred, seed_pt, matrix=None, large=False):
    """target_pred(centroid_local, normal_local) -> bool selects target faces (local space)."""
    v, f = np.asarray(v, float), np.asarray(f, int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cen = (a + b + c) / 3; nrm = np.cross(b - a, c - a); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-30
    tgt = [i for i in range(len(f)) if target_pred(cen[i], nrm[i])]
    return {"id": cid, "name": name, "verts": v.tolist(), "faces": f.tolist(), "target": tgt,
            "matrix": (np.eye(4) if matrix is None else matrix).tolist(), "seed_local": list(seed_pt), "large": large}


def _subdiv_box(c, s, step):
    """Box with faces split into ~step-sized quads (so face-based targets and IvyGen's BVH see real faces)."""
    c = np.asarray(c, float); s = np.asarray(s, float); h = s / 2
    vs, fs = [], []
    def face(o, u, w, nu, nw):
        base = len(vs)
        for j in range(nw + 1):
            for i in range(nu + 1):
                vs.append(o + u * i / nu + w * j / nw)
        for j in range(nw):
            for i in range(nu):
                a = base + j * (nu + 1) + i; b = a + 1; d = a + nu + 1; e = d + 1
                fs.extend([(a, b, e), (a, e, d)])
    n = lambda L: max(1, int(round(L / step)))
    X, Y, Z = np.array([s[0], 0, 0]), np.array([0, s[1], 0]), np.array([0, 0, s[2]])
    o = c - h
    face(o, X, Z, n(s[0]), n(s[2]))                       # -Y: u=X, w=Z -> normal X x Z = -Y
    face(o + Y, Z, X, n(s[2]), n(s[0]))                   # +Y
    face(o, Z, Y, n(s[2]), n(s[1]))                       # -X
    face(o + X, Y, Z, n(s[1]), n(s[2]))                   # +X
    face(o, Y, X, n(s[1]), n(s[0]))                       # -Z
    face(o + Z, X, Y, n(s[0]), n(s[1]))                   # +Z
    v, f = np.array(vs), np.array(fs)
    # weld duplicate corner/edge vertices so the mesh is closed
    key = np.round(v * 1e6).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[idx], inv.reshape(-1)[f]


def build_tuning():
    C = []
    ny = lambda nrm: nrm[1] < -0.9   # front (-Y) faces
    # 1 garden wall 3 x 0.25 x 3, target front 2 x 2 m
    v, f = _subdiv_box((0, 0, 1.5), (3, 0.25, 3), 0.25)
    C.append(_case(1, "wall", v, f, lambda c, n: ny(n) and abs(c[0]) <= 1 and c[2] <= 2, (0, -0.125, 0.05)))
    # 2 low wall, whole front
    v, f = _subdiv_box((0, 0, 0.6), (2, 0.3, 1.2), 0.2)
    C.append(_case(2, "low wall", v, f, lambda c, n: ny(n), (0, -0.15, 0.05)))
    # 3 column r 0.25 h 3, band z 0-2 all round
    v, f = _cyl((0, 0, 0), 0.25, 3, 32, 15)
    C.append(_case(3, "column", v, f, lambda c, n: abs(n[2]) < 0.5 and c[2] <= 2, (0.25, 0, 0.05)))
    # 4 tree trunk: tapered, noisy
    v, f = _cyl((0, 0, 0), 0.4, 4, 32, 20, r1=0.25, noise=0.15, seed=6604)
    C.append(_case(4, "tree trunk", v, f, lambda c, n: abs(n[2]) < 0.6 and c[2] <= 2.5, tuple(v[0] + [0, 0, 0.05])))
    # 5 rock r 1
    v, f = _ico((0, 0, 0.8), 1.0, 3, noise=0.25, seed=6605)
    i0 = int(np.argmin(np.abs(v[:, 2] - 0.6) + np.abs(v[:, 1]) + (v[:, 0] < 0) * 9))
    C.append(_case(5, "rock", v, f, lambda c, n: c[2] > 0.6, tuple(v[i0])))
    # 6 statue: pedestal + column + head
    v, f = _join([_subdiv_box((0, 0, 0.5), (1, 1, 1), 0.25), _cyl((0, 0, 1.0), 0.3, 1.2, 32, 6),
                  _ico((0, 0, 2.5), 0.4, 2)])
    C.append(_case(6, "statue", v, f, lambda c, n: c[1] < 0 and c[2] < 2.2 and n[2] < 0.5, (0, -0.5, 0.05)))
    # 7 fence: 5 posts + 2 rails
    parts = [_subdiv_box((x, 0, 0.6), (0.1, 0.1, 1.2), 0.1) for x in (-2, -1, 0, 1, 2)]
    parts += [_subdiv_box((0, -0.075, z), (4.2, 0.05, 0.1), 0.1) for z in (0.4, 0.9)]
    v, f = _join(parts)
    C.append(_case(7, "fence", v, f, lambda c, n: ny(n), (0, -0.05, 0.05)))
    # 8 garden arch
    v, f = _join([_subdiv_box((-0.8, 0, 1.1), (0.2, 0.3, 2.2), 0.2), _subdiv_box((0.8, 0, 1.1), (0.2, 0.3, 2.2), 0.2),
                  _subdiv_box((0, 0, 2.3), (1.8, 0.3, 0.2), 0.2)])
    C.append(_case(8, "garden arch", v, f, lambda c, n: ny(n) or n[0] < -0.9 and c[0] < -0.85, (-0.8, -0.15, 0.05)))
    # 9 L corner wall, inner faces
    v, f = _join([_subdiv_box((0, 0, 1.25), (3, 0.25, 2.5), 0.25), _subdiv_box((1.375, -1.375, 1.25), (0.25, 2.5, 2.5), 0.25)])
    C.append(_case(9, "corner wall", v, f, lambda c, n: (ny(n) and c[0] < 1.2) or (n[0] < -0.9 and c[0] > 1.2), (1.2, -0.2, 0.05)))
    # 10 pillar + overhanging cap: column + cap underside
    v, f = _join([_cyl((0, 0, 0), 0.3, 2.5, 32, 10), _subdiv_box((0, 0, 2.6), (1.2, 1.2, 0.2), 0.2)])
    C.append(_case(10, "pillar with cap", v, f, lambda c, n: (abs(n[2]) < 0.5 and c[2] < 2.45) or (n[2] < -0.9 and c[2] > 2.4),
                   (0.3, 0, 0.05)))
    # 11 standing ring (torus), outer upper half
    v, f = _torus((0, 0, 1.2), 1.0, 0.2)
    C.append(_case(11, "ring", v, f, lambda c, n: c[2] > 1.2 - 0.05 and np.hypot(c[0], c[2] - 1.2) > 1.0, (1.2, 0, 1.2)))
    # 12 dome (sphere r 1.5), upper half
    v, f = _ico((0, 0, 0), 1.5, 3)
    i0 = int(np.argmin(np.abs(v[:, 2]) + np.abs(v[:, 1]) + (v[:, 0] < 0) * 9))
    C.append(_case(12, "dome", v, f, lambda c, n: c[2] > 0, tuple(v[i0])))
    # 13 three steps
    v, f = _join([_subdiv_box((0, -0.75 + 0.5 * k + (1.5 - 0.5 * k) / 2, 0.15 * (k + 1)), (2, 1.5 - 0.5 * k, 0.3 * (k + 1)), 0.2)
                  for k in range(3)])
    C.append(_case(13, "steps", v, f, lambda c, n: n[1] < -0.9 or n[2] > 0.9, (0, -0.75, 0.05)))
    # 14 cone r 1 h 2, side
    v, f = _cone((0, 0, 0), 1.0, 2.0)
    C.append(_case(14, "cone", v, f, lambda c, n: abs(n[2]) < 0.95 and c[2] < 1.6, (1.0, 0, 0.05)))
    # 15 rotated + scaled wall (object transform must be honoured)
    v, f = _subdiv_box((0, 0, 1.0), (2, 0.2, 2), 0.2)
    M = _rotz(30) @ np.diag([1.5, 1, 1, 1]); M[:3, 3] = (3, 2, 0)
    C.append(_case(15, "rotated scaled wall", v, f, lambda c, n: ny(n), (0, -0.1, 0.05), matrix=M))
    # 16-20 large hosts (> 20 m), the buyer complaint "only spawns in small areas on large objects"
    v, f = _subdiv_box((0, 0, 7), (24, 0.5, 14), 1.0)
    C.append(_case(16, "large facade", v, f, lambda c, n: ny(n), (0, -0.25, 0.05), large=True))
    v, f = _subdiv_box((0, 0, 6), (20, 20, 12), 1.0)
    C.append(_case(17, "large building", v, f, lambda c, n: ny(n) or n[0] > 0.9, (10, -10, 0.05), large=True))
    v, f = _ico((0, 0, 0), 11.0, 3, noise=0.2, seed=6618)
    i0 = int(np.argmin(np.abs(v[:, 2]) + np.abs(v[:, 0]) + (v[:, 1] > 0) * 99))
    C.append(_case(18, "large rock", v, f, lambda c, n: c[2] > 0 and c[1] < 0, tuple(v[i0]), large=True))
    v, f = _cyl((0, 0, 0), 3.0, 25, 48, 25)
    C.append(_case(19, "large tower", v, f, lambda c, n: abs(n[2]) < 0.5 and c[2] <= 20, (3.0, 0, 0.05), large=True))
    parts = [_subdiv_box((0, 0, 3), (30, 0.6, 6), 1.0)] + [_subdiv_box((x, -0.8, 2.5), (0.6, 1.0, 5), 0.5)
                                                          for x in (-12, -6, 0, 6, 12)]
    v, f = _join(parts)
    C.append(_case(20, "large buttressed wall", v, f, lambda c, n: n[1] < -0.9 or (abs(n[0]) > 0.9 and c[1] < -0.3),
                   (3, -0.3, 0.05), large=True))
    return C


TUNING = None


def tuning():
    global TUNING
    if TUNING is None:
        TUNING = build_tuning()
    return TUNING

# ---------------------------------------------------------------- geometry

def world(case):
    M = np.asarray(case["matrix"], float)
    v = np.asarray(case["verts"], float)
    return v @ M[:3, :3].T + M[:3, 3], np.asarray(case["faces"], int)


def seed_world(case):
    M = np.asarray(case["matrix"], float)
    return (M[:3, :3] @ np.asarray(case["seed_local"], float) + M[:3, 3]).tolist()


def tri_normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a); area = np.linalg.norm(n, axis=1) / 2
    return n / (2 * area[:, None] + 1e-30), area


def closest_on_tris(p, v, f, chunk=None):
    """Exact unsigned distance and nearest triangle for each point (Ericson's closest point on triangle)."""
    A, B, Cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    chunk = chunk or max(8, int(1.5e6 // max(1, len(f))))
    dist = np.empty(len(p)); tri = np.empty(len(p), int)
    for s in range(0, len(p), chunk):
        P = p[s:s + chunk, None, :]
        ab, ac, ap = B - A, Cc - A, P - A
        d1 = np.einsum("tk,ptk->pt", ab, ap); d2 = np.einsum("tk,ptk->pt", ac, ap)
        bp = P - B; d3 = np.einsum("tk,ptk->pt", ab, bp); d4 = np.einsum("tk,ptk->pt", ac, bp)
        cp = P - Cc; d5 = np.einsum("tk,ptk->pt", ab, cp); d6 = np.einsum("tk,ptk->pt", ac, cp)
        va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
        denom = va + vb + vc; denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
        v_ = vb / denom; w_ = vc / denom
        Q = A + ab * v_[..., None] + ac * w_[..., None]          # interior
        # vertex / edge regions
        def put(mask, q):
            nonlocal Q
            Q = np.where(mask[..., None], q, Q)
        t = np.clip(d1 / np.where(np.abs(d1 - d3) < 1e-300, 1e-300, d1 - d3), 0, 1)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * t[..., None])
        t = np.clip(d2 / np.where(np.abs(d2 - d6) < 1e-300, 1e-300, d2 - d6), 0, 1)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * t[..., None])
        e43, e56 = d4 - d3, d5 - d6
        t = np.clip(e43 / np.where(np.abs(e43 + e56) < 1e-300, 1e-300, e43 + e56), 0, 1)
        put((va <= 0) & (e43 >= 0) & (e56 >= 0), B + (Cc - B) * t[..., None])
        put((d1 <= 0) & (d2 <= 0), np.broadcast_to(A, Q.shape))
        put((d3 >= 0) & (d4 <= d3), np.broadcast_to(B, Q.shape))
        put((d6 >= 0) & (d5 <= d6), np.broadcast_to(Cc, Q.shape))
        dd = np.linalg.norm(P - Q, axis=2)
        k = np.argmin(dd, axis=1)
        tri[s:s + chunk] = k; dist[s:s + chunk] = dd[np.arange(len(k)), k]
    return dist, tri


def winding(p, v, f, chunk=None):
    """Generalised winding number (Jacobson 2013); |w| ~ 1 inside a closed outward mesh, ~ 0 outside."""
    A, B, Cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    chunk = chunk or max(8, int(1.5e6 // max(1, len(f))))
    w = np.empty(len(p))
    for s in range(0, len(p), chunk):
        P = p[s:s + chunk, None, :]
        a, b, c = A - P, B - P, Cc - P
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("ptk,ptk->pt", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ptk,ptk->pt", a, b) * lc + np.einsum("ptk,ptk->pt", b, c) * la \
            + np.einsum("ptk,ptk->pt", c, a) * lb
        w[s:s + chunk] = (2 * np.arctan2(det, den)).sum(axis=1) / (4 * math.pi)
    return w


def sample_faces(v, f, idx, n, seed):
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx, int)
    nrm, area = tri_normals(v, f[idx])
    pick = rng.choice(len(idx), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = v[f[idx[pick], 0]], v[f[idx[pick], 1]], v[f[idx[pick], 2]]
    pts = a * (1 - s)[:, None] + b * (s * (1 - r2))[:, None] + c * (s * r2)[:, None]
    return pts, nrm[pick], area.sum()


def nearest_dist(q, pts, cell):
    """Distance from each q to the nearest of pts, exact when <= cell (else returns inf)."""
    if len(pts) == 0:
        return np.full(len(q), np.inf)
    key = np.floor(pts / cell).astype(np.int64)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    ks = key[order]; ps = pts[order]
    uk, start = np.unique(ks, axis=0, return_index=True)
    end = np.append(start[1:], len(ks))
    lut = {tuple(k): (a, b) for k, a, b in zip(uk.tolist(), start.tolist(), end.tolist())}
    qk = np.floor(q / cell).astype(np.int64)
    out = np.full(len(q), np.inf)
    for i in range(len(q)):
        best = np.inf; kx, ky, kz = qk[i]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    r = lut.get((kx + dx, ky + dy, kz + dz))
                    if r:
                        d = np.min(np.linalg.norm(ps[r[0]:r[1]] - q[i], axis=1))
                        if d < best:
                            best = d
        out[i] = best
    return out

# ---------------------------------------------------------------- grading

def grade(case, route):
    v, f = world(case)
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    stems = np.asarray(route.get("stems") or np.zeros((0, 4)), float).reshape(-1, 4)
    leaves = np.asarray(route.get("leaves") or np.zeros((0, 4, 3)), float).reshape(-1, 4, 3)
    res = {"case": case["id"], "name": case["name"], "n_stem_points": int(len(stems)), "n_leaves": int(len(leaves))}
    # leaf size
    if len(leaves):
        d1 = leaves[:, 2] - leaves[:, 0]; d2 = leaves[:, 3] - leaves[:, 1]
        qa = 0.5 * np.linalg.norm(np.cross(d1, d2), axis=1)
        L = float(np.median(np.sqrt(qa)))
        lc = leaves.mean(axis=1)
        ln = np.cross(d1, d2); ln /= np.linalg.norm(ln, axis=1)[:, None] + 1e-30
    else:
        L, lc, ln = float("nan"), np.zeros((0, 3)), np.zeros((0, 3))
    res["leaf_size_L"] = L
    # C1
    if len(stems) == 0 or not np.isfinite(L):
        res.update(C1=False, C1_note="no stems or no leaves")
    else:
        sel = stems
        if len(stems) > SUB_STEMS:
            sel = stems[np.random.default_rng(6601).choice(len(stems), SUB_STEMS, replace=False)]
        d, _ = closest_on_tris(sel[:, :3], v, f)
        w = winding(sel[:, :3], v, f)
        inside = (np.abs(w) > 0.5) & (d > INSIDE_TOL * diag)
        gap = np.maximum(d - sel[:, 3], 0)
        frac = float(np.mean(gap <= GAP_K * L))
        res.update(C1_inside=int(inside.sum()), C1_attached_frac=frac, C1_gap_p50=float(np.median(gap)),
                   C1_gap_p95=float(np.quantile(gap, 0.95)), C1_graded_points=int(len(sel)),
                   C1=bool(inside.sum() == 0 and frac >= ATTACH_FRAC))
    # C2
    pts, pn, tarea = sample_faces(v, f, case["target"], N_COVER, 6602 + case["id"])
    pv = winding(pts + pn * 1e-4 * max(1.0, diag / 10), v, f)
    keep = np.abs(pv) <= 0.5                       # drop target samples buried inside another component
    pts = pts[keep]
    res["target_area_m2"] = float(tarea)
    if len(lc) and np.isfinite(L) and L > 0:
        nd = nearest_dist(pts, lc, COVER_K * L)
        cov = float(np.mean(nd <= COVER_K * L))
    else:
        cov = 0.0
    res.update(C2_coverage=cov, C2_samples=int(len(pts)), C2=bool(np.isfinite(L) and L <= L_MAX and cov >= COVER_FRAC))
    # C3 (info)
    if len(lc):
        sub = np.arange(len(lc))
        if len(lc) > SUB_STEMS:
            sub = np.random.default_rng(6603).choice(len(lc), SUB_STEMS, replace=False)
        _, t = closest_on_tris(lc[sub], v, f)
        hn, _ = tri_normals(v, f[t])
        dots = np.abs(np.einsum("ij,ij->i", hn, ln[sub]))
        res.update(C3_facing_frac=float(np.mean(dots >= FACE_DOT)), C3=bool(np.mean(dots >= FACE_DOT) >= FACE_FRAC))
    else:
        res.update(C3=False)
    res["pass_C1_C2"] = bool(res["C1"] and res["C2"])
    return res

# ---------------------------------------------------------------- self-test

def ideal_route(case, L=0.05, r=0.002, seed=1):
    """Ideal ivy: stems on the target at gap 0 (centre at r), tangent leaves covering the target."""
    v, f = world(case)
    _, area = tri_normals(v, f[np.asarray(case["target"])])
    nl = int(3 * area.sum() / (L * L)) + 50
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    def exposed(p, n):
        k = np.abs(winding(p + n * 1e-4 * max(1.0, diag / 10), v, f)) <= 0.5
        return p[k], n[k]
    p, n = exposed(*sample_faces(v, f, case["target"], nl, 7000 + seed)[:2])
    t1 = np.cross(n, [0.0, 0.0, 1.0]); bad = np.linalg.norm(t1, axis=1) < 1e-3
    t1[bad] = np.cross(n[bad], [1.0, 0.0, 0.0]); t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(n, t1)
    c = p + n * 0.2 * L; h = L / 2
    leaves = np.stack([c - h * t1 - h * t2, c + h * t1 - h * t2, c + h * t1 + h * t2, c - h * t1 + h * t2], 1)
    ps, pn2 = exposed(*sample_faces(v, f, case["target"], min(nl, 6000), 8000 + seed)[:2])
    stems = np.hstack([ps + pn2 * r, np.full((len(ps), 1), r)])
    # Ruling 22 Dec 21:45: at a crease (statue head meets column) the r offset can land inside the other part;
    # the ideal route drops such stem points (an ideal ivy would route round them). grade() is unchanged.
    keep = np.abs(winding(stems[:, :3], v, f)) <= 0.5
    stems, ps, pn2 = stems[keep], ps[keep], pn2[keep]
    return {"stems": stems.tolist(), "leaves": leaves.tolist()}, (ps, pn2)


def mutants(case, route, aux):
    st = np.asarray(route["stems"]); lv = np.asarray(route["leaves"]); ps, pn = aux
    L = 0.05
    m = {}
    a = st.copy(); a[0, :3] = ps[0] - pn[0] * 0.01; m["one stem point 1 cm inside"] = {"stems": a, "leaves": lv}
    a = st.copy(); k = int(0.06 * len(a)) + 1; a[:k, :3] += pn[:k] * 0.2 * L
    m["6% of stems floating 0.2 L"] = {"stems": a, "leaves": lv}
    c = lv.mean(1); v, f = world(case); _, area = tri_normals(v, f[np.asarray(case["target"])])
    lo, hi = np.quantile(c, 0.0, axis=0), np.quantile(c, 1.0, axis=0); ax = int(np.argmax(hi - lo))
    cut = np.quantile(c[:, ax], 0.15)
    m["leaves missing on 15% of the target"] = {"stems": st, "leaves": lv[c[:, ax] > cut]}
    sc = 0.17 / L; big = c[:, None, :] + (lv - c[:, None, :]) * sc
    m["leaf size 0.17 m (over cap)"] = {"stems": st, "leaves": big}
    m["no leaves"] = {"stems": st, "leaves": np.zeros((0, 4, 3))}
    M = np.asarray(case["matrix"])
    if not np.allclose(M, np.eye(4)):
        Mi = np.linalg.inv(M)
        loc = lambda x: x @ Mi[:3, :3].T + Mi[:3, 3]
        a = st.copy(); a[:, :3] = loc(a[:, :3])
        m["object matrix ignored"] = {"stems": a, "leaves": loc(lv.reshape(-1, 3)).reshape(-1, 4, 3)}
    return m


def selftest(ids):
    ok = True
    for c in tuning():
        if c["id"] not in ids:
            continue
        L = 0.05 if not c["large"] else 0.12
        r, aux = ideal_route(c, L=L)
        g = grade(c, r)
        line = "case %2d %-22s ideal C1=%s C2=%s (cov %.3f, attached %.3f, L %.3f)" % (
            c["id"], c["name"], g["C1"], g["C2"], g["C2_coverage"], g.get("C1_attached_frac", 0), g["leaf_size_L"])
        ok &= g["pass_C1_C2"]
        print(line, "" if g["pass_C1_C2"] else "  <-- IDEAL FAILS", flush=True)
        if c["large"]:
            continue
        for name, mr in mutants(c, r, aux).items():
            mr = {"stems": np.asarray(mr["stems"]).tolist(), "leaves": np.asarray(mr["leaves"]).tolist()}
            gm = grade(c, mr)
            caught = not gm["pass_C1_C2"]
            ok &= caught
            print("   mutant %-38s caught=%s" % (name, caught), flush=True)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        ids = [int(x) for x in sys.argv[2:]] or list(range(1, 21))
        sys.exit(0 if selftest(ids) else 1)
    if sys.argv[1:2] == ["cases"]:
        for c in tuning():
            v, f = world(c)
            _, a = tri_normals(v, f[np.asarray(c["target"])])
            print(c["id"], c["name"], len(v), "verts", len(f), "tris", "target %.2f m2" % a.sum(),
                  "bbox", np.round(v.max(0) - v.min(0), 2).tolist())
