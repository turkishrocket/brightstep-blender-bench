# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Brightstep Tech Inc.
"""Easy Ivy core: a seeded surface walk over the target faces of a read-only copy of the host.

Pure mathutils + numpy (both ship with Blender); never imports an operator, never touches the host datablock.
Input is world-space triangles; output is stem polylines (point, radius) and leaf quads (4 corners).

How it works (BRIEF "How"):
- Every stem point is snapped to the nearest point of the target surface (BVH nearest) and offset by exactly its
  radius along that face's normal, so the stem touches the surface and never floats.
- A point that would end inside the host (a buried face of a joined host, thin parts) ends the stem there
  (ray parity per loose part).
- Growth: stems start at uncovered spots (lowest first, so ivy climbs), walk on the surface with a seeded wander
  and an upward pull, put tangent leaves left and right, and new stems start until the target is covered.
"""
import math
import random

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

DENSITY_GOAL = {"LIGHT": 0.45, "MEDIUM": 0.75, "FULL": 0.99}
RAY_DIR = Vector((0.5773, 0.5774, 0.5776)).normalized()


def _parts(nv, tris):
    """Loose parts: union-find over triangle vertices -> part id per triangle."""
    parent = np.arange(nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in tris:
        ra, rb, rc = find(a), find(b), find(c)
        if rb != ra:
            parent[rb] = ra
        if rc != ra:
            parent[find(rc)] = ra
    roots = np.array([find(t[0]) for t in tris])
    _, pid = np.unique(roots, return_inverse=True)
    return pid


def orient_outward(v, t):
    """Flip every closed loose part whose signed volume is negative (faces pointing inward), so 'outside' comes
    from the geometry, not from the user's face normals. Open parts are left as they are."""
    t = np.array(t, int)
    if len(t) == 0:
        return t
    pid = _parts(len(v), [tuple(x) for x in t.tolist()])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    for k in range(int(pid.max()) + 1):
        idx = np.nonzero(pid == k)[0]
        e = np.sort(np.concatenate([t[idx][:, [0, 1]], t[idx][:, [1, 2]], t[idx][:, [2, 0]]]), axis=1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        closed = bool(np.all(cnt == 2))
        if closed and vol6[idx].sum() < 0:
            t[idx] = t[idx][:, ::-1]
    return t


class Host:
    """Read-only world-space copy of the host mesh with BVHs for nearest point and inside tests."""

    def __init__(self, verts, tris, target):
        self.v = np.asarray(verts, float)
        self.t = np.asarray(tris, int)
        self.target = np.asarray(target, int)
        V = [Vector(p) for p in self.v.tolist()]
        T = [tuple(x) for x in self.t.tolist()]
        self.bvh = BVHTree.FromPolygons(V, T, all_triangles=True)
        self.tbvh = BVHTree.FromPolygons(V, [T[i] for i in self.target.tolist()], all_triangles=True)
        lo, hi = self.v.min(0), self.v.max(0)
        self.diag = float(np.linalg.norm(hi - lo)) or 1.0
        self.eps = 1e-6 * self.diag
        pid = _parts(len(self.v), T)
        self.parts = []
        for k in range(int(pid.max()) + 1):
            idx = np.nonzero(pid == k)[0]
            sub = self.t[idx]
            pv = self.v[np.unique(sub)]
            self.parts.append((BVHTree.FromPolygons(V, [T[i] for i in idx.tolist()], all_triangles=True),
                               Vector(pv.min(0).tolist()), Vector(pv.max(0).tolist())))

    def _parity(self, bvh, p):
        o = p.copy(); n = 0
        for _ in range(64):
            hit = bvh.ray_cast(o, RAY_DIR)
            if hit[0] is None:
                break
            n += 1
            o = hit[0] + RAY_DIR * self.eps
        return n % 2 == 1

    def inside(self, p):
        """True if p is inside any loose part of the host (each part tested alone, so overlaps count)."""
        for bvh, lo, hi in self.parts:
            if lo.x <= p.x <= hi.x and lo.y <= p.y <= hi.y and lo.z <= p.z <= hi.z:
                if self._parity(bvh, p):
                    return True
        return False

    def target_samples(self, spacing, rng):
        """Area-uniform samples on the target (numpy), buried ones dropped. Returns points, normals, area."""
        a, b, c = (self.v[self.t[self.target, k]] for k in range(3))
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1) / 2
        nrm = cr / (2 * area[:, None] + 1e-30)
        total = float(area.sum())
        if not np.isfinite(total) or total <= 1e-12:
            return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
        keep_t = area > 1e-14
        a, b, c, area, nrm = a[keep_t], b[keep_t], c[keep_t], area[keep_t], nrm[keep_t]
        total = float(area.sum())
        n = int(min(3_000_000, max(200, total / (spacing * spacing))))
        pick = rng.choice(len(area), size=n, p=area / total)
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        pts = a[pick] * (1 - s)[:, None] + b[pick] * (s * (1 - r2))[:, None] + c[pick] * (s * r2)[:, None]
        nn = nrm[pick]
        if len(self.parts) > 1:  # samples on faces buried inside another part are not visible: skip them
            off = 1e-4 * max(1.0, self.diag / 10)
            keep = np.ones(n, bool)
            for i in range(n):
                if self.inside(Vector((pts[i] + nn[i] * off).tolist())):
                    keep[i] = False
            pts, nn = pts[keep], nn[keep]
        return pts, nn, total


def _tangent_up(n, rnd):
    up = Vector((0.0, 0.0, 1.0))
    d = up - n * up.dot(n)
    if d.length < 0.3:  # floor / tread / ceiling: no "up", pick a seeded direction in the plane
        t = n.orthogonal().normalized()
        a = rnd.random() * 2 * math.pi
        d = t * math.cos(a) + n.cross(t) * math.sin(a)
    return d.normalized()


def _near_stem(grid, q, rmax, cell):
    kx, ky, kz = int(q.x // cell), int(q.y // cell), int(q.z // cell)
    best, bd = None, rmax * rmax
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for pt in grid.get((kx + dx, ky + dy, kz + dz), ()):
                    d = (pt[0] - q.x) ** 2 + (pt[1] - q.y) ** 2 + (pt[2] - q.z) ** 2
                    if d < bd:
                        best, bd = pt, d
    return best


def grow(verts, tris, target, leaf=0.06, density="FULL", seed=0, stem_r=0.0, max_leaves=3_000_000, start=None):
    """Grow ivy over `target` triangles. Returns dict(stems=[[(x,y,z,r),...],...], leaves=[(c0,c1,c2,c3),...],
    covered=float, area=float)."""
    verts = np.asarray(verts, float)
    tris = orient_outward(verts, tris)
    host = Host(verts, tris, target)
    L = float(leaf)
    r = float(stem_r) if stem_r > 0 else max(0.0008, 0.05 * L)
    h = 0.5 * L                      # stem step
    reach = 0.72 * L                 # own cover radius (the frozen oracle uses 0.75 L; keep a margin)
    goal = DENSITY_GOAL.get(density, 0.99)
    rnd = random.Random(seed * 7919 + 6611)
    rng = np.random.default_rng(seed * 7919 + 6612)
    pts, nrm, area = host.target_samples(0.5 * L, rng)
    ns = len(pts)
    if ns == 0:
        return {"stems": [], "leaves": [], "covered": 0.0, "area": area}
    kd = KDTree(ns)
    for i, p in enumerate(pts.tolist()):
        kd.insert(p, i)
    kd.balance()
    covered = bytearray(ns)
    ncov = 0
    if start is not None:   # grow from a point (3D cursor): nearest spots first
        order = np.argsort(np.linalg.norm(pts - np.asarray(start, float), axis=1) + rng.random(ns) * 0.1)
    else:
        order = np.argsort(pts[:, 2] + rng.random(ns) * 0.5)   # lowest first (ivy climbs), seeded jitter
    stems, leaves = [], []
    grid, cell = {}, 3.0 * L          # stem points by cell, for branching
    stem_k, leaf_k = [], []          # (walk number, step) per stem line / leaf, for the growth animation
    walks = 0
    max_steps = int(max(20, 3.0 / h))
    tbvh = host.tbvh
    multi = len(host.parts) > 1
    half = 0.5 * L

    def safe(p):
        if multi:
            return not host.inside(p)
        d = host.bvh.find_nearest(p)
        if d[0] is not None and d[3] < 0.5 * r:
            return not host.inside(p)
        return True

    for si in order.tolist():
        if covered[si]:
            continue
        if ncov >= goal * ns or len(leaves) >= max_leaves:
            break
        q = Vector(pts[si].tolist()); n = Vector(nrm[si].tolist())
        d = _tangent_up(n, rnd)
        line = []
        walks += 1
        # branching look: a new stem starts from the nearest existing stem point close by (if any)
        par = _near_stem(grid, q, 3.0 * L, cell)
        if par is not None:
            line.append(par)
        side = 1 if rnd.random() < 0.5 else -1
        idle = 0
        for _ in range(max_steps):
            p = q + n * r
            if not safe(p):
                break
            line.append((p.x, p.y, p.z, r))
            # leaf on alternating sides, snapped to the target and tangent to it
            s = n.cross(d).normalized() * side
            side = -side
            hit = tbvh.find_nearest(q + s * (0.42 * L) + d * (0.1 * L))
            new = 0
            if hit[0] is not None and hit[3] < 0.5 * L:
                ql, nl = hit[0], hit[1]
                c = ql + nl * (1.5 * r)
                hn = host.bvh.find_nearest(c)[1]
                if hn is not None and abs(hn.dot(nl)) < 0.75:
                    hit = (None,)          # on a convex edge the leaf would face the other side: skip it (C3)
            if hit[0] is not None and hit[3] < 0.5 * L:
                ang = rnd.uniform(-0.6, 0.6)
                ax = (s * math.cos(ang) + d * math.sin(ang))
                ax = (ax - nl * ax.dot(nl)).normalized()
                ay = nl.cross(ax)
                leaf_k.append((walks, len(line) - 1))
                leaves.append(((c - ax * half - ay * half)[:], (c + ax * half - ay * half)[:],
                               (c + ax * half + ay * half)[:], (c - ax * half + ay * half)[:]))
                for _co, i, _dist in kd.find_range(c, reach):
                    if not covered[i]:
                        covered[i] = 1; new += 1
                ncov += new
            if not covered[si]:
                covered[si] = 1; ncov += 1
            idle = idle + 1 if new == 0 else 0
            if idle >= 4:
                break
            # step: wander + upward pull, then snap back onto the target surface
            w = n.orthogonal().normalized()
            a = rnd.random() * 2 * math.pi
            jitter = (w * math.cos(a) + n.cross(w) * math.sin(a)) * 0.35
            up = Vector((0.0, 0.0, 1.0)); upt = up - n * up.dot(n)
            d2 = d + jitter + upt * 0.25
            d2 = d2 - n * d2.dot(n)
            if d2.length < 1e-9:
                break
            d2.normalize()
            nxt = tbvh.find_nearest(q + d2 * h)
            if nxt[0] is None or nxt[3] > 0.6 * h:
                break                                     # walked off the target
            step = nxt[0] - q
            if step.length < 0.25 * h:
                break                                     # stuck in a corner
            q, n = nxt[0], nxt[1]
            d = step - n * step.dot(n)
            d = d.normalized() if d.length > 1e-9 else d2
        if len(line) >= 2:
            stems.append(line)
            stem_k.append(walks)
            for pt in line:
                grid.setdefault((int(pt[0] // cell), int(pt[1] // cell), int(pt[2] // cell)), []).append(pt)
    # growth time 0..1: walks start in order (lowest first), each walk then grows along its length
    W = max(1, walks); S = float(max_steps)
    stem_t = [[0.8 * (k - 1) / W + 0.2 * i / S for i in range(len(line))] for k, line in zip(stem_k, stems)]
    leaf_t = [0.8 * (k - 1) / W + 0.2 * (i + 1) / S for k, i in leaf_k]
    return {"stems": stems, "leaves": leaves, "covered": ncov / ns, "area": area, "stem_r": r,
            "stem_t": stem_t, "leaf_t": leaf_t}
