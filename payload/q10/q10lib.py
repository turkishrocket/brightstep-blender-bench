# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 (independent QA, 2026-12-19) helpers: print metrics (3D-Print Toolbox tests), STL round trip, per-part
# bevel measurement, geometry hash, image lists (tuning / dir / own) and 6 own "real-looking" logos made here.
import hashlib, json, math, os, struct, sys
import bpy, bmesh
import numpy as np
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics_bm(bm):
    m = {"verts": len(bm.verts), "faces": len(bm.faces), "tris": sum(len(f.verts) - 2 for f in bm.faces),
         "nonmanifold_edges": sum(1 for e in bm.edges if len(e.link_faces) != 2),
         "loose_verts": sum(1 for v in bm.verts if not v.link_faces),
         "nonmanifold_verts": sum(1 for v in bm.verts if not v.is_manifold)}
    t = bm.copy(); bmesh.ops.triangulate(t, faces=t.faces[:]); t.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(t, epsilon=0.00001)  # as the 3D-Print Toolbox
    m["self_intersect_faces"] = len({i for p in tree.overlap(tree) for i in p})
    try:
        m["volume"] = round(t.calc_volume(signed=True), 10)
    except Exception:
        m["volume"] = None
    t.free()
    m["watertight"] = m["nonmanifold_edges"] == 0 and m["loose_verts"] == 0 and m["nonmanifold_verts"] == 0
    m["clean"] = m["watertight"] and m["self_intersect_faces"] == 0
    return m


def metrics(me):
    bm = bmesh.new(); bm.from_mesh(me)
    raw = metrics_bm(bm)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    mg = metrics_bm(bm); bm.free()
    return raw, mg


def parts_round(me, depth, bevel):
    """Per connected part: rounded height at the top rim (0 = straight walls). Expected off0 as the add-on clamps it."""
    bm = bmesh.new(); bm.from_mesh(me); bm.normal_update()
    bm.verts.ensure_lookup_table()
    parent = list(range(len(bm.verts)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for e in bm.edges:
        a, b = find(e.verts[0].index), find(e.verts[1].index)
        if a != b:
            parent[a] = b
    zmax = {}; slant_minz = {}
    for v in bm.verts:
        r = find(v.index); zmax[r] = max(zmax.get(r, -1e9), v.co.z)
    zmin = {}
    for v in bm.verts:
        r = find(v.index); zmin[r] = min(zmin.get(r, 1e9), v.co.z)
    for f in bm.faces:
        nz = abs(f.normal.z)
        if 0.02 < nz < 0.98:
            for v in f.verts:
                r = find(v.index)
                if v.co.z > (zmax[r] + zmin[r]) / 2:
                    slant_minz[r] = min(slant_minz.get(r, 1e9), v.co.z)
    bm.free()
    off0 = min(bevel, 0.45 * (depth + 2 * bevel)) if bevel > 0 else 0.0
    full = red = none = 0; rs = []
    for r in zmax:
        rd = zmax[r] - slant_minz[r] if r in slant_minz else 0.0
        rs.append(rd)
        if off0 == 0:
            continue
        if rd >= 0.97 * off0:
            full += 1
        elif rd > 1e-9:
            red += 1
        else:
            none += 1
    return {"parts": len(zmax), "full": full, "reduced": red, "straight": none, "off0": off0,
            "round_min": min(rs) if rs else None, "round_max": max(rs) if rs else None}


def stl_tris_bbox(p):
    b = open(p, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("x", "<u2")]))
    v = a["v"].reshape(-1, 3)
    ext = (v.max(0) - v.min(0)).tolist() if n else [0, 0, 0]
    return n, [round(x, 6) for x in ext], len(b) == 84 + 50 * n


def select_only(o):
    for x in bpy.context.view_layer.objects:
        x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o


def stl_roundtrip(objs, tmp):
    """Export the traced objects together (as a seller would), re-import, check the imported mesh."""
    for x in bpy.context.view_layer.objects:
        x.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    p = os.path.join(tmp, "rt.stl")
    bpy.ops.wm.stl_export(filepath=p, export_selected_objects=True)
    n, ext, okfile = stl_tris_bbox(p)
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=p)
    new = [x for x in bpy.data.objects if x not in before]
    res = {"stl_tris": n, "stl_extent": ext, "file_ok": okfile, "imported": len(new)}
    raw, mg = metrics(new[0].data)
    res["import_raw"] = {k: raw[k] for k in ("tris", "nonmanifold_edges", "self_intersect_faces", "watertight", "clean", "volume")}
    res["import_merged"] = {k: mg[k] for k in ("nonmanifold_edges", "self_intersect_faces", "watertight", "clean")}
    for x in new:
        bpy.data.objects.remove(x)
    return res


def geo_hash(objs):
    h = hashlib.sha256()
    for o in sorted(objs, key=lambda o: o.name):
        h.update(o.type.encode())
        h.update(repr([round(v, 9) for v in o.matrix_world.translation]).encode())
        if o.type == "MESH":
            me = o.data
            co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
            h.update(np.round(co, 9).tobytes())
            for p in me.polygons:
                h.update(bytes(str(tuple(p.vertices)), "ascii"))
        elif o.type == "CURVE":
            cu = o.data
            h.update(repr((cu.extrude, cu.bevel_depth, cu.bevel_resolution, cu.fill_mode, cu.offset)).encode())
            for sp in cu.splines:
                for bp in sp.bezier_points:
                    h.update(np.round(np.array([*bp.co, *bp.handle_left, *bp.handle_right]), 9).tobytes())
                h.update(b"|")
        if o.active_material:
            h.update(repr([round(c, 6) for c in o.active_material.diffuse_color]).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- images
def save_rgb(rgb, path, fmt="PNG", quality=90):
    H, W = rgb.shape[:2]
    img = bpy.data.images.new("q10_src", W, H, alpha=False)
    img.pixels.foreach_set(np.concatenate([np.clip(rgb[::-1], 0, 1), np.ones((H, W, 1))], 2).astype(np.float32).ravel())
    sc = bpy.context.scene
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    sc.view_settings.exposure = 0; sc.view_settings.gamma = 1
    st = sc.render.image_settings; st.color_mode = "RGB"; st.color_depth = "8"
    if fmt == "JPEG":
        st.file_format = "JPEG"; st.quality = quality
    else:
        st.file_format = "PNG"; st.compression = 15
    img.save_render(path, scene=sc); bpy.data.images.remove(img)


def _grid(W, H, ss=2):
    y, x = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32)
    return (x + .5) / ss / W, (y + .5) / ss / H


def _down(m, ss=2):
    H, W = m.shape[0] // ss, m.shape[1] // ss
    return m.reshape(H, ss, W, ss).mean((1, 3))


def _blur(a, r):
    for ax in (0, 1):
        k = np.ones(2 * r + 1) / (2 * r + 1)
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), ax, a)
    return a


def _stroke(W, H, pts, wpx, ss=2):
    """Mask of a polyline (pts in 0..1) of width wpx (scalar or per point), drawn as discs."""
    m = np.zeros((H * ss, W * ss), bool)
    yy, xx = np.mgrid[-40:41, -40:41]
    wv = np.broadcast_to(np.asarray(wpx, float), (len(pts),))
    for (x, y), w in zip(pts, wv):
        r = w * ss / 2; cx, cy = x * W * ss, y * H * ss
        R = int(math.ceil(r)) + 1
        x0, y0 = int(cx) - R, int(cy) - R
        sub = (xx[40 - R:41 + R, 40 - R:41 + R] + int(cx) - cx) ** 2 + (yy[40 - R:41 + R, 40 - R:41 + R] + int(cy) - cy) ** 2 <= r * r
        ys, xs = slice(max(0, y0 + R - R), 0), None
        Y0, X0 = max(0, int(cy) - R), max(0, int(cx) - R)
        Y1, X1 = min(H * ss, int(cy) + R + 1), min(W * ss, int(cx) + R + 1)
        if Y1 <= Y0 or X1 <= X0:
            continue
        m[Y0:Y1, X0:X1] |= sub[Y0 - (int(cy) - R):Y1 - (int(cy) - R), X0 - (int(cx) - R):X1 - (int(cx) - R)]
    return m


def own_images(tmp):
    """6 own logos (made here, public domain): badge with thin ring + small letter bars, red rubber stamp scan
    (rotated, ink holes, paper, JPEG), thin script monogram, paw + leaf with vein holes, phone photo of a cup sign
    (light falloff, skew, noise, JPEG), two-colour shield."""
    rng = np.random.default_rng(1219)
    out = []
    # 1 badge
    W = H = 1200; x, y = _grid(W, H); r = np.hypot(x - .5, y - .5); a = np.arctan2(y - .5, x - .5)
    ink = ((r < .46) & (r > .41)) | ((r < .335) & (r > .33)) | ((r < .345) & (r > .30) & False)
    star = np.zeros_like(ink)
    k = 5; rr = .18 * (0.55 + 0.45 * np.cos(k * a)) ** 2 + .07
    ink |= r < rr * (r < .3)
    for i in range(22):  # letters around the arc: short bars 6-10 px wide
        t = -2.6 + i * 0.12
        if 0.3 < (t % (2 * math.pi)) < 2.8:
            continue
        cx, cy = .5 + .375 * math.cos(t), .5 + .375 * math.sin(t)
        ink |= (np.abs((x - cx) * math.cos(t) + (y - cy) * math.sin(t)) < .022) & \
               (np.abs(-(x - cx) * math.sin(t) + (y - cy) * math.cos(t)) < (.004 if i % 3 else .007))
    g = 1 - _down(ink.astype(np.float32)) * 0.92
    p = os.path.join(tmp, "own1_badge_thin.png"); save_rgb(np.repeat(g[..., None], 3, 2), p); out.append(p)
    # 2 stamp scan
    W, H = 1600, 1100; x, y = _grid(W, H); ang = math.radians(3.5)
    u = (x - .5) * math.cos(ang) - (y - .5) * math.sin(ang) * H / W + .5
    v = (x - .5) * math.sin(ang) * W / H + (y - .5) * math.cos(ang) + .5
    border = ((np.abs(u - .5) < .44) & (np.abs(v - .5) < .40)) & ~((np.abs(u - .5) < .41) & (np.abs(v - .5) < .355))
    inner = ((np.abs(u - .5) < .395) & (np.abs(v - .5) < .34)) & ~((np.abs(u - .5) < .388) & (np.abs(v - .5) < .332))
    letters = np.zeros_like(border)
    for i in range(7):
        x0 = .17 + i * .1
        letters |= (u > x0) & (u < x0 + .07) & (v > .36) & (v < .55) & ~((u > x0 + .02) & (u < x0 + .05) & (v > .40) & (v < .51))
    for i in range(11):
        x0 = .2 + i * .056
        letters |= (u > x0) & (u < x0 + .03) & (v > .62) & (v < .68)
    ink = border | inner | letters
    m = _down(ink.astype(np.float32))
    m = _blur(m, 1) * (rng.random(m.shape) > 0.06)
    paper = np.dstack([0.95 + 0.02 * rng.standard_normal(m.shape), 0.92 + 0.02 * rng.standard_normal(m.shape),
                       0.84 + 0.02 * rng.standard_normal(m.shape)])
    col = np.array([0.72, 0.12, 0.14])
    rgb = paper * (1 - m[..., None] * 0.85) + col * m[..., None] * 0.85
    rgb[:, :40] *= np.linspace(0.6, 1, 40)[None, :, None]
    p = os.path.join(tmp, "own2_stamp_scan.jpg"); save_rgb(rgb, p, "JPEG", 60); out.append(p)
    # 3 thin script monogram
    W = H = 1000
    t = np.linspace(0, 2 * math.pi, 3000)
    pts = np.c_[.5 + .32 * np.sin(2 * t + .3), .5 + .3 * np.sin(3 * t)]
    w = 2.5 + 3.5 * (0.5 + 0.5 * np.sin(5 * t))
    ink = _stroke(W, H, pts, w)
    t2 = np.linspace(0, 1, 800)
    ink |= _stroke(W, H, np.c_[.2 + .6 * t2, .86 + .03 * np.sin(t2 * 18)], 3.0)
    x, y = _grid(W, H)
    for cx in (.3, .5, .7):
        ink |= (x - cx) ** 2 + (y - .12) ** 2 < .012 ** 2
    g = 1 - _down(ink.astype(np.float32)) * .95
    p = os.path.join(tmp, "own3_script_thin.png"); save_rgb(np.repeat(g[..., None], 3, 2), p); out.append(p)
    # 4 paw + leaf with vein holes
    W = H = 900; x, y = _grid(W, H)
    ink = ((x - .32) / .16) ** 2 + ((y - .62) / .13) ** 2 < 1
    for cx, cy in ((.16, .42), (.26, .3), (.4, .3), (.49, .42)):
        ink |= ((x - cx) / .055) ** 2 + ((y - cy) / .07) ** 2 < 1
    lx, ly = x - .74, y - .5
    leaf = (lx / .17) ** 2 + (ly / .36) ** 2 < 1
    veins = (np.abs(lx) < .006) & (np.abs(ly) < .3)
    for k in range(-4, 5):
        veins |= (np.abs(ly - k * .06 - np.abs(lx) * .8) < .005) & (np.abs(lx) < .12) & (np.abs(lx) > .01)
    ink |= leaf & ~veins
    g = 1 - _down(ink.astype(np.float32)) * .97
    p = os.path.join(tmp, "own4_paw_leaf.png"); save_rgb(np.repeat(g[..., None], 3, 2), p); out.append(p)
    # 5 phone photo of a cup sign
    W, H = 2000, 1500; x, y = _grid(W, H, 1)
    u = (x - .5) / (1 - .12 * (y - .5)) + .5 + .04 * (y - .5); v = y
    cup = (np.abs(u - .45) < .16) & (v > .4) & (v < .78)
    cup |= (np.hypot(u - .63, v - .55) < .09) & (np.hypot(u - .63, v - .55) > .05)
    cup |= (np.abs(u - .45) < .22) & (v > .8) & (v < .83)
    for k in range(3):
        cup |= (np.abs(u - (.36 + k * .09) - .02 * np.sin(v * 60)) < .012) & (v > .15) & (v < .34)
    m = _blur(cup.astype(np.float32), 2)
    light = 0.55 + 0.4 * (1 - np.hypot(x - .3, y - .25))
    base = np.dstack([0.93 * light, 0.9 * light, 0.86 * light])
    ink = np.array([0.12, 0.09, 0.08])
    rgb = base * (1 - m[..., None]) + ink * m[..., None] + 0.03 * rng.standard_normal((H, W, 1))
    p = os.path.join(tmp, "own5_phone_cup.jpg"); save_rgb(rgb, p, "JPEG", 75); out.append(p)
    # 6 two-colour shield
    W = H = 1024; x, y = _grid(W, H)
    sh = (np.abs(x - .5) < .34 * np.clip(1.25 - (y - .1) * 1.1, 0, 1)) & (y > .1) & (y < .92) & \
         ((y < .55) | (np.abs(x - .5) < .34 * (1 - (y - .55) / .37)))
    chev = (np.abs(y - .45 - .5 * np.abs(x - .5)) < .06) & (np.abs(x - .5) < .24)
    gap = (np.abs(y - .45 - .5 * np.abs(x - .5)) < .075) & (np.abs(x - .5) < .26)
    bars = np.zeros_like(sh)
    for i in range(6):
        bars |= (x > .3 + i * .07) & (x < .34 + i * .07) & (y > .68) & (y < .73)
    navy = _down((sh & ~gap & ~bars).astype(np.float32)); org = _down(chev.astype(np.float32))
    rgb = np.ones((H, W, 3)) * (1 - navy[..., None] - org[..., None]) + np.array([.1, .15, .35]) * navy[..., None] + \
        np.array([.95, .5, .1]) * org[..., None]
    p = os.path.join(tmp, "own6_shield_2col.png"); save_rgb(rgb, p); out.append(p)
    return out


def image_list(kind, arg, tmp):
    """kind tuning: '0,1,..' -> generated benchmark images; dir: folder of png/jpg; own: the 6 own logos."""
    if kind == "tuning":
        sys.path.insert(0, os.path.join(HERE, "..", "bench"))
        import gen
        res = []
        for i in [int(v) for v in arg.split(",")]:
            g = gen.build(i)
            jpg = g["damage"] == "jpeg40"
            p = os.path.join(tmp, "img%02d.%s" % (i, "jpg" if jpg else "png"))
            save_rgb(g["rgb"], p, "JPEG" if jpg else "PNG", 40)
            res.append(("t%02d" % i, p))
        return res
    if kind == "dir":
        d, _, sl = arg.partition(":")
        d = os.path.join(HERE, "..", d)
        fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg")) and not f.startswith("truth_")
                    and "_mask" not in f)
        if sl:
            a, b = (int(v) for v in sl.split("-")); fs = fs[a:b]
        return [(f, os.path.join(d, f)) for f in fs]
    if kind == "own":
        return [(os.path.basename(p), p) for p in own_images(tmp)]
    raise ValueError(kind)
