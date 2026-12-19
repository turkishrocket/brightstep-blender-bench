# SPDX-License-Identifier: GPL-3.0-or-later
# QA-007 delta checks for Easy Image Trace 0.0.7 (independent QA, 2026-12-19). Own images and checks.
#   blender -b --factory-startup --python qa6/qa6.py -- <out.json> <overlay dir>
# D defaults  T sticker / transparent / invert  G regressions (edge frame, scanner shadow, tight crop) + controls
# P 0.0.5 panel (fake layout)  A abuse  U undo  F file safety, save/reopen, prefs, handlers  N network  M media 08
import json, os, sys, tempfile, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
import qa6_lib as L
import score_ho

A = sys.argv[sys.argv.index("--") + 1:]
OUT, OV = A[0], os.path.abspath(A[1])
os.makedirs(OV, exist_ok=True)
R = {"ok": False, "blender": bpy.app.version_string, "platform": sys.platform, "checks": {}, "notes": {}}


def check(name, cond, note=None):
    R["checks"][name] = bool(cond)
    if note is not None:
        R["notes"][name] = note


# ------------------------------------------------------------ drawing
def grid(W, H, ss=3):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return [(xx + (i + 0.5) / ss, yy + (j + 0.5) / ss) for i in range(ss) for j in range(ss)]


def cov(fn, W, H):
    g = grid(W, H)
    return sum(fn(x, y).astype(np.float32) for x, y in g) / len(g)


def disc(cx, cy, r): return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r
def rect(x0, y0, x1, y1): return lambda x, y: (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
def ring(cx, cy, r0, r1): return lambda x, y: ((x - cx) ** 2 + (y - cy) ** 2 < r1 * r1) & ((x - cx) ** 2 + (y - cy) ** 2 >= r0 * r0)
def OR(*f): return lambda x, y: np.logical_or.reduce([g(x, y) for g in f])
def SUB(a, b): return lambda x, y: a(x, y) & ~b(x, y)


def heart(cx, cy, s):
    def f(x, y):
        u, v = (x - cx) / s, -(y - cy) / s
        return (u * u + v * v - 1) ** 3 - u * u * v ** 3 < 0
    return f


def letters(x0, y0, h, w, n, gap, st):
    """n blocky letters: E, O-box (hole), E, O-box..."""
    fs = []
    for k in range(n):
        lx = x0 + k * (w + gap)
        if k % 2 == 0:
            fs += [rect(lx, y0, lx + st, y0 + h), rect(lx, y0, lx + w, y0 + st), rect(lx, y0 + h / 2 - st / 2, lx + w, y0 + h / 2 + st / 2),
                   rect(lx, y0 + h - st, lx + w, y0 + h)]
        else:
            fs.append(SUB(rect(lx, y0, lx + w, y0 + h), rect(lx + st, y0 + st, lx + w - st, y0 + h - st)))
    return OR(*fs)


def paint(bg, W, H, layers):
    im = np.ones((H, W, 3), np.float32) * np.array(bg, np.float32)
    for col, c in layers:
        im = im * (1 - c[..., None]) + np.array(col, np.float32) * c[..., None]
    return im


rng = np.random.default_rng(6)


def scored(name, path, truth, want, note_extra=None, layer_masks=()):
    """Trace at the current settings, score against truth (RULE.md metric), overlay."""
    h0 = L.sha(path)
    res, made, dt = L.trace_file(path)
    H, W = truth.shape
    objs = [L.obj_info(o, W, H) for o in made]
    sc, ink = score_ho.score(objs, truth, want, layer_masks)
    L.overlay(os.path.join(OV, name + "_ov.png"), L.read_rgba(path), ink, truth)
    n = {"result": res, "s": round(dt, 2), "score": sc,
         "objects": [{k: v for k, v in o.items() if k != "splines"} for o in objs]}
    if note_extra:
        n.update(note_extra)
    R["notes"]["S_" + name] = n
    check("F_%s_source_unchanged" % name, L.sha(path) == h0)
    return sc, objs


def panel_items(active=None):
    m = sys.modules[L.MOD]
    got = []

    class Lay:
        scale_y = 1.0
        def column(self, **k): return self
        def row(self, **k): return self
        def box(self): return self
        def label(self, **k): got.append(["label", k.get("text")])
        def operator(self, op, **k): got.append(["op", op]); return type("O", (), {})()
        def prop(self, data, name, **k): got.append(["prop", name])

    class C:
        scene = bpy.context.scene
        active_object = active
    m.EASYIMAGETRACE_PT_panel.draw(type("P", (), {"layout": Lay()})(), C)
    return got


try:
    D = tempfile.mkdtemp(prefix="qa6_")
    prefs = bpy.context.preferences
    pf0 = {k: getattr(prefs.filepaths, k) for k in ("use_auto_save_temporary_files", "auto_save_time", "temporary_directory")}
    hb = {k: len(getattr(bpy.app.handlers, k)) for k in dir(bpy.app.handlers)
          if not k.startswith("_") and isinstance(getattr(bpy.app.handlers, k), list)}
    L.block_network()
    bpy.ops.preferences.addon_enable(module=L.MOD)
    s = L.S()
    # ---------------- D defaults
    dv = {k: getattr(s, k) for k in ("detail", "output", "layers", "invert", "despeckle_auto", "depth", "bevel", "show_more")}
    check("D_defaults", dv == {"detail": 50, "output": "CURVE", "layers": "AUTO", "invert": False, "despeckle_auto": True,
                               "depth": 0.0, "bevel": 0.0, "show_more": False}, dv)

    W = H = 600
    # ---------------- T sticker: red heart, 18 px white die-cut border, transparent outside
    hh = cov(heart(300, 300, 190), W, H)
    border = cov(heart(300, 290, 230), W, H)
    rgba = np.zeros((H, W, 4), np.float32)
    rgba[..., :3] = 1.0; rgba[..., 3] = border
    rgba[..., :3] = rgba[..., :3] * (1 - hh[..., None]) + np.array([0.85, 0.1, 0.12]) * hh[..., None]
    p = os.path.join(D, "sticker.png"); L.write_rgba(p, rgba)
    t_out = border >= 0.5
    sc, o = scored("T_sticker_default", p, t_out, 1)
    check("T_sticker_default_one_cut_line", sc["objects"] == 1 and sc["iou"] >= 0.95 and not sc["background"])
    s.layers = "2"
    sc2, o2 = scored("T_sticker_colours2", p, t_out, 2, layer_masks=[hh >= 0.5, t_out & ~(hh >= 0.5)])
    check("T_sticker_colours2_keeps_inside_design", sc2["objects"] == 2 and min(sc2.get("layer_iou", [0])) >= 0.85, sc2.get("layer_iou"))
    s.layers = "AUTO"
    # ---------------- T white logo on transparent
    lg = cov(OR(ring(200, 300, 90, 150), letters(380, 230, 140, 70, 2, 20, 22)), W, H)
    rgba = np.ones((H, W, 4), np.float32); rgba[..., 3] = lg
    p = os.path.join(D, "white_transparent.png"); L.write_rgba(p, rgba)
    sc, _ = scored("T_white_on_transparent", p, lg >= 0.5, 1)
    check("T_white_on_transparent_right", sc["right"])
    # ---------------- T white on black, default and with Light on dark
    im = paint((0.03, 0.03, 0.05), W, H, [((0.97, 0.97, 0.97), lg)])
    p = os.path.join(D, "white_on_black.png"); L.write_rgba(p, im)
    sc, _ = scored("T_white_on_black_default", p, lg >= 0.5, 1)
    check("T_white_on_black_default_right", sc["right"])
    s.invert = True
    sc, _ = scored("T_white_on_black_invert", p, lg >= 0.5, 1)
    check("T_white_on_black_invert_right", sc["right"])
    s.invert = False
    # ---------------- controls: plain black on white, black on paper
    im = paint((1, 1, 1), W, H, [((0.0, 0.0, 0.0), lg)])
    p = os.path.join(D, "black_on_white.png"); L.write_rgba(p, im)
    sc, _ = scored("C_black_on_white", p, lg >= 0.5, 1)
    check("C_black_on_white_right", sc["right"])
    im = paint((0.95, 0.93, 0.87), W, H, [((0.12, 0.12, 0.14), lg)]) + rng.normal(0, 0.01, (H, W, 3))
    p = os.path.join(D, "black_on_paper.jpg"); L.write_rgba(p, im, "JPEG", 80)
    sc, _ = scored("C_black_on_paper_jpg", p, lg >= 0.5, 1)
    check("C_black_on_paper_jpg_right", sc["right"])

    # ---------------- G1 logo with a dark frame touching the image edge (frame is part of the logo)
    W2, H2 = 800, 500
    fr = cov(SUB(rect(0, 0, W2, H2), rect(28, 28, W2 - 28, H2 - 28)), W2, H2)
    inner = cov(OR(ring(220, 250, 70, 120), letters(380, 180, 140, 70, 4, 22, 22)), W2, H2)
    ink = np.maximum(fr, inner)
    p = os.path.join(D, "g1_frame_to_edge.png"); L.write_rgba(p, paint((1, 1, 1), W2, H2, [((0.05, 0.05, 0.08), ink)]))
    sc, _ = scored("G1_dark_frame_to_edge", p, ink >= 0.5, 1)
    check("G1_dark_frame_to_edge_right", sc["right"])
    # G1b same with a thin (6 px) frame
    fr6 = cov(SUB(rect(0, 0, W2, H2), rect(6, 6, W2 - 6, H2 - 6)), W2, H2)
    ink6 = np.maximum(fr6, inner)
    p = os.path.join(D, "g1b_thin_frame_to_edge.png"); L.write_rgba(p, paint((1, 1, 1), W2, H2, [((0.05, 0.05, 0.08), ink6)]))
    sc, _ = scored("G1b_thin_frame_to_edge", p, ink6 >= 0.5, 1)
    check("G1b_thin_frame_to_edge_right", sc["right"])
    # ---------------- G2 dark-on-white scan, dark scanner shadow along the left edge (shadow is background)
    W3, H3 = 900, 600
    txt = cov(OR(letters(200, 150, 120, 70, 6, 24, 16), letters(200, 330, 120, 70, 6, 24, 16)), W3, H3)
    im = paint((0.96, 0.96, 0.94), W3, H3, [((0.08, 0.08, 0.08), txt)])
    xx = np.arange(W3, dtype=np.float32)[None, :]
    shade = np.clip(0.12 + 0.88 * (xx / 60.0) ** 1.5, 0.12, 1.0)  # near black at x=0, paper by x=60
    im = im * shade[..., None] + rng.normal(0, 0.012, (H3, W3, 3))
    p = os.path.join(D, "g2_scan_shadow.jpg"); L.write_rgba(p, im, "JPEG", 85)
    sc, _ = scored("G2_scan_shadow_left", p, txt >= 0.5, 1)
    check("G2_scan_shadow_left_right", sc["right"])
    # G2b: shadow along the top and left (corner fold)
    yy = np.arange(H3, dtype=np.float32)[:, None]
    shade2 = np.minimum(shade, np.clip(0.12 + 0.88 * (yy / 50.0) ** 1.5, 0.12, 1.0))
    im = paint((0.96, 0.96, 0.94), W3, H3, [((0.08, 0.08, 0.08), txt)]) * shade2[..., None] + rng.normal(0, 0.012, (H3, W3, 3))
    p = os.path.join(D, "g2b_scan_shadow_two_edges.jpg"); L.write_rgba(p, im, "JPEG", 85)
    sc, _ = scored("G2b_scan_shadow_two_edges", p, txt >= 0.5, 1)
    check("G2b_scan_shadow_two_edges_right", sc["right"])
    # ---------------- G3 black-on-white logo cropped tight to the edge (ink touches all four sides)
    W4, H4 = 640, 200
    tight = cov(letters(0, 0, 200, 112, 5, 20, 40), W4, H4)
    p = os.path.join(D, "g3_tight_crop.png"); L.write_rgba(p, paint((1, 1, 1), W4, H4, [((0, 0, 0), tight)]))
    sc, _ = scored("G3_tight_crop", p, tight >= 0.5, 1)
    check("G3_tight_crop_right", sc["right"])
    # G3b tight crop of a ring + bar badge (heavy ink on every edge)
    W5 = H5 = 400
    badge = cov(OR(ring(200, 200, 120, 200), rect(0, 180, 400, 220)), W5, H5)
    p = os.path.join(D, "g3b_tight_badge.png"); L.write_rgba(p, paint((1, 1, 1), W5, H5, [((0.02, 0.02, 0.02), badge)]))
    sc, _ = scored("G3b_tight_badge", p, badge >= 0.5, 1)
    check("G3b_tight_badge_right", sc["right"])
    # G3c tight crop JPEG of real-looking text on white (anti-aliased, q70)
    p = os.path.join(D, "g3c_tight_crop.jpg"); L.write_rgba(p, paint((1, 1, 1), W4, H4, [((0, 0, 0), tight)]), "JPEG", 70)
    sc, _ = scored("G3c_tight_crop_jpg", p, tight >= 0.5, 1)
    check("G3c_tight_crop_jpg_right", sc["right"])


    # ---------------- R new risks for 0.0.7 (QA-007)
    def blur1(a, r):
        """separable box blur x3 (about gaussian), edge-clamped"""
        a = a.astype(np.float32)
        for _ in range(3):
            for ax in (0, 1):
                p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(2)], mode="edge")
                c = np.cumsum(p, ax, dtype=np.float64)
                c = np.concatenate([np.zeros_like(np.take(c, [0], ax)), c], ax)
                n = a.shape[ax]
                a = ((np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), ax) - np.take(c, np.arange(0, n), ax)) / (2 * r + 1)).astype(np.float32)
        return a
    W6, H6 = 900, 500
    logo = cov(OR(ring(560, 250, 60, 110), letters(700, 190, 120, 60, 2, 18, 18)), W6, H6)
    # R1a: dark bar (logo part) from the left image edge into the ring, soft blurred edges (sigma ~8 px)
    bar = blur1(cov(rect(0, 215, 470, 285), W6, H6), 5)
    ink = np.maximum(logo, bar)
    p = os.path.join(D, "r1a_soft_bar_to_edge.png"); L.write_rgba(p, paint((1, 1, 1), W6, H6, [((0.04, 0.04, 0.06), ink)]))
    sc, _ = scored("R1a_soft_bar_to_edge", p, ink >= 0.5, 1)
    check("R1a_soft_bar_to_edge_right", sc["right"])
    # R1b: same bar, darkness fades with a soft gradient toward the left edge (0.05 at x=470 to 0.45 grey at x=0)
    xx6 = np.arange(W6, dtype=np.float32)[None, :]
    tone = 0.05 + 0.40 * np.clip(1 - xx6 / 470.0, 0, 1)
    barm = cov(rect(0, 215, 470, 285), W6, H6)
    im = np.ones((H6, W6, 3), np.float32)
    im = im * (1 - barm[..., None]) + (tone[..., None] * np.ones((H6, W6, 3))) * barm[..., None]
    im = im * (1 - logo[..., None]) + 0.05 * logo[..., None]
    lum = im.mean(2)
    p = os.path.join(D, "r1b_gradient_bar_to_edge.png"); L.write_rgba(p, im)
    t = lum < 0.5
    sc, objs = scored("R1b_gradient_bar_to_edge", p, t, 1)
    bar_t = (barm >= 0.5) & t
    check("R1b_gradient_bar_to_edge_right", sc["right"])
    # R1c: dark logo part with a soft radial glow (vignette-like) touching the top-right corner
    yy6 = np.arange(H6, dtype=np.float32)[:, None]
    d = np.sqrt((xx6 - W6) ** 2 + yy6 ** 2)
    glow = np.clip(1 - (d - 120) / 90.0, 0, 1)  # solid inside r=120, soft 90 px fall-off
    ink = np.maximum(logo, glow)
    p = os.path.join(D, "r1c_soft_corner_blob.png"); L.write_rgba(p, paint((1, 1, 1), W6, H6, [((0.04, 0.04, 0.06), ink)]))
    sc, _ = scored("R1c_soft_corner_blob", p, ink >= 0.5, 1)
    check("R1c_soft_corner_blob_right", sc["right"])
    # R2: plain black-on-white logo with a 1-2 px dark crop line on one edge (line is NOT ink; truth = logo only)
    lg2 = cov(OR(ring(250, 250, 80, 140), letters(450, 180, 140, 70, 3, 20, 22)), W6, H6)
    for nm, sl, grey, fmt in (("R2a_crop_line_top_1px", (slice(0, 1), slice(None)), 0.15, "PNG"),
                              ("R2b_crop_line_left_2px", (slice(None), slice(0, 2)), 0.10, "PNG"),
                              ("R2c_crop_line_bottom_2px_jpg", (slice(H6 - 2, H6), slice(None)), 0.20, "JPEG"),
                              ("R2d_crop_line_right_1px_black", (slice(None), slice(W6 - 1, W6)), 0.0, "PNG")):
        im = paint((1, 1, 1), W6, H6, [((0.0, 0.0, 0.0), lg2)])
        im[sl] = grey
        p = os.path.join(D, nm + (".jpg" if fmt == "JPEG" else ".png")); L.write_rgba(p, im, fmt, 85)
        sc, _ = scored(nm, p, lg2 >= 0.5, 1)
        check(nm + "_right", sc["right"])
        # lenient: logo kept (IoU on the logo with the line pixels excluded from both sides)
        R["notes"]["S_" + nm]["logo_kept"] = sc["iou"] >= 0.90 and not any("covers" in b for b in sc["background"])

    # ---------------- P panel (0.0.5 changes), fake layout
    L.clear(); s.filepath = ""
    it = panel_items(None)
    check("P_no_file_one_pick_button", ["op", "easy_image_trace.pick"] in it and ["prop", "filepath"] not in it, it)
    s.filepath = os.path.join(D, "black_on_white.png")
    it = panel_items(None)
    check("P_file_set_field_only", ["prop", "filepath"] in it and ["op", "easy_image_trace.pick"] not in it, it)
    # image empty -> trace -> active trace result: the panel names the source image
    img = bpy.data.images.load(os.path.join(D, "black_on_white.png"))
    em = bpy.data.objects.new("QA Empty", None); em.empty_display_type = "IMAGE"; em.data = img
    bpy.context.collection.objects.link(em)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    em.select_set(True); bpy.context.view_layer.objects.active = em
    r = bpy.ops.easy_image_trace.trace()
    act = bpy.context.view_layer.objects.active
    it = panel_items(act)
    check("P_after_trace_shows_source_name", act is not em and ["label", img.name] in it and ["prop", "filepath"] not in it,
          {"active": act.name, "items": it})
    check("P_trace_from_empty_records_source", act.get("easy_image_trace_source") == em.name)
    # trace again with the result active: uses the same source
    n0 = len(bpy.data.objects)
    r2 = bpy.ops.easy_image_trace.trace()
    check("A_retrace_with_result_active", sorted(r2) == ["FINISHED"] and len(bpy.data.objects) > n0)
    s.show_more = True
    it = panel_items(act)
    check("P_more_options_sticker_hint", ["label", "Sticker? Set Colours to 2"] in it, it)
    s.show_more = False
    # image plane source
    me = bpy.data.meshes.new("qa_plane"); me.from_pydata([(-1, -0.5, 0), (1, -0.5, 0), (1, 0.5, 0), (-1, 0.5, 0)], [], [(0, 1, 2, 3)])
    pl = bpy.data.objects.new("QA Plane", me); bpy.context.collection.objects.link(pl)
    mat = bpy.data.materials.new("qa_m"); mat.use_nodes = True
    tn = mat.node_tree.nodes.new("ShaderNodeTexImage"); tn.image = img; me.materials.append(mat)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    pl.select_set(True); bpy.context.view_layer.objects.active = pl
    r3 = bpy.ops.easy_image_trace.trace()
    check("A_trace_image_plane", sorted(r3) == ["FINISHED"] and bpy.context.view_layer.objects.active.get("easy_image_trace_source") == pl.name)
    check("F_image_not_dirty", not img.is_dirty)

    # ---------------- A abuse
    def run_path(p):
        L.clear()
        s.filepath = p
        try:
            rr = sorted(bpy.ops.easy_image_trace.trace())
        except Exception as e:
            rr = ["EXC " + str(e)[:150]]
        return rr, len(bpy.data.objects)
    rr, n = run_path(os.path.join(D, "nope.png"))
    check("A_missing_file_cancelled", rr != ["FINISHED"] and n == 0, rr)
    gp = os.path.join(D, "garbage.png"); open(gp, "wb").write(os.urandom(5000))
    rr, n = run_path(gp)
    check("A_garbage_file_no_objects", rr != ["FINISHED"] and n == 0, rr)
    L.write_rgba(os.path.join(D, "white.png"), np.ones((300, 300, 3)))
    rr, n = run_path(os.path.join(D, "white.png"))
    check("A_all_white_nothing", n == 0, rr)
    L.write_rgba(os.path.join(D, "black.png"), np.zeros((300, 300, 3)))
    rr, n = run_path(os.path.join(D, "black.png"))
    R["notes"]["A_all_black"] = [rr, n]
    big = 0
    if n:
        o = bpy.data.objects[0]
        big = L.obj_info(o, 300, 300)
        sc, _ = score_ho.score([big], np.zeros((300, 300), bool), 0)
        check("A_all_black_no_full_rectangle", not any("covers" in b for b in sc["background"]), sc["background"])
    else:
        check("A_all_black_no_full_rectangle", True)
    rgba = np.zeros((200, 200, 4), np.float32)
    L.write_rgba(os.path.join(D, "clear.png"), rgba)
    rr, n = run_path(os.path.join(D, "clear.png"))
    check("A_fully_transparent_nothing", n == 0, rr)
    L.write_rgba(os.path.join(D, "one.png"), np.zeros((1, 1, 3)))
    rr, n = run_path(os.path.join(D, "one.png"))
    check("A_1px_no_crash", True, [rr, n])
    L.write_rgba(os.path.join(D, "thin.png"), np.zeros((3, 2000, 3)) + 1.0)
    rr, n = run_path(os.path.join(D, "thin.png"))
    check("A_3x2000_no_crash", True, [rr, n])
    L.clear(); s.filepath = ""
    try:
        rr = sorted(bpy.ops.easy_image_trace.trace())
    except Exception as e:
        rr = ["EXC " + str(e)[:150]]
    check("A_nothing_selected_cancelled", rr != ["FINISHED"] and len(bpy.data.objects) == 0, rr)
    # big image (downsample path)
    BW, BH = 6000, 4000
    big = np.ones((BH, BW, 3), np.float32)
    yy, xx = np.mgrid[0:BH, 0:BW]
    big[((xx - 3000) ** 2 + (yy - 2000) ** 2 < 1500 ** 2) & ((xx - 3000) ** 2 + (yy - 2000) ** 2 >= 900 ** 2)] = 0.05
    del yy, xx
    bp = os.path.join(D, "big.png"); L.write_rgba(bp, big); del big
    rr, made, dt = L.trace_file(bp)
    check("A_big_6000x4000_ring", rr == ["FINISHED"] and len(made) == 1 and made[0]["easy_image_trace"]["loops"] == 2 and dt < 30,
          {"r": rr, "s": round(dt, 2), "loops": [o["easy_image_trace"]["loops"] for o in made]})
    # detail extremes and mesh with extrude + bevel
    p = os.path.join(D, "black_on_white.png")
    for dval in (0, 100):
        s.detail = dval
        rr, made, dt = L.trace_file(p)
        check("A_detail_%d" % dval, rr == ["FINISHED"] and len(made) == 1, [rr, [L.obj_info(o)["loops"] for o in made]])
    s.detail = 50
    s.output = "MESH"; s.depth = 0.05; s.bevel = 0.005
    rr, made, dt = L.trace_file(p)
    ok = rr == ["FINISHED"] and len(made) == 1 and made[0].type == "MESH" and len(made[0].data.polygons) > 0
    if ok:
        import bmesh
        bm = bmesh.new(); bm.from_mesh(made[0].data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        bm.free()
        R["notes"]["A_mesh_extrude_nonmanifold_edges"] = nm
    check("A_mesh_extrude_bevel", ok)
    s.output = "CURVE"; s.depth = 0.0; s.bevel = 0.0
    # preview on/off (draw handler only)
    s.filepath = p
    try:
        a1 = sorted(bpy.ops.easy_image_trace.preview()); h1 = sys.modules[L.MOD]._PREVIEW["handle"] is not None
        a2 = sorted(bpy.ops.easy_image_trace.preview()); h2 = sys.modules[L.MOD]._PREVIEW["handle"] is None
        check("A_preview_toggle", a1 == a2 == ["FINISHED"] and h1 and h2)
    except Exception as e:
        check("A_preview_toggle", False, str(e)[:200])

    # ---------------- U undo (pushed as a click would)
    L.clear()
    bpy.ops.ed.undo_push(message="qa base")
    n0 = len(bpy.data.objects)
    s.filepath = p
    bpy.ops.easy_image_trace.trace()
    n1 = len(bpy.data.objects)
    try:
        bpy.ops.ed.undo_push(message="qa after")
        bpy.ops.ed.undo()
        check("U_one_undo_removes_trace", n1 > n0 and len(bpy.data.objects) == n0, [n0, n1, len(bpy.data.objects)])
    except Exception as e:
        check("U_one_undo_removes_trace", False, str(e)[:200])
    try:
        bpy.ops.ed.redo()
        check("U_redo_brings_back", len(bpy.data.objects) == n1, [len(bpy.data.objects)])
    except Exception as e:
        R["notes"]["U_redo_exc"] = str(e)[:200]

    # ---------------- F save / reopen, prefs, handlers
    s = L.S()  # re-fetch: the old reference is stale after ed.undo (QA-006 5.3.1 crash)
    s.filepath = p; s.detail = 63; s.invert = False
    bpy.ops.easy_image_trace.trace()
    bf = os.path.join(D, "user.blend")
    bpy.ops.wm.save_as_mainfile(filepath=bf)
    hb0 = L.sha(bf)
    n_tr = sum(1 for o in bpy.data.objects if o.get("easy_image_trace"))
    bpy.ops.wm.open_mainfile(filepath=bf)
    n_tr2 = sum(1 for o in bpy.data.objects if o.get("easy_image_trace"))
    check("F_save_reopen_keeps_traces_settings", n_tr2 == n_tr >= 1 and L.S().detail == 63, [n_tr, n_tr2, L.S().detail])
    bpy.ops.easy_image_trace.trace()
    check("F_user_blend_not_written_by_addon", L.sha(bf) == hb0)
    pf1 = {k: getattr(prefs.filepaths, k) for k in pf0}
    check("F_prefs_autosave_unchanged", pf1 == pf0, [pf0, pf1])
    ha = {k: len(getattr(bpy.app.handlers, k)) for k in hb}
    check("F_no_app_handlers_added", ha == hb, {k: [hb[k], ha[k]] for k in hb if hb[k] != ha[k]})

    check("N_no_network_calls", not L.NET["net"], L.NET["net"])
    check("N_no_subprocess_calls", not L.NET["sub"], L.NET["sub"])
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc()
R["fails"] = [k for k, v in R["checks"].items() if not v]
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(R, open(OUT, "w"), indent=1, default=str)
print("QA6 done; fails:", R["fails"])
