# SPDX-License-Identifier: GPL-3.0-or-later
# QA 045 GUI side (from gui_044c.py; screenshots by Blender's own screen.screenshot, all OSes) (no -b): default sidebar width, Blender factory theme, given ui_scale. Installs the release zip,
# opens the Print Texture tab, sets panel states one by one and copies the Xvfb frame buffer for each.
import importlib, json, os, shutil, sys, time, traceback
import bpy
A = sys.argv[sys.argv.index("--") + 1:]
ZIP, UI = A[0], float(A[1])
SH = os.environ["QA_SHOTS"]
TAB = "Print Texture"
M = "bl_ext.user_default.easy_3d_print_texture"
G = {"i": 0, "scan": 0, "states": [], "phase": "setup", "wait": 0}


def area():
    w = bpy.context.window_manager.windows[0]
    a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    return w, a, [r for r in a.regions if r.type == "UI"][0]


def redraw():
    for ar in bpy.context.window_manager.windows[0].screen.areas: ar.tag_redraw()


def mod(): return sys.modules[M]


def knob(name="Model", r=20, d=40):
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=r, depth=d, location=(0, 0, d / 2))
    o = bpy.context.active_object; o.name = name; return o


def activate(o):
    vl = bpy.context.view_layer
    for x in vl.objects: x.select_set(False)
    o.hide_set(False); o.select_set(True); vl.objects.active = o


def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.scene.unit_settings.scale_length = 0.001
    s = bpy.context.scene.easy_print_texture; s.status = ""; s.progress = 0.0


def fake(info, tris=27404, name="Model_textured"):
    clear(); o = knob(name); activate(o)
    o["ept_report"] = mod().report_text(info)
    # QA 045: a drawn report must match the object, as after a real Apply (count + fingerprint), or 0.4.5 says "Changed"
    o["ept_triangles"] = len(o.data.polygons); o["ept_sig"] = mod().mesh_sig(o)
    return o


def status(msg):
    clear(); o = knob(); activate(o); bpy.context.scene.easy_print_texture.status = msg


OKI = dict(crossing_verts_left=0, lost_share=0.0, thin_wall_share=0.0, untextured_cells=0)


def st_pre():
    clear(); s = bpy.context.scene.easy_print_texture; s.texture, s.size_mm, s.depth_mm = "KNURL", 4.0, 0.6
    activate(knob())


def st_toobig():
    clear(); s = bpy.context.scene.easy_print_texture; s.size_mm = 2.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=400, location=(0, 0, 400)); activate(bpy.context.active_object)


def st_refused():
    o = bpy.context.active_object
    try:
        bpy.ops.easy_print_texture.apply(wait=True)
    except RuntimeError:
        pass


def st_real():
    clear(); s = bpy.context.scene.easy_print_texture; s.texture, s.size_mm, s.depth_mm = "KNURL", 4.0, 0.6
    o = knob(); activate(o)
    bpy.ops.easy_print_texture.apply(wait=True)
    res = bpy.context.active_object
    G["real"] = {"name": res.name, "polys": len(res.data.polygons), "prop": res.get("ept_triangles"), "status": s.status}


def core_msg(pred, thin):
    c = importlib.import_module(M + ".core")
    return c._too_slow(pred, thin, 0.33, 2.0)


def st_80m():
    clear(); bpy.context.scene.unit_settings.scale_length = 1.0
    s = bpy.context.scene.easy_print_texture; s.texture, s.size_mm, s.depth_mm = "KNURL", 5.0, 0.6
    bpy.ops.mesh.primitive_cube_add(size=80, location=(0, 0, 40)); activate(bpy.context.active_object)


def st_gifknob():
    clear(); bpy.context.scene.unit_settings.scale_length = 0.001
    s = bpy.context.scene.easy_print_texture; s.texture, s.size_mm, s.depth_mm = "KNURL", 4.0, 0.6
    o = knob(r=20, d=22); activate(o)


def st_changed():
    st_real(); o = bpy.context.active_object; md = o.modifiers.new("d", "DECIMATE"); md.ratio = 0.3


def st_editmode():
    st_real(); bpy.ops.object.mode_set(mode="EDIT")


def st_obj():
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")


STATES = [
    ("20_unit80m_pre", st_80m),
    ("21_unit80m_refused", st_refused),
    ("22_gifknob_pre", st_gifknob),
    ("01_pre_apply", st_pre),
    ("02_too_big_line", st_toobig),
    ("03_too_big_refused_status", st_refused),
    ("04_real_apply_knob", st_real),
    ("05_ready", lambda: fake(dict(OKI))),
    ("06_ready_thickened", lambda: fake(dict(OKI, thickened_share=0.05))),
    ("07_thin_walls", lambda: fake(dict(OKI, thin_wall_share=0.1, thin_wall_mm=0.4))),
    ("08_shape_lost", lambda: fake(dict(OKI, lost_share=0.12))),
    ("09_no_texture", lambda: fake(dict(OKI, untextured_cells=5, untextured_share=0.07))),
    ("10_selection_small", lambda: fake(dict(OKI, selection_faded_share=0.8))),
    ("11_points_cross", lambda: fake(dict(OKI, crossing_verts_left=12))),
    ("12_not_checked", lambda: fake({})),
    ("13_stopped_early_thin", lambda: status(core_msg(400.0, 0.3))),
    ("14_stopped_early_none", lambda: status(core_msg(None, None))),
    ("16_cancelled", lambda: status("Cancelled")),
    ("23_changed_since_apply", st_changed),
    ("24_edit_mode", st_editmode),
    ("25_back_object", st_obj),
]


def shot(name):
    w, a, ui = area()
    if a.spaces.active.show_region_ui is False: a.spaces.active.show_region_ui = True
    if os.environ.get("QA_FB") and sys.platform.startswith("linux") and os.path.exists(os.environ["QA_FB"]):
        shutil.copy(os.environ["QA_FB"], os.path.join(SH, name + ".xwd"))  # Xvfb: screen.screenshot gives a blank image
    full = os.path.join(SH, name + "_full.png")
    with bpy.context.temp_override(window=w, screen=w.screen, area=a):
        bpy.ops.screen.screenshot(filepath=full)
    try:
        import numpy as np
        im = bpy.data.images.load(full); W_, H_ = im.size
        px = np.array(im.pixels[:], dtype=np.float32).reshape(H_, W_, 4)
        x0 = max(0, ui.x - 4); x1 = min(W_, ui.x + ui.width); y0 = max(0, ui.y); y1 = min(H_, ui.y + ui.height)
        crop = px[y0:y1, x0:x1].copy()
        c = bpy.data.images.new(name + "_sb", x1 - x0, y1 - y0); c.pixels = crop.ravel()
        c.filepath_raw = os.path.join(SH, name + "_sidebar.png"); c.file_format = "PNG"; c.save()
        bpy.data.images.remove(c); bpy.data.images.remove(im)
    except Exception:
        traceback.print_exc()
    # lines the panel draws for this state at this region width (the add-on's own draw with a recording layout)
    lines = []
    class L:
        def column(self, *a, **k): return self
        def row(self, *a, **k): return self
        def label(self, text="", **k): lines.append(text)
        def prop(self, *a, **k): pass
        def operator(self, *a, **k): pass
        def progress(self, factor=0, text="", **k): lines.append("[progress] " + text)
    try:
        import types as _t
        with bpy.context.temp_override(window=w, area=a, region=ui):
            mod().EPT_PT_panel.draw(_t.SimpleNamespace(layout=L()), bpy.context)
    except Exception:
        traceback.print_exc()
    s = bpy.context.scene.easy_print_texture; ob = bpy.context.active_object
    G["states"].append({"name": name, "ui": [ui.x, ui.y, ui.width, ui.height], "area_w": a.width,
                        "report": ob.get("ept_report") if ob else None, "tris": ob.get("ept_triangles") if ob else None,
                        "status": s.status, "real": G.get("real"), "lines": lines,
                        "dots": [l for l in lines if "..." in l], "ui_scale": bpy.context.preferences.view.ui_scale,
                        "platform": sys.platform, "blender": bpy.app.version_string})
    json.dump(G["states"], open(os.path.join(SH, "states.json"), "w"), indent=1)


def tick():
    try:
        ph = G["phase"]
        if ph == "setup":
            p = bpy.context.preferences; p.use_preferences_save = False; p.view.show_splash = False; p.view.ui_scale = UI
            bpy.ops.extensions.package_install_files(filepath=ZIP, repo="user_default", enable_on_install=True)
            bpy.context.scene.unit_settings.scale_length = 0.001
            clear(); activate(knob())
            w, a, ui = area(); a.spaces.active.show_region_ui = True
            G["phase"] = "tab"; return 1.0
        if ph == "tab":
            w, a, ui = area()
            try: ui.active_panel_category = TAB
            except Exception: pass
            if ui.active_panel_category != TAB:
                k = G["scan"]; G["scan"] += 1
                x = ui.x + ui.width - int(10 * UI); y = ui.y + ui.height - int(20 * UI) - k * int(8 * UI)
                if y > ui.y:
                    w.event_simulate(type="MOUSEMOVE", value="NOTHING", x=x, y=y)
                    w.event_simulate(type="LEFTMOUSE", value="PRESS", x=x, y=y)
                    w.event_simulate(type="LEFTMOUSE", value="RELEASE", x=x, y=y)
                    return 0.3
            w.event_simulate(type="MOUSEMOVE", value="NOTHING", x=a.x + a.width // 3, y=a.y + a.height // 2)
            print("[qa] tab", ui.active_panel_category, "ui width", ui.width, flush=True)
            G["phase"] = "set"; return 0.5
        if ph == "set":
            if G["i"] >= len(STATES):
                bpy.ops.wm.quit_blender(); return None
            name, fn = STATES[G["i"]]
            if name != "25_back_object": st_obj()
            fn(); redraw(); G["phase"] = "shot"; return 1.2
        if ph == "shot":
            name, fn = STATES[G["i"]]
            redraw(); shot(name); print("[qa] shot", name, flush=True)
            G["i"] += 1; G["phase"] = "set"; return 0.2
    except Exception:
        traceback.print_exc(); G["i"] += 1; G["phase"] = "set"; return 0.5


bpy.app.timers.register(tick, first_interval=2.0)
