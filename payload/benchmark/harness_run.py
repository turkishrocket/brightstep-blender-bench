# SPDX-License-Identifier: GPL-3.0-or-later
"""Easy Sculpt Layers harness. Outer (blender -b, a CI case):
    blender -b --factory-startup --python benchmark/harness_run.py -- <route> <case> <out.json>
route: ideal | ideal:<mutant> | stock | sculptools | slm. Starts a windowed Blender under xvfb-run (SPEC: scripted
strokes need a 3D Viewport) running this same file as the inner driver, then copies its JSON verdict.
Inner: builds the case mesh (harness_build), enters Sculpt Mode, drives the route's own operators through the case
actions (sculptlayerspec.TUNING), measures every stroke delta, and lets the frozen oracle grade."""
import json, os, random, shutil, statistics, subprocess, sys, tempfile, time, traceback
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A = sys.argv[sys.argv.index("--") + 1:]
ROUTE, CASE, OUT = A[0], int(A[1]), os.path.abspath(A[2])
ZIPS = {"sculptools": "ext/sculptools_layers-1.1.2.zip", "slm": "ext/sculpt_layers_multires-1.13.35.zip"}


def outer():
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, ESL_INNER="1", BLENDER_USER_RESOURCES=tmp)
    for k in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
        env.pop(f"BLENDER_USER_{k}", None)
    inner_out = OUT + ".inner.json"
    cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x900x24", bpy.app.binary_path, "--factory-startup",
           "--gpu-backend", "opengl", "-t", "4", "-p", "0", "0", "1600", "900",
           "--python", os.path.abspath(__file__), "--", ROUTE, str(CASE), inner_out]
    r = {"route": ROUTE, "case": CASE, "blender": bpy.app.version_string}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1500)
        r["rc"] = p.returncode
        open(OUT + ".gui.log", "w").write(p.stdout[-200000:] + "\n---\n" + p.stderr[-50000:])
    except Exception as e:  # noqa: BLE001
        r["error"] = str(e)
    r["seconds"] = round(time.time() - t0, 1)
    inner = json.load(open(inner_out)) if os.path.exists(inner_out) else None
    r["inner"] = inner
    # "ok" = the harness ran to the end (a verdict exists). The case verdict is inner["pass"].
    r["ok"] = bool(inner and inner.get("done"))
    json.dump(r, open(OUT, "w"), indent=1)
    print("ESL", json.dumps({k: r[k] for k in ("route", "case", "ok")}), "pass", inner and inner.get("pass"))


# ---------------------------------------------------------------- inner (windowed Blender)
class Unsupported(Exception):
    pass


R = {"route": ROUTE, "case": CASE, "blender": bpy.app.version_string, "log": [], "done": False}


def log(*a):
    s = " ".join(str(x) for x in a)
    R["log"].append(s[:400])
    print("[esl]", s, flush=True)


def view3d():
    w = bpy.context.window_manager.windows[0]
    a = max((a for a in w.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    reg = [r for r in a.regions if r.type == "WINDOW"][0]
    return w, a, reg


def ov(with_obj=True):
    w, a, reg = view3d()
    d = dict(window=w, screen=w.screen, area=a, region=reg)
    o = bpy.context.view_layer.objects.active
    if with_obj and o is not None:
        d.update(active_object=o, object=o)
    return d


def call(opname, **kw):
    """Run an operator the way a click does: bpy.ops(..., 'EXEC_DEFAULT', True) = undo enabled, so the window
    manager pushes the operator's undo step itself when it has the UNDO flag (Ruling R1)."""
    mod, name = opname.split(".")
    op = getattr(getattr(bpy.ops, mod), name)
    with bpy.context.temp_override(**ov()):
        ret = op("EXEC_DEFAULT", True, **kw)
    log("op", opname, kw, sorted(ret))
    if "FINISHED" not in ret:
        raise Unsupported(f"{opname} {kw} returned {sorted(ret)}")
    return ret


def obj():
    return bpy.data.objects[R["mesh"]]


def has_mr(o):
    return any(m.type == "MULTIRES" for m in o.modifiers)


def read_shape():
    o = obj()
    if not has_mr(o):
        me = o.data
        a = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", a)
        return a.reshape(-1, 3).astype(np.float64)
    mode = o.mode
    if mode != "OBJECT":   # Ruling R1: Multires is read in Object Mode (sculpt grids flush on mode exit)
        with bpy.context.temp_override(**ov()):
            bpy.ops.object.mode_set(mode="OBJECT")
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    ev.to_mesh_clear()
    if mode != "OBJECT":
        with bpy.context.temp_override(**ov()):
            bpy.ops.object.mode_set(mode=mode)
    return a.reshape(-1, 3).astype(np.float64)


def setup_brush():
    ts = bpy.context.tool_settings
    with bpy.context.temp_override(**ov()):
        if bpy.app.version >= (4, 3, 0):
            bpy.ops.brush.asset_activate(asset_library_type="ESSENTIALS",
                                         relative_asset_identifier="brushes/essentials_brushes-mesh_sculpt.blend/Brush/Draw")
        else:
            bpy.ops.wm.tool_set_by_id(name="builtin_brush.Draw")
            ts.sculpt.brush = bpy.data.brushes.get("SculptDraw") or ts.sculpt.brush
    b = ts.sculpt.brush
    b.size = 50
    b.strength = 0.5
    ups = getattr(ts, "unified_paint_settings", None) or getattr(ts.sculpt, "unified_paint_settings", None)
    if ups is not None:
        ups.size = 50
        ups.strength = 0.5
    for a_ in ("use_unified_strength",):
        if hasattr(ups, a_):
            setattr(ups, a_, False)
    for a_ in ("use_automasking_topology", "use_automasking_face_sets", "use_automasking_boundary_edges"):
        if hasattr(ts.sculpt, a_):
            setattr(ts.sculpt, a_, False)
    o = obj()
    for a_ in ("use_mesh_mirror_x", "use_mesh_mirror_y", "use_mesh_mirror_z"):
        if hasattr(o, a_):
            setattr(o, a_, False)
    for a_ in ("use_mirror_x", "use_mirror_y", "use_mirror_z"):
        if hasattr(o.data, a_):
            setattr(o.data, a_, False)
    log("brush", b.name, b.size, b.strength)


def stroke_points(n):
    """Stroke n: 21 points (start + 20) along a fixed arc around the region centre (SPEC scripted stroke)."""
    _, _, reg = view3d()
    cx, cy = reg.width / 2, reg.height / 2
    rnd = random.Random(1000 + n)
    ox, oy = rnd.uniform(-90, 90), rnd.uniform(-70, 70)
    pts = []
    for i in range(21):
        t = i / 20.0
        x = cx + ox + (t - 0.5) * 220
        y = cy + oy + 40 * np.sin(t * np.pi * 2 + n)
        pts.append((x, y))
    return pts


def hit(x, y):
    """World location of the surface under region pixel (x, y), as an interactive stroke would record it."""
    from bpy_extras import view3d_utils
    w, a, reg = view3d()
    r3d = a.spaces.active.region_3d
    org = view3d_utils.region_2d_to_origin_3d(reg, r3d, (x, y))
    vec = view3d_utils.region_2d_to_vector_3d(reg, r3d, (x, y))
    dg = bpy.context.evaluated_depsgraph_get()
    ok, loc, *_ = bpy.context.scene.ray_cast(dg, org, vec)
    return tuple(loc) if ok else None


def do_stroke(n, radius=50, strength=0.5, single=False):
    keys = set(bpy.types.OperatorStrokeElement.bl_rna.properties.keys())
    pts = stroke_points(n)[:1] if single else stroke_points(n)
    st = []
    misses = 0
    hits = [hit(x, y) for x, y in pts]
    o = obj()
    if has_mr(o) and o.mode == "SCULPT" and all(h is None for h in hits):
        # Blender 4.2 ray_cast sees no Multires surface in Sculpt Mode: cast in Object Mode, same view
        with bpy.context.temp_override(**ov()):
            bpy.ops.object.mode_set(mode="OBJECT")
        hits = [hit(x, y) for x, y in pts]
        with bpy.context.temp_override(**ov()):
            bpy.ops.object.mode_set(mode="SCULPT")
    for i, (x, y) in enumerate(pts):
        loc = hits[i]
        if loc is None:
            misses += 1
            loc = (0.0, 0.0, 0.0)
        e = {"name": "", "location": loc, "mouse": (x, y), "mouse_event": (x, y), "pen_flip": False,
             "is_start": i == 0, "pressure": 1.0, "size": float(radius), "time": float(i) * 0.02,
             "x_tilt": 0.0, "y_tilt": 0.0}
        st.append({k: v for k, v in e.items() if k in keys})
    if n < 2:
        _, _, reg = view3d()
        log("stroke diag", n, "region", reg.width, reg.height, "misses", misses, "p0", pts[0], "loc0", st[0].get("location"))
    with bpy.context.temp_override(**ov()):
        ret = bpy.ops.sculpt.brush_stroke(stroke=st, mode="NORMAL")
    return ret


def set_view():
    w, a, reg = view3d()
    sp = a.spaces.active
    r3d = sp.region_3d
    r3d.view_perspective = "PERSP"
    r3d.view_location = (0, 0, 0)
    from mathutils import Euler
    r3d.view_rotation = Euler((1.1, 0.0, 0.5)).to_quaternion()
    r3d.view_distance = 3.2
    sp.overlay.show_overlays = False
    sp.show_gizmo = False
    for ar in w.screen.areas:  # sidebars and toolbars off: a fixed viewport
        if ar.type == "VIEW_3D":
            ar.spaces.active.show_region_toolbar = False
            ar.spaces.active.show_region_ui = False


# ---------------------------------------------------------------- routes
class Ideal:
    name = "ideal"

    def __init__(self, mutant=""):
        import ideal_route
        self.m = ideal_route
        ideal_route.register(mutant)
        self.ids = []

    def idx(self, i):
        st = obj().esl
        return next(k for k, L in enumerate(st.layers) if L.name == i)

    def add(self, i):
        call("sculpt.easy_layer_add", name=i)

    def active(self, i):
        call("sculpt.easy_layer_active", index=self.idx(i))

    def set(self, i, s, v):
        call("sculpt.easy_layer_set", index=self.idx(i), strength=float(s), visible=int(bool(v)))

    def solo(self, i):
        call("sculpt.easy_layer_set", index=self.idx(i), solo=self.idx(i))

    def unsolo(self):
        call("sculpt.easy_layer_set", index=0, solo=-1)

    def move(self, i, d):
        call("sculpt.easy_layer_move", index=self.idx(i), direction=d)

    def merge(self, i):
        call("sculpt.easy_layer_merge_down", index=self.idx(i))

    def erase(self, i):
        call("sculpt.easy_layer_erase_masked")

    def commit(self):
        st = obj().esl
        call("sculpt.easy_layer_active", index=st.active)

    def layer_data(self):
        return self.m.layer_data(obj())


class Sculptools:
    """Free extension "Sculptools: Layers" 1.1.2 (extensions.blender.org, GPL), driven by its own operators."""
    name = "sculptools"

    def __init__(self):
        self.map = {}   # harness id -> layer_attrib_name

    def u(self):
        m = sys.modules.get("bl_ext.user_default.sculptools_layers.layers_utils")
        return m

    def base(self):
        u = self.u()
        return u.getBaseObject(u.parent_collection(obj()))

    def idx(self, i):
        b = self.base()
        return next(k for k, L in enumerate(b.sculptLayers) if L.layer_attrib_name == self.map[i])

    def add(self, i):
        call("sl.add_layer")
        b = self.base()
        self.map[i] = b.sculptLayers[b.sculptLayers_index].layer_attrib_name

    def active(self, i):
        call("sl.set_active_layer", index=self.idx(i))

    def set(self, i, s, v):
        if s > 1.0:
            raise Unsupported("opacity max is 1.0 (layer_opacity max=1.0; sl.set_opacity value max=1.0)")
        L = self.base().sculptLayers[self.idx(i)]
        if abs(L.layer_opacity - s) > 0:
            call("sl.set_opacity", index=self.idx(i), value=float(s))
        if bool(L.visible) != bool(v):
            call("sl.change_visibility", index=self.idx(i))

    def solo(self, i):
        call("sl.change_visibility", index=self.idx(i), isolate=True)
        self.soloed = i

    def unsolo(self):
        call("sl.change_visibility", index=self.idx(self.soloed), isolate=True)

    def move(self, i, d):
        self.active(i)
        call("sl.move_layer", action=d)

    def merge(self, i):
        self.active(i)
        call("sl.merge_layer")

    def erase(self, i, m):
        """README step 9: Morph Brush, a mask protects what it covers; one dab, strength 1, constant falloff,
        radius covering the object, so the removal is m where the protection is 1 - m. Then Apply Morph."""
        self.active(i)
        set_mask(1.0 - m)
        call("sl.morph_brush")
        ts = bpy.context.tool_settings
        b = ts.sculpt.brush
        b.strength = 1.0
        for a_ in ("curve_preset", "curve_distance_falloff_preset"):
            if hasattr(b, a_):
                try:
                    setattr(b, a_, "CONSTANT")
                except Exception:  # noqa: BLE001
                    pass
        ups = getattr(ts, "unified_paint_settings", None) or getattr(ts.sculpt, "unified_paint_settings", None)
        if ups is not None:
            ups.strength = 1.0
            ups.size = 3000
        b.size = 3000
        log("morph brush", b.name, getattr(b, "curve_preset", None))
        yield 0.5
        ret = do_stroke(0, radius=3000, strength=1.0, single=True)
        log("morph stroke", sorted(ret))
        yield 0.5
        call("sl.apply_morph")
        yield 0.5
        set_mask(np.asarray(m))   # the harness's mask back (not graded)

    def commit(self):
        call("sl.save_layer")

    def layer_data(self):
        u, b = self.u(), self.base()
        out = {}
        if b is None:
            return out
        inv = {v: k for k, v in self.map.items()}
        for L in b.sculptLayers:
            a = u._read_point_attr(b.data, L.layer_attrib_name, 3)
            out[inv.get(L.layer_attrib_name, L.layer_attrib_name)] = None if a is None else a.copy()
        return out


def data_only(d, skip):
    """Layer data only (C5, C6): no stack settings, not the layer that is allowed to change."""
    return {k: v for k, v in d.items() if k != skip and not k.startswith(".") and not k.endswith(".settings")}


def set_mask(m):
    o = obj()
    mode = o.mode
    with bpy.context.temp_override(**ov()):
        bpy.ops.object.mode_set(mode="OBJECT")
    at = o.data.attributes.get(".sculpt_mask") or o.data.attributes.new(".sculpt_mask", "FLOAT", "POINT")
    at.data.foreach_set("value", np.ascontiguousarray(m, dtype=np.float32))
    o.data.update()
    with bpy.context.temp_override(**ov()):
        bpy.ops.object.mode_set(mode=mode)


def harness_mask(o):
    a = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
    o.data.vertices.foreach_get("co", a)
    p = a.reshape(-1, 3)
    return np.clip(0.5 + 0.7 * np.sin(3.0 * p[:, 0]) * np.cos(2.0 * p[:, 2]), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- the case
def run_case():
    import harness_build
    import sculptlayerspec as G
    case = G.TUNING[CASE]
    R["mesh"] = case["mesh"]
    bpy.context.preferences.use_preferences_save = False
    route = None
    if ROUTE in ZIPS:
        z = os.path.join(HERE, "..", ZIPS[ROUTE])
        bpy.ops.extensions.package_install_files(filepath=os.path.abspath(z), repo="user_default",
                                                 enable_on_install=True)
        yield 1.0
    with bpy.context.temp_override(**ov(False)):
        o, sha = harness_build.build(case["mesh"])
    R["mesh_sha256"] = sha
    R["nverts_base"] = len(o.data.vertices)
    set_view()
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    with bpy.context.temp_override(**ov()):
        bpy.ops.object.mode_set(mode="SCULPT")
    yield 1.0
    setup_brush()
    with bpy.context.temp_override(**ov()):
        bpy.ops.ed.undo_push(message="mesh ready")   # the user's file before any layer work
    if ROUTE.startswith("ideal"):
        route = Ideal(ROUTE.split(":", 1)[1] if ":" in ROUTE else "")
    elif ROUTE == "sculptools":
        route = Sculptools()
    elif ROUTE == "stock":
        route = None
    yield 0.5
    base = read_shape()
    R["nverts_read"] = len(base)
    orc = G.Oracle(base)
    R["diag"] = orc.diag
    undo_test = ROUTE.startswith("ideal")
    nstroke = [0]
    snap = {}
    hist = []   # oracle snapshots for "undo"
    expressible = True
    R["c10_ms"] = None

    def state():
        return {"shape": read_shape().astype(np.float32), **{("L:" + k): v for k, v in route.layer_data().items()}}

    def op(fn, *a, model=None):
        """One layer operation; on the ideal route also C8: Ctrl+Z restores the pre-op state bitwise, redo after."""
        import copy
        hist.append(copy.deepcopy((orc.order, orc.L, orc.active, orc.solo)))
        pre = state() if undo_test else None
        fn(*a)
        if model:
            model()
        if undo_test:
            post = state()
            with bpy.context.temp_override(**ov()):
                bpy.ops.ed.undo()
            orc.check_bitwise("C8", pre, state(), note=f"undo {fn.__name__}{a}")
            with bpy.context.temp_override(**ov()):
                bpy.ops.ed.redo()
            orc.check_bitwise("C8", post, state(), note=f"redo {fn.__name__}{a}")

    try:
        for act in case["do"]:
            k = act[0]
            log("action", act)
            if route is None and k not in ("stroke",):
                continue
            if k == "add":
                op(route.add, act[1], model=lambda: orc.add(act[1]))
                snap = route.layer_data()
            elif k == "active":
                op(route.active, act[1], model=lambda: orc.set_active(act[1]))
            elif k == "stroke":
                b0 = read_shape()
                ret = do_stroke(nstroke[0])
                nstroke[0] += 1
                yield 0.3
                d = read_shape() - b0
                mv = float(np.sqrt((d ** 2).sum(1)).max())
                log("stroke", nstroke[0], sorted(ret), "max move", mv)
                R.setdefault("stroke_max_move", []).append(mv)
                if route is not None:
                    orc.stroke(d)
                    R["last_stroke_layer"] = orc.active
            elif k == "c5":
                act_id = R.get("last_stroke_layer")
                route.commit()
                yield 0.3
                after = route.layer_data()
                orc.check_bitwise("C5", data_only(snap, act_id), data_only(after, act_id), note=f"strokes on {act_id}")
                snap = after
            elif k == "set":
                op(route.set, act[1], act[2], act[3], model=lambda: orc.set(act[1], act[2], act[3]))
            elif k == "solo":
                op(route.solo, act[1], model=lambda: orc.set_solo(act[1]))
            elif k == "unsolo":
                op(route.unsolo, model=lambda: orc.set_solo(None))
            elif k == "move":
                op(route.move, act[1], act[2], model=lambda: orc.move(act[1], act[2]))
            elif k == "merge":
                op(route.merge, act[1], model=lambda: orc.merge_down(act[1]))
            elif k == "mask":
                o = obj()
                m = harness_mask(o)
                set_mask(m)
                at = o.data.attributes.get(".sculpt_mask")
                mm = np.empty(len(o.data.vertices), dtype=np.float32)
                at.data.foreach_get("value", mm)
                orc.set_mask(mm)
                R["mask_mean"] = float(mm.mean())
            elif k == "erase":
                if isinstance(route, Ideal) and orc.active != act[1]:
                    op(route.active, act[1], model=lambda: orc.set_active(act[1]))
                before = route.layer_data()
                if isinstance(route, Sculptools):
                    g = route.erase(act[1], orc.mask)
                    for t in g:
                        yield t
                    orc.erase_masked(act[1])
                else:
                    op(route.erase, act[1], model=lambda: orc.erase_masked(act[1]))
                yield 0.3
                after = route.layer_data()
                orc.check_bitwise("C6", data_only(before, act[1]), data_only(after, act[1]),
                                  note="other layers unchanged")
            elif k == "check":
                yield 0.5
                orc.check(act[1] if act[1] != "C6" else "C6", read_shape(), note=f"after {len(R['log'])} log lines")
            elif k == "sweep":
                for s in act[2]:
                    try:
                        op(route.set, act[1], s, True, model=lambda: orc.set(act[1], s, True))
                    except Unsupported as e:
                        expressible = False
                        log("unsupported", e)
                        orc.checks.append({"clause": "C2", "pass": False, "note": f"s={s}: {e}"})
                        continue
                    yield 0.3
                    orc.check("C2", read_shape(), note=f"s={s}")
            elif k == "drift":
                yield 0.5
                start = read_shape()
                rnd = random.Random(act[1])
                ids = list(orc.order)
                vis = {i: True for i in ids}
                for n in range(100):
                    i = ids[n % len(ids)]
                    vis[i] = not vis[i]
                    route.set(i, 1.0, vis[i])
                    yield 0.05
                for n in range(100):
                    i = ids[n % len(ids)]
                    route.set(i, round(rnd.uniform(0.0, 1.0), 6), vis[i])
                    yield 0.05
                for i in ids:
                    route.set(i, 1.0, True)
                yield 0.5
                orc.check_against("C4", read_shape(), start, note="100 eye + 100 slider moves, back to start")
            elif k == "undo":
                with bpy.context.temp_override(**ov()):
                    bpy.ops.ed.undo()
                orc.order, orc.L, orc.active, orc.solo = hist.pop()
                yield 0.5
            yield 0.2
        if route is not None and ROUTE.startswith("ideal") and CASE in (3, 5):
            ts = []
            i = orc.order[0]
            for n in range(20):
                t0 = time.perf_counter()
                route.set(i, 0.5 if n % 2 else 0.6, True)
                read_shape()
                ts.append((time.perf_counter() - t0) * 1000)
                yield 0.05
            R["c10_ms"] = statistics.median(ts)
    except Unsupported as e:
        expressible = False
        log("unsupported", e)
    except Exception:  # noqa: BLE001
        expressible = False
        R["error"] = traceback.format_exc()
        log(R["error"])
    if route is None:
        import hashlib
        R["final_sha256"] = hashlib.sha256(read_shape().astype(np.float32).tobytes()).hexdigest()
    R["checks"] = orc.checks
    R["expressible"] = expressible
    R["pass"] = G.grade(orc.checks, expressible) if route is not None else None
    R["by_clause"] = {}
    for c in orc.checks:
        d = R["by_clause"].setdefault(c["clause"], [0, 0])
        d[0] += int(c["pass"])
        d[1] += 1
    R["done"] = True


GEN = {"g": None}


def step():
    try:
        if GEN["g"] is None:
            GEN["g"] = run_case()
        return next(GEN["g"])
    except StopIteration:
        pass
    except Exception:  # noqa: BLE001
        R["error"] = traceback.format_exc()
        log(R["error"])
    json.dump(R, open(OUT, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.quit_blender()
    return None


if os.environ.get("ESL_INNER") == "1":
    bpy.app.timers.register(step, first_interval=2.0)
else:
    outer()
