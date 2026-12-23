"""bench_ivy.py: Blender harness for the Easy Ivy kill test (free IvyGen 0.1.5, extensions.blender.org, GPL-2.0+).

  blender -b --factory-startup --python benchmark/bench_ivy.py -- base <i0> <i1> <out.json>
      grows IvyGen on tuning cases i0..i1-1 (0-based) at each setting in SETTINGS and grades with ivyspec.grade.
  blender -b --factory-startup --python benchmark/bench_ivy.py -- selftest <out.json>
      runs ivyspec.selftest on all 20 cases (Blender's bundled numpy), no bpy use.
IvyGen is loaded from ivygen/__init__.py (the unmodified 0.1.5 zip content) and registered here.
"""
import importlib.util, json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ivyspec

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def target_extent(case):
    v, f = ivyspec.world(case)
    idx = np.asarray(case["target"], int)
    p = v[f[idx].reshape(-1)]
    return float(np.linalg.norm(p.max(0) - p.min(0)))


# Fixed before the run (SPEC.md "Kill test"): defaults, and three generous settings a buyer could find.
def settings(case):
    ext = target_extent(case)
    long_ = dict(maxIvyLength=max(1.0, 1.5 * ext), maxTime=150.0)
    return [
        ("S0 defaults", None),
        ("S1 long", dict(long_)),
        ("S2 long dense", dict(long_, branchingProbability=0.25, leafProbability=0.7, ivyLeafSize=0.04,
                               adhesionWeight=0.5)),
        ("S3 long big leaves", dict(long_, ivyLeafSize=0.06, ivySize=0.05, branchingProbability=0.25,
                                    leafProbability=0.7, adhesionWeight=0.5)),
    ]


def load_ivygen():
    spec = importlib.util.spec_from_file_location("ivygen", os.path.join(HERE, "..", "ivygen", "__init__.py"))
    mod = importlib.util.module_from_spec(spec); sys.modules["ivygen"] = mod; spec.loader.exec_module(mod)
    mod.register()
    return mod


def build_host(case):
    import bpy
    from mathutils import Matrix
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("host")
    me.from_pydata([tuple(x) for x in case["verts"]], [], [tuple(x) for x in case["faces"]])
    me.update()
    ob = bpy.data.objects.new("host", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = Matrix(case["matrix"])
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.context.view_layer.update()
    bpy.context.scene.cursor.location = seed_out(case)
    return ob


def seed_out(case, off=0.005):
    """Ruling 23 Dec 00:05 (oracle review F1): the IvyGen seed sits 5 mm out along the nearest host triangle's
    normal, so it never starts inside the host (case 4 was 1.2 mm inside). seed_local and grade() are unchanged."""
    v, f = ivyspec.world(case)
    s = np.asarray(ivyspec.seed_world(case), float)
    _, t = ivyspec.closest_on_tris(s[None, :], v, f)
    n, _ = ivyspec.tri_normals(v, f[t])
    return (s + n[0] * off).tolist()


class _Arr(np.ndarray):
    """ndarray whose truth value is 'has rows' (grade() uses `route.get(...) or default`)."""
    def __bool__(self):
        return self.size > 0


def read_route():
    """Memory-light read (k2, 22 Dec): numpy foreach_get instead of Python lists (k1 runners died on large hosts)."""
    import bpy
    stems, leaves = [np.zeros((0, 4))], [np.zeros((0, 4, 3))]
    for ob in bpy.data.objects:
        if ob.type == "CURVE" and ob.name.startswith("IVY_Curve"):
            M = np.array(ob.matrix_world); bev = ob.data.bevel_depth
            for sp in ob.data.splines:
                n = len(sp.points)
                co = np.empty(n * 4, np.float32); sp.points.foreach_get("co", co); co = co.reshape(n, 4)[:, :3]
                r = np.empty(n, np.float32); sp.points.foreach_get("radius", r)
                w = co.astype(float) @ M[:3, :3].T + M[:3, 3]
                stems.append(np.hstack([w, (r.astype(float) * bev)[:, None]]))
        if ob.type == "MESH" and ob.name.startswith("IvyLeaf"):
            me = ob.data; M = np.array(ob.matrix_world)
            co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]
            lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
            ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
            vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi)
            q = ls[lt == 4]
            idx = np.stack([vi[q], vi[q + 1], vi[q + 2], vi[q + 3]], 1)
            leaves.append(co[idx])
    return {"stems": np.vstack(stems).view(_Arr), "leaves": np.concatenate(leaves).view(_Arr)}


def run_base(i0, i1, out, only=None):
    import bpy, resource
    load_ivygen()
    res = {"route": "IvyGen 0.1.5", "blender": bpy.app.version_string, "cases": [], "ok": True}
    for case in ivyspec.tuning()[i0:i1]:
        row = {"case": case["id"], "name": case["name"], "settings": []}
        for si, (name, s) in enumerate(settings(case)):
            if only is not None and si != only:
                continue
            build_host(case)
            json.dump(dict(res, running={"case": case["id"], "setting": name}), open(out, "w"), default=str)
            t = time.time(); err = None
            try:
                if s is None:
                    r = bpy.ops.curve.ivy_gen(updateIvy=True, defaultIvy=True)
                else:
                    props = bpy.context.window_manager.ivy_gen_props
                    for k, val in s.items():
                        setattr(props, k, val)
                    r = bpy.ops.curve.ivy_gen(updateIvy=True, defaultIvy=False)
            except Exception:
                err = traceback.format_exc()[-800:]; r = None
            dt = time.time() - t
            route = read_route()
            g = ivyspec.grade(case, route) if err is None else {"pass_C1_C2": False, "C1": False, "C2": False}
        if err is None:
            try:
                g.update(tube_check(case))
            except Exception:
                g["tube_error"] = traceback.format_exc()[-600:]
            g.update(setting=name, params=s, op_result=str(r), seconds=round(dt, 2), error=err,
                     maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
            del route
            print("case %2d %-22s %-20s %6.1fs stems %6d leaves %6d C1=%s C2=%s %s" % (
                case["id"], case["name"], name, dt, g.get("n_stem_points", 0), g.get("n_leaves", 0), g["C1"], g["C2"],
                {k: g.get(k) for k in ("C1_inside", "C1_attached_frac", "C2_coverage", "leaf_size_L")}), flush=True)
            row["settings"].append(g)
            # reset props to defaults between settings
            props = bpy.context.window_manager.ivy_gen_props
            for k in ("maxIvyLength", "maxTime", "branchingProbability", "leafProbability", "ivyLeafSize", "ivySize",
                      "adhesionWeight"):
                props.property_unset(k)
        row["pass_any"] = any(x["pass_C1_C2"] for x in row["settings"])
        row["pass_defaults"] = any(x["pass_C1_C2"] for x in row["settings"] if x["setting"].startswith("S0"))
        res["cases"].append(row)
        json.dump(res, open(out, "w"), indent=1, default=str)
    json.dump(res, open(out, "w"), indent=1, default=str)


def load_ours():
    """Our add-on from the payload's src/ (the same files as the zip), registered like an enabled extension."""
    src = os.path.join(HERE, "..", "src")
    spec = importlib.util.spec_from_file_location("easy_ivy", os.path.join(src, "__init__.py"),
                                                  submodule_search_locations=[src])
    mod = importlib.util.module_from_spec(spec); sys.modules["easy_ivy"] = mod; spec.loader.exec_module(mod)
    mod.register()
    return mod


def host_hash(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    return [float(co.astype(float).sum()), len(me.vertices), len(me.polygons), round(float(np.array(ob.matrix_world).sum()), 9),
            len(ob.modifiers)]


def attr_np(me, name, n):
    """Named attribute as float array of length n (bool/float), robust to the bool foreach quirks seen in b1/b2."""
    a = me.attributes.get(name)
    if a is None or len(a.data) != n:
        return np.zeros(n)
    if a.data_type == "BOOLEAN":
        return np.array([d.value for d in a.data], float)
    buf = np.empty(n, np.float32); a.data.foreach_get("value", buf)
    return buf.astype(float)


def tube_check(case):
    """QA-001 fix check: the rendered/exported stem tube vertices (not graded by ivyspec) must sit within
    2 x stem radius + 1 mm of the host surface. Reads the evaluated mesh: non-centreline verts not on leaf faces."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    v, f = ivyspec.world(case)
    worst = 0.0; n = 0; rmax = 0.0
    for ob in bpy.data.objects:
        if "easy_ivy_host" not in ob:
            continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); M = np.array(ev.matrix_world)
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]
        st = attr_np(me, "ivy_stem", len(me.vertices)) > 0.5
        rmax = max(rmax, float(attr_np(me, "ivy_r", len(me.vertices))[st].max(initial=0)))
        lf = attr_np(me, "ivy_leaf", len(me.polygons)) > 0.5
        vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi)
        ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
        onleaf = np.zeros(len(me.vertices), bool)
        for k in range(4):
            q = ls[lf & (lt == 4)] + k
            onleaf[vi[q]] = True
        tube = co[~st & ~onleaf]
        ev.to_mesh_clear()
        if len(tube) > 20000:
            tube = tube[np.random.default_rng(6604).choice(len(tube), 20000, replace=False)]
        if len(tube):
            d, _ = ivyspec.closest_on_tris(tube, v, f)
            worst = max(worst, float(d.max())); n += len(tube)
    return {"tube_verts_checked": n, "tube_max_dist": worst, "tube_ok": n > 0 and worst <= 2 * rmax + 0.001}


def flipped_check(case):
    """QA-001 #12: same host with every face reversed must still get ivy outside (C1 vs the original case)."""
    import bpy
    c2 = dict(case, faces=[list(reversed(t)) for t in case["faces"]])
    ob = build_host(c2)
    sel = np.zeros(len(ob.data.polygons), bool); sel[list(case["target"])] = True
    ob.data.polygons.foreach_set("select", sel.tolist())
    r = bpy.ops.object.easy_ivy_grow(density="FULL", leaf_size=0.06)
    bpy.context.view_layer.update()
    g = ivyspec.grade(case, read_ours())
    return {"flip_op": str(r), "flip_C1": g["C1"], "flip_inside": g.get("C1_inside"), "flip_C2": g["C2_coverage"],
            "flip_C3": g.get("C3_facing_frac"), "flip_pass": bool(g["pass_C1_C2"] and g.get("C3"))}


def zero_area_check():
    """QA-001 #14: a host with only a zero-area face -> plain CANCELLED message, no Python error."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("z"); me.from_pydata([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [], [(0, 1, 2)]); me.update()
    ob = bpy.data.objects.new("z", me); bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    try:
        r = bpy.ops.object.easy_ivy_grow()
        return {"zero_area": str(r), "zero_area_ok": "CANCELLED" in str(r)}
    except Exception as e:
        return {"zero_area": repr(e)[-200:], "zero_area_ok": False}


def cursor_check(case):
    """SPEC More options: grow from the 3D cursor; the first stem point must start near the cursor."""
    import bpy
    ob = build_host(case)
    sel = np.zeros(len(ob.data.polygons), bool); sel[list(case["target"])] = True
    ob.data.polygons.foreach_set("select", sel.tolist())
    v, f = ivyspec.world(case)
    cur = v[f[case["target"][len(case["target"]) // 2]]].mean(0)
    bpy.context.scene.cursor.location = cur.tolist()
    bpy.ops.object.easy_ivy_grow(density="LIGHT", leaf_size=0.06, from_cursor=True)
    bpy.context.view_layer.update()
    rt = read_ours(); g = ivyspec.grade(case, rt)
    d0 = float(np.linalg.norm(np.asarray(rt["stems"])[0, :3] - cur)) if len(rt["stems"]) else None
    return {"cursor_first_stem_dist": d0, "cursor_C1": g["C1"], "cursor_ok": d0 is not None and d0 < 0.2 and g["C1"]}


def read_ours():
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    stems, leaves = [np.zeros((0, 4))], [np.zeros((0, 4, 3))]
    for ob in bpy.data.objects:
        if "easy_ivy_host" not in ob:
            continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); M = np.array(ev.matrix_world)
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]
        print("  eval mesh: verts %d polys %d attrs %s" % (len(me.vertices), len(me.polygons), [
            (a.name, a.domain, a.data_type, len(a.data)) for a in me.attributes if a.name.startswith("ivy")]), flush=True)
        st = attr_np(me, "ivy_stem", len(me.vertices)) > 0.5
        r = attr_np(me, "ivy_r", len(me.vertices))
        stems.append(np.hstack([co[st], r[st].astype(float)[:, None]]))
        lf = attr_np(me, "ivy_leaf", len(me.polygons)) > 0.5
        lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
        ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
        vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi)
        q = ls[(lt == 4) & lf]
        leaves.append(co[np.stack([vi[q], vi[q + 1], vi[q + 2], vi[q + 3]], 1)])
        ev.to_mesh_clear()
    return {"stems": np.vstack(stems).view(_Arr), "leaves": np.concatenate(leaves).view(_Arr)}



def run_ours(ids, out, density="FULL", leaf=0.06):
    """Builder dev loop (not QA): grow with the SPEC harness contract and grade with the frozen oracle."""
    import bpy
    res = {"route": "Easy Ivy (builder dev run)", "blender": bpy.app.version_string, "cases": [], "ok": True}
    load_ours()
    for case in ivyspec.tuning():
        if case["id"] not in ids:
            continue
        ob = build_host(case)
        tgt = set(case["target"])
        sel = np.zeros(len(ob.data.polygons), bool); sel[list(tgt)] = True
        ob.data.polygons.foreach_set("select", sel.tolist())
        h0 = host_hash(ob)
        json.dump(dict(res, running={"case": case["id"]}), open(out, "w"), default=str)
        t = time.time(); err = None; r = None
        try:
            r = bpy.ops.object.easy_ivy_grow(density=density, leaf_size=leaf)
        except Exception:
            err = traceback.format_exc()[-1500:]
        t_op = time.time() - t
        bpy.context.view_layer.update()
        route = read_ours() if err is None else {"stems": [], "leaves": []}
        t_all = time.time() - t
        g = ivyspec.grade(case, route) if err is None else {"pass_C1_C2": False, "C1": False, "C2": False}
        if err is None:
            try:
                g.update(tube_check(case))
            except Exception:
                g["tube_error"] = traceback.format_exc()[-600:]
        h1 = host_hash(ob)
        ivy = [o for o in bpy.data.objects if "easy_ivy_host" in o]
        g.update(op_result=str(r), error=err, seconds_op=round(t_op, 2), seconds_op_eval=round(t_all, 2),
                 host_unchanged=h0 == h1, n_ivy_objects=len(ivy),
                 own_covered=float(ivy[0]["easy_ivy_covered"]) if ivy else None)
        print("case %2d %-22s op %5.1fs +eval %5.1fs stems %6d leaves %6d C1=%s C2=%s C3=%s %s" % (
            case["id"], case["name"], t_op, t_all, g.get("n_stem_points", 0), g.get("n_leaves", 0), g["C1"], g["C2"],
            g.get("C3"), {k: g.get(k) for k in ("C1_inside", "C1_attached_frac", "C2_coverage", "leaf_size_L",
                                                 "C3_facing_frac", "host_unchanged")}), flush=True)
        if err:
            print(err, flush=True)
        if err is None and not case["large"]:
            for name, fn in (("smoke", lambda: extra_checks(g["n_leaves"])), ("gltf", lambda: gltf_check(g["n_leaves"])),
                             ("mod", lambda: modifier_check(case)), ("flip", lambda: flipped_check(case)),
                             ("cursor", lambda: cursor_check(case)), ("zero", zero_area_check)):
                try:
                    g.update(fn())
                except Exception:
                    g[name + "_error"] = traceback.format_exc()[-600:]
            print("   extra:", {k: g.get(k) for k in g if k.startswith(("C5", "C6", "C8", "mod", "flip", "cursor", "zero", "tube")) or k.endswith("_error")},
                  flush=True)
        res["cases"].append(g)
        json.dump(res, open(out, "w"), indent=1, default=str)
    json.dump(res, open(out, "w"), indent=1, default=str)


def ivy_objects():
    import bpy
    return [o for o in bpy.data.objects if "easy_ivy_host" in o]


def undo_check():
    """C8 one UNDO: push, grow, undo once -> no ivy object left (headless undo may be unavailable: reported)."""
    import bpy
    bpy.ops.object.easy_ivy_remove()
    before = len(ivy_objects())
    bpy.ops.ed.undo_push(message="before ivy")
    bpy.ops.object.easy_ivy_grow(density="FULL", leaf_size=0.06)
    grown = len(ivy_objects())
    bpy.ops.ed.undo()
    after = len(ivy_objects())
    return {"C8_undo": [before, grown, after], "C8_one_undo_ok": before == 0 and grown == 1 and after == 0}


def modifier_check(case):
    """Host with a Displace modifier (5 cm out): ivy must follow the evaluated surface (C1 vs the evaluated mesh)
    and the host datablock must stay unchanged."""
    import bpy
    ob = build_host(case)
    sel = np.zeros(len(ob.data.polygons), bool); sel[list(case["target"])] = True
    ob.data.polygons.foreach_set("select", sel.tolist())
    m = ob.modifiers.new("disp", "DISPLACE"); m.strength = 0.05; m.mid_level = 0.0
    h0 = host_hash(ob)
    bpy.ops.object.easy_ivy_grow(density="FULL", leaf_size=0.06)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); me = ev.to_mesh()
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri)
    c2 = dict(case, verts=co.reshape(-1, 3).astype(float).tolist(), faces=tri.reshape(-1, 3).tolist())
    ev.to_mesh_clear()
    g = ivyspec.grade(c2, read_ours())
    return {"mod_C1": g["C1"], "mod_C1_inside": g.get("C1_inside"), "mod_attached": g.get("C1_attached_frac"),
            "mod_C2": g["C2_coverage"], "mod_host_unchanged": h0 == host_hash(ob)}


def gltf_check(n_leaves):
    """C6: after Make Real Mesh, export glTF (GLB), import it into an empty scene, count leaf triangles / 2."""
    import bpy, tempfile
    o = ivy_objects()[0]
    for x in bpy.context.view_layer.objects:
        x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    path = os.path.join(tempfile.mkdtemp(), "ivy.glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)
    size = os.path.getsize(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    tris = 0
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        me = ob.data; me.calc_loop_triangles()
        leafm = {i for i, mt in enumerate(me.materials) if mt and mt.name.startswith("Easy Ivy Leaf")}
        mi = np.empty(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get("material_index", mi)
        tris += int(np.isin(mi, list(leafm)).sum())
    return {"C6_gltf_bytes": size, "C6_gltf_leaves": tris / 2, "C6_gltf_within_1pct": abs(tris / 2 - n_leaves) <= 0.01 * n_leaves}


def extra_checks(n_leaves):
    """Builder smoke checks (not QA): growth animation jump vs play (C5), Make Real Mesh leaf count (C6)."""
    import bpy
    sc = bpy.context.scene
    sc.frame_start = 1
    bpy.ops.object.easy_ivy_animate(frames=100)

    def count():
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        o = next(o for o in bpy.data.objects if "easy_ivy_host" in o)
        ev = o.evaluated_get(dg); me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        r = (len(me.vertices), len(me.polygons), round(float(co.astype(float).sum()), 4)); ev.to_mesh_clear()
        return r
    sc.frame_set(40); jump40 = count()
    sc.frame_set(1)
    for f in range(1, 41):
        sc.frame_set(f)
    play40 = count()
    sc.frame_set(1); first = count()
    sc.frame_set(101); last = count()
    bpy.ops.object.easy_ivy_make_real()
    o = next(o for o in bpy.data.objects if "easy_ivy_host" in o)
    lf = attr_np(o.data, "ivy_leaf", len(o.data.polygons)) > 0.5
    return {"C5_scrub_same": jump40 == play40, "C5_counts": [first, jump40, play40, last],
            "C6_real_leaves": int(sum(lf)), "C6_within_1pct": abs(sum(lf) - n_leaves) <= 0.01 * max(1, n_leaves)}


def main():
    if argv[0] == "selftest":
        ok = ivyspec.selftest(list(range(1, 21)))
        json.dump({"selftest": "PASS" if ok else "FAIL", "ok": True}, open(argv[1], "w"))
    elif argv[0] == "base":
        import resource  # k2: cap memory at 12 GB so a runaway IvyGen fails this case, not the whole runner
        resource.setrlimit(resource.RLIMIT_AS, (12 << 30, 12 << 30))
        run_base(int(argv[1]), int(argv[2]), argv[3], int(argv[4]) if len(argv) > 4 else None)
    elif argv[0] == "ours":   # ours <ids comma list> <out.json>
        run_ours([int(x) for x in argv[1].split(",")], argv[2])


main()
