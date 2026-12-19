# SPDX-License-Identifier: GPL-3.0-or-later
# QA print-facts (independent QA, 2026-12-19): Easy Image Trace 0.0.7 as a 3D-print source.
#   blender -b --factory-startup --python pf.py -- <out.json> mesh tuning <i,j,...> | mesh dir <set dir>
#   blender -b --factory-startup --python pf.py -- <out.json> size <image>
#   blender -b --factory-startup --python pf.py -- <out.json> stroke <tmp dir>
import json, os, struct, sys, tempfile, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import bpy, bmesh
import numpy as np
from mathutils.bvhtree import BVHTree
import qa6_lib as L

A = sys.argv[sys.argv.index("--") + 1:]
OUT, MODE = A[0], A[1]
R = {"ok": False, "blender": bpy.app.version_string, "mode": MODE}
DEPTHS = [0.0, 0.0375, 0.003]  # default (0) | 3 mm on an 80 mm long side (1 m trace) | literal 3 mm on the 1 m trace


def save_image(rgb, path, damage):  # same as bench/bench.py
    H, W = rgb.shape[:2]
    img = bpy.data.images.new("bench_src", W, H, alpha=False)
    img.pixels.foreach_set(np.concatenate([rgb[::-1], np.ones((H, W, 1))], 2).astype(np.float32).ravel())
    sc = bpy.context.scene
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    sc.view_settings.exposure = 0; sc.view_settings.gamma = 1
    st = sc.render.image_settings
    st.color_mode = "RGB"; st.color_depth = "8"
    if damage == "jpeg40":
        st.file_format = "JPEG"; st.quality = 40
    else:
        st.file_format = "PNG"; st.compression = 15
    img.save_render(path, scene=sc)
    bpy.data.images.remove(img)


def metrics_bm(bm):
    m = {"verts": len(bm.verts), "faces": len(bm.faces),
         "tris": sum(len(f.verts) - 2 for f in bm.faces),
         "nonmanifold_edges": sum(1 for e in bm.edges if len(e.link_faces) != 2),
         "boundary_edges": sum(1 for e in bm.edges if len(e.link_faces) == 1),
         "multi_face_edges": sum(1 for e in bm.edges if len(e.link_faces) > 2),
         "wire_edges": sum(1 for e in bm.edges if not e.link_faces),
         "loose_verts": sum(1 for v in bm.verts if not v.link_faces),
         "nonmanifold_verts": sum(1 for v in bm.verts if not v.is_manifold)}
    t = bm.copy()
    bmesh.ops.triangulate(t, faces=t.faces[:])
    t.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(t, epsilon=0.00001)  # as the 3D-Print Toolbox does
    m["self_intersect_faces"] = len({i for p in tree.overlap(tree) for i in p})
    try:
        m["volume"] = round(t.calc_volume(signed=True), 9)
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
    mg = metrics_bm(bm)
    bm.free()
    return raw, mg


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
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def stl_export(path, **kw):
    if hasattr(bpy.ops.wm, "stl_export"):
        bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, **kw)
        return "wm.stl_export"
    raise RuntimeError("no wm.stl_export")


def stl_roundtrip(o, tmp):
    select_only(o)
    p = os.path.join(tmp, "rt.stl")
    how = stl_export(p)
    n, ext, okfile = stl_tris_bbox(p)
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=p)
    new = [x for x in bpy.data.objects if x not in before]
    imp = new[0]
    raw, mg = metrics(imp.data)
    for x in new:
        bpy.data.objects.remove(x)
    return {"exporter": how, "stl_tris": n, "stl_extent": ext, "file_ok": okfile, "import_raw": raw,
            "import_merged": mg}


def run_mesh(path, tag, tmp):
    res = {}
    for d in DEPTHS:
        s = L.S(); s.output = "MESH"; s.depth = d
        r, made, dt = L.trace_file(path)
        objs = []
        for o in made:
            raw, mg = metrics(o.data)
            x = {"name": o.name, "type": o.type, "raw": raw, "merged": mg,
                 "dims": [round(v, 6) for v in o.dimensions]}
            if d == 0.0375 and o.type == "MESH":
                x["stl"] = stl_roundtrip(o, tmp)
                x["stl"]["tris_match"] = x["stl"]["stl_tris"] == raw["tris"]
            objs.append(x)
        res["d%g" % d] = {"result": r, "seconds": round(dt, 2), "objects": objs}
        print("PF", tag, d, r, [(x["raw"]["nonmanifold_edges"], x["merged"]["nonmanifold_edges"],
                                 x["merged"]["self_intersect_faces"]) for x in objs], flush=True)
    s = L.S(); s.output = "CURVE"; s.depth = 0.0
    return res


def dims_of(objs):
    lo = np.array([1e9] * 3); hi = -lo
    for o in objs:
        for c in o.bound_box:
            v = o.matrix_world @ __import__("mathutils").Vector(c)
            lo = np.minimum(lo, v); hi = np.maximum(hi, v)
    return [round(float(x), 6) for x in (hi - lo)]


try:
    L.block_network()
    bpy.ops.preferences.addon_enable(module=L.MOD)
    tmp = tempfile.mkdtemp(prefix="pf")
    if MODE == "mesh":
        R["images"] = {}
        if A[2] == "tuning":
            import gen
            for i in [int(x) for x in A[3].split(",")]:
                g = gen.build(i)
                p = os.path.join(tmp, "img%02d.%s" % (i, "jpg" if g["damage"] == "jpeg40" else "png"))
                save_image(g["rgb"], p, g["damage"])
                R["images"]["t%02d" % i] = run_mesh(p, "t%02d" % i, tmp)
        else:
            D = os.path.abspath(A[3])
            for t in json.load(open(os.path.join(D, "truth.json")))["images"]:
                R["images"][t["image"]] = run_mesh(os.path.join(D, t["image"]), t["image"], tmp)
    elif MODE == "size":
        p = os.path.abspath(A[2])
        sc = bpy.context.scene
        S = {}
        r, made, _ = L.trace_file(p)
        S["file_metric_m"] = {"dims_BU": dims_of(made), "result": r}
        # plain route A: metres scene, scale result to 80 mm, extrude 37.5 mm before
        s = L.S(); s.output = "MESH"; s.depth = 0.0375
        r, made, _ = L.trace_file(p)
        o = made[0]; dm = o.dimensions.copy(); k = 0.08 / max(dm.x, dm.y)
        o.scale = (k, k, k); bpy.context.view_layer.update()
        S["A_metres_scaled"] = {"dims_BU": [round(v, 6) for v in o.dimensions],
                                "display": [bpy.utils.units.to_string("METRIC", "LENGTH", v) for v in o.dimensions]}
        select_only(o)
        for name, kw in (("default", {}), ("scale1000", {"global_scale": 1000.0}),
                         ("scene_unit", {"use_scene_unit": True})):
            f = os.path.join(tmp, "a_%s.stl" % name); stl_export(f, **kw)
            S["A_metres_scaled"]["stl_" + name] = stl_tris_bbox(f)[1]
        # route B: mm scene (Length mm + Unit Scale 0.001)
        L.clear()
        sc.unit_settings.system = "METRIC"; sc.unit_settings.length_unit = "MILLIMETERS"
        sc.unit_settings.scale_length = 0.001
        s.depth = 3.0
        r, made, _ = L.trace_file(p)
        o = made[0]
        S["B_mm_scene_trace"] = {"dims_BU": [round(v, 6) for v in o.dimensions], "note": "depth=3.0 BU (user typed 3 mm)"}
        dm = o.dimensions.copy(); k = 80.0 / max(dm.x, dm.y)
        o.scale = (k, k, k); bpy.context.view_layer.update()
        S["B_mm_scene_scaled80"] = {"dims_BU": [round(v, 6) for v in o.dimensions]}
        select_only(o)
        for name, kw in (("default", {}), ("scene_unit", {"use_scene_unit": True})):
            f = os.path.join(tmp, "b_%s.stl" % name); stl_export(f, **kw)
            S["B_mm_scene_scaled80"]["stl_" + name] = stl_tris_bbox(f)[1]
        # mm scene but Unit Scale left at 1.0 (only Length = mm)
        L.clear(); sc.unit_settings.scale_length = 1.0; s.depth = 0.0
        r, made, _ = L.trace_file(p)
        S["C_mm_length_only"] = {"dims_BU": dims_of(made),
                                 "display": [bpy.utils.units.to_string("METRIC", "LENGTH", v) for v in made[0].dimensions]}
        sc.unit_settings.length_unit = "METERS"
        # image empty (reference image) and image plane sources
        L.clear(); s.output = "CURVE"; s.filepath = ""
        img = bpy.data.images.load(p, check_existing=True)
        try:
            bpy.ops.object.empty_image_add(filepath=p, align="WORLD")
            e = bpy.context.active_object
            src = "ops.object.empty_image_add"
        except Exception as ex:
            e = bpy.data.objects.new("ref", None); e.empty_display_type = "IMAGE"; e.data = img
            bpy.context.collection.objects.link(e); src = "objects.new (op failed: %s)" % str(ex)[:120]
        select_only(e)
        before = set(bpy.data.objects)
        r = bpy.ops.easy_image_trace.trace()
        S["empty"] = {"how": src, "empty_display_size": e.empty_display_size, "result": sorted(r),
                      "dims_BU": dims_of([x for x in bpy.data.objects if x not in before])}
        L.clear()
        try:
            bpy.ops.image.import_as_mesh_planes(files=[{"name": os.path.basename(p)}], directory=os.path.dirname(p))
            pl = bpy.context.active_object
            select_only(pl)
            before = set(bpy.data.objects)
            r = bpy.ops.easy_image_trace.trace()
            S["plane"] = {"plane_dims": [round(v, 6) for v in pl.dimensions], "result": sorted(r),
                          "dims_BU": dims_of([x for x in bpy.data.objects if x not in before])}
        except Exception as ex:
            S["plane"] = {"error": str(ex)[:300]}
        R["size"] = S
        print("PF size", json.dumps(S), flush=True)
    elif MODE == "stroke":
        W = 1024
        widths = [1, 2, 3, 4, 6, 8]
        def bars(ws, vertical=False):
            a = np.ones((W, W, 3), np.float32); pos = []
            for k, w in enumerate(ws):
                y0 = 120 + k * 140 if len(ws) > 1 else 500
                if vertical:
                    a[212:812, y0:y0 + w] = 0
                else:
                    a[y0:y0 + w, 212:812] = 0
                pos.append(y0)
            return a, pos
        def kept(made, y0, w, vertical):
            best = None
            for o in made:
                for sp in L.dump(o, W, W):
                    P = np.asarray(sp)
                    if vertical:
                        P = P[:, ::-1]
                    xs, ys = P[:, 0], P[:, 1]
                    if abs(ys.mean() - (y0 + w / 2)) < 8 and xs.max() - xs.min() > 450 and ys.max() - ys.min() < 30:
                        h = float(ys.max() - ys.min())
                        best = {"len": round(float(xs.max() - xs.min()), 1), "thick": round(h, 2), "pts": len(P)}
            return best
        S = {}
        for vert in (False, True):
            a, pos = bars(widths, vert)
            p = os.path.join(tmp, "all_%d.png" % vert); save_image(a, p, "")
            r, made, _ = L.trace_file(p)
            S["combined_%s" % ("v" if vert else "h")] = {
                "result": r, "objects": [L.obj_info(o) for o in made],
                "bars": {str(w): kept(made, y, w, vert) for w, y in zip(widths, pos)}}
        for w in widths:
            a, pos = bars([w])
            p = os.path.join(tmp, "one_%d.png" % w); save_image(a, p, "")
            r, made, _ = L.trace_file(p)
            S["single_%d" % w] = {"result": r, "kept": kept(made, pos[0], w, False),
                                  "objects": [L.obj_info(o) for o in made]}
        R["stroke"] = S
        print("PF stroke", json.dumps(S), flush=True)
    R["net_calls"], R["subproc_calls"] = L.NET["net"], L.NET["sub"]
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc()
    print(R["error"])
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(R, open(OUT, "w"), default=str)
