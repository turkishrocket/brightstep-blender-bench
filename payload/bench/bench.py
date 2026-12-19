# SPDX-License-Identifier: GPL-3.0-or-later
# Easy Bas Relief tuning benchmark, one model per Blender run:
#   blender -b --factory-startup --python bench/bench.py -- <out.json> <index>
# Needs the extension installed. Truth and scoring are this file's own ray casts; the add-on's solver is never
# imported here. The baseline (Z pass + Displace) uses the add-on's depth sampler and plate builder with a linear
# height map (same depth, same grid, same plate, same base: only the height function differs).
import hashlib, json, math, os, platform, sys, time, traceback
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT, IDX = ARGS[0], int(ARGS[1])
HERE = os.path.dirname(os.path.abspath(__file__))
MOD = "bl_ext.user_default.easy_bas_relief"
MESHES = os.path.join(HERE, "meshes")
SIZE, BASE, DETAIL = 100.0, 2.0, 1024
OFF_J, OFF_I = 0.3, 0.2  # sample point inside each grid cell (never on a vertex or a diagonal)

CASES = [
    ("venus_front", "ply:scan_venus_de_milo", "FRONT", 4), ("boulder_01", "ply:scan_ph_boulder_01", "FRONT", 8),
    ("namaqua_06_top", "ply:scan_ph_namaqualand_boulder_06", "TOP", 2),
    ("drill_press", "ply:hard_ph_drill_press_01", "FRONT", 4),
    ("compressor_left", "ply:hard_ph_military_compressor", "LEFT", 8),
    ("sphere", "sphere", "FRONT", 2), ("torus", "torus", "FRONT", 4), ("steps", "steps", "FRONT", 8),
    ("text", "text", "FRONT", 2), ("suzanne", "suzanne", "FRONT", 4), ("coin", "coin", "TOP", 2),
    ("rock", "rock", "FRONT", 8), ("snowman", "snowman", "FRONT", 4), ("gear", "gear", "TOP", 4),
    ("wave", "wave", "TOP", 2), ("cup", "cup", "FRONT", 8), ("tree", "tree", "FRONT", 2),
    ("suzanne_left", "suzanne", "LEFT", 8), ("dumbbell", "dumbbell", "FRONT", 4),
    ("venus_left", "ply:scan_venus_de_milo", "LEFT", 8),
]
VIEWS = {"FRONT": ((1, 0, 0), (0, 0, 1), (0, -1, 0)), "LEFT": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
         "TOP": ((1, 0, 0), (0, 1, 0), (0, 0, 1))}


def last():
    return bpy.context.active_object


def text_obj(body, size, extrude, bevel, loc=(0, 0, 0), rot=(0, 0, 0)):
    bpy.ops.object.text_add(location=loc, rotation=rot)
    ob = last()
    ob.data.body = body
    ob.data.size = size
    ob.data.extrude = extrude
    ob.data.bevel_depth = bevel
    ob.data.align_x = "CENTER"
    ob.data.align_y = "CENTER"
    return ob


def build(kind):
    ops = bpy.ops.mesh
    R90 = math.pi / 2
    if kind.startswith("ply:"):
        bpy.ops.wm.ply_import(filepath=os.path.join(MESHES, kind[4:] + ".ply"))
    elif kind == "sphere":
        ops.primitive_uv_sphere_add(segments=128, ring_count=64, radius=1)
    elif kind == "torus":
        ops.primitive_torus_add(major_segments=96, minor_segments=48, rotation=(R90, 0, 0))
    elif kind == "steps":
        for s, y in ((1.0, 0.0), (0.6, -0.3), (0.3, -0.6)):
            ops.primitive_cube_add(location=(0, y, 0), scale=(s, 0.2, s))
    elif kind == "text":
        text_obj("RELIEF", 1.0, 0.1, 0.02, rot=(R90, 0, 0))
    elif kind == "suzanne":
        ops.primitive_monkey_add()
        m = last().modifiers.new("s", "SUBSURF")
        m.levels = 2
    elif kind == "coin":
        ops.primitive_cylinder_add(vertices=128, radius=1, depth=0.15)
        text_obj("1 OZ", 0.6, 0.03, 0.0, loc=(0, 0, 0.075))
    elif kind == "rock":
        ops.primitive_ico_sphere_add(subdivisions=6, radius=1)
        me = last().data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        rng = np.random.default_rng(7)
        d = rng.normal(size=(12, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        f = rng.uniform(2, 9, 12)
        ph = rng.uniform(0, 6.3, 12)
        n = co / np.linalg.norm(co, axis=1, keepdims=True)
        bump = sum(np.sin(f[k] * (n @ d[k]) + ph[k]) / f[k] for k in range(12))
        co = co * (1 + 0.35 * bump)[:, None]
        me.vertices.foreach_set("co", co.ravel())
        me.update()
    elif kind == "snowman":
        for r, z in ((1.0, 0.0), (0.7, 1.4), (0.5, 2.5)):
            ops.primitive_uv_sphere_add(segments=96, ring_count=48, radius=r, location=(0, 0, z))
        ops.primitive_cone_add(vertices=64, radius1=0.1, depth=0.5, location=(0, -0.6, 2.5), rotation=(R90, 0, 0))
    elif kind == "gear":
        bm = bmesh.new()
        pts = []
        for k in range(96):
            a = 2 * math.pi * k / 96
            r = 1.0 if (k % 4) in (0, 1) else 0.85
            pts.append(bm.verts.new((r * math.cos(a), r * math.sin(a), 0)))
        f = bm.faces.new(pts)
        ext = bmesh.ops.extrude_face_region(bm, geom=[f])
        bmesh.ops.translate(bm, vec=(0, 0, 0.3), verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new("gear")
        bm.to_mesh(me)
        ob = bpy.data.objects.new("gear", me)
        bpy.context.collection.objects.link(ob)
        ops.primitive_cylinder_add(vertices=64, radius=0.3, depth=1.0, location=(0, 0, 0.15))
        cut = last()
        m = ob.modifiers.new("b", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.object = cut
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="b")
        bpy.data.objects.remove(cut)
    elif kind == "wave":
        ops.primitive_grid_add(x_subdivisions=200, y_subdivisions=200, size=2)
        me = last().data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[:, 2] = 0.1 * np.sin(6 * co[:, 0]) * np.cos(6 * co[:, 1])
        me.vertices.foreach_set("co", co.ravel())
        me.update()
    elif kind == "cup":
        ops.primitive_cylinder_add(vertices=128, radius=0.6, depth=1.2)
        ops.primitive_torus_add(major_segments=64, minor_segments=24, major_radius=0.35, minor_radius=0.08,
                                location=(0.75, 0, 0), rotation=(R90, 0, 0))
    elif kind == "tree":
        for r, z in ((1.0, 0.5), (0.75, 1.1), (0.5, 1.6)):
            ops.primitive_cone_add(vertices=96, radius1=r, depth=1.0, location=(0, 0, z))
        ops.primitive_cylinder_add(vertices=48, radius=0.15, depth=0.6, location=(0, 0, -0.2))
    elif kind == "dumbbell":
        for x in (-1, 1):
            ops.primitive_uv_sphere_add(segments=96, ring_count=48, radius=0.5, location=(x, 0, 0))
        ops.primitive_cylinder_add(vertices=48, radius=0.15, depth=2.0, rotation=(0, R90, 0))
        for o in bpy.context.scene.objects:
            o.select_set(True)
        bpy.ops.transform.rotate(value=math.radians(30), orient_axis="Z", center_override=(0, 0, 0))
    # one object
    for o in bpy.context.scene.objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = [o for o in bpy.context.scene.objects][0]
    bpy.ops.object.convert(target="MESH")
    if len(bpy.context.selected_objects) > 1:
        bpy.ops.object.join()
    ob = last()
    ob.name = "Model"
    return ob


def world_tris(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    tri = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    mw = np.array(ev.matrix_world)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    ev.to_mesh_clear()
    return co, tri.reshape(-1, 3)


def mesh_hash(ob):
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    return hashlib.sha256(co.tobytes() + np.array(ob.matrix_world, np.float32).tobytes()).hexdigest()


def truth(co, tri, basis, fr):
    r, u, t = (np.array(b, float) for b in basis)
    u0, v0, px, W, H = fr
    bvh = BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)
    pw = co @ t
    far = float(pw.max()) + 1.0
    d = Vector((-t).tolist())
    N = np.zeros((H - 1, W - 1, 3))
    M = np.zeros((H - 1, W - 1), bool)
    R, U = Vector((r * px).tolist()), Vector((u * px).tolist())
    base = Vector((r * u0 + u * v0 + t * far).tolist())
    rv, uv_, tv = Vector(r.tolist()), Vector(u.tolist()), Vector(t.tolist())
    for i in range(H - 1):
        row = base + U * (i + 0.5 + OFF_I)
        for j in range(W - 1):
            hit = bvh.ray_cast(row + R * (j + 0.5 + OFF_J), d)
            if hit[0] is not None:
                n = hit[1]
                nv = (n.dot(rv), n.dot(uv_), n.dot(tv))
                if nv[2] < 0:
                    nv = (-nv[0], -nv[1], -nv[2])
                N[i, j] = nv
                M[i, j] = True
    return N, M


def score_relief(ob, W, H, budget_mm, unit, Nt, Mt):
    co, tri = world_tris(ob)
    co_mm = co / unit
    zmin, zmax = float(co_mm[:, 2].min()), float(co_mm[:, 2].max())
    xmin, xmax = float(co_mm[:, 0].min()), float(co_mm[:, 0].max())
    ymin, ymax = float(co_mm[:, 1].min()), float(co_mm[:, 1].max())
    res = {"plate_mm": [round(xmax - xmin, 4), round(ymax - ymin, 4), round(zmax - zmin, 4)]}
    res["depth_err_mm"] = abs((zmax - zmin - BASE) - budget_mm)
    # watertight + orientation
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    res["edges_not2"] = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    res["loose_verts"] = sum(1 for v in bm.verts if not v.link_faces)
    bm.free()
    a, b, c = co_mm[tri[:, 0]], co_mm[tri[:, 1]], co_mm[tri[:, 2]]
    res["volume_mm3"] = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    res["watertight"] = res["edges_not2"] == 0 and res["loose_verts"] == 0 and res["volume_mm3"] > 0
    # undercut: every face that does not face up is a side wall (on the border) or the flat bottom
    nrm = np.cross(b - a, c - a)
    eps = 1e-6
    down = nrm[:, 2] <= 0
    on_bottom = (np.abs(a[:, 2] - zmin) < eps) & (np.abs(b[:, 2] - zmin) < eps) & (np.abs(c[:, 2] - zmin) < eps)
    def border(p):
        return (np.abs(p[:, 0] - xmin) < eps) | (np.abs(p[:, 0] - xmax) < eps) | \
            (np.abs(p[:, 1] - ymin) < eps) | (np.abs(p[:, 1] - ymax) < eps)
    wall = border(a) & border(b) & border(c) & (np.abs(nrm[:, 2]) < 1e-9 * np.linalg.norm(nrm, axis=1) + 1e-12)
    res["undercut_faces"] = int((down & ~on_bottom & ~wall).sum())
    # read the top head-on, same sample points as the truth
    bvh = BVHTree.FromPolygons(co_mm.tolist(), tri.tolist(), all_triangles=True)
    sx, sy = (xmax - xmin) / (W - 1), (ymax - ymin) / (H - 1)
    d = Vector((0, 0, -1))
    hgt = np.zeros((H - 1, W - 1))
    Nr = np.zeros((H - 1, W - 1, 3))
    top = zmax + 1.0
    for i in range(H - 1):
        y = ymin + (i + OFF_I) * sy
        for j in range(W - 1):
            hit = bvh.ray_cast((xmin + (j + OFF_J) * sx, y, top), d)
            if hit[0] is not None:
                hgt[i, j] = hit[0][2] - zmin - BASE
                Nr[i, j] = hit[1]
    Ms = hgt > 0.005 * budget_mm
    inter, union = (Ms & Mt).sum(), (Ms | Mt).sum()
    res["iou"] = float(inter / max(union, 1))
    cosang = np.clip((Nr * Nt).sum(-1), -1, 1)
    res["normal_err_deg"] = float(np.degrees(np.arccos(cosang[Mt])).mean())
    res["bg_min_mm"] = float(hgt[~Mt].min()) if (~Mt).any() else 0.0
    return res


def main():
    r = {"ok": False, "idx": IDX, "blender": bpy.app.version_string, "os": platform.system(),
         "machine": platform.machine()}
    try:
        name, kind, view, pct = CASES[IDX]
        r.update(name=name, view=view, budget_pct=pct)
        bpy.ops.preferences.addon_enable(module=MOD)
        mod = sys.modules[MOD]
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        model = build(kind)
        r["faces"] = len(model.data.polygons)
        h0 = mesh_hash(model)
        co, tri = world_tris(model)
        basis = VIEWS[view]
        r_, u_, t_ = (np.array(b, float) for b in basis)
        fr = mod.relief.frame(co @ r_, co @ u_, DETAIL)
        u0, v0, px, W, H = fr
        r["grid"] = [W, H]
        budget_mm = pct / 100.0 * SIZE * DETAIL / ((DETAIL - 1) * (1 + 2 * mod.relief.MARGIN))
        r["budget_mm"] = budget_mm
        unit = mod.unit_per_mm(bpy.context.scene)
        t0 = time.perf_counter()
        Nt, Mt = truth(co, tri, basis, fr)
        r["truth_s"] = time.perf_counter() - t0
        # ours, through the operator (timed), then one undo
        p = bpy.context.scene.easy_bas_relief
        p.view, p.size_mm, p.depth_mm, p.base_mm, p.detail = view, SIZE, budget_mm, BASE, DETAIL
        for o in bpy.context.scene.objects:
            o.select_set(o is model)
        bpy.context.view_layer.objects.active = model
        n_before = len(bpy.data.objects)
        bpy.ops.ed.undo_push(message="bench: before relief")
        t0 = time.perf_counter()
        res = bpy.ops.easy_bas_relief.make()
        r["make_s"] = time.perf_counter() - t0
        ob = bpy.context.active_object
        r["op"] = list(res)
        r["ours"] = score_relief(ob, W, H, budget_mm, unit, Nt, Mt)
        relief_name = ob.name
        bpy.ops.ed.undo_push(message="bench: after relief")
        bpy.ops.ed.undo()
        m2 = bpy.data.objects.get("Model")
        r["undo_ok"] = (relief_name not in bpy.data.objects and len(bpy.data.objects) == n_before)
        r["source_unchanged"] = m2 is not None and mesh_hash(m2) == h0
        # baseline: Z pass + Displace (linear), same depth, grid, plate and base
        m2 = bpy.data.objects.get("Model")
        ob2, _ = mod.build_relief(bpy.context, [m2], view, SIZE, budget_mm, BASE, DETAIL, 0.0,
                                  heights=lambda z, m, b, px_: mod.relief.linear(z, m, b))
        r["base"] = score_relief(ob2, W, H, budget_mm, unit, Nt, Mt)
        o, b = r["ours"], r["base"]
        r["clauses"] = {
            "below_baseline": o["normal_err_deg"] < b["normal_err_deg"],
            "iou_099": o["iou"] >= 0.99,
            "depth_exact": o["depth_err_mm"] <= 0.001 and abs(o["bg_min_mm"]) <= 0.001,
            "no_undercut": o["undercut_faces"] == 0,
            "watertight": bool(o["watertight"]),
            "under_10s": r["make_s"] < 10.0,
            "undo": bool(r["undo_ok"] and r["source_unchanged"]),
        }
        r["ok"] = True
    except Exception:
        r["error"] = traceback.format_exc()
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    json.dump(r, open(OUT, "w"), indent=1, default=float)
    print("BENCH", IDX, json.dumps({k: r.get(k) for k in ("ok", "name", "make_s", "clauses", "error")}, default=str))


main()
