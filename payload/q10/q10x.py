# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 extras (independent QA, 2026-12-19): undo/redo of a bevelled solid, cancel paths with Bevel, panel note
# lifetime, file safety and leaks on the bevel path, network/subprocess recorder.
#   blender -b --factory-startup --python q10/q10x.py -- <out.json>
import json, os, sys, tempfile, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "qa6"))
import bpy
import numpy as np
import qa6_lib as L
import q10lib as Q
OUT = sys.argv[sys.argv.index("--") + 1:][0]
R = {"ok": False, "blender": bpy.app.version_string, "checks": {}, "notes": {}}


def check(n, c, note=None):
    R["checks"][n] = bool(c)
    if note is not None:
        R["notes"][n] = note


def counts():
    return {"objects": len(bpy.data.objects), "meshes": len(bpy.data.meshes), "curves": len(bpy.data.curves)}


try:
    L.block_network()
    bpy.ops.preferences.addon_enable(module=L.MOD)
    tmp = tempfile.mkdtemp(prefix="q10x")
    own = dict(Q.image_list("own", "x", tmp))
    thin = own["own3_script_thin.png"]; bold = own["own4_paw_leaf.png"]
    s = L.S()
    # note lifetime
    s.output = "MESH"; s.depth = 0.003; s.bevel = 0.005
    r, made, dt = L.trace_file(thin); n1 = s.bevel_note
    s.bevel = 0.0; r2, _, _ = L.trace_file(thin); n2 = s.bevel_note
    s.bevel = 0.005; s.depth = 0.0375; r3, _, _ = L.trace_file(bold); n3 = s.bevel_note
    check("N_note_set_on_thin", bool(n1), [r, n1])
    check("N_note_cleared_on_bevel0", n2 == "", [r2, n2])
    s.bevel = 0.005; s.depth = 0.003; L.trace_file(thin); s.bevel = 0.0
    R["notes"]["N_note_after_user_sets_bevel0_without_retrace"] = s.bevel_note
    s.output = "CURVE"; R["notes"]["N_note_value_after_switch_to_curve"] = s.bevel_note
    R["notes"]["N_bold_note"] = [r3, n3]
    # cancel paths with bevel
    W = 512
    a = np.ones((W, W, 3)); a[100:101, 50:460] = 0; a[200:460, 300:301] = 0
    p1 = os.path.join(tmp, "only_1px.png"); Q.save_rgb(a, p1)
    for d, b in ((0.0375, 0.005), (0.0, 0.005)):
        s.output = "MESH"; s.depth = d; s.bevel = b
        c0 = counts(); r, made, dt = L.trace_file(p1); c1 = counts()
        check("C_only_1px_bevel_d%g_cancel_nothing_made" % d, r == ["CANCELLED"] and not made, [r, c0, c1])
    s.filepath = os.path.join(tmp, "missing.png")
    try:
        rr = sorted(bpy.ops.easy_image_trace.trace())
    except Exception as e:
        rr = ["EXC " + str(e)[:100]]
    check("C_missing_file_bevel_cancel", rr != ["FINISHED"], rr)
    # leaks + source safety on bevel path
    for blk in (bpy.data.meshes, bpy.data.curves):
        for x in list(blk):
            if x.users == 0:
                blk.remove(x)
    s.output = "MESH"; s.depth = 0.0375; s.bevel = 0.005
    h0 = L.sha(thin); r, made, dt = L.trace_file(thin)
    check("F_bevel_no_temp_objects", not any(o.name.startswith("_eit") for o in bpy.data.objects), [o.name for o in bpy.data.objects])
    orph = [m.name for m in bpy.data.meshes if m.users == 0] + [c.name for c in bpy.data.curves if c.users == 0]
    check("F_bevel_no_orphan_data", not orph, orph[:10])
    check("F_bevel_source_unchanged", L.sha(thin) == h0)
    # undo / redo of a bevelled solid
    L.clear(); bpy.ops.ed.undo_push(message="qa base")
    n0 = len(bpy.data.objects)
    s.filepath = bold; s.output = "MESH"; s.depth = 0.0375; s.bevel = 0.005
    bpy.ops.easy_image_trace.trace(); n1 = len(bpy.data.objects)
    try:
        bpy.ops.ed.undo_push(message="qa after"); bpy.ops.ed.undo()
        check("U_one_undo_removes_bevel_solid", n1 > n0 and len(bpy.data.objects) == n0, [n0, n1, len(bpy.data.objects)])
        bpy.ops.ed.redo()
        ms = [o for o in bpy.data.objects if o.type == "MESH"]
        ok = len(bpy.data.objects) == n1 and ms and all(Q.metrics(o.data)[0]["clean"] for o in ms)
        check("U_redo_brings_clean_bevel_solid_back", ok, [len(bpy.data.objects)])
    except Exception as e:
        check("U_one_undo_removes_bevel_solid", False, str(e)[:200])
    check("N_no_network_calls", not L.NET["net"], L.NET["net"])
    check("N_no_subprocess_calls", not L.NET["sub"], L.NET["sub"])
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc(); print(R["error"])
R["fails"] = [k for k, v in R["checks"].items() if not v]
json.dump(R, open(OUT, "w"), indent=1, default=str)
print("Q10X fails:", R["fails"], R["notes"])
