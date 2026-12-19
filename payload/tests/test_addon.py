# SPDX-License-Identifier: GPL-3.0-or-later
# blender -b --factory-startup --python tests/test_addon.py -- <out.json>   (extension installed first)
# Checks: register, panel props, Make Relief on a cube (one new object, source unchanged), Save STL writes mm
# (long side 100 mm in the file whatever the scene unit), unregister.
import json, os, struct, sys, tempfile, traceback
import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1]
MOD = "bl_ext.user_default.easy_bas_relief"
r = {"ok": False, "checks": {}}
try:
    bpy.ops.preferences.addon_enable(module=MOD)
    r["checks"]["registered"] = hasattr(bpy.types.Scene, "easy_bas_relief")
    cube = bpy.data.objects["Cube"]
    for o in bpy.context.scene.objects:
        o.select_set(o is cube)
    bpy.context.view_layer.objects.active = cube
    co0 = [tuple(v.co) for v in cube.data.vertices]
    p = bpy.context.scene.easy_bas_relief
    p.detail = 256
    n = len(bpy.data.objects)
    res = bpy.ops.easy_bas_relief.make()
    rel = bpy.context.active_object
    r["checks"]["made"] = res == {"FINISHED"} and len(bpy.data.objects) == n + 1 and rel.name.endswith("Relief")
    r["checks"]["source_unchanged"] = co0 == [tuple(v.co) for v in cube.data.vertices]
    for scale in (1.0, 0.001):
        bpy.context.scene.unit_settings.scale_length = scale
        if scale != 1.0:  # remake in the new unit
            for o in bpy.context.scene.objects:
                o.select_set(o is cube)
            bpy.context.view_layer.objects.active = cube
            bpy.ops.easy_bas_relief.make()
        path = os.path.join(tempfile.mkdtemp(), "r.stl")
        bpy.ops.easy_bas_relief.save_stl(filepath=path)
        data = open(path, "rb").read()
        nt = struct.unpack("<I", data[80:84])[0]
        arr = np.frombuffer(data[84:84 + nt * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        v = arr["v"].reshape(-1, 3)
        ext = v.max(0) - v.min(0)
        r["stl_extent_mm_scale_%g" % scale] = ext.tolist()
        r["checks"]["stl_mm_scale_%g" % scale] = bool(abs(max(ext[0], ext[1]) - 100.0) < 0.01 and abs(ext[2] - 6.0) < 0.01)
    bpy.ops.preferences.addon_disable(module=MOD)
    r["checks"]["unregistered"] = not hasattr(bpy.types.Scene, "easy_bas_relief")
    r["ok"] = all(r["checks"].values())
except Exception:
    r["error"] = traceback.format_exc()
json.dump(r, open(OUT, "w"), indent=1, default=float)
print("TEST", json.dumps(r))
