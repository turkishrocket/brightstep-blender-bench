# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 identity, child side: enable the installed version; hash geometry per image and mode.
import json, os, sys
import bpy
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import q10lib as Q
A = sys.argv[sys.argv.index("--") + 1:]
OUT, LST = A[0], A[1]
MOD = "bl_ext.user_default.easy_image_trace"
bpy.ops.preferences.addon_enable(module=MOD)
R = {"file": str(getattr(sys.modules.get(MOD), "__file__", "")), "h": {}}
import tomllib
try:
    R["file"] += " v=" + tomllib.load(open(os.path.join(os.path.dirname(R["file"]), "blender_manifest.toml"), "rb"))["version"]
except Exception as e:
    R["file"] += " v?" + str(e)[:60]
s = bpy.context.scene.easy_image_trace
for tag, p in json.load(open(LST)):
    for mode, d, b in (("CURVE", 0.0, 0.0), ("CURVE", 0.0375, 0.005), ("MESH", 0.0, 0.0), ("MESH", 0.003, 0.0),
                       ("MESH", 0.0375, 0.0)):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        s.filepath = p; s.output = mode; s.depth = d; s.bevel = b
        try:
            r = sorted(bpy.ops.easy_image_trace.trace())
        except Exception as e:
            r = ["EXC " + str(e)[:100]]
        R["h"]["%s|%s_d%g_b%g" % (tag, mode, d, b)] = "%s:%s" % (",".join(r), Q.geo_hash(list(bpy.data.objects)))
json.dump(R, open(OUT, "w"), indent=1)
