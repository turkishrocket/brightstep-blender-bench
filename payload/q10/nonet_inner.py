# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 inner side, Mesh + Extrude 0.0375 + Bevel 0.005 of the no-network run: canary, enable the installed extension, trace the held-out images.
import json, os, socket, sys, time
import bpy
A = sys.argv[sys.argv.index("--") + 1:]
OUT, HO = A[0], os.path.abspath(A[1])
R = {"ok": False, "blender": bpy.app.version_string}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3); R["canary_connect"] = "CONNECTED (network open!)"
except Exception as e:
    R["canary_connect"] = "refused: %s" % e
try:
    socket.getaddrinfo("example.com", 443); R["canary_dns"] = "RESOLVED (network open!)"
except Exception as e:
    R["canary_dns"] = "refused: %s" % e
MOD = "bl_ext.user_default.easy_image_trace"
bpy.ops.preferences.addon_enable(module=MOD)
R["enabled"] = MOD in bpy.context.preferences.addons
tr = json.load(open(os.path.join(HO, "truth.json")))
R["images"] = {}
for t in tr["images"]:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.context.scene.easy_image_trace.filepath = os.path.join(HO, t["image"])
    bpy.context.scene.easy_image_trace.output = "MESH"; bpy.context.scene.easy_image_trace.depth = 0.0375; bpy.context.scene.easy_image_trace.bevel = 0.005
    t0 = time.perf_counter()
    try:
        r = sorted(bpy.ops.easy_image_trace.trace())
    except Exception as e:
        r = ["EXC " + str(e)[:100]]
    R["images"][t["image"]] = {"r": r, "objects": len(bpy.data.objects), "s": round(time.perf_counter() - t0, 2)}
R["all_finished"] = all(v["r"] == ["FINISHED"] for v in R["images"].values())
R["ok"] = R["enabled"] and R["all_finished"] and "refused" in R["canary_connect"] and "refused" in R["canary_dns"]
json.dump(R, open(OUT, "w"), indent=1)
print(R)
