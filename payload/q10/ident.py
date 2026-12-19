# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 identity (independent QA, 2026-12-19): 0.0.8 vs 0.0.10 on the SAME runner, each in its own user profile
# (all five BLENDER_USER_* set, as fixed in QA-008). Child traces every image in Curve (defaults), Curve + Extrude
# 0.0375 + Bevel 0.005, and Mesh Bevel 0 at Extrude 0 / 0.003 / 0.0375; parent compares geometry hashes.
#   blender -b --factory-startup --python q10/ident.py -- <out.json> <zip old> <zip new> <kind> <arg> [<kind> <arg> ...]
import json, os, subprocess, sys, tempfile
A = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(A[0]); Z = {"0.0.8": os.path.abspath(A[1]), "0.0.10": os.path.abspath(A[2])}
SETS = A[3:]
import bpy
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import q10lib as Q
R = {"ok": False}
try:
    tmp = tempfile.mkdtemp(prefix="q10id")
    imgs = []
    for k in range(0, len(SETS), 2):
        imgs += Q.image_list(SETS[k], SETS[k + 1], tmp)
    lst = os.path.join(tmp, "imgs.json"); json.dump(imgs, open(lst, "w"))
    res = {}
    for v, z in Z.items():
        d = tempfile.mkdtemp(prefix="prof")
        env = dict(os.environ)
        for k in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES", "RESOURCES"):
            env["BLENDER_USER_" + k] = os.path.join(d, k.lower())
        p = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--command", "extension", "install-file",
                            "-r", "user_default", "-e", z], capture_output=True, text=True, env=env, timeout=300)
        j = os.path.join(tmp, "r_%s.json" % v)
        p = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python", os.path.join(here, "ident_inner.py"),
                            "--", j, lst], capture_output=True, text=True, env=env, timeout=2400)
        try:
            res[v] = json.load(open(j))
        except Exception as e:
            res[v] = {"err": str(e), "tail": p.stdout[-1500:] + p.stderr[-800:]}
    R["versions_loaded"] = {v: res[v].get("file") for v in res}
    a, b = res["0.0.8"].get("h", {}), res["0.0.10"].get("h", {})
    R["n"] = len(a); R["same"] = sum(1 for k in a if b.get(k) == a[k])
    R["diff"] = [k for k in a if b.get(k) != a[k]]
    R["by_mode"] = {}
    for k in a:
        m = k.split("|")[1]
        x = R["by_mode"].setdefault(m, [0, 0]); x[1] += 1; x[0] += b.get(k) == a[k]
    R["ok"] = R["n"] > 0
    R["raw"] = res
except Exception:
    import traceback; R["error"] = traceback.format_exc(); print(R["error"])
json.dump(R, open(OUT, "w"), indent=1, default=str)
print("IDENT", R.get("n"), R.get("same"), R.get("by_mode"), R.get("diff")[:20] if R.get("diff") else None)
