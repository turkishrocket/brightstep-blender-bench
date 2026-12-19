# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 print grid (independent QA, 2026-12-19): Mesh output at Extrude 0 / 0.003 / 0.0375 x Bevel 0 / 0.002 / 0.005.
# Per image and setting: result, time, panel note, raw + merged print metrics, STL export + re-import metrics,
# size (Z = Extrude + 2 Bevel, XY equal to Bevel 0), per-part rounding (full / reduced / straight).
#   blender -b --factory-startup --python q10/q10.py -- <out.json> tuning 0,1 | dir ho[:a-b] | own x
import json, os, sys, tempfile, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "qa6"))
import bpy
import qa6_lib as L
import q10lib as Q

A = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND, ARG = A[0], A[1], A[2]
R = {"ok": False, "blender": bpy.app.version_string, "platform": sys.platform, "images": {}}
COMBOS = [(d, b) for d in (0.0, 0.003, 0.0375) for b in (0.0, 0.002, 0.005)]


def bbox(objs):
    import mathutils
    lo = [1e9] * 3; hi = [-1e9] * 3
    for o in objs:
        for c in o.bound_box:
            v = o.matrix_world @ mathutils.Vector(c)
            for k in range(3):
                lo[k] = min(lo[k], v[k]); hi[k] = max(hi[k], v[k])
    return [round(hi[k] - lo[k], 7) for k in range(3)]


try:
    L.block_network()
    bpy.ops.preferences.addon_enable(module=L.MOD)
    tmp = tempfile.mkdtemp(prefix="q10")
    imgs = Q.image_list(KIND, ARG, tmp)
    for tag, p in imgs:
        res = {}
        for d, b in COMBOS:
            s = L.S(); s.output = "MESH"; s.depth = d; s.bevel = b
            r, made, dt = L.trace_file(p)
            x = {"r": r, "s": round(dt, 2), "note": s.bevel_note, "types": [o.type for o in made]}
            if r == ["FINISHED"] and made:
                x["size"] = bbox(made)
                agg = {"wt_raw": True, "clean_raw": True, "wt_merged": True, "clean_merged": True, "nm_raw": 0,
                       "selfx_raw": 0, "nm_merged": 0, "selfx_merged": 0, "tris": 0}
                pr = {"parts": 0, "full": 0, "reduced": 0, "straight": 0, "round_min": None}
                for o in made:
                    if o.type != "MESH":
                        agg["wt_raw"] = agg["clean_raw"] = agg["wt_merged"] = agg["clean_merged"] = False
                        continue
                    a, m = Q.metrics(o.data)
                    agg["wt_raw"] &= a["watertight"]; agg["clean_raw"] &= a["clean"]
                    agg["wt_merged"] &= m["watertight"]; agg["clean_merged"] &= m["clean"]
                    agg["nm_raw"] += a["nonmanifold_edges"]; agg["selfx_raw"] += a["self_intersect_faces"]
                    agg["nm_merged"] += m["nonmanifold_edges"]; agg["selfx_merged"] += m["self_intersect_faces"]
                    agg["tris"] += a["tris"]
                    if (d > 0 or b > 0):
                        q = Q.parts_round(o.data, d, b)
                        for k in ("parts", "full", "reduced", "straight"):
                            pr[k] += q[k]
                        pr["off0"] = q["off0"]
                        if q["round_min"] is not None:
                            pr["round_min"] = q["round_min"] if pr["round_min"] is None else min(pr["round_min"], q["round_min"])
                x["m"] = agg; x["parts"] = pr
                if (d > 0 or b > 0) and all(o.type == "MESH" for o in made):
                    st = {"objects": 0, "file_ok": True, "tris_match": True, "import_wt": True, "import_clean": True,
                          "import_nm": 0, "import_selfx": 0, "extent": []}
                    try:
                        for o in made:  # one STL per traced object (per colour layer), as in QA-008
                            a, _ = Q.metrics(o.data)
                            y = Q.stl_roundtrip([o], tmp)
                            st["objects"] += 1; st["file_ok"] &= y["file_ok"]
                            st["tris_match"] &= y["stl_tris"] == a["tris"]
                            st["import_wt"] &= y["import_raw"]["watertight"]; st["import_clean"] &= y["import_raw"]["clean"]
                            st["import_nm"] += y["import_raw"]["nonmanifold_edges"]
                            st["import_selfx"] += y["import_raw"]["self_intersect_faces"]
                            st["extent"].append(y["stl_extent"])
                    except Exception as e:
                        st["error"] = str(e)[:200]
                    x["stl"] = st
            res["d%g_b%g" % (d, b)] = x
            print("Q10", tag, d, b, r, x.get("m"), x.get("parts"), x.get("note"), x["s"], flush=True)
        R["images"][tag] = res
    R["net_calls"], R["subproc_calls"] = L.NET["net"], L.NET["sub"]
    R["ok"] = True
except Exception:
    R["error"] = traceback.format_exc(); print(R["error"])
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(R, open(OUT, "w"), default=str)
