# SPDX-License-Identifier: GPL-3.0-or-later
# sha256 of every traced object's geometry for 46 images: Mesh d0.0375/b0, Mesh d0.003/b0, Mesh d0/b0, Curve.
import hashlib, json, os, sys, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pf")); sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import bpy
import qa6_lib as L
OUT = sys.argv[sys.argv.index("--") + 1]
bpy.ops.preferences.addon_enable(module=L.MOD)
import numpy as np, tempfile, gen
_src = open(os.path.join(HERE, "..", "pf", "pf.py")).read()
_ns = {"np": np, "bpy": bpy, "os": os, "struct": struct}
exec("def save_image" + _src.split("def save_image")[1].split("\ndef ")[0], _ns)
tmp = tempfile.mkdtemp(prefix="gh")
R = {"blender": bpy.app.version_string, "images": {}}
paths = []
for d in ("m1", "ho"):
    D = os.path.join(HERE, "..", d)
    for t in json.load(open(os.path.join(D, "truth.json")))["images"]:
        paths.append((d + "/" + t["image"], os.path.join(D, t["image"])))
for i in range(20):
    g = gen.build(i)
    p = os.path.join(tmp, "img%02d.%s" % (i, "jpg" if g["damage"] == "jpeg40" else "png"))
    _ns["save_image"](g["rgb"], p, g["damage"])
    paths.append(("t%02d" % i, p))
def geo(o):
    h = hashlib.sha256()
    if o.type == "MESH":
        for v in o.data.vertices: h.update(struct.pack("<3d", *v.co))
        for p in o.data.polygons: h.update(struct.pack("<%di" % len(p.vertices), *p.vertices))
    else:
        h.update(struct.pack("<2d", o.data.extrude, o.data.bevel_depth))
        for sp in o.data.splines:
            for b in sp.bezier_points:
                h.update(struct.pack("<9d", *b.co, *b.handle_left, *b.handle_right))
    h.update(struct.pack("<16d", *[x for r in o.matrix_world for x in r]))
    return h.hexdigest()
for tag, p in paths:
    row = {}
    for key, out, d in (("mesh_d0.0375", "MESH", 0.0375), ("mesh_d0.003", "MESH", 0.003), ("mesh_d0", "MESH", 0.0),
                        ("curve", "CURVE", 0.0), ("curve_d0.0375", "CURVE", 0.0375)):
        s = L.S(); s.output = out; s.depth = d; s.bevel = 0.0
        r, made, _ = L.trace_file(p)
        row[key] = [r, [geo(o) for o in made]]
    R["images"][tag] = row
    print("GH", tag, flush=True)
json.dump(R, open(OUT, "w"), indent=0)
