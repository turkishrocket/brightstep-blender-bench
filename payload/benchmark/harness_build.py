# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds one M20 mesh (sculpt20.json) as the only object in the scene, in Object Mode. Procedural, deterministic."""
import hashlib, json, os
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def spec(key):
    return json.load(open(os.path.join(HERE, "sculpt20.json")))["meshes"][key]


def positions(me):
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    return a


def build(key):
    s = spec(key)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    k = s["kind"]
    if k == "uv":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=s["segments"], ring_count=s["rings"], radius=1.0)
    elif k == "ico":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=s["subdiv"], radius=1.0)
    elif k == "torus":
        bpy.ops.mesh.primitive_torus_add(major_segments=s["major"], minor_segments=s["minor"],
                                         major_radius=0.75, minor_radius=0.3)
    elif k == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.6)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.subdivide(number_cuts=s["cuts"])
        bpy.ops.object.mode_set(mode="OBJECT")
    o = bpy.context.view_layer.objects.active
    o.name = key
    me = o.data
    for a in ("use_mirror_x", "use_mirror_y", "use_mirror_z"):
        if hasattr(me, a):
            setattr(me, a, False)
    sha = hashlib.sha256(positions(me).tobytes()).hexdigest()
    if s.get("multires"):
        m = o.modifiers.new("Multires", "MULTIRES")
        for _ in range(s["multires"]):
            with bpy.context.temp_override(object=o, active_object=o):  # noqa
                bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
        m.levels = m.sculpt_levels = m.render_levels = m.total_levels
    return o, sha
