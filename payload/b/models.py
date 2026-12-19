# SPDX-License-Identifier: GPL-3.0-or-later
# Easy Impostors tuning set: 20 scripted game-asset-like models (seeded). Generated geometry: CC0.
# build(i) clears the scene's objects and returns the list of new objects (selected, first active).
import math
import random

import bpy
import bmesh
from mathutils import Matrix, Vector, noise

NAMES = ["pine", "round_tree", "bush", "rock", "slab", "boulders", "cactus", "mushroom", "barrel", "crate",
         "lamp_post", "fence", "torus_knot", "spiky_sphere", "palm", "dead_tree", "grass", "fern", "sapling",
         "chair"]


def mat(name, color, noise_scale=0.0, alpha_leaf=False):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*color, 1.0)
    if noise_scale:
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise_scale
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (color[0] * 0.5, color[1] * 0.5, color[2] * 0.5, 1)
        ramp.color_ramp.elements[1].color = (min(1, color[0] * 1.4), min(1, color[1] * 1.4), min(1, color[2] * 1.4), 1)
        nt.links.new(tex.outputs["Fac"], ramp.inputs[0])
        nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    if alpha_leaf:  # leaf shape cut by alpha: ellipse in UV space
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"], sep.inputs[0])

        def mth(op, a, b):
            n = nt.nodes.new("ShaderNodeMath")
            n.operation = op
            for k, v in enumerate((a, b)):
                if isinstance(v, float):
                    n.inputs[k].default_value = v
                else:
                    nt.links.new(v, n.inputs[k])
            return n.outputs[0]
        dx = mth("MULTIPLY", mth("SUBTRACT", sep.outputs[0], 0.5), 2.0)
        dy = mth("MULTIPLY", mth("SUBTRACT", sep.outputs[1], 0.5), 2.0)
        w = mth("MULTIPLY", mth("SUBTRACT", 1.0, mth("POWER", dy, 2.0)), 0.9)
        a = mth("LESS_THAN", mth("ABSOLUTE", dx, 0.0), w)
        nt.links.new(a, p.inputs["Alpha"])
    return m


def _set_new(bm, before, idx):
    for f in bm.faces:
        if f not in before:
            f.material_index = idx


def cone(bm, r1, r2, depth, seg, M, idx=0):
    before = set(bm.faces)
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth, matrix=M)
    _set_new(bm, before, idx)


def ico(bm, r, sub, M, idx=0, disp=0.0, seed=0):
    before = set(bm.faces)
    vb = set(bm.verts)
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r, matrix=M)
    if disp:
        c = M.translation
        for v in bm.verts:
            if v not in vb:
                d = (v.co - c).normalized()
                v.co += d * disp * noise.noise(v.co * 2.0 + Vector((seed, seed * 2, 0)))
    _set_new(bm, before, idx)


def cube(bm, size, M, idx=0):
    before = set(bm.faces)
    bmesh.ops.create_cube(bm, size=1.0, matrix=M @ Matrix.Diagonal((*size, 1.0)))
    _set_new(bm, before, idx)


def cyl(bm, a, b, r, seg=8, idx=0):
    a, b = Vector(a), Vector(b)
    d = b - a
    rot = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    cone(bm, r, r * 0.8, d.length, seg, Matrix.Translation((a + b) / 2) @ rot, idx)


def leaf(bm, base, direction, length, width, idx, twist=0.0):
    d = Vector(direction).normalized()
    side = d.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        side = Vector((1, 0, 0))
    side.normalize()
    side = side * math.cos(twist) + d.cross(side) * math.sin(twist)
    b = Vector(base)
    pts = [b - side * width / 2, b + side * width / 2, b + side * width / 2 + d * length,
           b - side * width / 2 + d * length]
    f = bm.faces.new([bm.verts.new(p) for p in pts])
    f.material_index = idx
    uv = bm.loops.layers.uv.verify()
    for lp, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        lp[uv].uv = t


def build(i):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)
    rnd = random.Random(1000 + i)
    T = Matrix.Translation
    bark = mat("bark", (0.25, 0.15, 0.08), 6.0)
    green = mat("green", (0.10, 0.35, 0.08), 3.0)
    bm = bmesh.new()
    bm.loops.layers.uv.verify()
    n = NAMES[i]
    mats = [bark, green]
    if n == "pine":
        cyl(bm, (0, 0, 0), (0, 0, 1.0), 0.12, 10, 0)
        for k in range(4):
            cone(bm, 0.9 - 0.18 * k, 0.0, 1.0, 14, T((0, 0, 1.0 + 0.55 * k)), 1)
    elif n == "round_tree":
        cyl(bm, (0, 0, 0), (0, 0, 1.6), 0.13, 10, 0)
        for k in range(7):
            p = Vector((rnd.uniform(-0.6, 0.6), rnd.uniform(-0.6, 0.6), 2.0 + rnd.uniform(-0.3, 0.5)))
            ico(bm, rnd.uniform(0.45, 0.7), 2, T(p), 1, 0.15, k)
    elif n == "bush":
        for k in range(9):
            p = Vector((rnd.uniform(-0.6, 0.6), rnd.uniform(-0.6, 0.6), rnd.uniform(0.2, 0.6)))
            ico(bm, rnd.uniform(0.3, 0.5), 2, T(p), 1, 0.1, k)
    elif n in ("rock", "slab", "boulders"):
        mats = [mat("stone", (0.45, 0.43, 0.40), 4.0)]
        if n == "rock":
            ico(bm, 1.0, 4, T((0, 0, 0.8)), 0, 0.35, 3)
        elif n == "slab":
            ico(bm, 1.0, 4, T((0, 0, 0.3)) @ Matrix.Diagonal((1.6, 1.0, 0.35, 1)), 0, 0.2, 5)
        else:
            for k in range(5):
                p = Vector((rnd.uniform(-0.9, 0.9), rnd.uniform(-0.9, 0.9), 0.35))
                ico(bm, rnd.uniform(0.3, 0.6), 3, T(p), 0, 0.2, k)
    elif n == "cactus":
        mats = [mat("cactus", (0.15, 0.45, 0.15), 8.0)]
        cyl(bm, (0, 0, 0), (0, 0, 2.0), 0.25, 12, 0)
        cyl(bm, (0, 0, 0.9), (0.6, 0, 0.9), 0.15, 10, 0)
        cyl(bm, (0.55, 0, 0.9), (0.55, 0, 1.6), 0.15, 10, 0)
        cyl(bm, (0, 0, 1.2), (0, -0.5, 1.2), 0.13, 10, 0)
        cyl(bm, (0, -0.45, 1.2), (0, -0.45, 1.7), 0.13, 10, 0)
    elif n == "mushroom":
        mats = [mat("stem", (0.85, 0.80, 0.70)), mat("cap", (0.7, 0.08, 0.05), 5.0)]
        cyl(bm, (0, 0, 0), (0, 0, 0.8), 0.15, 12, 0)
        ico(bm, 0.6, 3, T((0, 0, 0.8)) @ Matrix.Diagonal((1, 1, 0.5, 1)), 1)
    elif n == "barrel":
        mats = [mat("wood", (0.45, 0.25, 0.10), 10.0), mat("iron", (0.2, 0.2, 0.22))]
        cone(bm, 0.45, 0.45, 1.2, 20, T((0, 0, 0.6)), 0)
        for z in (0.15, 0.6, 1.05):
            cone(bm, 0.47, 0.47, 0.06, 20, T((0, 0, z)), 1)
    elif n == "crate":
        mats = [mat("crate", (0.6, 0.4, 0.2), 12.0)]
        cube(bm, (1, 1, 1), T((0, 0, 0.5)), 0)
        cube(bm, (0.6, 0.6, 0.6), T((0.2, 0.1, 1.3)) @ Matrix.Rotation(0.4, 4, "Z"), 0)
    elif n == "lamp_post":
        mats = [mat("metal", (0.1, 0.1, 0.12)), mat("glass", (1.0, 0.9, 0.5))]
        cyl(bm, (0, 0, 0), (0, 0, 3.0), 0.05, 8, 0)
        cyl(bm, (0, 0, 2.9), (0.5, 0, 2.9), 0.03, 6, 0)
        ico(bm, 0.15, 2, T((0.5, 0, 2.75)), 1)
    elif n == "fence":
        mats = [mat("plank", (0.55, 0.40, 0.25), 9.0)]
        for x in (-1.0, -0.5, 0.0, 0.5, 1.0):
            cube(bm, (0.08, 0.08, 1.0), T((x, 0, 0.5)), 0)
        for z in (0.3, 0.75):
            cube(bm, (2.2, 0.04, 0.12), T((0, 0.06, z)), 0)
    elif n == "torus_knot":
        mats = [mat("knot", (0.2, 0.3, 0.8), 3.0)]
        pts = []
        for k in range(120):
            t = 2 * math.pi * k / 120
            pts.append(Vector(((2 + math.cos(3 * t)) * math.cos(2 * t), (2 + math.cos(3 * t)) * math.sin(2 * t),
                               math.sin(3 * t) + 1.2)) * 0.4)
        for k in range(120):
            cyl(bm, pts[k], pts[(k + 1) % 120], 0.12, 8, 0)
    elif n == "spiky_sphere":
        mats = [mat("ball", (0.8, 0.5, 0.1)), mat("spike", (0.3, 0.1, 0.4))]
        ico(bm, 0.7, 3, T((0, 0, 1.2)), 0)
        for k in range(30):
            d = Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1))).normalized()
            M = T(Vector((0, 0, 1.2)) + d * 0.95) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
            cone(bm, 0.12, 0.0, 0.6, 6, M, 1)
    elif n == "palm":
        mats = [bark, mat("palm_leaf", (0.15, 0.45, 0.1))]
        prev = Vector((0, 0, 0))
        for k in range(1, 9):
            p = Vector((0.05 * k * k / 8, 0, 0.4 * k))
            cyl(bm, prev, p, 0.14 - 0.008 * k, 8, 0)
            prev = p
        for k in range(8):
            a = 2 * math.pi * k / 8
            leaf(bm, prev, (math.cos(a), math.sin(a), 0.1), 1.6, 0.5, 1)
    elif n == "dead_tree":
        mats = [bark]

        def branch(a, d, ln, r, depth):
            b = a + d * ln
            cyl(bm, a, b, r, 6, 0)
            if depth == 0:
                return
            for _ in range(2):
                nd = (d + Vector((rnd.uniform(-0.8, 0.8), rnd.uniform(-0.8, 0.8), rnd.uniform(0.0, 0.6)))).normalized()
                branch(b, nd, ln * 0.7, r * 0.65, depth - 1)
        branch(Vector((0, 0, 0)), Vector((0, 0, 1)), 1.2, 0.15, 4)
    elif n == "grass":
        mats = [mat("grass", (0.25, 0.55, 0.12))]
        for k in range(40):
            p = Vector((rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4), 0))
            d = Vector((rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.3), 1.0))
            leaf(bm, p, d, rnd.uniform(0.5, 0.9), 0.05, 0, rnd.uniform(0, 3))
    elif n in ("fern", "sapling"):
        lm = mat("leaf", (0.12, 0.45, 0.10), 0.0, alpha_leaf=True)
        if n == "fern":
            mats = [lm]
            for k in range(12):
                a = 2 * math.pi * k / 12 + rnd.uniform(-0.1, 0.1)
                leaf(bm, (0, 0, 0.05), (math.cos(a), math.sin(a), rnd.uniform(0.4, 1.0)), 1.0, 0.45, 0, 0.3)
        else:
            mats = [bark, lm]
            cyl(bm, (0, 0, 0), (0, 0, 1.6), 0.05, 8, 0)
            for k in range(26):
                z = rnd.uniform(0.5, 1.7)
                a = rnd.uniform(0, 2 * math.pi)
                leaf(bm, (0, 0, z), (math.cos(a), math.sin(a), rnd.uniform(-0.2, 0.6)), 0.5, 0.3, 1,
                     rnd.uniform(0, 3))
    elif n == "chair":
        mats = [mat("chair", (0.5, 0.3, 0.15), 10.0), mat("seat", (0.6, 0.1, 0.1))]
        for x in (-0.25, 0.25):
            for y in (-0.25, 0.25):
                cube(bm, (0.05, 0.05, 0.5), T((x, y, 0.25)), 0)
        cube(bm, (0.6, 0.6, 0.06), T((0, 0, 0.5)), 1)
        for x in (-0.25, 0.25):
            cube(bm, (0.05, 0.05, 0.6), T((x, 0.25, 0.8)), 0)
        cube(bm, (0.55, 0.04, 0.25), T((0, 0.25, 0.95)), 0)
    me = bpy.data.meshes.new(n)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(ob)
    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    return [ob]
