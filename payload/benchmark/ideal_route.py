# ideal_route.py: SPEC "How" built directly in the harness (no add-on). World "Easy HDRI" with the sun region masked
# (cone + ring fill), sun lamp from the oracle sun rule, ground disc at z = 0 whose material looks the HDRI up along
# normalize(P - C) (Object coordinates of an empty at C), shaded by the Diffuse BSDF ratio of Ruling R1:
# colour = env(P - C) * pi / E_unoccluded, so an unshadowed ground shows exactly the projected HDRI and a shadowed one
# is darkened by the shadow factor, in Cycles and EEVEE alike.
import math

import bpy
import numpy as np

import hdrispec as S


def node(nt, kind, loc=(0, 0)):
    n = nt.nodes.new(kind)
    n.location = loc
    return n


def world(image, rot_deg=0.0, cone=None, name="Easy HDRI"):
    """cone = (dir, radius_deg, fill_rgb) or None. Returns the world."""
    w = bpy.data.worlds.new(name)
    w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = node(nt, "ShaderNodeOutputWorld")
    bg = node(nt, "ShaderNodeBackground")
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rot_deg)
    et = node(nt, "ShaderNodeTexEnvironment")
    et.image = image
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], et.inputs["Vector"])
    col = et.outputs["Color"]
    if cone is not None:
        nv = node(nt, "ShaderNodeVectorMath")
        nv.operation = "NORMALIZE"
        dt = node(nt, "ShaderNodeVectorMath")
        dt.operation = "DOT_PRODUCT"
        dt.inputs[1].default_value = tuple(cone[0])
        gt = node(nt, "ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = math.cos(math.radians(cone[1]))
        mx = node(nt, "ShaderNodeMix")
        mx.data_type = "RGBA"
        nt.links.new(tc.outputs["Generated"], nv.inputs[0])
        nt.links.new(nv.outputs["Vector"], dt.inputs[0])
        nt.links.new(dt.outputs["Value"], gt.inputs[0])
        nt.links.new(gt.outputs["Value"], mx.inputs["Factor"])
        nt.links.new(col, mx.inputs[6])
        mx.inputs[7].default_value = tuple(cone[2]) + (1.0,)
        col = mx.outputs[2]
    nt.links.new(col, bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


def disc(name, R, coll=None):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=R, segments=512)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def ground_material(image, center_obj, scale=None, rot_deg=0.0, emission=False, name="Easy HDRI Ground"):
    """scale = per-channel pi / E (Diffuse ratio) or None with emission=True (plain projection, BSE 164909 style)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = node(nt, "ShaderNodeOutputMaterial")
    tc = node(nt, "ShaderNodeTexCoord")
    tc.object = center_obj
    nv = node(nt, "ShaderNodeVectorMath")
    nv.operation = "NORMALIZE"
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rot_deg)
    et = node(nt, "ShaderNodeTexEnvironment")
    et.image = image
    nt.links.new(tc.outputs["Object"], nv.inputs[0])
    nt.links.new(nv.outputs["Vector"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], et.inputs["Vector"])
    if emission:
        em = node(nt, "ShaderNodeEmission")
        nt.links.new(et.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    else:
        mu = node(nt, "ShaderNodeVectorMath")
        mu.operation = "MULTIPLY"
        mu.inputs[1].default_value = tuple(scale)
        df = node(nt, "ShaderNodeBsdfDiffuse")
        nt.links.new(et.outputs["Color"], mu.inputs[0])
        nt.links.new(mu.outputs["Vector"], df.inputs["Color"])
        nt.links.new(df.outputs["BSDF"], out.inputs["Surface"])
    return m


def sun_lamp(rule, name="Easy HDRI Sun"):
    d = np.asarray(rule["dir"], float)
    Eh = np.asarray(rule["E_h"], float)
    En = Eh / max(d[2], 1e-3)
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = float(En.max())
    ld.color = tuple(En / En.max())
    ld.angle = math.radians(max(2 * rule["radius_deg"], 0.5))
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    z = d / np.linalg.norm(d)
    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.999 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    import mathutils
    ob.matrix_world = mathutils.Matrix([list(r) for r in M])
    return ob


def build(image, img_np, h, rule, R=50.0, rot_deg=0.0, mask=True, shadow=True, ground_rot=None, h_off=0.0):
    """full ideal setup in the current scene. Returns dict(world, lamp, ground, E)."""
    sun = rule is not None and not rule.get("none")
    cone = (rule["dir"], rule["radius_deg"] + 1.0, rule["ring"]) if (sun and mask) else None
    w = world(image, rot_deg, cone)
    bpy.context.scene.world = w
    lamp = sun_lamp(rule) if sun else None
    E = S.irradiance_h(img_np, (cone[0], cone[1], cone[2]) if cone else None)
    if sun:
        E = E + np.asarray(rule["E_h"])
    emp = bpy.data.objects.new("Easy HDRI Center", None)
    emp.location = (0, 0, h + h_off)
    bpy.context.scene.collection.objects.link(emp)
    g = disc("Easy HDRI Ground", R)
    scale = np.pi / np.maximum(E, 1e-9)
    gm = ground_material(image, emp, scale=scale, rot_deg=rot_deg if ground_rot is None else ground_rot,
                         emission=not shadow)
    g.data.materials.append(gm)
    return dict(world=w, lamp=lamp, ground=g, E=E.tolist())
