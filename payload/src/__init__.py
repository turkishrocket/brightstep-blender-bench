# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Brightstep Tech Inc.
"""Easy Ivy: ivy that grows on any surface.

Never breaks the user's file: the host is only read (a world-space copy of its triangles), ivy is one new object
with a Geometry Nodes modifier built by code. Operators only (REGISTER + UNDO): no modal, handlers, timers,
drivers, network or file writes.
"""
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import core

GN_NAME = "Easy Ivy Stems 0.0.2"
TAG = "easy_ivy_host"


# ------------------------------------------------------------------ host copy (read only)

def host_triangles(ob, context):
    """World-space triangles of the host as the user sees it (modifiers applied, evaluated copy; the host
    datablock is never changed) and the target triangle indices (selected faces, else all)."""
    if ob.mode == "EDIT":
        ob.update_from_editmode()
    base = ob.data
    bsel = [False] * len(base.polygons); base.polygons.foreach_get("select", bsel)   # bool foreach: plain lists
    bsel = np.array(bsel, bool)
    ev = ob.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        nv, nt = len(me.vertices), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(float)
        M = np.array(ob.matrix_world)
        co = co @ M[:3, :3].T + M[:3, 3]
        tri = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        if np.linalg.det(M[:3, :3]) < 0:   # mirrored object: keep outward winding in world space
            tri = tri[:, ::-1]
        pidx = np.empty(nt, np.int32); me.loop_triangles.foreach_get("polygon_index", pidx)
        if len(me.polygons) == len(base.polygons):
            sel = bsel
        else:   # modifiers changed the faces: carry the selection if Blender kept it, else grow on all
            sel = np.zeros(len(me.polygons), bool)
            a = me.attributes.get(".select_poly")
            if a is not None and bsel.any():
                lst = [False] * len(a.data); a.data.foreach_get("value", lst); sel = np.array(lst, bool)
        target = np.nonzero(sel[pidx])[0] if sel.any() else np.arange(nt)
    finally:
        ev.to_mesh_clear()
    return co, tri, target


# ------------------------------------------------------------------ geometry nodes (built by code)

def _materials():
    mats = []
    for name, col in (("Easy Ivy Leaf", (0.06, 0.22, 0.04, 1.0)), ("Easy Ivy Stem", (0.18, 0.11, 0.05, 1.0))):
        m = bpy.data.materials.get(name)
        if m is None:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = col
                bsdf.inputs["Roughness"].default_value = 0.6
            m.diffuse_color = col
            if name == "Easy Ivy Leaf" and bsdf:
                _leaf_shape(m, bsdf)
        mats.append(m)
    return mats


def _leaf_shape(m, bsdf):
    """Procedural ivy leaf (no image): alpha = inside a pointed leaf outline drawn in the quad's UVs."""
    N, Lk = m.node_tree.nodes, m.node_tree.links
    uv = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ"); Lk.new(uv.outputs["UV"], sep.inputs[0])
    # x = |u - 0.5| ; v along the leaf. Width profile w(v) = 0.48 * sin(pi * v) ** 0.7 (pointed tip and stalk)
    ax = N.new("ShaderNodeMath"); ax.operation = "SUBTRACT"; Lk.new(sep.outputs[0], ax.inputs[0]); ax.inputs[1].default_value = 0.5
    ab = N.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; Lk.new(ax.outputs[0], ab.inputs[0])
    pv = N.new("ShaderNodeMath"); pv.operation = "MULTIPLY"; Lk.new(sep.outputs[1], pv.inputs[0]); pv.inputs[1].default_value = 3.14159
    sn = N.new("ShaderNodeMath"); sn.operation = "SINE"; Lk.new(pv.outputs[0], sn.inputs[0])
    pw = N.new("ShaderNodeMath"); pw.operation = "POWER"; pw.use_clamp = False
    Lk.new(sn.outputs[0], pw.inputs[0]); pw.inputs[1].default_value = 0.7
    w = N.new("ShaderNodeMath"); w.operation = "MULTIPLY"; Lk.new(pw.outputs[0], w.inputs[0]); w.inputs[1].default_value = 0.48
    lt = N.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; Lk.new(ab.outputs[0], lt.inputs[0]); Lk.new(w.outputs[0], lt.inputs[1])
    Lk.new(lt.outputs[0], bsdf.inputs["Alpha"])
    for attr, val in (("blend_method", "CLIP"), ("surface_render_method", "DITHERED")):
        try:
            setattr(m, attr, val)
        except (AttributeError, TypeError):
            pass


def stem_group():
    """Stems: the loose stem edges (point attribute ivy_stem) become tubes of radius ivy_r; leaves pass through."""
    ng = bpy.data.node_groups.get(GN_NAME)
    if ng is not None:
        return ng
    leaf_mat, stem_mat = _materials()
    ng = bpy.data.node_groups.new(GN_NAME, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, Lk = ng.nodes, ng.links
    gi0 = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    # growth: growth = clamp((frame - EI_Start) / (EI_End - EI_Start)); points whose growth time ivy_t is later
    # are dropped. Pure function of the frame (no keys, drivers or handlers), so jumping = playing (C5).
    # Not animated: start/end far in the past, so growth = 1 on every frame.
    st = N.new("ShaderNodeValue"); st.name = st.label = "EI_Start"; st.outputs[0].default_value = -1.0e6
    en = N.new("ShaderNodeValue"); en.name = en.label = "EI_End"; en.outputs[0].default_value = -1.0e6 + 1
    tm = N.new("GeometryNodeInputSceneTime")
    mr = N.new("ShaderNodeMapRange"); mr.data_type = "FLOAT"; mr.clamp = True
    Lk.new(tm.outputs["Frame"], mr.inputs[0]); Lk.new(st.outputs[0], mr.inputs[1]); Lk.new(en.outputs[0], mr.inputs[2])
    mr.inputs[3].default_value = 0.0; mr.inputs[4].default_value = 1.0
    tnode = N.new("GeometryNodeInputNamedAttribute"); tnode.data_type = "FLOAT"
    tnode.inputs["Name"].default_value = "ivy_t"
    later = N.new("FunctionNodeCompare"); later.data_type = "FLOAT"; later.operation = "GREATER_THAN"
    Lk.new(tnode.outputs["Attribute"], later.inputs[0]); Lk.new(mr.outputs[0], later.inputs[1])
    dele = N.new("GeometryNodeDeleteGeometry"); dele.domain = "POINT"
    Lk.new(gi0.outputs[0], dele.inputs["Geometry"]); Lk.new(later.outputs[0], dele.inputs["Selection"])
    grown = dele.outputs[0]
    is_stem = N.new("GeometryNodeInputNamedAttribute"); is_stem.data_type = "FLOAT"
    is_stem.inputs["Name"].default_value = "ivy_stem"
    rad = N.new("GeometryNodeInputNamedAttribute"); rad.data_type = "FLOAT"
    rad.inputs["Name"].default_value = "ivy_r"
    m2c = N.new("GeometryNodeMeshToCurve")
    Lk.new(grown, m2c.inputs["Mesh"]); Lk.new(is_stem.outputs["Attribute"], m2c.inputs["Selection"])
    scr = N.new("GeometryNodeSetCurveRadius")
    Lk.new(m2c.outputs[0], scr.inputs["Curve"]); Lk.new(rad.outputs["Attribute"], scr.inputs["Radius"])
    circ = N.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 4; circ.inputs["Radius"].default_value = 1.0
    c2m = N.new("GeometryNodeCurveToMesh")
    if "Scale" in c2m.inputs:
        # Blender 5.x: Curve to Mesh does not apply the curve radius (QA-001: 1 m blades); scale the profile by
        # ivy_r directly and leave the radius at 1, so either rule gives the same tube.
        Lk.new(m2c.outputs[0], c2m.inputs["Curve"]); Lk.new(rad.outputs["Attribute"], c2m.inputs["Scale"])
    else:
        Lk.new(scr.outputs[0], c2m.inputs["Curve"])
    Lk.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    clear = N.new("GeometryNodeStoreNamedAttribute"); clear.data_type = "FLOAT"; clear.domain = "POINT"
    clear.inputs["Name"].default_value = "ivy_stem"
    Lk.new(c2m.outputs[0], clear.inputs["Geometry"])           # tube vertices are not centreline stem points
    # Mesh to Curve carried ivy_leaf to the tube's points; store it on the tube's faces as 0, so the join keeps
    # ivy_leaf a FACE attribute (b3: it became POINT and the leaves could not be read)
    noleaf = N.new("GeometryNodeStoreNamedAttribute"); noleaf.data_type = "FLOAT"; noleaf.domain = "FACE"
    noleaf.inputs["Name"].default_value = "ivy_leaf"
    Lk.new(clear.outputs[0], noleaf.inputs["Geometry"])
    smat = N.new("GeometryNodeSetMaterial"); smat.inputs["Material"].default_value = stem_mat
    Lk.new(noleaf.outputs[0], smat.inputs["Geometry"])
    lmat = N.new("GeometryNodeSetMaterial"); lmat.inputs["Material"].default_value = leaf_mat
    Lk.new(grown, lmat.inputs["Geometry"])
    join = N.new("GeometryNodeJoinGeometry")
    Lk.new(smat.outputs[0], join.inputs[0]); Lk.new(lmat.outputs[0], join.inputs[0])
    Lk.new(join.outputs[0], go.inputs[0])
    for i, nd in enumerate((gi0, dele, is_stem, m2c, scr, c2m, clear, noleaf, smat, join, go)):
        nd.location = (i * 200, 0)
    return ng


def build_ivy_object(context, host, res, leaf, density, seed):
    stems, leaves = res["stems"], res["leaves"]
    ns = sum(len(s) for s in stems)
    verts = np.empty((ns + 4 * len(leaves), 3), np.float32)
    rads = np.zeros(len(verts), np.float32)
    edges = []
    k = 0
    for s in stems:
        a = np.asarray(s, np.float32)
        verts[k:k + len(a)] = a[:, :3]; rads[k:k + len(a)] = a[:, 3]
        edges.extend((k + i, k + i + 1) for i in range(len(a) - 1))
        k += len(a)
    if leaves:
        verts[k:] = np.asarray(leaves, np.float32).reshape(-1, 3)
    faces = (np.arange(4 * len(leaves)).reshape(-1, 4) + k).tolist()
    me = bpy.data.meshes.new("Easy Ivy")
    me.from_pydata(verts.tolist(), edges, faces)
    stem_flag = np.zeros(len(verts), bool); stem_flag[:k] = True
    # flags are FLOAT 1/0, not BOOLEAN: bool foreach_set/get failed on 4.2 and 5.3 (CI b1, b2)
    me.attributes.new("ivy_stem", "FLOAT", "POINT").data.foreach_set("value", stem_flag.astype(np.float32))
    me.attributes.new("ivy_r", "FLOAT", "POINT").data.foreach_set("value", rads)
    tt = [t for line in res["stem_t"] for t in line] + [t for t in res["leaf_t"] for _ in range(4)]
    me.attributes.new("ivy_t", "FLOAT", "POINT").data.foreach_set("value", tt)
    me.attributes.new("ivy_leaf", "FLOAT", "FACE").data.foreach_set("value", np.ones(len(faces), np.float32))
    if faces:
        uv = me.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32), len(faces)))
    me.update()
    ob = bpy.data.objects.new("Easy Ivy", me)
    (host.users_collection[0] if host.users_collection else context.scene.collection).objects.link(ob)
    mod = ob.modifiers.new("Easy Ivy", "NODES")
    mod.node_group = stem_group()
    ob[TAG] = host.name
    ob["easy_ivy_leaves"] = len(leaves)
    ob["easy_ivy_area"] = float(res["area"])
    ob["easy_ivy_covered"] = float(res["covered"])
    ob["easy_ivy_settings"] = "%s %.3f %d" % (density, leaf, seed)
    return ob


# ------------------------------------------------------------------ operators and panel

DENSITY_ITEMS = [("LIGHT", "Light", "Patches of ivy"), ("MEDIUM", "Medium", "Most of the area"),
                 ("FULL", "Full", "Covers the whole area")]


class EASYIVY_OT_grow(Operator):
    """Grow ivy over the selected faces (Edit Mode), or over the whole object if none are selected"""
    bl_idname = "object.easy_ivy_grow"
    bl_label = "Grow on Selected"
    bl_options = {"REGISTER", "UNDO"}

    density: EnumProperty(name="Density", items=DENSITY_ITEMS, default="FULL")
    leaf_size: FloatProperty(name="Leaf Size", default=0.06, min=0.01, max=0.15, subtype="DISTANCE", unit="LENGTH")
    seed: IntProperty(name="Seed", default=0, min=0)
    stem_thickness: FloatProperty(name="Stem Thickness", default=0.0, min=0.0, max=0.05, subtype="DISTANCE",
                                  unit="LENGTH", description="Stem radius; 0 = automatic (5% of the leaf size)")
    from_cursor: BoolProperty(name="Grow from 3D Cursor", default=False,
                              description="Start the ivy at the 3D cursor instead of the lowest part")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and TAG not in ob

    def execute(self, context):
        host = context.active_object
        t0 = time.perf_counter()
        co, tri, target = host_triangles(host, context)
        if len(tri) == 0 or len(target) == 0:
            self.report({"WARNING"}, "This object has no faces to grow on")
            return {"CANCELLED"}
        start = tuple(context.scene.cursor.location) if self.from_cursor else None
        res = core.grow(co, tri, target, leaf=self.leaf_size, density=self.density, seed=self.seed,
                        stem_r=self.stem_thickness, start=start)
        if res["area"] <= 1e-12:
            self.report({"WARNING"}, "The selected faces have no area to grow on")
            return {"CANCELLED"}
        if not res["leaves"]:
            self.report({"WARNING"}, "No ivy fitted on this surface")
            return {"CANCELLED"}
        ob = build_ivy_object(context, host, res, self.leaf_size, self.density, self.seed)
        ob["easy_ivy_seconds"] = time.perf_counter() - t0
        self.report({"INFO"}, result_line(ob))
        return {"FINISHED"}


class EASYIVY_OT_remove(Operator):
    """Remove the ivy grown on the active object"""
    bl_idname = "object.easy_ivy_remove"
    bl_label = "Remove Ivy"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None

    def execute(self, context):
        host = context.active_object
        name = host.get(TAG, host.name)
        gone = [o for o in bpy.data.objects if o.get(TAG) == name]
        for o in gone:
            me = o.data
            bpy.data.objects.remove(o)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
        self.report({"INFO"}, "Removed %d ivy object%s" % (len(gone), "" if len(gone) == 1 else "s"))
        return {"FINISHED"}


class EASYIVY_OT_make_real(Operator):
    """Turn the ivy of the active object into one plain mesh (for game engines and glTF export)"""
    bl_idname = "object.easy_ivy_make_real"
    bl_label = "Make Real Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None

    def execute(self, context):
        import bmesh
        host = context.active_object
        name = host.get(TAG, host.name)
        dg = context.evaluated_depsgraph_get()
        made = 0; nleaf = 0
        for o in [o for o in bpy.data.objects if o.get(TAG) == name and o.modifiers]:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
            bm = bmesh.new(); bm.from_mesh(me)
            stem = bm.verts.layers.float.get("ivy_stem")
            if stem is not None:   # the centreline is a grading/edit aid; a game mesh needs only faces
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[stem] > 0.5], context="VERTS")
            bm.to_mesh(me); bm.free()
            if "ivy_leaf" in me.attributes:
                lf = np.empty(len(me.polygons), np.float32); me.attributes["ivy_leaf"].data.foreach_get("value", lf)
                nleaf += int((lf > 0.5).sum())
            for a in ("ivy_stem", "ivy_r"):
                if a in me.attributes:
                    me.attributes.remove(me.attributes[a])
            old = o.data
            groups = [m.node_group for m in o.modifiers if m.type == "NODES" and m.node_group]
            o.modifiers.clear()
            for g in groups:
                if g.users == 0:
                    bpy.data.node_groups.remove(g)
            o.data = me
            if old.users == 0:
                bpy.data.meshes.remove(old)
            o["easy_ivy_real"] = True
            made += 1
        if not made:
            self.report({"WARNING"}, "No ivy to convert on this object")
            return {"CANCELLED"}
        self.report({"INFO"}, "Real mesh made: %s leaves" % format(nleaf, ","))
        return {"FINISHED"}


class EASYIVY_OT_animate(Operator):
    """Animate the ivy growing, from the scene's first frame over the given number of frames"""
    bl_idname = "object.easy_ivy_animate"
    bl_label = "Growth Animation"
    bl_options = {"REGISTER", "UNDO"}

    frames: IntProperty(name="Frames", default=100, min=2)

    @classmethod
    def poll(cls, context):
        return context.active_object is not None

    def execute(self, context):
        host = context.active_object
        name = host.get(TAG, host.name)
        f0 = context.scene.frame_start
        n = 0
        for o in [o for o in bpy.data.objects if o.get(TAG) == name]:
            mod = next((m for m in o.modifiers if m.type == "NODES" and m.node_group
                        and m.node_group.name.startswith("Easy Ivy Stems")), None)
            if mod is None:
                continue
            if not mod.node_group.name.startswith(GN_NAME + " (animated"):   # own copy: the shared group stays still
                g = mod.node_group.copy(); g.name = GN_NAME + " (animated)"
                mod.node_group = g
            nd = mod.node_group.nodes
            nd["EI_Start"].outputs[0].default_value = float(f0)
            nd["EI_End"].outputs[0].default_value = float(f0 + self.frames)
            n += 1
        if not n:
            self.report({"WARNING"}, "No ivy to animate on this object")
            return {"CANCELLED"}
        return {"FINISHED"}


def result_line(ob):
    a = ob.get("easy_ivy_area", 0.0); c = ob.get("easy_ivy_covered", 0.0)
    return "1 object, %.1f m2 covered (%d%%), %s leaves." % (a * c, round(100 * c), format(ob.get("easy_ivy_leaves", 0), ","))


class EasyIvySettings(PropertyGroup):
    density: EnumProperty(name="Density", items=DENSITY_ITEMS, default="FULL")
    leaf_size: FloatProperty(name="Leaf Size", default=0.06, min=0.01, max=0.15, subtype="DISTANCE", unit="LENGTH")
    seed: IntProperty(name="Seed", default=0, min=0)
    stem_thickness: FloatProperty(name="Stem Thickness", default=0.0, min=0.0, max=0.05, subtype="DISTANCE",
                                  unit="LENGTH")
    from_cursor: BoolProperty(name="Grow from 3D Cursor", default=False)


class EASYIVY_PT_panel(Panel):
    bl_label = "Ivy"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Ivy"

    def draw(self, context):
        s = context.scene.easy_ivy
        col = self.layout.column()
        op = col.operator(EASYIVY_OT_grow.bl_idname, icon="OUTLINER_OB_CURVES")
        op.density, op.leaf_size, op.seed, op.stem_thickness = s.density, s.leaf_size, s.seed, s.stem_thickness
        op.from_cursor = s.from_cursor
        col.prop(s, "density")
        col.prop(s, "leaf_size")
        ob = context.active_object
        ivy = ob if ob is not None and TAG in ob else next(
            (o for o in context.scene.objects if ob is not None and o.get(TAG) == ob.name), None)
        if ivy is not None:
            col.label(text=result_line(ivy))


class EASYIVY_PT_more(Panel):
    bl_label = "More options"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Ivy"
    bl_parent_id = "EASYIVY_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.easy_ivy
        col = self.layout.column()
        col.prop(s, "from_cursor")
        col.prop(s, "seed")
        col.prop(s, "stem_thickness")
        col.operator(EASYIVY_OT_animate.bl_idname, icon="ANIM")
        col.operator(EASYIVY_OT_make_real.bl_idname, icon="MESH_DATA")
        col.operator(EASYIVY_OT_remove.bl_idname, icon="TRASH")


CLASSES = (EasyIvySettings, EASYIVY_OT_grow, EASYIVY_OT_remove, EASYIVY_OT_make_real, EASYIVY_OT_animate, EASYIVY_PT_panel, EASYIVY_PT_more)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.easy_ivy = PointerProperty(type=EasyIvySettings)


def unregister():
    del bpy.types.Scene.easy_ivy
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
