# SPDX-License-Identifier: GPL-3.0-or-later
"""Ideal route: SPEC "How" as plain operators under the harness contract names (sculpt.easy_layer_*), no add-on.
Kill step 0.3 runs it to see whether the mechanism holds (C1, C8 on Multires). Mutants for the oracle self-test are
switched by MUTANT (one defect each, BRIEF "Oracle self-test")."""
import uuid
import bpy
import numpy as np

MUTANT = ""   # "", f32, nocommit, sq, solo1, erase_all, mrlevel, noundo
P = "esl."


class ESL_Layer(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty()
    uid: bpy.props.StringProperty()
    strength: bpy.props.FloatProperty(default=1.0, min=0.0, max=2.0)
    visible: bpy.props.BoolProperty(default=True)


class ESL_Stack(bpy.types.PropertyGroup):
    layers: bpy.props.CollectionProperty(type=ESL_Layer)
    active: bpy.props.IntProperty(default=-1)
    solo: bpy.props.IntProperty(default=-1)
    nverts: bpy.props.IntProperty(default=0)
    layer_mesh: bpy.props.StringProperty()


def mr(o):
    return next((m for m in o.modifiers if m.type == "MULTIRES"), None)


def read_current(o):
    """Plain: mesh positions. Multires: evaluated mesh at the sculpt level."""
    if mr(o) is None:
        a = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", a)
        return a.reshape(-1, 3).astype(np.float64)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    ev.to_mesh_clear()
    return a.reshape(-1, 3).astype(np.float64)


def layer_mesh(o):
    st = o.esl
    if mr(o) is None:
        return o.data
    return bpy.data.meshes.get(st.layer_mesh)


def get_attr(me, name):
    at = me.attributes.get(name)
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    at.data.foreach_get("vector", a)
    return a.reshape(-1, 3)


def set_attr(me, name, v):
    at = me.attributes.get(name) or me.attributes.new(name, "FLOAT_VECTOR", "POINT")
    at.data.foreach_set("vector", np.ascontiguousarray(v, dtype=np.float32).ravel())


def weight(st, i):
    L = st.layers[i]
    s = L.strength ** 2 if MUTANT == "sq" else L.strength
    if st.solo >= 0:
        if i == st.solo:
            return s
        return 0.01 * s if (MUTANT == "solo1" and i == (st.solo + 1) % len(st.layers)) else 0.0
    return s if L.visible else 0.0


def composite(o):
    st, me = o.esl, layer_mesh(o)
    S = get_attr(me, P + "base").astype(np.float64)
    for i, L in enumerate(st.layers):
        S += weight(st, i) * get_attr(me, P + L.uid).astype(np.float64)
    return S


def write(o, S):
    st, me = o.esl, layer_mesh(o)
    set_attr(me, P + "last", S)
    m = mr(o)
    if m is None:
        o.data.vertices.foreach_set("co", np.ascontiguousarray(S, dtype=np.float32).ravel())
        o.data.update()
        return
    me.vertices.foreach_set("co", np.ascontiguousarray(S, dtype=np.float32).ravel())
    me.update()
    tmp = bpy.data.objects.new("ESL_tmp", me)
    bpy.context.scene.collection.objects.link(tmp)
    lv = m.sculpt_levels
    try:
        sel = [x for x in bpy.context.scene.objects if x.select_get()]
        for x in sel:
            x.select_set(False)
        tmp.select_set(True)
        o.select_set(True)
        with bpy.context.temp_override(object=o, active_object=o, selected_editable_objects=[o, tmp],
                                       selected_objects=[o, tmp]):
            bpy.ops.object.multires_reshape(modifier=m.name)
    finally:
        m.sculpt_levels = lv
        bpy.data.objects.remove(tmp, do_unlink=True)
        o.select_set(True)


def commit(o):
    st = o.esl
    if st.active < 0 or not len(st.layers):
        return
    me = layer_mesh(o)
    cur = read_current(o)
    d = cur - get_attr(me, P + "last").astype(np.float64)
    if not np.any(d):
        return
    uid = st.layers[st.active].uid
    set_attr(me, P + uid, get_attr(me, P + uid).astype(np.float64) + d)   # SPEC: d_active += current - last_S
    set_attr(me, P + "last", cur)


def ensure(o):
    st = o.esl
    if st.nverts:
        return
    m = mr(o)
    cur = read_current(o)
    if m is not None:
        lv = m.levels
        if MUTANT == "mrlevel":   # defect: layer mesh built with the modifier's levels off by one
            m.levels = max(0, m.total_levels - 1)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        m.levels = lv
        me.name = "ESL_" + o.name
        me.use_fake_user = True
        st.layer_mesh = me.name
    me = layer_mesh(o)
    set_attr(me, P + "base", cur)
    set_attr(me, P + "last", cur)
    st.nverts = len(cur)


class _ObjectModeForMultires:
    """Multires in Sculpt Mode: grids are flushed and evaluated in Object Mode; the operator leaves and re-enters
    Sculpt Mode around its work (plain meshes stay in Sculpt Mode)."""

    def __init__(self, o):
        self.o, self.mode = o, o.mode

    def __enter__(self):
        # Ruling R1: boundary undo step first. Undoing INTO a sculpt stroke step never reloads Object data, so
        # without it one Ctrl+Z after our operator would not restore the pre-operator state.
        if self.mode == "SCULPT" and not MUTANT == "noundo":
            bpy.ops.ed.undo_push(message="Easy Sculpt Layers")
        if mr(self.o) is not None and self.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

    def __exit__(self, *a):
        if mr(self.o) is not None and self.o.mode != self.mode:
            bpy.ops.object.mode_set(mode=self.mode)


class _Base:
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return self.execute(context)

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH"

    def execute(self, context):
        o = context.active_object
        with _ObjectModeForMultires(o):
            return self.run(context)

    def run(self, context):
        o = context.active_object
        ensure(o)
        commit(o)
        self.change(o)
        write(o, composite(o))
        return {"FINISHED"}


class SCULPT_OT_easy_layer_add(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_add"
    bl_label = "Add Layer"
    name: bpy.props.StringProperty(default="Layer")

    def change(self, o):
        st = o.esl
        L = st.layers.add()
        L.name, L.uid = self.name, uuid.uuid4().hex[:12]
        me = layer_mesh(o)
        set_attr(me, P + L.uid, np.zeros((st.nverts, 3)))
        st.active = len(st.layers) - 1


class SCULPT_OT_easy_layer_active(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_active"
    bl_label = "Set Active Layer"
    index: bpy.props.IntProperty()

    def run(self, context):
        o = context.active_object
        ensure(o)
        if MUTANT != "nocommit":
            commit(o)
        else:  # defect: switch without commit; pending strokes stay on the mesh and land on the next layer
            pass
        o.esl.active = self.index
        if MUTANT != "nocommit":
            write(o, composite(o))
        return {"FINISHED"}

    def change(self, o):
        pass


class SCULPT_OT_easy_layer_set(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_set"
    bl_label = "Set Layer"
    index: bpy.props.IntProperty()
    strength: bpy.props.FloatProperty(default=-1.0)
    visible: bpy.props.IntProperty(default=-1)
    solo: bpy.props.IntProperty(default=-2)

    def run(self, context):
        o = context.active_object
        ensure(o)
        commit(o)
        st = o.esl
        if MUTANT == "f32":   # defect: incremental float32 update of the shape
            me = layer_mesh(o)
            before = [weight(st, i) for i in range(len(st.layers))]
            self.change(o)
            after = [weight(st, i) for i in range(len(st.layers))]
            S = get_attr(me, P + "last").astype(np.float32)
            for i, L in enumerate(st.layers):
                if before[i] != after[i]:
                    S = S + np.float32(after[i] - before[i]) * get_attr(me, P + L.uid)
            write(o, S)
            return {"FINISHED"}
        self.change(o)
        write(o, composite(o))
        return {"FINISHED"}

    def change(self, o):
        st = o.esl
        L = st.layers[self.index]
        if self.strength >= 0:
            L.strength = self.strength
        if self.visible >= 0:
            L.visible = bool(self.visible)
        if self.solo != -2:
            st.solo = self.solo


class SCULPT_OT_easy_layer_move(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_move"
    bl_label = "Move Layer"
    index: bpy.props.IntProperty()
    direction: bpy.props.StringProperty(default="UP")

    def change(self, o):
        st = o.esl
        j = self.index + (1 if self.direction == "UP" else -1)
        if 0 <= j < len(st.layers):
            st.layers.move(self.index, j)
            if st.active == self.index:
                st.active = j


class SCULPT_OT_easy_layer_merge_down(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_merge_down"
    bl_label = "Merge Down"
    index: bpy.props.IntProperty()

    def change(self, o):
        st, me = o.esl, layer_mesh(o)
        i = self.index
        if i <= 0:
            return
        u, l_ = st.layers[i], st.layers[i - 1]
        eff = weight(st, i) * get_attr(me, P + u.uid).astype(np.float64) + \
            weight(st, i - 1) * get_attr(me, P + l_.uid).astype(np.float64)
        set_attr(me, P + l_.uid, eff)
        l_.strength, l_.visible = 1.0, True
        me.attributes.remove(me.attributes[P + u.uid])
        st.layers.remove(i)
        st.active = i - 1


class SCULPT_OT_easy_layer_erase_masked(_Base, bpy.types.Operator):
    bl_idname = "sculpt.easy_layer_erase_masked"
    bl_label = "Erase Masked"

    def change(self, o):
        st, me = o.esl, layer_mesh(o)
        at = o.data.attributes.get(".sculpt_mask")
        if at is None:
            return
        m = np.empty(len(o.data.vertices), dtype=np.float32)
        at.data.foreach_get("value", m)
        f = (1.0 - m.astype(np.float64))[:, None]
        for i, L in enumerate(st.layers):
            if i == st.active or MUTANT == "erase_all":
                set_attr(me, P + L.uid, get_attr(me, P + L.uid).astype(np.float64) * f)


CLASSES = [ESL_Layer, ESL_Stack, SCULPT_OT_easy_layer_add, SCULPT_OT_easy_layer_active, SCULPT_OT_easy_layer_set,
           SCULPT_OT_easy_layer_move, SCULPT_OT_easy_layer_merge_down, SCULPT_OT_easy_layer_erase_masked]


def register(mutant=""):
    global MUTANT
    MUTANT = mutant
    if mutant == "noundo":
        SCULPT_OT_easy_layer_set.bl_options = {"REGISTER"}
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.esl = bpy.props.PointerProperty(type=ESL_Stack)


def layer_data(o):
    """Stored data per layer (C5, C8): uid -> float32 array, plus the stack settings."""
    st = o.esl
    me = layer_mesh(o)
    out = {}
    if me is None or not st.nverts:
        return out
    for L in st.layers:
        out[L.name] = get_attr(me, P + L.uid).copy()
        out[L.name + ".settings"] = np.array([L.strength, float(L.visible)])
    out[".stack"] = np.array([st.active, st.solo, len(st.layers)])
    return out
