# SPDX-License-Identifier: GPL-3.0-or-later
# QA-007 shared Blender helpers (independent QA, 2026-12-19): network/subprocess recorder, trace a file at the
# current settings, dump traced splines in image pixels, read/write images, overlay PNG.
import hashlib, os, socket, subprocess, time
import bpy
import numpy as np

MOD = "bl_ext.user_default.easy_image_trace"
NET = {"net": [], "sub": []}


def block_network():
    def blk(kind):
        def f(*a, **k):
            NET[kind].append(repr(a)[:200])
            raise OSError("QA: %s blocked" % kind)
        return f
    socket.socket.connect = blk("net")
    socket.socket.connect_ex = blk("net")
    socket.socket.sendto = blk("net")
    socket.create_connection = blk("net")
    socket.getaddrinfo = blk("net")
    subprocess.Popen.__init__ = blk("sub")
    os.system = blk("sub")


def S():
    return bpy.context.scene.easy_image_trace


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.context.view_layer.objects.active = None


def bez_points(sp, n=16):
    bp = sp.bezier_points
    k = len(bp)
    out = []
    for i in range(k):
        a, b = bp[i], bp[(i + 1) % k]
        P0, P1, P2, P3 = (np.array(v[:2], np.float64) for v in (a.co, a.handle_right, b.handle_left, b.co))
        for j in range(n):
            t = j / n
            out.append(((1 - t) ** 3) * P0 + 3 * ((1 - t) ** 2) * t * P1 + 3 * (1 - t) * t * t * P2 + t ** 3 * P3)
    return out


def dump(ob, W, H):
    """Splines of a traced curve object in image pixels (file source: centred at the cursor, long side 1)."""
    mx = float(max(W, H)); wl, hl = W / mx, H / mx
    mw = ob.matrix_world
    res = []
    if ob.type != "CURVE":
        return res
    for sp in ob.data.splines:
        pts = []
        for p in bez_points(sp):
            v = mw @ __import__("mathutils").Vector((p[0], p[1], 0.0))
            pts.append([round((v.x / wl + 0.5) * W, 3), round((0.5 - v.y / hl) * H, 3)])
        res.append(pts)
    return res


def trace_file(path):
    clear()
    S().filepath = path
    before = set(o.name for o in bpy.data.objects)
    t0 = time.perf_counter()
    try:
        r = bpy.ops.easy_image_trace.trace()
        r = sorted(r)
    except Exception as e:
        r = ["EXC: " + str(e)[:200]]
    dt = time.perf_counter() - t0
    made = [o for o in bpy.data.objects if o.name not in before]
    return r, made, dt


def obj_info(o, W=None, H=None):
    d = o.get("easy_image_trace")
    col = tuple(round(c, 3) for c in o.active_material.diffuse_color[:3]) if o.active_material else None
    x = {"name": o.name, "type": o.type, "loops": int(d["loops"]) if d else None,
         "segments": int(d["segments"]) if d else None, "colour": col}
    if W:
        x["splines"] = dump(o, W, H)
    return x


def read_rgba(path):
    img = bpy.data.images.load(path, check_existing=False)
    W, H = img.size
    a = np.empty(W * H * img.channels, np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(H, W, img.channels)[::-1].copy()
    bpy.data.images.remove(img)
    return a


def write_rgba(path, rgba, fmt="PNG", quality=90):
    rgba = np.asarray(rgba, np.float32)
    H, W = rgba.shape[:2]
    if rgba.shape[2] == 3:
        rgba = np.concatenate([rgba, np.ones((H, W, 1), np.float32)], 2)
    img = bpy.data.images.new("qa_w", W, H, alpha=True)
    img.pixels.foreach_set(np.clip(rgba[::-1], 0, 1).astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = fmt
    sc = bpy.context.scene.render.image_settings
    if fmt == "JPEG":
        sc.quality = quality
    img.save()
    bpy.data.images.remove(img)


def overlay(path, src_rgba, ink, truth=None):
    """Input greyed; traced ink blue; with truth: missed ink red, extra ink orange."""
    g = src_rgba[..., :3].mean(2, keepdims=True) * 0.35 + 0.65
    o = np.repeat(g, 3, 2)
    o[ink] = o[ink] * 0.3 + np.array([0.1, 0.3, 0.9]) * 0.7
    if truth is not None:
        o[truth & ~ink] = [0.9, 0.1, 0.1]
        o[ink & ~truth] = [1.0, 0.55, 0.0]
    write_rgba(path, o)
