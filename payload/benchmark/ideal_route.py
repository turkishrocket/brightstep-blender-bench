"""Easy Scene Optimizer benchmark: the IDEAL route = SPEC "How" written in the harness (no add-on).

apply(scene, quality='SAFE', margin=None, out_dir='easy_scene_optimizer', mutate=None) -> report dict.
Need per image = area-weighted p99 of density d = sqrt(screen px area / UV area) over in-frustum triangles of the
evaluated mesh instances using it (UV-fed Image Texture), every sampled frame, x margin, next power of two, clamped
to [256, original]. Off-screen-only: min(original, 1024). Box-filter resize in numpy (power-of-two factors), no
colour conversion, same format (JPEG q95). New datablock "<name> [ESO n]" + user_remap; original keeps a fake user.
Packed originals get packed copies. Kept: non-UV-fed images, non-file images (none in the kill cases).
Harness deviations, all against the ideal route (conservative): copies of 1-channel JPEGs are written RGB.
mutate: 'hero256' (largest-need image forced to 256), 'jpeg_png' (the diffuse with the most screen area saved as PNG
after an sRGB->linear conversion), None.
"""
import bpy, math, os
import numpy as np

MARGIN = {"SAFE": 1.5, "SMALLER": 1.0}


def _uv_images(mat):
    if not mat or not mat.use_nodes:
        return []
    out = []
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.image.source == "FILE":
            v = n.inputs["Vector"]
            if not v.is_linked or v.links[0].from_node.type == "UVMAP" or (
                    v.links[0].from_node.type == "TEX_COORD" and v.links[0].from_socket.name == "UV"):
                out.append(n.image)
    return out


def _frames(s):
    if s.frame_end > s.frame_start:
        f = list(range(s.frame_start, s.frame_end + 1, 10))
        if s.frame_end not in f:
            f.append(s.frame_end)
        return f
    return [s.frame_current]


def _mesh_cache(me):
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tv = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tv)
    tl = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("loops", tl)
    tm = np.empty(nt, np.int64)
    me.loop_triangles.foreach_get("material_index", tm)
    uvl = me.uv_layers.active
    if uvl is None:
        return None
    uv = np.empty(len(me.loops) * 2, np.float64)
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[tl.reshape(-1, 3)]
    uva = 0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                       - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
    return co.reshape(-1, 3), tv.reshape(-1, 3), tm, uva


def measure(scene):
    """-> {image name: (densities array, weights array)}, set of images seen by any user."""
    dg = bpy.context.evaluated_depsgraph_get()
    r = scene.render
    rx = r.resolution_x * r.resolution_percentage / 100.0
    ry = r.resolution_y * r.resolution_percentage / 100.0
    users = {}  # image name -> list of (d, w)
    allimg = {}
    fr0 = scene.frame_current
    for f in _frames(scene):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cam = scene.camera.evaluated_get(dg)
        P = np.array(cam.calc_matrix_camera(dg, x=int(rx), y=int(ry), scale_x=r.pixel_aspect_x,
                                            scale_y=r.pixel_aspect_y))
        V = np.array(cam.matrix_world.inverted())
        cache = {}
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type != "MESH":
                continue
            me = ob.data
            mats = [s.material for s in ob.material_slots] or list(me.materials)
            imgs = [_uv_images(m) for m in mats]
            for lst in imgs:
                for im in lst:
                    allimg[im.name] = im
            if not any(imgs):
                continue
            key = me.name_full if hasattr(me, "name_full") else me.name
            if key not in cache:
                cache[key] = _mesh_cache(me)
            c = cache[key]
            if c is None:
                continue
            co, tv, tm, uva = c
            M = P @ V @ np.array(inst.matrix_world)
            h = np.c_[co, np.ones(len(co))] @ M.T
            w = h[:, 3]
            ndc = h[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[:, None]
            px = (ndc + 1) * 0.5 * np.array([rx, ry])
            tw = w[tv]
            front = (tw > cam.data.clip_start).all(1)
            tn = ndc[tv]
            cen = tn.mean(1)
            inside = (np.abs(tn) <= 1).all(2).any(1) | (np.abs(cen) <= 1).all(1)
            ok = front & inside & (uva > 1e-12)
            if not ok.any():
                continue
            tp = px[tv]
            sa = 0.5 * np.abs((tp[:, 1, 0] - tp[:, 0, 0]) * (tp[:, 2, 1] - tp[:, 0, 1])
                              - (tp[:, 2, 0] - tp[:, 0, 0]) * (tp[:, 1, 1] - tp[:, 0, 1]))
            d = np.sqrt(sa / np.maximum(uva, 1e-12))
            for mi, lst in enumerate(imgs):
                if not lst:
                    continue
                sel = ok & (tm == mi)
                if not sel.any():
                    continue
                for im in lst:
                    users.setdefault(im.name, []).append((d[sel], sa[sel]))
    scene.frame_set(fr0)
    return {k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])) for k, v in users.items()}, allimg


def p99(d, w):
    """Area-weighted 99th percentile of d."""
    o = np.argsort(d)
    d, w = d[o], w[o]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(d.max())
    i = min(int(np.searchsorted(cw, 0.99 * cw[-1])), len(d) - 1)
    return float(d[i])


def need_px(d, w, margin, orig):
    n = p99(d, w) * margin
    n = 2 ** math.ceil(math.log2(max(n, 1.0)))
    return int(min(max(n, 256), orig))


def _resize(im, nw, nh):
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)
    fx, fy = w // nw, h // nh
    assert fx * nw == w and fy * nh == h, (im.name, w, h, nw, nh)
    b = a.reshape(nh, fy, nw, fx, 4).mean(axis=(1, 3))
    im.buffers_free()
    return b


def write_copy(im, nw, nh, out_dir, mutate_png=False, tag=None):
    b = _resize(im, nw, nh)
    ext = os.path.splitext(im.filepath)[1].lower() or ".png"
    fmt = "JPEG" if ext in (".jpg", ".jpeg") else "PNG"
    if mutate_png:
        b[..., :3] = np.where(b[..., :3] <= 0.04045, b[..., :3] / 12.92, ((b[..., :3] + 0.055) / 1.055) ** 2.4)
        fmt, ext = "PNG", ".png"
    folder = bpy.path.abspath("//" + out_dir)
    os.makedirs(folder, exist_ok=True)
    base = os.path.splitext(os.path.basename(im.filepath) or im.name)[0]
    path = os.path.join(folder, "%s_%dx%d%s" % (base, nw, nh, ext))
    new = bpy.data.images.new("%s [ESO %d]" % (im.name, max(nw, nh)), nw, nh, alpha=fmt == "PNG")
    new.pixels.foreach_set(b.astype(np.float32).ravel())
    new.filepath_raw = path
    new.file_format = fmt
    try:
        new.save(filepath=path, quality=95)
    except TypeError:
        new.save()
    new.source = "FILE"
    new.filepath = bpy.path.relpath(path)
    new.colorspace_settings.name = im.colorspace_settings.name
    new.alpha_mode = im.alpha_mode
    new.reload()
    if im.packed_file:
        new.pack()
    return new, path


def apply(scene, quality="SAFE", margin=None, out_dir="easy_scene_optimizer", mutate=None):
    m = margin if margin is not None else MARGIN[quality]
    dens, allimg = measure(scene)
    plan = {}
    for name, im in allimg.items():
        w, h = im.size
        orig = max(w, h)
        if name in dens:
            n = need_px(dens[name][0], dens[name][1], m, orig)
            area = float(dens[name][1].sum())
        else:
            n, area = min(orig, 1024), 0.0
        plan[name] = {"orig": orig, "need": n, "area_px": area, "offscreen": name not in dens}
    if mutate == "hero256":
        hero = max(plan, key=lambda k: (plan[k]["need"], plan[k]["area_px"]))
        plan[hero]["need"] = 256
        plan[hero]["mutant"] = True
    png_victim = None
    if mutate == "jpeg_png":
        diff = [k for k in plan if allimg[k].colorspace_settings.name == "sRGB"]
        png_victim = max(diff, key=lambda k: plan[k]["area_px"])
        plan[png_victim]["mutant"] = True
    resized = 0
    for name, p in plan.items():
        im = allimg[name]
        if p["need"] >= p["orig"] and name != png_victim:
            p["kept"] = "need >= original"
            continue
        w, h = im.size
        nw, nh = (max(1, w * p["need"] // p["orig"]), max(1, h * p["need"] // p["orig"]))
        new, path = write_copy(im, nw, nh, out_dir, mutate_png=name == png_victim)
        im.user_remap(new)
        im.use_fake_user = True
        p["copy"] = os.path.basename(path)
        resized += 1
    return {"margin": m, "resized": resized, "images": len(plan), "plan": plan}
