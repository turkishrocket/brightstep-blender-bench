"""Easy Scene Optimizer step 0 on CI: oracle self-test + kill test 0.1 / 0.2 for one kill case, one process.

blender -b --factory-startup --python benchmark/run_kill.py -- <mode> <case> <out.json>
mode: smoke (build + 1-sample render + property discovery) | kill (self-test parts + ideal + U + T)
Self-test parts (Ruling R1): R0 == R0' (max diff 0), 1-sample probe P == 64-sample P (within 1 %), mutants
hero256 + jpeg_png (case 1) and margin 0.5 (cases 1, 2, 4, 7) must fail C2 or C3.
"""
import bpy, glob, json, os, shutil, sys, time, traceback

sys.path.insert(0, os.path.join(os.getcwd(), "benchmark"))
import harness_build as hb  # noqa: E402
import harness_dump as hd  # noqa: E402
import ideal_route as ir  # noqa: E402
import optimizerspec as osp  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
MODE, CASE, OUT = argv[0], int(argv[1]), argv[2]
WORK = os.path.abspath("work/case%02d" % CASE)
RES = {"case": CASE, "mode": MODE, "blender": bpy.app.version_string, "ok": False, "t": {}}
T0 = time.time()


def save():
    RES["elapsed_s"] = round(time.time() - T0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    json.dump(RES, open(OUT, "w"), indent=1, default=str)


def props():
    s = bpy.context.scene
    out = {}
    for owner, nm in ((s.render, "render"), (s.cycles, "cycles")):
        for p in owner.bl_rna.properties:
            k = p.identifier
            if any(w in k for w in ("texture", "simplify", "tile")):
                try:
                    out[nm + "." + k] = getattr(owner, k)
                except Exception:  # noqa: BLE001
                    pass
    return out


def tr_prop():
    s = bpy.context.scene
    for owner, nm in ((s.cycles, "cycles"), (s.render, "render")):
        for p in owner.bl_rna.properties:
            k = p.identifier
            if "texture" in k and ("resolution" in k or "scale" in k or "percent" in k) and "render" in k:
                return owner, k
        for p in owner.bl_rna.properties:
            k = p.identifier
            if "texture" in k and ("resolution" in k or "scale" in k or "percent" in k):
                return owner, k
    return None, None


def frames():
    s = bpy.context.scene
    return [s.frame_start, (s.frame_start + s.frame_end) // 2, s.frame_end] if s.frame_end > s.frame_start else [s.frame_current]


def open_case(path):
    bpy.ops.wm.open_mainfile(filepath=path)


def rend(tag, samples=None, keep=True):
    s = bpy.context.scene
    peaks, pxs, tails = [], [], []
    for f in frames():
        p, px, tail = hd.render(os.path.join(WORK, "r_%s_f%03d.png" % (tag, f)), f, samples, keep)
        peaks.append(p)
        pxs.append(px)
        tails.append(tail)
    RES.setdefault("mem_log", []).append({"tag": tag, **{k: hd.LAST.get(k) for k in ("stdout_peak", "handler_peak", "mem5_max", "hwm_mb")}})
    if any(p is None for p in peaks):
        RES.setdefault("no_peak", []).append({"tag": tag, "tail": tails[-1]})
        return None, pxs
    return max(peaks), pxs


def clear_tx():
    for d in glob.glob(os.path.join(hb.CACHE, "**", "blender_tx"), recursive=True) + \
            glob.glob(os.path.join(WORK, "**", "blender_tx"), recursive=True):
        shutil.rmtree(d, ignore_errors=True)


def main():
    t = time.time()
    shutil.rmtree(WORK, ignore_errors=True)
    blend = hb.build(CASE, WORK)
    RES["t"]["build"] = round(time.time() - t, 1)
    RES["assets_sha256"] = hb.FETCHED
    open_case(blend)
    s = bpy.context.scene
    RES["factory_props"] = props()
    RES["images"] = len([i for i in bpy.data.images if i.source == "FILE"])
    RES["packed"] = len([i for i in bpy.data.images if i.packed_file])
    RES["frames"] = frames()
    owner, trk = tr_prop()
    RES["tr_prop"] = trk
    if MODE == "smoke":
        t = time.time()
        p, _ = rend("smoke", samples=1, keep=False)
        RES["t"]["probe"] = round(time.time() - t, 1)
        RES["p_probe"] = p
        RES["smoke_last"] = dict(hd.LAST)
        t = time.time()
        rep = ir.apply(bpy.context.scene, "SAFE")
        RES["t"]["ideal_apply"] = round(time.time() - t, 1)
        RES["ideal_plan"] = {k: {kk: v[kk] for kk in ("orig", "need", "offscreen")} for k, v in rep["plan"].items()}
        p1, _ = rend("smoke1", samples=1, keep=False)
        RES["p1_probe"] = p1
        RES["ok"] = p is not None and p1 is not None
        return
    origs = [bpy.path.abspath(i.filepath) for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
    h_before = hd.disk_hash(origs)
    # R0, R0', probe
    t = time.time()
    P0, R0 = rend("r0")
    RES["t"]["render64"] = round((time.time() - t) / len(R0), 1)
    RES["P0"] = P0
    save()
    if MODE == "kill_full_selftest" or True:
        _, R0b = rend("r0b")
        RES["selftest_r0_maxdiff"] = osp.compare(R0, R0b)["maxdiff"]
    t = time.time()
    P0p, _ = rend("r0p", samples=1, keep=False)
    RES["t"]["probe"] = round(time.time() - t, 1)
    RES["P0_probe"] = P0p
    save()
    # 0.1 ideal route at Safe
    open_case(blend)
    t = time.time()
    rep = ir.apply(bpy.context.scene, "SAFE")
    RES["t"]["ideal_apply"] = round(time.time() - t, 1)
    RES["ideal_plan"] = {k: {kk: v[kk] for kk in ("orig", "need", "offscreen")} for k, v in rep["plan"].items()}
    RES["ideal_resized"] = rep["resized"]
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "ideal.blend"))
    P1, R1 = rend("r1")
    P1p, _ = rend("r1p", samples=1, keep=False)
    RES["P1"], RES["P1_probe"] = P1, P1p
    RES["ideal"] = osp.compare(R0, R1)
    RES["ideal"]["cut"] = osp.cut(P0, P1) if P0 and P1 else None
    RES["ideal"]["pass"] = osp.pass_route(P0, P1, RES["ideal"]["ssim"])
    RES["selftest_originals_unchanged"] = hd.disk_hash(origs) == h_before
    save()
    # self-test mutants (Ruling R1)
    muts = []
    if CASE == 1:
        muts += [("hero256", {"mutate": "hero256"}), ("jpeg_png", {"mutate": "jpeg_png"})]
    if CASE in (1, 2, 4, 7):
        muts += [("margin05", {"margin": 0.5})]
    RES["mutants"] = {}
    for name, kw in muts:
        open_case(blend)
        ir.apply(bpy.context.scene, "SAFE", out_dir="eso_mut_" + name, **kw)
        Pm, Rm = rend("m_" + name)
        c = osp.compare(R0, Rm)
        c["P"] = Pm
        c["fails_c2_or_c3"] = c["ssim"] < 0.990 or c["de_p999"] >= 3.0 or c["de_max"] >= 10
        RES["mutants"][name] = c
        save()
    # 0.2 U: uniform Simplify routes; candidates by 1-sample probe P <= 1.05 x P1 probe (Ruling R1)
    bound = osp.U_P * (P1p or P1)
    maxside = max(max(i.size) for i in bpy.data.images if i.source == "FILE")
    tl = [L for L in osp.TL_LEVELS if L < maxside]
    trs = osp.TR_LEVELS if trk else []
    probes, cands = [], []

    def probe(L, r):
        open_case(blend)
        sc = bpy.context.scene
        sc.render.use_simplify = True
        if L:
            sc.cycles.texture_limit_render = str(L)
        if r:
            o, k = tr_prop()
            v = getattr(o, k)
            setattr(o, k, r / 100.0 if isinstance(v, float) and v <= 1.0 and not k.endswith("percentage") else r)
        p, _ = rend("u_probe", samples=1, keep=False)
        probes.append({"L": L, "r": r, "P": p})
        save()
        return p is not None and p <= bound

    def first_fit(seq):
        for x in seq:
            if x():
                return True
        return False

    # TL alone, weakest first; stop at first fit (monotone)
    for L in tl:
        if probe(L, None):
            cands.append((L, None))
            break
    weaker_L = [L for L in tl if not cands or L > cands[0][0]] if cands else tl
    for r in trs:
        if probe(None, r):
            cands.append((None, r))
            break
    # combos: for each TL level weaker than the TL-alone fit, the weakest TR that fits
    alone_r = next((c[1] for c in cands if c[0] is None), None)
    for L in (weaker_L if trs else []):
        for r in trs:
            if alone_r is not None and r <= alone_r:
                break  # dominated by TR alone (stronger reduction on both axes)
            if probe(L, r):
                cands.append((L, r))
                break
    RES["u_probes"] = probes
    RES["u_candidates"] = cands
    best = None
    RES["u_rendered"] = []
    for L, r in cands:  # weakest reduction first; stop when one reaches SSIM >= 0.990
        open_case(blend)
        sc = bpy.context.scene
        sc.render.use_simplify = True
        if L:
            sc.cycles.texture_limit_render = str(L)
        if r:
            o, k = tr_prop()
            v = getattr(o, k)
            setattr(o, k, r / 100.0 if isinstance(v, float) and v <= 1.0 and not k.endswith("percentage") else r)
        Pu, Ru = rend("u_%s_%s" % (L, r))
        c = osp.compare(R0, Ru)
        c.update({"L": L, "r": r, "P": Pu})
        RES["u_rendered"].append(c)
        if best is None or c["ssim"] > best["ssim"]:
            best = c
        save()
        if c["ssim"] >= osp.SSIM_BAR:
            break
    RES["u_best"] = best
    # 0.2 T: Blender Texture Cache (5.2+)
    if hasattr(bpy.context.scene.render, "use_texture_cache"):
        clear_tx()
        open_case(blend)
        sc = bpy.context.scene
        sc.render.use_texture_cache = True
        sc.render.use_auto_generate_texture_cache = True
        t = time.time()
        Pt, Rt = rend("t")
        RES["t"]["texcache_render"] = round(time.time() - t, 1)
        c = osp.compare(R0, Rt)
        c["P"] = Pt
        RES["texcache"] = c
        RES["tx_files"] = len(glob.glob(os.path.join(hb.CACHE, "**", "*.tx"), recursive=True)) + \
            len(glob.glob(os.path.join(WORK, "**", "*.tx"), recursive=True))
        clear_tx()
    RES["ok"] = True


try:
    main()
except Exception:  # noqa: BLE001
    RES["error"] = traceback.format_exc()
finally:
    save()
    shutil.rmtree(WORK, ignore_errors=True)
