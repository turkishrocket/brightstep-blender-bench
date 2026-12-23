"""Easy Scene Optimizer benchmark: render a frame, read Cycles Peak memory (SPEC "Exact definitions"), read pixels.

render(path, frame, samples=None) -> (peak_mb, pixels float array (h, w, 3) of the 8-bit sRGB PNG / 255).
Peak = the "Peak" value of the last Cycles stats line `| Mem:..M, Peak:..M |` of the frame (stdout).
Stdout is captured by redirecting fd 1 to a file around the render (same process).
"""
import bpy, os, re, tempfile
import numpy as np

MEM5 = re.compile(r"(?:^|\| )Mem: ([\d.]+)([MG])(?: \||$)")
PEAK = re.compile(r"\| Mem:\s*([\d.]+)([MG]), Peak:\s*([\d.]+)([MG])")


def _mb(v, u):
    return float(v) * (1024.0 if u == "G" else 1.0)


STATS = []


def _on_stats(*a):
    for x in a:
        if isinstance(x, str):
            STATS.append(x)


def _hwm_reset():
    try:
        open("/proc/self/clear_refs", "w").write("5")
        return True
    except Exception:  # noqa: BLE001
        return False


def hwm_mb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmHWM:"):
                return int(l.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        return None


LAST = {}


def render(png, frame=None, samples=None, keep_png=True):
    s = bpy.context.scene
    if frame is not None:
        s.frame_set(frame)
    if samples is not None:
        s.cycles.samples = samples
    s.render.filepath = png
    if _on_stats not in bpy.app.handlers.render_stats:
        bpy.app.handlers.render_stats.append(_on_stats)
    del STATS[:]
    _hwm_reset()
    log = tempfile.NamedTemporaryFile(delete=False, suffix=".log")
    log.close()
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    saved, saved2 = os.dup(1), os.dup(2)
    fd = os.open(log.name, os.O_WRONLY | os.O_TRUNC)
    os.dup2(fd, 1)
    os.dup2(fd, 2)  # 5.x prints render stats through CLOG
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved, 1)
        os.dup2(saved2, 2)
        os.close(fd)
        os.close(saved)
        os.close(saved2)
    txt = open(log.name, errors="replace").read()
    os.unlink(log.name)
    LAST["hwm_mb"] = hwm_mb()
    peaks = [_mb(m.group(3), m.group(4)) for m in PEAK.finditer(txt)]
    LAST["stdout_peak"] = peaks[-1] if peaks else None
    hp = [_mb(m.group(3), m.group(4)) for x in STATS for m in PEAK.finditer(x)]
    LAST["handler_peak"] = hp[-1] if hp else None
    LAST["handler_tail"] = STATS[-1][:300] if STATS else None
    LAST["n_stats"] = len(STATS)
    mm = [x for x in STATS if "eak" in x or "Mem" in x or "emory" in x]
    LAST["mem_strings"] = (mm[:2] + mm[-2:])[:4] if mm else STATS[20:24]
    m5 = [_mb(m.group(1), m.group(2)) for x in STATS for m in MEM5.finditer(x)]
    LAST["mem5_max"] = max(m5) if m5 else None
    peak = LAST["stdout_peak"] if LAST["stdout_peak"] is not None else LAST["handler_peak"]
    if peak is None:
        peak = LAST["mem5_max"]  # Blender 5.x: stats show "Mem: NM" only (SPEC Ruling R1 item 7)
    px = read_png(png) if keep_png else None
    lines = [l for l in txt.splitlines() if "Peak" in l or "peak" in l or "Mem" in l]
    return peak, px, "\n".join(lines[-6:]) if peak is None else txt[-300:]


def read_png(path):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[:, :, :3].astype(np.float64)


def disk_hash(paths):
    import hashlib
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sorted(paths)}
