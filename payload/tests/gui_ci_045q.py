# SPDX-License-Identifier: GPL-3.0-or-later
# QA 045 (from gui_ci_044.py): outer half; Linux under Xvfb, Windows/macOS as a plain GUI app.
# QA 044: outer half of the panel screenshot run (a `blender -b` case on Linux). Starts a GUI Blender under Xvfb with
# gui_044.py; the GUI side copies the Xvfb frame buffer for each panel state; here each XWD becomes a PNG of the
# whole window and a PNG of the sidebar (region box written by the GUI side).
#   blender -b --factory-startup --python tests/gui_ci_044.py -- <out dir> <zip> <ui_scale>
import json, os, shutil, struct, subprocess, sys, tempfile, zlib
import bpy
import numpy as np
A = sys.argv[sys.argv.index("--") + 1:]
out, ZIP, UI = os.path.abspath(A[0]), os.path.abspath(A[1]), A[2]
GUI = A[3] if len(A) > 3 else "gui_044.py"
os.makedirs(out, exist_ok=True)
r = {"blender": bpy.app.version_string, "ui_scale": UI, "ok": False}
LINUX = sys.platform.startswith("linux")
if LINUX and not shutil.which("xvfb-run"):
    subprocess.run("sudo apt-get install -y -qq xvfb", shell=True, capture_output=True)
W, H = 1280, 720
t = tempfile.mkdtemp(); fb = tempfile.mkdtemp(); shots = os.path.join(out, "xwd"); os.makedirs(shots, exist_ok=True)
env = dict(os.environ, BLENDER_USER_RESOURCES=t, QA_FB=os.path.join(fb, "Xvfb_screen0"), QA_SHOTS=shots)
here = os.path.dirname(os.path.abspath(__file__))
start = os.path.join(t, "start.blend")  # opening a file on the command line skips the splash screen (run 50411883930 had it)
bpy.ops.wm.save_as_mainfile(filepath=start, copy=True)
inner = [bpy.app.binary_path, "--factory-startup"] + (["--gpu-backend", "opengl"] if LINUX else []) + ["--enable-event-simulate", "-p", "0", "0",
         str(W), str(H), start, "--python", os.path.join(here, GUI), "--", ZIP, UI]
script = " ".join("'%s'" % x for x in inner)
try:
    if LINUX:
        p = subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 %dx%dx24 -fbdir %s" % (W, H, fb), "bash", "-c", "timeout 500 " + script],
                           env=env, capture_output=True, text=True, timeout=600)
    else:
        p = subprocess.run(inner, env=env, capture_output=True, text=True, timeout=500)
except subprocess.TimeoutExpired as e:
    p = subprocess.CompletedProcess(inner, -9, str(e.stdout or ""), "TIMEOUT")
r["rc"] = p.returncode
open(os.path.join(out, "gui.log"), "w").write(p.stdout + "\n---\n" + p.stderr)


def png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def ch(tag, data): return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                           ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b""))


states = json.load(open(os.path.join(shots, "states.json"))) if os.path.exists(os.path.join(shots, "states.json")) else []
r["states"] = states
for st in states:
    x = os.path.join(shots, st["name"] + ".xwd")
    if os.path.exists(x):
        b = open(x, "rb").read()
        h = struct.unpack(">25I", b[:100]); hs, w, hh, bpl, ncol, bo = h[0], h[4], h[5], h[12], h[19], h[7]
        px = np.frombuffer(b, dtype=np.uint8, offset=hs + ncol * 12, count=bpl * hh).reshape(hh, bpl)[:, :w * 4].reshape(hh, w, 4)
        bgr = px[:, :, :3] if bo == 0 else px[:, :, 1:4][:, :, ::-1]
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        png(os.path.join(shots, st["name"] + "_full.png"), rgb)
        ux, uy, uw, uh = st["ui"]
        y0 = max(0, hh - (uy + uh)); crop = np.ascontiguousarray(rgb[y0:hh - uy, max(0, ux - 4):ux + uw])
        png(os.path.join(shots, st["name"] + "_sidebar.png"), crop)
        os.remove(x)
    st["has_png"] = os.path.exists(os.path.join(shots, st["name"] + "_sidebar.png"))
r["ok"] = True  # screenshots are judged by eye; gui.json lists states
r["n_states"] = len(states)
json.dump(r, open(os.path.join(out, "gui.json"), "w"), indent=1)
print("GUI", r["rc"], len(states))
