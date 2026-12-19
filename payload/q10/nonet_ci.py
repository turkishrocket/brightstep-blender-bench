# SPDX-License-Identifier: GPL-3.0-or-later
# QA-010 (copy of QA-007) OS-level no-network run (Linux CI only): a child Blender in its own empty network namespace
# (sudo unshare -n, then back to the runner user) installs the release zip into a new user profile, enables it and
# traces the 12 held-out images + checks that a canary connect and DNS lookup fail inside.
#   blender -b --factory-startup --python qa6/nonet_ci.py -- <out dir> <zip>
import getpass, json, os, subprocess, sys, tempfile
A = sys.argv[sys.argv.index("--") + 1:]
out, ZIP = os.path.abspath(A[0]), os.path.abspath(A[1])
os.makedirs(out, exist_ok=True)
r = {"ok": False}
if not sys.platform.startswith("linux"):
    r.update(ok=True, skipped="not linux"); json.dump(r, open(os.path.join(out, "nonet.json"), "w")); sys.exit(0)
import bpy
here = os.path.dirname(os.path.abspath(__file__))
t = tempfile.mkdtemp(); os.chmod(t, 0o777)
user = getpass.getuser()
b = bpy.app.binary_path
inner = ("export BLENDER_USER_RESOURCES=%s; " % t +
         "'%s' -b --factory-startup --command extension install-file -r user_default -e '%s' > '%s/install.log' 2>&1; echo install rc=$?; " % (b, ZIP, out) +
         "'%s' -b --factory-startup --python '%s/nonet_inner.py' -- '%s/nonet_inner.json' '%s/../ho' > '%s/inner.log' 2>&1; echo inner rc=$?" % (b, here, out, here, out))
cmd = ["sudo", "unshare", "-n", "--", "sudo", "-u", user, "-E", "bash", "-c", inner]
p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
r["rc"] = p.returncode; r["stdout"] = p.stdout[-2000:]; r["stderr"] = p.stderr[-2000:]
try:
    r["inner"] = json.load(open(os.path.join(out, "nonet_inner.json")))
except Exception as e:
    r["inner_err"] = str(e)
r["ok"] = bool(r.get("inner", {}).get("ok"))
json.dump(r, open(os.path.join(out, "nonet.json"), "w"), indent=1)
print(r)
