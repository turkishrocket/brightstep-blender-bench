#!/usr/bin/env python3
"""Blender add-on CI driver (platform dept). Two modes:
  --matrix payload/ci.json          print matrix=<json> for GitHub Actions
  --run payload/ci.json --os X --blender V   download Blender, install the zip, run the cases
ci.json: {"blender": ["4.2.23", "5.3.1"], "os": ["linux", "windows", "macos-intel"],
          "zip": "dist/addon.zip" (optional, installed + enabled as a case),
          "timeout": 900, "cases": [{"name": "exec", "args": ["--python", "tests/t.py", "--", "{OUT}/exec.json"]}],
          "shards": 1 (optional: split the cases over N parallel jobs per os+blender; case i runs in shard i % N),
          "job_timeout": 60 (optional: minutes per job, max 360)}
Cases run in payload/ as `blender -b --factory-startup <args>`; {OUT} = out/; a case passes when the exit code is 0
and, if {OUT}/<name>.json exists, its "ok" is true. Results: payload/out/summary.json."""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

RUNNER = {"linux": "ubuntu-latest", "windows": "windows-latest", "macos-intel": "macos-15-intel",
          "macos-arm": "macos-15"}  # Apple Silicon runner (macos-14 label retired: run 50178558579), 18 Dec, blender-addons
SUFFIX = {"linux": "linux-x64.tar.xz", "windows": "windows-x64.zip", "macos-intel": "macos-x64.dmg",
          "macos-arm": "macos-arm64.dmg"}


def matrix(cfg):
    inc = []
    n = max(1, int(cfg.get("shards", 1)))
    jt = min(360, max(5, int(cfg.get("job_timeout", 60))))
    for o in cfg.get("os", list(RUNNER)):
        for v in cfg["blender"]:
            if o == "macos-intel" and int(v.split(".")[0]) >= 5:
                continue  # Blender 5.x has no Intel Mac build
            for i in range(n):
                inc.append({"os": o, "blender": v, "runner": RUNNER[o], "shard": i, "shards": n, "timeout": jt})
    print("matrix=" + json.dumps({"include": inc}))


def get_blender(o, v):
    mm = ".".join(v.split(".")[:2])
    name = f"blender-{v}-{SUFFIX[o]}"
    dl = os.path.abspath("blender-dl")
    os.makedirs(dl, exist_ok=True)
    f = os.path.join(dl, name)
    if not os.path.exists(f):
        # download.blender.org answered 403 to urllib's default agent (14 Dec run 49234578052): real UA, retries, mirrors
        bases = ["https://download.blender.org/release", "https://mirrors.ocf.berkeley.edu/blender/release",
                 "https://ftp.nluug.nl/pub/graphics/blender/release"]
        err = None
        for attempt in range(6):
            url = f"{bases[attempt % len(bases)]}/Blender{mm}/{name}"
            try:
                print("download", url, flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (brightstep-blender-ci)"})
                with urllib.request.urlopen(req, timeout=120) as r, open(f + ".part", "wb") as w:
                    shutil.copyfileobj(r, w, 1 << 20)
                os.replace(f + ".part", f)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = e
                print("download failed:", e, flush=True)
                time.sleep(5 * (attempt + 1))
        if err:
            raise err
    dest = os.path.abspath("blender-app")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    if o == "linux":
        with tarfile.open(f) as t:
            t.extractall(dest)
        return glob.glob(os.path.join(dest, "*", "blender"))[0]
    if o == "windows":
        subprocess.check_call(["7z", "x", "-y", "-bso0", f"-o{dest}", f])
        return glob.glob(os.path.join(dest, "*", "blender.exe"))[0]
    mnt = "/Volumes/blenderci"
    subprocess.check_call(["hdiutil", "attach", "-nobrowse", "-quiet", "-mountpoint", mnt, f])
    subprocess.check_call(["cp", "-R", f"{mnt}/Blender.app", dest])
    subprocess.call(["hdiutil", "detach", "-quiet", mnt])
    return os.path.join(dest, "Blender.app", "Contents", "MacOS", "Blender")


def cpu_info():
    """CPU of this runner, so timing budgets can be read against the machine (17 Dec, blender-addons)."""
    model = ""
    try:
        if sys.platform.startswith("linux"):
            model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
        elif sys.platform == "darwin":
            model = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        else:
            model = os.environ.get("PROCESSOR_IDENTIFIER", "")
    except Exception:  # noqa: BLE001
        pass
    return {"cpus": os.cpu_count(), "model": model}


def run(cfg_path, o, v, shard=0, shards=1):
    cfg = json.load(open(cfg_path))
    blender = get_blender(o, v)
    os.chdir(os.path.dirname(os.path.abspath(cfg_path)))
    os.makedirs("out", exist_ok=True)
    home = os.path.abspath("bhome")
    env = dict(os.environ)
    env["PWD"] = os.getcwd()  # Blender 4.2 on Linux resolves --python paths against $PWD, not the real cwd
    for k in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES", "RESOURCES"):
        env[f"BLENDER_USER_{k}"] = os.path.join(home, k.lower())
    cases = []
    if cfg.get("zip"):
        z = cfg["zip"]
        cases.append({"name": "install", "args": ["--command", "extension", "install-file", "-r", "user_default", "-e", z]})
        ext_id = None
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith("blender_manifest.toml"):
                    for line in zf.read(n).decode().splitlines():
                        if line.strip().startswith("id"):
                            ext_id = line.split("=", 1)[1].strip().strip('"')
        if ext_id:
            expr = ("import bpy,addon_utils,sys,json;m='bl_ext.user_default.%s';"
                    "ok=m in bpy.context.preferences.addons or bool(addon_utils.enable(m,default_set=True));"
                    "json.dump({'ok':bool(ok),'module':m},open('out/enable.json','w'));sys.exit(0 if ok else 1)") % ext_id
            cases.append({"name": "enable", "args": ["--python-expr", expr]})
    cases += [c for i, c in enumerate(cfg.get("cases", [])) if i % shards == shard]
    res, t_all = [], cfg.get("timeout", 900)
    ver = subprocess.run([blender, "-b", "--version"], capture_output=True, text=True, env=env).stdout.splitlines()[:1]
    for c in cases:
        args = [a.replace("{OUT}", "out") for a in c["args"]]
        cmd = [blender, "-b", "--factory-startup"] + args if c["name"] not in ("install",) else [blender, "-b"] + args
        t0 = time.time()
        tmp = os.path.abspath(os.path.join("ctmp", c["name"]))  # own temp dir per case (like tests/run.sh)
        os.makedirs(tmp, exist_ok=True)
        cenv = dict(env, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=cenv, timeout=c.get("timeout", t_all))
            rc, log = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            rc, log = "timeout", str(e)
        open(f"out/{c['name']}.log", "w", encoding="utf-8").write(log)
        j = f"out/{c['name']}.json"
        ok_json = json.load(open(j)).get("ok") if os.path.exists(j) else None
        want_json = any(a.endswith(".json") and "{OUT}" in a for a in c["args"])
        ok = rc == 0 and ok_json is not False and (ok_json is not None or not want_json)
        if "could not be opened" in log or "Error: Python" in log:
            ok = False
        if "Traceback" in log and c["name"] in ("install", "enable"):
            ok = False
        res.append({"case": c["name"], "ok": ok, "rc": rc, "json_ok": ok_json, "seconds": round(time.time() - t0, 1)})
        print(("PASS" if ok else "FAIL"), c["name"], "rc", rc, "json_ok", ok_json, flush=True)
    summ = {"os": o, "blender": v, "version": ver, "shard": shard, "shards": shards, "cpu": cpu_info(),
            "pass": all(r["ok"] for r in res), "cases": res}
    json.dump(summ, open("out/summary.json", "w"), indent=1)
    md = os.environ.get("GITHUB_STEP_SUMMARY")
    if md:
        with open(md, "a") as f:
            f.write(f"### {o} Blender {v} shard {shard + 1}/{shards}\n| case | ok | rc | s |\n|---|---|---|---|\n")
            for r in res:
                f.write(f"| {r['case']} | {r['ok']} | {r['rc']} | {r['seconds']} |\n")
    sys.exit(0 if summ["pass"] else 1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--matrix")
    a.add_argument("--run")
    a.add_argument("--os")
    a.add_argument("--blender")
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    x = a.parse_args()
    if x.matrix:
        matrix(json.load(open(x.matrix)))
    else:
        run(x.run, x.os, x.blender, x.shard, x.shards)
