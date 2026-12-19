# SPDX-License-Identifier: GPL-3.0-or-later
# Held-out set 2 case: blender -b --factory-startup --python bench/bench_ho2.py -- <out.json> <rig>:<case> [methods=...]
# Runs bench_ik.py's own scoring and methods unchanged; only the rig source (rigs_ho: real CC0 rigs) and setup()
# (S and T from CMU mocap frames instead of random samples) are swapped in.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "bench_ik.py")).read()
a, b = src.index("def setup():"), src.index("def truth_ctx(")
src = src[:a] + open(os.path.join(HERE, "ho2_setup.py.txt")).read() + src[b:]
assert "import rigs  # noqa: E402" in src
src = src.replace("import rigs  # noqa: E402", "import rigs_ho2 as rigs  # noqa: E402")
g = {"__name__": "__main__", "__file__": os.path.join(HERE, "bench_ik.py")}
exec(compile(src, "bench_ho2(bench_ik.py)", "exec"), g)
