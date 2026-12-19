# SPDX-License-Identifier: GPL-3.0-or-later
# Rig-coverage tuning case: blender -b --factory-startup --python bench/bench_cov.py -- <out.json> <rig>:<case> [methods=...]
# bench_ik.py unchanged (scoring, S/T sampling, methods); only the rig module is swapped for rigs_cov (scripted
# UE5 / VRoid / Daz / MPFB-layout / no-clavicle rigs).
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "bench_ik.py")).read()
assert "import rigs  # noqa: E402" in src
src = src.replace("import rigs  # noqa: E402", "import rigs_cov as rigs  # noqa: E402")
g = {"__name__": "__main__", "__file__": os.path.join(HERE, "bench_ik.py")}
exec(compile(src, "bench_cov(bench_ik.py)", "exec"), g)
