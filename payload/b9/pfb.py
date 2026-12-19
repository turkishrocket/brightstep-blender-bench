# SPDX-License-Identifier: GPL-3.0-or-later
# Run QA's pf.py unchanged with a fixed Bevel: blender ... --python b9/pfb.py -- <bevel> <pf.py args...>
import os, runpy, sys
import bpy
i = sys.argv.index("--")
bev = float(sys.argv[i + 1])
del sys.argv[i + 1]
bpy.ops.preferences.addon_enable(module="bl_ext.user_default.easy_image_trace")
bpy.context.scene.easy_image_trace.bevel = bev
pf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pf", "pf.py")
runpy.run_path(os.path.abspath(pf), run_name="__main__")
