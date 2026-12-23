# synth_hdri.py: build the synthetic H20 HDRIs (cases 1-10) analytically in numpy (Ruling R1: no Cycles render, so
# the HDRI is exact and noise-free) and save them as 32-bit OpenEXR through Blender's image API.
import os

import numpy as np

import hdrispec as S


def save_exr(arr, path):
    import bpy
    H, W = arr.shape[:2]
    im = bpy.data.images.new(os.path.basename(path), W, H, alpha=True, float_buffer=True)
    rgba = np.concatenate([arr.astype(np.float32), np.ones((H, W, 1), np.float32)], -1)
    im.pixels.foreach_set(rgba.ravel())
    im.use_half_precision = False
    im.filepath_raw = path
    im.file_format = "OPEN_EXR"
    im.save()
    bpy.data.images.remove(im)
    return path


def build(case, path):
    return save_exr(S.synth(case), path)
