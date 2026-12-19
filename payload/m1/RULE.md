# heldout-messy1: scoring rule (written 2026-12-19, before any scoring)

Held-out set for Easy Image Trace. The builder must not open this folder, its images or its generator before a
scored run. Set made by an independent test author who did not read the add-on source or any run output.

## Inputs
12 images (`*.png`, `*.jpg`), 2 of each kind: tiny screenshot logo, logo on gradient, light logo on dark or
coloured background, phone photo of a sheet or sign, logo on a texture (wood, fabric), two-colour logo on a
non-white background. Truth is in `truth.json`: `objects` (ink layers a user wants), `shape` (what the ink is),
`mask` (union of intended ink, same size as the image, 255 = ink) and, for two-colour images, `layer_masks`.

## How a run is scored
1. Trace each image once with the add-on at its **defaults** (no setting changed, no per-image tuning).
2. Rasterise every traced filled shape (holes respected) into the image's pixel grid (pixel centres, same
   width x height, image y down). Union of all traced shapes = traced ink.
3. **IoU** = |traced ink AND truth mask| / |traced ink OR truth mask|.
4. **Object count** = number of separate Blender objects the trace creates (one per ink layer / colour).
5. **Background traced** = any traced object, or any closed spline larger than 0.5% of the image area, that lies
   80% or more outside the truth mask dilated by 2 px, or any traced shape covering 50% or more of the image.
   The sheet or sign board, the desk, the wall, UI chrome, gradient and texture are all background.

## An image is "right at defaults" when all three hold
- IoU >= 0.90, and
- object count == `objects` in truth.json, and
- no background traced (rule 5).

For two-colour images, per-layer IoU against `layer_masks` is reported for information; it does not gate.

## Pass bar for the set
**>= 10 of 12 images right at defaults.** Fewer is a FAIL. The rule and the truth do not change after the first
scored run; a changed set gets a new name (heldout-messy2).

## Integrity
`FROZEN.txt` holds the sha256 of every file at freeze time. A scorer first checks every hash; any mismatch voids
the run. The generator (`make/make_messy.py`, deterministic, `python3 -I make/make_messy.py <dir>`) rebuilds the
same bytes with Python 3.11, Pillow 11.3.0 and numpy 2.3.2 (verified: two runs gave identical hashes).
