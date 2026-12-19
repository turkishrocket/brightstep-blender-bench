# heldout-messy2: scoring rule (written 2026-12-19, before any image or truth was made)

Second held-out set for Easy Image Trace. The builder must not open this folder, its images or its generator
before a scored run. Made by an independent test author who did not read the add-on source, any run output,
`benchmark/image-trace/messy/` or any QA folder. Method copied from `heldout-messy1` (format only).

## Inputs
14 images (`*.png`, `*.jpg`), 2 of each kind:

| Kind (file prefix) | What it is | What is ink |
|---|---|---|
| `plain_` | Plain black logo on white (control) | the logo |
| `frame_` | Logo inside a dark frame / border drawn as part of the design; the frame touches the image edge (flush or cropped by it) | logo **and** frame (same ink colour as the logo) |
| `scan_` | Scanned sheet with a dark scanner shadow / vignette along 1-2 edges | the logo only; the shadow is background |
| `colour_` | Dark logo on a coloured or gradient background | the logo |
| `dark_` | Light logo on a dark background | the light logo |
| `photo_` | Phone photo of a sheet or sign: perspective, blur, JPEG q30-50, scene around it | the logo only; sheet, sign board, screws, wall, desk are background |
| `tiny_` | Screenshot logo 120-250 px wide | the logo only; UI chrome is background |

Every image has exactly one ink colour, so `objects` = 1 for all 14. Truth is in `truth.json`: `objects`,
`shape` (what the ink is), `mask` (union of intended ink, same size as the image, 255 = ink; ink pixel = intended
ink coverage >= 0.5 from a 4x supersampled render).

## How a run is scored (same as heldout-messy1)
1. Trace each image once with the add-on at its **defaults** (no setting changed, no per-image tuning).
2. Rasterise every traced filled shape (holes respected) into the image's pixel grid (pixel centres, same
   width x height, image y down). Union of all traced shapes = traced ink.
3. **IoU** = |traced ink AND truth mask| / |traced ink OR truth mask|.
4. **Object count** = number of separate Blender objects the trace creates.
5. **Background traced** = any traced object, or any closed spline larger than 0.5% of the image area, that lies
   80% or more outside the truth mask dilated by 2 px, or any traced shape whose rasterised filled area (holes
   respected) covers 50% or more of the image. The scanner shadow, sheet, sign board, wall, desk, gradient and UI
   chrome are all background. A `frame_` border is ink, so tracing it is correct and leaving it out lowers IoU.

## An image is "right at defaults" when all three hold
- IoU >= 0.90, and
- object count == `objects` in truth.json (1), and
- no background traced (rule 5).

## Pass bar for the set
**PASS only if all of these hold:**
- >= 12 of 14 images right at defaults, and
- both `plain_` controls right (a plain logo must never break), and
- both `frame_` images right.

Anything else is a FAIL. The rule and the truth do not change after the first scored run; a changed set gets a
new name (heldout-messy3).

## Integrity
`FROZEN.txt` holds the sha256 of every file at freeze time. A scorer first checks every hash; any mismatch voids
the run. The generator (`make/make_messy2.py`, deterministic,
`python3.11 -I make/make_messy2.py <dir>`) rebuilds the same bytes with Python 3.11, Pillow 11.3.0 and numpy 2.3.2.
