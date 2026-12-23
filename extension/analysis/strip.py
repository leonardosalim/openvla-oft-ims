"""Before/after picture strips for the slides: the same episode without and with recovery.
For each example it writes one image with two rows of frames (top: original run, bottom: run with recovery)
taken at the same steps, plus single frames for free layout.
Usage: python strip.py <output folder>"""
import os
import sys

import imageio
import numpy as np
from PIL import Image

R = "/workspace/results_ext"
# suite, task, episode, steps to show (the recovery starts at the first step listed after the lead-in)
EXAMPLES = [
    ("libero_spatial", 9, 12, [40, 57, 68, 95, 125, 153]),
    ("libero_10", 9, 37, [100, 140, 149, 200, 280, 357]),
    ("libero_10", 3, 14, [120, 175, 184, 205, 230, 256]),
    ("libero_goal", 4, 37, [35, 55, 66, 85, 110, 134]),
]
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for suite, t, e, steps in EXAMPLES:
    before = imageio.mimread(f"{R}/fail_rerun/{suite}/videos/t{t:02d}_e{e:02d}_fail.mp4", memtest=False)
    after = imageio.mimread(f"{R}/rec_both/{suite}/videos/t{t:02d}_e{e:02d}_success.mp4", memtest=False)
    print(suite, t, e, "frames before", len(before), "after", len(after))
    rows = []
    for name, frames in (("before", before), ("after", after)):
        tiles = []
        for s in steps:
            im = Image.fromarray(frames[min(s, len(frames) - 1)]).resize((256, 256), Image.LANCZOS)
            im.save(f"{out}/{suite}_t{t:02d}_e{e:02d}_{name}_{s:03d}.png")
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(f"{out}/{suite}_t{t:02d}_e{e:02d}_strip.jpg", quality=90)
