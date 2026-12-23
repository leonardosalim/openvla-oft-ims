"""Tile evenly spaced frames of rollout videos into one image per video (for a quick look at failures).
Usage: python sheet.py "<glob of mp4 files>" <output folder> [frames per video]"""
import glob
import os
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw

files = sorted(glob.glob(sys.argv[1]))
out = sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
os.makedirs(out, exist_ok=True)
for f in files:
    frames = imageio.mimread(f, memtest=False)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    tiles = []
    for i in idx:
        im = Image.fromarray(frames[i]).resize((192, 192))
        ImageDraw.Draw(im).text((4, 4), str(i), fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    rows = [np.concatenate(tiles[r : r + 6], axis=1) for r in range(0, n, 6)]
    name = os.path.basename(os.path.dirname(os.path.dirname(f))) + "_" + os.path.basename(f).replace(".mp4", ".jpg")
    Image.fromarray(np.concatenate(rows, axis=0)).save(os.path.join(out, name), quality=85)
print(len(files), "sheets written to", out)
