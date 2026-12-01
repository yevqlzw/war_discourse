"""
Take the HW3 figures straight from the saved outputs of eda_final.ipynb and remove their HW3 header
("FIGURE n", the variable-style title and the subtitle). In the HW4 report each figure gets a new
number and an insight title in its caption instead.

    python hw4_report/crop_hw3_figures.py            # crop and save to hw4_report/figures/
    python hw4_report/crop_hw3_figures.py --bands    # only print the text bands of each image
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NOTEBOOK, OUT = HERE.parent / "eda_final.ipynb", HERE / "figures"

# HW3 image ("c<cell index>_<n-th image output of that cell>") -> HW4 file name; extra settings per figure
FIGURES = {
    "c022_0": ("fig02_2019_us_politics", {}),
    "c017_0": ("fig03_daily_2022", {}),
    "c014_0": ("fig04_share_of_activity", {}),
    "c079_0": ("fig06_weapons_timeline", {}),
    "c088_0": ("fig07_tone_ukraine_russia", {"drop_legend": True, "drop_bottom_bands": 2}),
    "c096_0": ("fig08_tone_map", {}),
    "c099_0": ("fig10_attention_vs_tone", {}),
    "c105_0": ("fig11_upvotes", {}),
    "c102_0": ("fig12_communities", {}),
    "c018_0": ("figA1_placebo", {"keep_all": True}),
    "c085_0": ("figA2_confusion", {}),
}


def bands(img):
    """Horizontal text bands: (top, bottom, darkest luminance, has saturated colour)."""
    a = np.asarray(img.convert("RGB")).astype(int)
    lum = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    ink = (lum < 200).any(axis=1)
    out, y = [], 0
    while y < len(ink):
        if ink[y]:
            y0 = y
            while y < len(ink) and ink[y]:
                y += 1
            rows = slice(y0, y)
            out.append((y0, y, int(lum[rows].min()), bool((sat[rows] > 60).any())))
        y += 1
    return out


def header_end(b, drop_legend=False):
    """Bottom of the HW3 header: 'FIGURE n' label, bold title line(s), grey subtitle line(s)."""
    i = 0
    if i < len(b) and b[i][2] > 110:                      # FIGURE n (muted grey)
        i += 1
    while i < len(b) and b[i][2] < 45 and not b[i][3]:    # title (near black)
        i += 1
    while i < len(b) and 55 <= b[i][2] <= 110 and not b[i][3]:   # subtitle (dark grey)
        i += 1
    if drop_legend and i < len(b) and b[i][3]:            # legend row (coloured handles)
        i += 1
    return b[i - 1][1] if i else 0


def notebook_image(cells, key):
    """The n-th PNG output of cell i, for a key like 'c088_0'."""
    i, n = (int(x) for x in key[1:].split("_"))
    pngs = [o["data"]["image/png"] for o in cells[i].get("outputs", []) if "image/png" in o.get("data", {})]
    return Image.open(io.BytesIO(base64.b64decode(pngs[n])))


def main():
    OUT.mkdir(exist_ok=True)
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for key, (name, opt) in FIGURES.items():
        img = notebook_image(cells, key)
        b = bands(img)
        if "--bands" in sys.argv:
            print(key, img.size, b[:7], "...", b[-3:])
            continue
        top = 0 if opt.get("keep_all") else header_end(b, opt.get("drop_legend", False))
        if top:
            nxt = next(t for t, *_ in b if t > top)
            top = top + (nxt - top) // 2                  # cut half-way into the gap
        bottom = img.size[1]
        if opt.get("drop_bottom_bands"):
            bottom = b[-opt["drop_bottom_bands"]][0] - 8
        img.crop((0, top, img.size[0], bottom)).save(OUT / f"{name}.png")
        print(f"{key} -> {name}.png  (cut {top}px from top, {img.size[1] - bottom}px from bottom)")


if __name__ == "__main__":
    main()
