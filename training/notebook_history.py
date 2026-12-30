"""Pull the training curves printed in brats-utils.ipynb into JSON for the website.

    python notebook_history.py ../brats-utils.ipynb ../web/src/data/notebook-runs.json
"""
import json
import re
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))


def text(cell):
    return "".join("".join(o.get("text", [])) for o in nb["cells"][cell]["outputs"])


def grab(cell, pattern):
    return [[float(v) for v in m] for m in re.findall(pattern, text(cell))]


psnr = r"PSNR ([\d.]+) \| SSIM ([\d.]+)"
runs = {
    "gan": grab(2, psnr),
    "vgg": grab(4, psnr),
    "binary": [float(v) for v in re.findall(r"Dice: ([\d.]+)", text(6))],
    "random3d": [float(v) for v in re.findall(r"Loss: ([\d.]+)", text(7))],
    "focused3d": [float(v) for v in re.findall(r"Loss: ([\d.]+)", text(9))],
    "final": {k: float(v) for k, v in re.findall(r"(WT|TC|ET): ([\d.]+)", text(12))},
}
json.dump(runs, open(sys.argv[2], "w"))
print({k: (len(v) if isinstance(v, list) else v) for k, v in runs.items()})
