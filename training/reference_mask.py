"""Predict one demo patient in Python, for checking the website against.

    python reference_mask.py <patient_dir> <weights_dir> <out.bin> [--missing T1CE,T2]

Writes the 240 x 240 x 155 label volume as raw bytes (x fastest, enhancing = 3).
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from models import Generator, UNet, drop_tiny_enhancing

SCANS = ["T1", "T2", "T1CE", "FLAIR"]

ap = argparse.ArgumentParser()
ap.add_argument("patient", type=Path)
ap.add_argument("weights", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--missing", default="")
a = ap.parse_args()
gone = [SCANS.index(s) for s in a.missing.split(",") if s]

seg, gen = UNet().eval(), Generator().eval()
seg.load_state_dict(torch.load(a.weights / "seg_best.pt", map_location="cpu", weights_only=True))
gen.load_state_dict(torch.load(a.weights / "synth_best.pt", map_location="cpu", weights_only=True))
vols = [nib.load(a.patient / f"{s.lower()}.nii.gz").get_fdata(dtype=np.float32)[24:216, 24:216, 29:125] for s in SCANS]
x = np.stack(vols).transpose(3, 0, 1, 2)
lo = x.min((2, 3), keepdims=True)
x = (x - lo) / ((x - lo).max((2, 3), keepdims=True) + 1e-8)
x = torch.from_numpy(x.astype(np.float32))
ac = torch.ones(len(x), 4)
ac[:, gone] = 0
m = ac[:, :, None, None]
lab = np.zeros((240, 240, 155), np.uint8)
with torch.no_grad():
    for s in range(0, 96, 8):
        b, mb = x[s:s + 8], m[s:s + 8]
        if gone:
            b = b * mb + gen(b * mb, ac[s:s + 8]) * (1 - mb)
        lab[24:216, 24:216, 29 + s:29 + s + len(b)] = seg(b).argmax(1).numpy().transpose(1, 2, 0)
drop_tiny_enhancing(lab)
a.out.write_bytes(lab.tobytes(order="F"))
print(a.out.name, "voxels per label:", np.bincount(lab.ravel(), minlength=4).tolist())
