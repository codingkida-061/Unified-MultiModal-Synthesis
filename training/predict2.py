"""Run version 2 on one patient folder of .nii.gz files, as the website does.

    python predict2.py <patient_dir> <weights_dir> <out.bin> [--missing T1CE,T2]

Writes the 240 x 240 x 155 label volume as raw bytes (x fastest, enhancing = 3), for
checking the website against.
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from models import drop_tiny_enhancing
from models2 import Generator2, UNet2
from prepare2 import scale, window
from train2 import DEV, fill, load, segment

SCANS = ["T1", "T2", "T1CE", "FLAIR"]


def models(weights):
    return load(Generator2(), weights / "synth_best.pt"), load(UNet2(), weights / "seg_best.pt")


def read(folder):
    """(96, 4, 192, 192) in 0..1, rounded to bytes like the training data."""
    out = [np.round(scale(window(nib.load(folder / f"{s.lower()}.nii.gz").get_fdata(dtype=np.float32)), s.lower()) * 255)
           for s in SCANS]
    return torch.from_numpy(np.stack(out).transpose(3, 0, 1, 2).astype(np.float32) / 255).to(DEV)


@torch.no_grad()
def predict(gen, seg, vol, have):
    """All four scans with the missing ones rebuilt, and the labels of the whole 240 x 240 x 155 scan."""
    full = fill(gen, vol, have, batch=8)
    lab = np.zeros((240, 240, 155), np.uint8)
    lab[24:216, 24:216, 29:125] = segment(seg, full, have, batch=8).argmax(1).cpu().numpy().transpose(1, 2, 0)
    return full, drop_tiny_enhancing(lab)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("patient", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--missing", default="")
    a = ap.parse_args()
    gone = [SCANS.index(s) for s in a.missing.split(",") if s]
    _, labels = predict(*models(a.weights), read(a.patient), [i for i in range(4) if i not in gone])
    a.out.write_bytes(labels.tobytes(order="F"))
    print(a.out.name, "voxels per label:", np.bincount(labels.ravel(), minlength=4).tolist())
