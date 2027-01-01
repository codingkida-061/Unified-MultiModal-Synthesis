"""Prepare BraTS 2019 for version 2, from a copy of the dataset on disk.

    python prepare2.py <data_dir> <dataset_folder> [--train 225 --cal 50 --val 20 --test 40]

Validation and test patients are the same as in version 1, so both versions can be
compared. The calibration group (used only to measure how wrong predictions can be) is
made of the patients version 1 never used, plus some of its training patients.

What changed: each scan is divided by the brightness of normal brain in that scan, instead
of stretching every slice to its own maximum, so brightness means the same in every slice.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from prepare_data import CROP, MODS, SLICES, list_local, make_split, nifti_array, read_local

# Brightness that maps to 1, in multiples of the brain's median. Measured on 20 patients:
# the brightest enhancing tumor reached 1.8 (T1), 3.2 (T2), 3.6 (T1CE) and 4.1 (FLAIR).
TOP = {"t1": 2.0, "t2": 4.0, "t1ce": 4.0, "flair": 4.0}
LOW_SHARE = 0.23


def scale(vol, name):
    """Central window of a scan -> 0..1, with background at 0."""
    vol = np.maximum(vol.astype(np.float32), 0)
    brain = vol[vol > 0]
    mid = float(np.median(brain)) if brain.size else 1.0
    return np.clip(vol / (mid * TOP[name]), 0, 1)


def window(vol):
    a, b, c = ((n - m) // 2 for n, m in zip(vol.shape, (CROP, CROP, SLICES)))
    return vol[a:a + CROP, b:b + CROP, c:c + SLICES]


def split_v2(cases, train, cal, val, test):
    """Version 1's split, then a calibration group from unused and training patients."""
    v1_train = min(train + cal, len(cases) - val - test)
    split = make_split(cases, {"test": test, "val": val, "train": 0})
    used = {c for part in split.values() for _, c in part}
    if (test, val) == (40, 20):                   # the real run: rebuild version 1's training group
        split = make_split(cases, {"test": test, "val": val, "train": 250})
        used = {c for part in split.values() for _, c in part}
    spare = [[g, c] for g, c in sorted(cases) if c not in used]
    pool = split["train"]
    low = round(cal * LOW_SHARE)
    want = {"LGG": low, "HGG": cal - low}
    picked = []
    for g, n in want.items():
        own = [p for p in spare if p[0] == g] + [p for p in reversed(pool) if p[0] == g]
        picked += own[:n]
    ids = {c for _, c in picked}
    split["cal"] = picked
    split["train"] = [p for p in pool + spare if p[1] not in ids][:v1_train - cal]
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("--train", type=int, default=225)
    ap.add_argument("--cal", type=int, default=50)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--same-test-as", type=Path, help="version 1's test_results ids, to be sure they match")
    a = ap.parse_args()
    (a.data_dir / "cases").mkdir(parents=True, exist_ok=True)

    cases = list_local(a.source)
    split = split_v2(cases, a.train, a.cal, a.val, a.test)
    ids = [c for part in split.values() for _, c in part]
    assert len(ids) == len(set(ids)), "a patient is in two groups"
    if a.same_test_as:
        old = json.loads(a.same_test_as.read_text())
        assert [c for _, c in split["test"]] == old, "test patients differ from version 1"
        print("test patients are the same 40 as in version 1")
    (a.data_dir / "split.json").write_text(json.dumps(split, indent=1))
    for k, v in split.items():
        print(f"{k:5} {len(v):4} patients, {sum(g == 'LGG' for g, _ in v)} low-grade")

    def one(grade, cid):
        dest = a.data_dir / "cases" / f"{cid}.npy"
        if dest.exists():
            return
        bufs = {k: read_local(p) for k, p in cases[(grade, cid)].items()}
        seg = nifti_array(bufs["seg"])
        out = np.zeros((5, SLICES, CROP, CROP), np.uint8)
        for c, m in enumerate(MODS):
            out[c] = np.round(scale(window(nifti_array(bufs[m])), m) * 255).transpose(2, 0, 1)
        lab = window(seg).transpose(2, 0, 1)
        out[4] = np.where(lab == 4, 3, lab)
        # True sizes over the whole scan, including slices the models never see. 1 voxel = 1 mm3.
        n = {i: int((seg == i).sum()) for i in (1, 2, 4)}
        (a.data_dir / "cases" / f"{cid}.json").write_text(json.dumps(
            {"WT": sum(n.values()) / 1000, "TC": (n[1] + n[4]) / 1000, "ET": n[4] / 1000}))
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            np.save(f, out)
        tmp.replace(dest)

    todo = [(g, c) for v in split.values() for g, c in v]
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(one, *t) for t in todo]
        for n, f in enumerate(as_completed(jobs), 1):
            f.result()                             # a broken patient stops the run here
            if n % 25 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} patients ready", flush=True)


if __name__ == "__main__":
    main()
