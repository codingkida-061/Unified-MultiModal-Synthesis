"""Measure the version 2 models on the validation, calibration and test patients.

    python evaluate2.py <data_dir> <weights_dir> <out.json>

Three tumor models are measured with all 15 sets of available scans:
  main   trained on rebuilt scans, given rebuilt scans
  blank  trained on missing scans, given nothing in their place
  real   trained on complete sets only, given rebuilt scans
Only raw measurements are saved here. ranges.py turns them into scores and size ranges.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models2 import Generator2, UNet2
from train import ssim_map
from train2 import COMBOS, DEV, Patients, dice3, fill, flags, half, load, segment

SCANS = ["T1", "T2", "T1CE", "FLAIR"]
LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
SETS = [(0, 1, 2, 3)] + COMBOS


def name_of(have):
    return "+".join(SCANS[i] for i in have)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, help="only the first few patients, for a rehearsal")
    a = ap.parse_args()
    gen = load(Generator2(), a.weights / "synth_best.pt")
    nets = {k: load(UNet2(), a.weights / f"{f}_best.pt")
            for k, f in (("main", "seg"), ("blank", "seg_blank"), ("real", "seg_real"))}
    out, t0 = {k: {} for k in nets} | {"rebuilt": {}}, time.time()

    for part in ("val", "cal", "test"):
        pats = Patients(a.data_dir, part, a.limit)
        rows = {k: [] for k in nets}
        quality = {name_of(s): [] for s in COMBOS}
        for i, cid in enumerate(pats.ids):
            vol, lab = pats.scans(i), pats.labels(i)
            truth = json.loads((a.data_dir / "cases" / f"{cid}.json").read_text())
            seen_et = (lab == 3).sum().item() / 1000
            got = {k: {} for k in nets}
            with half():
                for s in SETS:
                    full = fill(gen, vol, s)
                    if len(s) < 4:
                        q = {}
                        for c in set(range(4)) - set(s):
                            f, t = full[:, c], vol[:, c]
                            q[SCANS[c]] = [ssim_map(f[::2, None], t[::2, None]).mean().item(),
                                           (f - t)[lab > 0].abs().mean().item(),
                                           (f - t)[(lab == 0) & (t > 0)].abs().mean().item()]
                        quality[name_of(s)].append(q)
                    for k, net in nets.items():
                        x = vol * flags(s, 1)[0][:, None, None] if k == "blank" else full
                        p = segment(net, x, s)
                        hard = p.argmax(1)
                        prob = {"WT": 1 - p[:, 0], "TC": p[:, 1] + p[:, 3], "ET": p[:, 3]}
                        got[k][name_of(s)] = {
                            "dice": [round(d, 5) for d in dice3(hard, lab)],
                            "ml": [(hard > 0).sum().item() / 1000,
                                   ((hard == 1) | (hard == 3)).sum().item() / 1000,
                                   (hard == 3).sum().item() / 1000],
                            "ml_at": {r: [(v > c).sum().item() / 1000 for c in LEVELS] for r, v in prob.items()}}
            for k in nets:
                rows[k].append({"id": cid, "truth": truth, "seen_et": seen_et, "sets": got[k]})
            if (i + 1) % 5 == 0 or i + 1 == len(pats.ids):
                print(f"{part} {i + 1}/{len(pats.ids)}  {time.time() - t0:.0f}s", flush=True)
        for k in nets:
            out[k][part] = rows[k]
        out["rebuilt"][part] = quality
        del pats
    assert np.isfinite([r["sets"][s]["ml"] for k in nets for p in out[k].values() for r in p for s in r["sets"]]).all()
    a.out.write_text(json.dumps(out))
    print("saved", a.out.name, f"{a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
