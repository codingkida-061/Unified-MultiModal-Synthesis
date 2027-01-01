"""Score both trained models on the test patients, which training never touched.

    python evaluate.py <data_dir> <weights_dir> <out.json> [--stride 2]

For all 15 combinations of available scans it reports whole-patient Dice
  filled : missing scans rebuilt by the generator, then segmented (what the site does)
  blank  : missing scans left empty, then segmented (what you get without the generator)
plus PSNR / SSIM of every rebuilt scan. The all-scans row always uses every slice.

Scores include the cleanup in models.drop_tiny_enhancing. It turns enhancing tumor into
core, so it can only change the ET score.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import MIN_ENHANCING, Generator, UNet
from train import DEV, Slices, ssim_map

SCANS = ["T1", "T2", "T1CE", "FLAIR"]
REGIONS = {"WT": lambda z: z > 0, "TC": lambda z: (z == 1) | (z == 3), "ET": lambda z: z == 3}


class Overlap:
    """Dice of one patient, added up batch by batch. step: 2 if only every second slice is seen."""

    def __init__(self, step=1):
        self.step = step
        self.i, self.p, self.t = (torch.zeros(3, device=DEV) for _ in range(3))

    def add(self, p, t):
        for r, f in enumerate(REGIONS.values()):
            a, b = f(p), f(t)
            self.i[r] += (a & b).sum()
            self.p[r] += a.sum()
            self.t[r] += b.sum()

    def dice(self):
        i, p, t = self.i.tolist(), self.p.tolist(), self.t.tolist()
        if p[2] * self.step < MIN_ENHANCING:           # same as drop_tiny_enhancing
            i[2] = p[2] = 0
        return [1.0 if a + b == 0 else 2 * c / (a + b) for c, a, b in zip(i, p, t)]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, help="only the first few patients, for a quick test")
    a = ap.parse_args()

    seg, gen = UNet().to(DEV).eval(), Generator().to(DEV).eval()
    seg.load_state_dict(torch.load(a.weights / "seg_best.pt", map_location=DEV, weights_only=True))
    gen.load_state_dict(torch.load(a.weights / "synth_best.pt", map_location=DEV, weights_only=True))
    test = Slices(a.data_dir, "test")
    test.ids, test.vols = test.ids[:a.limit], test.vols[:a.limit]
    combos = [c for r in (3, 2, 1) for c in itertools.combinations(range(4), r)]

    full = []
    rows = {c: {"filled": [], "blank": [], "psnr": {}, "ssim": {}} for c in combos}
    t0 = time.time()
    for n, (cid, vol) in enumerate(zip(test.ids, test.vols), 1):
        whole = Overlap()
        part = {(c, k): Overlap(a.stride) for c in combos for k in ("filled", "blank")}
        q = {c: ([], []) for c in combos}
        for step, use in ((1, "full"), (a.stride, "combos")):
            idx = np.arange(0, vol.shape[1], step)
            for s in range(0, len(idx), a.batch):
                x = torch.from_numpy(np.array(vol[:, idx[s:s + a.batch]])).to(DEV).transpose(0, 1)
                y, x = x[:, 4], x[:, :4].float() / 255
                if use == "full":
                    whole.add(seg(x).argmax(1), y)
                    continue
                for c in combos:
                    ac = torch.zeros(len(x), 4, device=DEV)
                    ac[:, list(c)] = 1
                    m = ac[:, :, None, None]
                    fake = gen(x * m, ac)
                    part[c, "filled"].add(seg(x * m + fake * (1 - m)).argmax(1), y)
                    part[c, "blank"].add(seg(x * m).argmax(1), y)
                    gone = [i for i in range(4) if i not in c]
                    mse = ((fake[:, gone] - x[:, gone]) ** 2).mean((2, 3))
                    b, g = mse.shape
                    sm = ssim_map(fake[:, gone].reshape(b * g, 1, *x.shape[2:]),
                                  x[:, gone].reshape(b * g, 1, *x.shape[2:])).mean((1, 2, 3))
                    q[c][0].append(-10 * torch.log10(mse + 1e-8))
                    q[c][1].append(sm.view(b, g))
        full.append(whole.dice())
        for c in combos:
            for k in ("filled", "blank"):
                rows[c][k].append(part[c, k].dice())
            for j, name in enumerate(("psnr", "ssim")):
                per = torch.cat(q[c][j]).mean(0).tolist()
                for i, v in zip([i for i in range(4) if i not in c], per):
                    rows[c][name].setdefault(SCANS[i], []).append(v)
        print(f"{n}/{len(test.ids)} {cid}  WT/TC/ET " +
              " ".join(f"{d:.3f}" for d in full[-1]) + f"  {time.time() - t0:.0f}s", flush=True)

    def mean3(v):
        return dict(zip(REGIONS, np.mean(v, 0).round(4).tolist()))

    out = {
        "patients": len(test.ids), "slices": int(test.vols[0].shape[1]), "combo_stride": a.stride,
        "all_scans": mean3(full), "all_scans_median": dict(zip(REGIONS, np.median(full, 0).round(4).tolist())),
        "per_patient": [{"id": c, **dict(zip(REGIONS, np.round(d, 4).tolist()))}
                        for c, d in zip(test.ids, full)],
        "combos": [{"have": [SCANS[i] for i in c], "filled": mean3(rows[c]["filled"]),
                    "blank": mean3(rows[c]["blank"]),
                    "psnr": {k: round(float(np.mean(v)), 2) for k, v in rows[c]["psnr"].items()},
                    "ssim": {k: round(float(np.mean(v)), 4) for k, v in rows[c]["ssim"].items()}}
                   for c in combos],
    }
    a.out.write_text(json.dumps(out, indent=1))
    print("all scans:", out["all_scans"])


if __name__ == "__main__":
    main()
