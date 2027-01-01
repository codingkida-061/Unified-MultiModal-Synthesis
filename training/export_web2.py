"""Put version 2 on the website.

    python export_web2.py <weights2_dir> <version 1 test_results.json> <web_public_dir>

Needs the demo patients that export_web.py put in <web_public_dir>/demo; the patients stay
the same, so both versions can be compared. Writes models/*.onnx, results.json, the 3D
brain of the home page and the pictures of the explainer.
"""
import argparse
import gzip
import itertools
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # the processor is fast enough, and ONNX is checked on it

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from evaluate2 import SCANS
from export2 import Probs
from export_web import export
from models import MIN_ENHANCING
from predict2 import models, predict, read
from ranges import FULL, REGIONS, error, table
from train2 import context, fill, flags, segment

COLOUR = np.array([[0, 0, 0, 0], [208, 138, 42, 235], [43, 159, 216, 200], [240, 86, 122, 235]], np.uint8)


def results(weights, old, demo):
    measure = json.loads((weights / "measure.json").read_text())
    ranges = json.loads((weights / "ranges.json").read_text())
    main, blank = ranges["main"], ranges["blank"]
    min_et = main["min_et_ml"]
    assert min_et == MIN_ENHANCING / 1000, "validation chose another limit than models.py and the website use"
    rows = measure["main"]["test"]
    dice = table(rows, FULL, min_et)[0]
    per = [{"id": r["id"], **dict(zip(REGIONS, d.round(4).tolist()))} for r, d in zip(rows, dice)]
    assert {p["id"] for p in per} == {p["id"] for p in old["per_patient"]}
    v1 = {"+".join(c["have"]): c["filled"] for c in old["combos"]}

    # How far off the size usually is, for each set of scans. From the calibration patients,
    # so the advice on which scan to add is not chosen on the test patients.
    def off(part, s):
        _, pred, true = table(measure["main"][part], s, min_et)
        return [round(float(v), 4) for v in np.abs(error(true, pred)).mean(0)]

    sets = list(main["sets"])
    inside = lambda names, regions, full=False: float(np.mean(
        [(main["sets"][s]["range"][k]["with_full_set_limits"] if full else main["sets"][s]["range"][k])["inside"]
         for s in names for k in regions]))
    no_ce = [s for s in sets if "T1CE" not in s.split("+")]
    by_id = {p["id"]: p for p in per}
    return {
        "version": 2, "patients": len(per),
        "all_scans": main["sets"][FULL]["dice"], "all_scans_median": main["sets"][FULL]["median"],
        "v1_all_scans": old["all_scans"], "per_patient": per,
        "combos": [{"have": s.split("+"), "filled": main["sets"][s]["dice"], "blank": blank["sets"][s]["dice"],
                    "v1": v1[s], "ssim": {c: q[0] for c, q in ranges["rebuilt"][s].items()},
                    "tumor_error": {c: q[1] for c, q in ranges["rebuilt"][s].items()}} for s in sets if s != FULL],
        "ranges": {s: {k: [main["sets"][s]["range"][k][e] for e in ("lo", "hi")] for k in REGIONS} for s in sets},
        "size_error": {s: off("cal", s) for s in sets},
        "coverage": {"target": ranges["target"], "calibration_patients": ranges["patients"]["cal"],
                     "all": inside(sets, REGIONS), "all_one_range": inside(sets, REGIONS, True),
                     "et_without_t1ce": inside(no_ce, ["ET"]), "et_without_t1ce_one_range": inside(no_ce, ["ET"], True)},
        "history": {t: json.loads((weights / f"{t}_history.json").read_text()) for t in ("seg", "synth")},
        "demo": [{**d, "dice": {k: by_id[d["id"]][k] for k in REGIONS}} for d in demo],
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("v1_results", type=Path)
    ap.add_argument("public", type=Path)
    a = ap.parse_args()
    demo = json.loads((a.public / "results.json").read_text())["demo"]
    res = results(a.weights, json.loads(a.v1_results.read_text()), demo)
    gen, seg = models(a.weights)

    ac = torch.tensor([[1., 0, 1, 1], [0, 1, 0, 0]])
    x = torch.rand(2, 12, 192, 192) * ac.repeat_interleave(3, 1)[:, :, None, None]
    export(Probs(seg).eval(), (x, ac), ["x", "ac"], a.public / "models" / "segment.onnx")
    export(gen, (x, ac), ["x", "ac"], a.public / "models" / "generate.onnx")
    (a.public / "results.json").write_text(json.dumps(res))

    # Home page: a real T1 brain with the prediction inside it.
    folder = a.public / "demo" / demo[0]["dir"]
    t1 = nib.load(folder / "t1.nii.gz").get_fdata(dtype=np.float32)
    vol = read(folder)
    _, pred = predict(gen, seg, vol, range(4))
    hero = np.clip(t1 / np.percentile(t1[t1 > 0], 99.5), 0, 1)
    hero = np.stack([(hero * 255).astype(np.uint8), pred * 85], -1)[24:216, 12:228, 0:152]
    (a.public / "demo" / "hero.bin.gz").write_bytes(gzip.compress(hero.transpose(2, 1, 0, 3).tobytes(), 9))

    # Explainer: one slice, every set of scans, the four generator outputs and the prediction.
    truth = np.asarray(nib.load(folder / "seg.nii.gz").dataobj)[24:216, 24:216, 29:125]
    k = int((truth > 0).sum((0, 1)).argmax())
    part = vol[k - 2:k + 3]                                 # enough neighbours for the middle slice
    bright = [float(np.percentile(s[s > 0], 99.5)) for s in vol[k].numpy()]
    show = lambda im: np.asarray(im).T                      # [x][y] -> upright image
    grey = lambda im, c: show((im / bright[c]).clamp(0, 1).mul(255).byte())
    sets = [c for r in (4, 3, 2, 1) for c in itertools.combinations(range(4), r)]
    sheet, masks = np.zeros((192 * 15, 192 * 4), np.uint8), np.zeros((192 * 15, 192), np.uint8)
    for r, have in enumerate(sets):
        full = fill(gen, part, have)
        m = flags(have, 1)[0][:, None, None]
        drawn = gen(context(part * m), flags(have, len(part)))[2]
        for c in range(4):
            sheet[192 * r:192 * r + 192, 192 * c:192 * c + 192] = grey(drawn[c], c)
        masks[192 * r:192 * r + 192] = show(segment(seg, full, have).argmax(1)[2].numpy())
    Image.fromarray(sheet).save(a.public / "img" / "rebuilt.webp", quality=88)
    Image.fromarray(np.hstack([grey(vol[k, c], c) for c in range(4)])).save(a.public / "img" / "real.webp", quality=92)
    Image.fromarray(COLOUR[masks]).save(a.public / "img" / "masks.png", optimize=True)
    Image.fromarray(COLOUR[show(np.where(truth[:, :, k] == 4, 3, truth[:, :, k]).astype(np.uint8))]).save(
        a.public / "img" / "truth.png", optimize=True)
    print("explainer slice", k, "of", demo[0]["id"], "| coverage", {n: round(v, 3) for n, v in res["coverage"].items()})


if __name__ == "__main__":
    main()
