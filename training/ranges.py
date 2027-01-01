"""Turn measurements into Dice scores and size ranges with a coverage guarantee.

    python ranges.py <measure.json> <out.json>

Split conformal prediction, done separately for every set of available scans:
  error = log((true ml + 1) / (predicted ml + 1)), over the calibration patients
  range = the prediction moved by the 5th and 95th percentile errors (finite-sample version)
If new patients resemble the calibration patients, the true size is inside at least 90% of
the time, on average over such patients. It is not a promise for any single patient.

Nothing here is chosen on the test patients: the smallest believable enhancing size comes
from validation, the ranges from calibration, and test is only used to report results.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REGIONS = ["WT", "TC", "ET"]
ALPHA = 0.10
FULL = "T1+T2+T1CE+FLAIR"
MIN_ET = [0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]      # ml


def table(rows, name, min_et):
    """Per patient: Dice, predicted ml and true ml, after dropping specks of enhancing tumor."""
    dice = np.array([r["sets"][name]["dice"] for r in rows], float)
    pred = np.array([r["sets"][name]["ml"] for r in rows], float)
    true = np.array([[r["truth"][k] for k in REGIONS] for r in rows], float)
    speck = pred[:, 2] < min_et
    dice[speck, 2] = [1.0 if r["seen_et"] == 0 else 0.0 for r, s in zip(rows, speck) if s]
    pred[speck, 2] = 0
    return dice, pred, true


def error(true, pred):
    return np.log((true + 1) / (pred + 1))


def limits(err):
    """Lower and upper error limits; infinite when there are too few patients for the guarantee."""
    e, n = np.sort(err), len(err)
    lo, hi = math.floor((n + 1) * ALPHA / 2), math.ceil((n + 1) * (1 - ALPHA / 2))
    return (e[lo - 1] if lo >= 1 else -np.inf), (e[hi - 1] if hi <= n else np.inf)


def interval(pred, lim):
    return np.maximum(0, (pred + 1) * np.exp(lim[0]) - 1), (pred + 1) * np.exp(lim[1]) - 1


def study(parts):
    sets = list(parts["test"][0]["sets"])
    # One cut-off for all sets, chosen on validation.
    score = [np.mean([table(parts["val"], s, m)[0][:, 2].mean() for s in sets]) for m in MIN_ET]
    min_et = MIN_ET[int(np.argmax(score))]
    out = {"min_et_ml": min_et, "sets": {}}
    full_lim = None
    for s in sets:
        dice, pred, true = table(parts["test"], s, min_et)
        raw = table(parts["test"], s, 0)[0]
        _, cp, ct = table(parts["cal"], s, min_et)
        lims = [limits(error(ct[:, r], cp[:, r])) for r in range(3)]
        if s == FULL:
            full_lim = lims
        row = {"dice": dict(zip(REGIONS, dice.mean(0).round(4).tolist())),
               "median": dict(zip(REGIONS, np.median(dice, 0).round(4).tolist())),
               "dice_before_cutoff": dict(zip(REGIONS, raw.mean(0).round(4).tolist())), "range": {}}
        for r, k in enumerate(REGIONS):
            def result(lim):
                lo, hi = interval(pred[:, r], lim)
                hit = (true[:, r] >= lo - 1e-9) & (true[:, r] <= hi + 1e-9)
                return {"inside": float(hit.mean()), "width_ml": float(np.median(hi - lo))}
            finite = [None if not np.isfinite(v) else round(float(v), 5) for v in lims[r]]
            clo, chi = interval(cp[:, r], lims[r])
            row["range"][k] = {"lo": finite[0], "hi": finite[1], **result(lims[r]),
                               "with_full_set_limits": result(full_lim[r]),
                               "width_ml_cal": float(np.median(chi - clo))}
        out["sets"][s] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("measure", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    data = json.loads(a.measure.read_text())
    res = {"patients": {p: len(v) for p, v in data["main"].items()}, "target": 1 - ALPHA,
           **{k: study(data[k]) for k in ("main", "blank", "real")}}
    res["rebuilt"] = {s: {c: np.mean([q[c] for q in v], 0).round(4).tolist() for c in v[0]}
                      for s, v in data["rebuilt"]["test"].items()}
    safe = lambda o: (None if isinstance(o, float) and not math.isfinite(o) else
                      {k: safe(v) for k, v in o.items()} if isinstance(o, dict) else
                      [safe(v) for v in o] if isinstance(o, list) else o)
    a.out.write_text(json.dumps(safe(res), indent=1))

    print(f"Dice on {res['patients']['test']} test patients (WT / TC / ET), and how often the 90% range held")
    print(f"{'available scans':20} {'main model':>18} {'trained on blanks':>18} {'real scans only':>18}   own ranges   full-set ranges")
    for s, m in res["main"]["sets"].items():
        cells = [" ".join(f"{100 * res[k]['sets'][s]['dice'][r]:5.1f}" for r in REGIONS) for k in ("main", "blank", "real")]
        own = np.mean([m["range"][r]["inside"] for r in REGIONS])
        naive = np.mean([m["range"][r]["with_full_set_limits"]["inside"] for r in REGIONS])
        print(f"{s:20} {cells[0]:>18} {cells[1]:>18} {cells[2]:>18}   {100 * own:9.0f}%   {100 * naive:9.0f}%")


if __name__ == "__main__":
    main()
