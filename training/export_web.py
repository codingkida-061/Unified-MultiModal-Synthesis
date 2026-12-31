"""Export the trained models and demo data for the website.

    python export_web.py <data_dir> <weights_dir> <web_public_dir>

Writes models/*.onnx (checked against PyTorch), demo patients, the brain volume used
for the 3D hero, the explainer image sheets, and results.json for the charts.
"""
import argparse
import gzip
import itertools
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from models import Generator, UNet, drop_tiny_enhancing

SCANS = ["T1", "T2", "T1CE", "FLAIR"]


class SegProbs(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), 1)


def export(net, args, names, path):
    net.eval()      # the exporter puts back whatever mode it finds, for every layer inside
    torch.onnx.export(net, args, str(path), input_names=names, output_names=["out"],
                      dynamic_axes={n: {0: "batch"} for n in names + ["out"]},
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    big = [torch.cat([a, a.flip(0)]) for a in args]         # a different batch size
    got = sess.run(None, {n: a.numpy() for n, a in zip(names, big)})[0]
    diff = float(np.abs(got - net(*big).numpy()).max())
    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, max difference from PyTorch {diff:.1e}")
    assert diff < 1e-3, "ONNX export does not match PyTorch"


def norm(img):
    img = img.astype(np.float32) - img.min()
    return img / (img.max() + 1e-8)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("public", type=Path)
    ap.add_argument("--demo", type=int, default=3)
    a = ap.parse_args()
    for d in ("models", "demo", "img"):
        (a.public / d).mkdir(parents=True, exist_ok=True)

    seg, gen = UNet().eval(), Generator().eval()
    seg.load_state_dict(torch.load(a.weights / "seg_best.pt", map_location="cpu", weights_only=True))
    gen.load_state_dict(torch.load(a.weights / "synth_best.pt", map_location="cpu", weights_only=True))
    x = torch.rand(2, 4, 192, 192)
    export(SegProbs(seg), (x,), ["x"], a.public / "models" / "segment.onnx")
    ac = torch.tensor([[1., 0, 1, 1], [0, 1, 0, 0]])
    export(gen, (x * ac[:, :, None, None], ac), ["x", "ac"], a.public / "models" / "generate.onnx")

    res = json.loads((a.weights / "test_results.json").read_text())
    res["history"] = {t: json.loads((a.weights / f"{t}_history.json").read_text())
                      for t in ("seg", "synth")}

    # Demo patients: the middle of the pack, not the best cases, so the demo is typical.
    order = sorted(res["per_patient"], key=lambda p: -(p["WT"] + p["TC"] + p["ET"]))
    mid = len(order) // 2
    chosen = [order[len(order) // 4], order[mid], order[(3 * len(order)) // 4]][:a.demo]
    split = dict((c, g) for g, c in json.loads((a.data_dir / "split.json").read_text())["test"])
    res["demo"] = []
    for n, p in enumerate(chosen, 1):
        dst = a.public / "demo" / f"patient{n}"
        dst.mkdir(exist_ok=True)
        for k in ("t1", "t2", "t1ce", "flair", "seg"):
            shutil.copyfile(a.data_dir / "raw_test" / p["id"] / f"{k}.nii.gz", dst / f"{k}.nii.gz")
        res["demo"].append({"dir": f"patient{n}", "id": p["id"], "grade": split[p["id"]],
                            "dice": {k: p[k] for k in ("WT", "TC", "ET")}})
    (a.public / "results.json").write_text(json.dumps(res))

    # Hero volume: a real T1 brain with the model's own prediction inside it.
    hero = a.data_dir / "raw_test" / chosen[0]["id"]
    t1 = nib.load(hero / "t1.nii.gz").get_fdata(dtype=np.float32)
    case = np.load(a.data_dir / "cases" / f"{chosen[0]['id']}.npy")
    pred = np.zeros(t1.shape, np.uint8)
    for s in range(0, 96, 8):
        b = torch.from_numpy(case[:4, s:s + 8]).transpose(0, 1).float() / 255
        pred[24:216, 24:216, 29 + s:29 + s + b.shape[0]] = seg(b).argmax(1).numpy().transpose(1, 2, 0)
    drop_tiny_enhancing(pred)
    vol = np.clip(t1 / np.percentile(t1[t1 > 0], 99.5), 0, 1)
    vol = np.stack([(vol * 255).astype(np.uint8), pred * 85], -1)[24:216, 12:228, 0:152]
    (a.public / "demo" / "hero.bin.gz").write_bytes(
        gzip.compress(vol.transpose(2, 1, 0, 3).tobytes(), 9))
    print("hero volume", vol.shape, f"{(a.public / 'demo' / 'hero.bin.gz').stat().st_size / 1e6:.1f} MB")

    # Explainer: one slice, all 15 input combinations, 4 generator outputs and the mask.
    k = int((case[4] > 0).sum((1, 2)).argmax())
    real = torch.from_numpy(case[:4, k]).float()[None] / 255
    combos = [c for r in (4, 3, 2, 1) for c in itertools.combinations(range(4), r)]
    show = lambda im: np.asarray(im).T                      # [x][y] -> upright image
    sheet = np.zeros((192 * 15, 192 * 4), np.uint8)
    masks = np.zeros((192 * 15, 192), np.uint8)
    for r, c in enumerate(combos):
        ac = torch.zeros(1, 4)
        ac[0, list(c)] = 1
        m = ac[:, :, None, None]
        fake = gen(real * m, ac)
        lab = seg(real * m + fake * (1 - m)).argmax(1)[0].numpy()
        for i in range(4):
            sheet[192 * r:192 * r + 192, 192 * i:192 * i + 192] = show((fake[0, i] * 255).byte())
        masks[192 * r:192 * r + 192] = show(lab)
    Image.fromarray(sheet).save(a.public / "img" / "rebuilt.webp", quality=88)
    Image.fromarray(np.hstack([show((real[0, i] * 255).byte()) for i in range(4)])).save(
        a.public / "img" / "real.webp", quality=92)
    colour = np.array([[0, 0, 0, 0], [208, 138, 42, 235], [43, 159, 216, 200], [240, 86, 122, 235]], np.uint8)
    Image.fromarray(colour[masks]).save(a.public / "img" / "masks.png", optimize=True)
    Image.fromarray(colour[show(case[4, k])]).save(a.public / "img" / "truth.png", optimize=True)
    print("explainer slice", k, "of", chosen[0]["id"])


if __name__ == "__main__":
    main()
