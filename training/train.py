"""Train the tumor U-Net or the missing-scan generator on prepared slices.

    python train.py seg   <data_dir> <out_dir> [--epochs 24 --samples 2400 --batch 8]
    python train.py synth <data_dir> <out_dir>
    python train.py seg   <data_dir> <out_dir> --bench     # speed test, trains nothing

Writes <task>_last.pt every epoch (resumes from it), <task>_best.pt by validation
score, and <task>_history.json. Validation patients are never trained on, and the
test patients are not read by this script at all.

Differences from the notebook, made so training fits a small GPU:
  - cosine learning rate from 1e-3 instead of a fixed 1e-4, with left-right flips
  - perceptual (VGG) loss on one random missing scan per step instead of on all four
  - SSIM loss is differentiable; the notebook's version was detached, so it had no effect
"""
import argparse
import json
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import Generator, UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
class Slices:
    def __init__(self, data_dir, part):
        split = json.loads((Path(data_dir) / "split.json").read_text())[part]
        self.ids = [c for _, c in split]
        self.vols = [np.load(Path(data_dir) / "cases" / f"{c}.npy", mmap_mode="r")
                     for c in self.ids]
        cache = Path(data_dir) / f"index_{part}.json"
        if cache.exists():
            idx = json.loads(cache.read_text())
        else:
            idx = {"tumor": [], "brain": []}
            for v, vol in enumerate(self.vols):
                area = (np.asarray(vol[4]) > 0).sum((1, 2))
                for s, a in enumerate(area):
                    idx["tumor" if a > 0 else "brain"].append([v, s])
            cache.write_text(json.dumps(idx))
        self.tumor, self.brain = idx["tumor"], idx["brain"]

    def get(self, v, s, flip=False):
        x = np.array(self.vols[v][:, s])
        return x[:, ::-1].copy() if flip else x      # axis 0 of a slice is left-right


def batches(data, n, batch, tumor_share, seed):
    """Random training batches, read ahead on a background thread."""
    rng, q, stop = random.Random(seed), queue.Queue(6), threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                return q.put(item, timeout=0.5)
            except queue.Full:
                pass

    def fill():
        for _ in range(n // batch):
            xs = []
            for _ in range(batch):
                pool = data.tumor if rng.random() < tumor_share else data.brain
                v, s = rng.choice(pool)
                xs.append(data.get(v, s, rng.random() < 0.5))
            put(torch.from_numpy(np.stack(xs)))
            if stop.is_set():
                return
        put(None)

    reader = threading.Thread(target=fill, daemon=True)
    reader.start()
    try:
        while (x := q.get()) is not None:
            x = x.to(DEV)
            yield x[:, :4].float() / 255, x[:, 4].long()
    finally:                                       # also runs when the time limit ends an epoch
        stop.set()
        reader.join()


def random_availability(b):
    """1 to 3 of the 4 scans missing, chosen separately for every slice."""
    ac = torch.ones(b, 4, device=DEV)
    for r in range(b):
        ac[r, random.sample(range(4), random.randint(1, 3))] = 0
    return ac


# ---------------------------------------------------------------- losses
def dice_loss(logits, target):
    p = torch.softmax(logits, 1)
    t = F.one_hot(target, 4).permute(0, 3, 1, 2).float()
    inter = (p * t).sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)).mean()


_g = torch.exp(-((torch.arange(11.) - 5) ** 2) / (2 * 1.5 ** 2))
_WIN = (_g[:, None] * _g[None] / _g.sum() ** 2)[None, None]


def ssim_map(a, b):
    """SSIM for (N, 1, H, W) images scaled 0..1."""
    with torch.autocast(a.device.type, enabled=False):      # too delicate for half precision
        return _ssim_map(a.float(), b.float())


def _ssim_map(a, b):
    w = _WIN.to(a)
    ma, mb = F.conv2d(a, w), F.conv2d(b, w)
    va = F.conv2d(a * a, w) - ma ** 2
    vb = F.conv2d(b * b, w) - mb ** 2
    cov = F.conv2d(a * b, w) - ma * mb
    return ((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / (
        (ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))


class VGGFeatures(torch.nn.Module):
    """First 16 layers of VGG16 (up to relu3_3), loaded without torchvision."""

    def __init__(self, path):
        super().__init__()
        layers, c = [], 3
        for v in [64, 64, "M", 128, 128, "M", 256, 256, 256]:
            if v == "M":
                layers.append(torch.nn.MaxPool2d(2))
            else:
                layers += [torch.nn.Conv2d(c, v, 3, padding=1), torch.nn.ReLU(inplace=True)]
                c = v
        self.features = torch.nn.Sequential(*layers)
        state = torch.load(path, map_location="cpu", weights_only=True)
        own = {k: v for k, v in state.items() if k in self.state_dict()}
        self.load_state_dict(own)
        self.requires_grad_(False)

    def forward(self, x):
        return self.features(x.repeat(1, 3, 1, 1))


def synth_loss(net, vgg, x, ac):
    m = ac[:, :, None, None]
    fake = net(x * m, ac)
    err = (fake - x).abs().mean((2, 3))
    miss = 1 - ac
    b = len(x)
    l_syn, l_rec = (err * miss).sum() / b, (err * ac).sum() / b
    n = x.shape[0] * 4
    l_ssim = (1 - ssim_map(fake.reshape(n, 1, *x.shape[2:]),
                           x.reshape(n, 1, *x.shape[2:])).mean((1, 2, 3))).sum() / b
    loss = 50 * l_syn + 20 * l_rec + 10 * l_ssim
    if vgg is not None:
        pick = torch.multinomial(miss, 1)[:, 0]
        r = torch.arange(b, device=x.device)
        with torch.no_grad():
            want = vgg(x[r, pick][:, None])
        loss = loss + 20 * F.l1_loss(vgg(fake[r, pick][:, None]), want)
    return loss


# ---------------------------------------------------------------- validation
@torch.no_grad()
def validate_seg(net, data, batch=16):
    """Whole-patient 3D Dice, averaged over patients."""
    out = {k: [] for k in ("WT", "TC", "ET")}
    for vol in data.vols:
        inter, total = np.zeros(3), np.zeros(3)
        for s in range(0, vol.shape[1], batch):
            x = torch.from_numpy(np.array(vol[:, s:s + batch])).to(DEV)
            p = net(x[:4].transpose(0, 1).float() / 255).argmax(1)
            t = x[4]
            for r, f in enumerate((lambda z: z > 0, lambda z: (z == 1) | (z == 3),
                                   lambda z: z == 3)):
                a, c = f(p), f(t)
                inter[r] += (a & c).sum().item()
                total[r] += a.sum().item() + c.sum().item()
        for r, k in enumerate(out):
            out[k].append(1.0 if total[r] == 0 else 2 * inter[r] / total[r])
    res = {k: float(np.mean(v)) for k, v in out.items()}
    return res, float(np.mean(list(res.values())))


@torch.no_grad()
def validate_synth(net, data):
    """Each scan rebuilt from the other three, on 12 spread-out slices per patient."""
    psnr, ssim = [[] for _ in range(4)], [[] for _ in range(4)]
    for vol in data.vols:
        pick = np.linspace(8, vol.shape[1] - 9, 12).astype(int)
        x = torch.from_numpy(np.array(vol[:4, pick])).to(DEV).transpose(0, 1).float() / 255
        for m in range(4):
            ac = torch.ones(len(x), 4, device=DEV)
            ac[:, m] = 0
            f = net(x * ac[:, :, None, None], ac)[:, m:m + 1]
            t = x[:, m:m + 1]
            psnr[m] += (-10 * torch.log10(((f - t) ** 2).mean((1, 2, 3)) + 1e-8)).tolist()
            ssim[m] += ssim_map(f, t).mean((1, 2, 3)).tolist()
    names = ["T1", "T2", "T1CE", "FLAIR"]
    res = {"PSNR": float(np.mean(psnr)), "SSIM": float(np.mean(ssim)),
           "PSNR_by_scan": {n: float(np.mean(p)) for n, p in zip(names, psnr)}}
    return res, res["PSNR"] / 40 + res["SSIM"]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["seg", "synth"])
    ap.add_argument("data_dir")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--minutes", type=float, help="train for this long instead of a set number of epochs")
    ap.add_argument("--samples", type=int, default=2400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vgg", help="path to vgg16-397923af.pth (synth only)")
    ap.add_argument("--full-precision", action="store_true", help="turn off half precision")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = True

    net = (UNet() if a.task == "seg" else Generator()).to(DEV)
    vgg = VGGFeatures(a.vgg).to(DEV).eval() if a.vgg and a.task == "synth" else None

    half = DEV == "cuda" and not a.full_precision
    scaler = torch.amp.GradScaler(DEV, enabled=half)

    def loss_fn(x, y):
        with torch.autocast(DEV, torch.float16, enabled=half):
            if a.task == "seg":
                p = net(x).float()
                return F.cross_entropy(p, y) + dice_loss(p, y)
            return synth_loss(net, vgg, x, random_availability(len(x)))

    def step(x, y):
        """One update. Returns the loss, and whether the scaler accepted the step."""
        loss = loss_fn(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        return loss.item(), scaler.get_scale() >= before

    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    if a.bench:                                    # random tensors: no data needed
        x = torch.rand(a.batch, 4, 192, 192, device=DEV)
        y = torch.randint(0, 4, (a.batch, 192, 192), device=DEV)
        t0, n = time.time(), 0
        while n < 3 or time.time() - t0 < 12:      # 3 warm-up steps, then about 12 s
            if n == 3:
                torch.cuda.synchronize()
                t0 = time.time()
            step(x, y)
            n += 1
        dt = (time.time() - t0) / (n - 3)
        print(f"{a.task} batch {a.batch}: {dt * 1000:.0f} ms/step, {a.batch / dt:.1f} slices/s, "
              f"peak {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
        return

    train, val = Slices(a.data_dir, "train"), Slices(a.data_dir, "val")
    steps = a.epochs * (a.samples // a.batch)
    done, spent = 0, 0.0                           # updates made, training seconds used

    def set_lr(progress):
        """Short warm-up, then a cosine down to zero as progress goes 0 -> 1."""
        lr = a.lr * min(1.0, (done + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        for g in opt.param_groups:
            g["lr"] = lr

    last, history, start, best = a.out_dir / f"{a.task}_last.pt", [], 0, -1.0
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=True)
        net.load_state_dict(ck["net"])
        scaler.load_state_dict(ck["scaler"])
        opt.load_state_dict(ck["opt"])
        done, spent = ck["done"], ck["spent"]
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"resuming after epoch {start}", flush=True)

    ep = start - 1
    while (spent < a.minutes * 60) if a.minutes else (ep + 1 < a.epochs):
        ep += 1
        t0, tot, n, skipped = time.time(), 0.0, 0, 0
        net.train()
        loader = batches(train, a.samples, a.batch, 0.75 if a.task == "seg" else 0.6, ep)
        for x, y in loader:
            used = spent + time.time() - t0
            if a.minutes and used >= a.minutes * 60 and n:
                break
            set_lr(used / (a.minutes * 60) if a.minutes else done / steps)
            loss, ok = step(x, y)
            ok = ok and math.isfinite(loss)            # the scaler never applies a bad step
            skipped += not ok
            tot, n, done = tot + (loss if ok else 0.0), n + 1, done + 1
        spent += time.time() - t0
        loader.close()
        if skipped > max(5, n // 10):
            raise SystemExit(f"{skipped} of {n} steps in epoch {ep + 1} were unstable; stopping")
        t1 = time.time()
        net.eval()
        res, score = (validate_seg if a.task == "seg" else validate_synth)(net, val)
        history.append({"epoch": ep + 1, "loss": tot / max(1, n - skipped), **res})
        (a.out_dir / f"{a.task}_history.json").write_text(json.dumps(history, indent=1))
        if score > best:
            best = score
            torch.save(net.state_dict(), a.out_dir / f"{a.task}_best.pt")
        tmp = last.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "done": done, "spent": spent,
                    "scaler": scaler.state_dict(),
                    "epoch": ep + 1, "best": best, "history": history}, tmp)
        tmp.replace(last)
        shown = "  ".join(f"{k} {v:.4f}" for k, v in res.items() if isinstance(v, float))
        goal = f"{spent / 60:.0f} of {a.minutes:g} min" if a.minutes else f"of {a.epochs}"
        print(f"epoch {ep + 1} ({goal})  loss {tot / max(1, n - skipped):.4f}  {shown}  "
              f"train {t1 - t0:.0f}s val {time.time() - t1:.0f}s"
              + (f"  ({skipped} unstable steps skipped)" if skipped else ""), flush=True)


if __name__ == "__main__":
    main()
