"""Train version 2.

    python train2.py synth <data_dir> <out_dir> --minutes 150 --vgg vgg16-397923af.pth
    python train2.py seg   <data_dir> <out_dir> --minutes 150 --missing rebuild
    python train2.py seg   <data_dir> <out_dir> --minutes 150 --missing blank --name seg_blank
    python train2.py seg   <data_dir> <out_dir> --minutes 150 --missing none  --name seg_real

--missing says what the tumor model sees in training when scans are missing:
  rebuild  the finished generator's versions of them (the main model; needs synth_best.pt)
  blank    nothing, only the flag that they are missing (the fair baseline)
  none     scans are never missing (how version 1 was trained)

Writes <name>_best.pt, <name>_history.json and <name>_last.pt after every epoch, and
continues from <name>_last.pt when started again.
"""
import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models2 import Generator2, UNet2, context
from train import VGGFeatures, dice_loss, ssim_map

DEV = "cuda" if torch.cuda.is_available() else "cpu"
COMBOS = [c for r in (3, 2, 1) for c in itertools.combinations(range(4), r)]      # 14 ways to miss scans
REGIONS = {"WT": lambda z: z > 0, "TC": lambda z: (z == 1) | (z == 3), "ET": lambda z: z == 3}


def half():
    return torch.autocast(DEV, torch.float16, enabled=DEV == "cuda")


def flags(have, n):
    ac = torch.zeros(n, 4, device=DEV)
    ac[:, list(have)] = 1
    return ac


# ---------------------------------------------------------------- data
class Patients:
    """All patients of a group, kept on the GPU as bytes: (P, 5, 96, 192, 192)."""

    def __init__(self, data_dir, part, limit=None):
        d = Path(data_dir)
        self.ids = [c for _, c in json.loads((d / "split.json").read_text())[part]][:limit]
        first = np.load(d / "cases" / f"{self.ids[0]}.npy", mmap_mode="r")
        self.data = torch.empty((len(self.ids), *first.shape), dtype=torch.uint8, device=DEV)
        for i, c in enumerate(self.ids):
            self.data[i] = torch.from_numpy(np.load(d / "cases" / f"{c}.npy"))

    def index(self):
        """Lists of (patient, slice) with and without tumor."""
        area = torch.stack([(v[4] > 0).flatten(1).sum(1) for v in self.data])
        return (area > 0).nonzero(), (area == 0).nonzero()

    def scans(self, i):
        return self.data[i, :4].transpose(0, 1).float() / 255          # 96, 4, H, W

    def labels(self, i):
        return self.data[i, 4]


class Sampler:
    def __init__(self, pats, tumor_share):
        self.d, self.share = pats.data, tumor_share
        self.tumor, self.brain = pats.index()
        if not len(self.brain):
            self.share = 1.0

    def batch(self, n):
        """n random slices, each with `pad` slices on both sides: scans (n, 4, 5, H, W), labels."""
        k = int(sum(random.random() < self.share for _ in range(n)))
        pick = torch.cat([self.tumor[torch.randint(len(self.tumor), (k,), device=DEV)],
                          self.brain[torch.randint(max(1, len(self.brain)), (n - k,), device=DEV)]])
        p, s = pick[:, 0, None], pick[:, 1, None]
        near = (s + torch.arange(-2, 3, device=DEV)).clamp(0, self.d.shape[2] - 1)
        x = self.d[p, :, near][:, :, :4].transpose(1, 2).float() / 255
        return x, self.d[pick[:, 0], 4, pick[:, 1]]


def turn(x, y):
    """The same random flip, rotation (up to 15 degrees) and zoom (10%) for a slice's scans and labels."""
    n = len(x)
    ang = (torch.rand(n, device=DEV) * 2 - 1) * math.pi / 12
    zoom = 1 + (torch.rand(n, device=DEV) * 2 - 1) * 0.1
    keep = torch.rand(n, device=DEV) < 0.5                    # half of them only get the flip
    ang, zoom = ang.masked_fill(keep, 0), zoom.masked_fill(keep, 1)
    flip = torch.where(torch.rand(n, device=DEV) < 0.5, -1.0, 1.0)
    cos, sin, zero = ang.cos() * zoom, ang.sin() * zoom, torch.zeros(n, device=DEV)
    # In a stored slice the first image axis (grid y) is left-right.
    theta = torch.stack([torch.stack([cos, -sin * flip, zero], 1),
                         torch.stack([sin, cos * flip, zero], 1)], 1)
    grid = F.affine_grid(theta, (n, 1, *x.shape[-2:]), align_corners=False)
    x = F.grid_sample(x.flatten(1, 2), grid, align_corners=False).view_as(x)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    return x, y


def random_missing(n, full_share):
    have = [range(4) if random.random() < full_share else random.choice(COMBOS) for _ in range(n)]
    return torch.tensor([[float(c in h) for c in range(4)] for h in have], device=DEV)


@torch.no_grad()
def rebuild(gen, five, ac):
    """Fill the missing scans of (n, 4, 5, H, W) and return the middle three slices (n, 12, H, W)."""
    out = five[:, :, 1:4].clone()
    todo = (ac.sum(1) < 4).nonzero()[:, 0]
    if len(todo):
        a, m = ac[todo], ac[todo][:, :, None, None]
        for j in range(3):
            part = (five[todo, :, j:j + 3] * m[:, :, None]).flatten(1, 2)
            fake = gen(part, a).float()
            out[todo, :, j] = five[todo, :, j + 1] * m + fake * (1 - m)
    return out.flatten(1, 2)


# ---------------------------------------------------------------- losses
def synth_loss(gen, vgg, x, y, ac):
    """x: (n, 12, H, W). Errors inside the tumor count more, most of all where it enhances."""
    n, real = len(x), x[:, 1::3]
    m = ac.repeat_interleave(3, 1)[:, :, None, None]
    fake = gen(x * m, ac).float()
    w = 1 + 5.0 * (y > 0)[:, None].float().repeat(1, 4, 1, 1)
    w[:, 2] += 10.0 * (y == 3)
    err = ((fake - real).abs() * w).mean((2, 3))
    miss = 1 - ac
    ssim = (1 - ssim_map(fake.flatten(0, 1)[:, None], real.flatten(0, 1)[:, None])).mean((1, 2, 3)).view(n, 4)
    loss = (50 * (err * miss).sum() + 5 * (err * ac).sum() + 10 * (ssim * miss).sum()) / n
    if vgg is not None:
        r, pick = torch.arange(n, device=DEV), torch.multinomial(miss, 1)[:, 0]
        with torch.no_grad():
            want = vgg(real[r, pick][:, None])
        loss = loss + 20 * F.l1_loss(vgg(fake[r, pick][:, None]).float(), want.float())
    return loss


# ---------------------------------------------------------------- running on whole patients
@torch.no_grad()
def fill(gen, vol, have, batch=32):
    """A patient's scans (96, 4, H, W) with the ones not in `have` replaced by the generator's."""
    if len(have) == 4:
        return vol
    m = flags(have, 1)[0][:, None, None]
    x = context(vol * m)
    fake = torch.cat([gen(b, flags(have, len(b))).float() for b in x.split(batch)])
    return vol * m + fake * (1 - m)


@torch.no_grad()
def segment(seg, vol, have, batch=32):
    """Class probabilities (96, 4, H, W)."""
    return torch.cat([torch.softmax(seg(b, flags(have, len(b))).float(), 1)
                      for b in context(vol).split(batch)])


def dice3(p, t):
    out = []
    for f in REGIONS.values():
        a, b = f(p), f(t)
        n = (a.sum() + b.sum()).item()
        out.append(1.0 if n == 0 else 2 * (a & b).sum().item() / n)
    return out


@torch.no_grad()
def validate_seg(seg, gen, val, missing):
    """Whole-patient Dice with all scans and, unless --missing none, with four harder sets."""
    sets = [(0, 1, 2, 3)] + ([] if missing == "none" else [(0, 1, 3), (0, 1, 2), (1,), (2,)])
    rows = {s: [] for s in sets}
    with half():
        for i in range(len(val.ids)):
            vol = val.scans(i)
            for s in sets:
                x = fill(gen, vol, s) if missing == "rebuild" else vol * flags(s, 1)[0][:, None, None]
                rows[s].append(dice3(segment(seg, x, s).argmax(1), val.labels(i)))
    mean = {s: np.mean(v, 0) for s, v in rows.items()}
    res = dict(zip(REGIONS, mean[sets[0]].tolist()))
    if len(sets) > 1:
        res["missing"] = float(np.mean([mean[s].mean() for s in sets[1:]]))
        return res, 0.5 * float(mean[sets[0]].mean()) + 0.5 * res["missing"]
    return res, float(mean[sets[0]].mean())


@torch.no_grad()
def validate_synth(gen, val):
    """Each scan rebuilt from the other three: similarity, and error inside the tumor."""
    ssim, inside = [[] for _ in range(4)], [[] for _ in range(4)]
    with half():
        for i in range(len(val.ids)):
            vol, lab = val.scans(i), val.labels(i)
            for c in range(4):
                have = [k for k in range(4) if k != c]
                f, t = fill(gen, vol, have)[:, c], vol[:, c]
                ssim[c].append(ssim_map(f[::4, None], t[::4, None]).mean().item())
                hit = lab > 0
                inside[c].append((f - t)[hit].abs().mean().item() if hit.any() else 0.0)
    s, e = np.mean(ssim, 1), np.mean(inside, 1)
    names = ["T1", "T2", "T1CE", "FLAIR"]
    res = {"SSIM": float(s.mean()), "tumor_error": float(e.mean()),
           "SSIM_by_scan": dict(zip(names, s.tolist())), "tumor_error_by_scan": dict(zip(names, e.tolist()))}
    return res, float(s.mean() - 2 * e.mean())


# ---------------------------------------------------------------- main
def load(net, path):
    net.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    return net.to(DEV).eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["seg", "synth"])
    ap.add_argument("data_dir")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--minutes", type=float, required=True, help="training time, without validation")
    ap.add_argument("--missing", choices=["rebuild", "blank", "none"], default="rebuild")
    ap.add_argument("--name")
    ap.add_argument("--samples", type=int, default=28800, help="slices per epoch")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vgg")
    ap.add_argument("--limit", type=int, help="only a few patients, for a rehearsal")
    a = ap.parse_args()
    name = a.name or a.task
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = True

    net = (UNet2() if a.task == "seg" else Generator2()).to(DEV)
    ema = (UNet2() if a.task == "seg" else Generator2()).to(DEV).eval().requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    gen = load(Generator2(), a.out_dir / "synth_best.pt") if a.task == "seg" and a.missing == "rebuild" else None
    vgg = VGGFeatures(a.vgg).to(DEV).eval() if a.vgg and a.task == "synth" else None
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(DEV, init_scale=1024, enabled=DEV == "cuda")

    t0 = time.time()
    train = Sampler(Patients(a.data_dir, "train", a.limit), 0.75 if a.task == "seg" else 0.6)
    val = Patients(a.data_dir, "val", a.limit)
    print(f"{name}: {len(train.d)} training patients loaded in {time.time() - t0:.0f}s", flush=True)

    def step():
        five, y = train.batch(a.batch)
        five, y = turn(five, y)
        with half():
            if a.task == "synth":
                loss = synth_loss(net, vgg, five[:, :, 1:4].flatten(1, 2), y, random_missing(a.batch, 0))
            else:
                ac = random_missing(a.batch, 1.0 if a.missing == "none" else 0.35)
                x = (rebuild(gen, five, ac) if a.missing == "rebuild"
                     else (five[:, :, 1:4] * ac[:, :, None, None, None]).flatten(1, 2))
                gain = 1 + (torch.rand(a.batch, 4, device=DEV) - 0.5) * 0.3       # scanners differ in brightness
                x = x * gain.repeat_interleave(3, 1)[:, :, None, None]
                p = net(x, ac).float()
                loss = F.cross_entropy(p, y) + dice_loss(p, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        return loss.item(), scaler.get_scale() >= before

    @torch.no_grad()
    def average(done):
        """A running average of the weights scores better than the latest weights."""
        keep = min(0.999, (1 + done) / (10 + done))
        for e, w in zip(ema.state_dict().values(), net.state_dict().values()):
            e.lerp_(w, 1 - keep) if e.is_floating_point() else e.copy_(w)

    last, history, best, done, spent = a.out_dir / f"{name}_last.pt", [], -1e9, 0, 0.0
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=True)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        history, best, done, spent = ck["history"], ck["best"], ck["done"], ck["spent"]
        torch.manual_seed(done); random.seed(done)
        print(f"resuming after epoch {len(history)}", flush=True)

    limit = a.minutes * 60
    while spent < limit:
        t0, tot, n, skipped = time.time(), 0.0, 0, 0
        net.train()
        for _ in range(max(1, a.samples // a.batch)):
            used = spent + time.time() - t0
            if used >= limit and n:
                break
            lr = a.lr * min(1.0, (done + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, used / limit)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss, ok = step()
            ok = ok and math.isfinite(loss)
            skipped += not ok
            tot, n, done = tot + (loss if ok else 0.0), n + 1, done + 1
            if ok:
                average(done)
        spent += time.time() - t0
        if skipped > max(10, n // 10):
            raise SystemExit(f"{skipped} of {n} steps were unstable; stopping")
        t1 = time.time()
        res, score = validate_seg(ema, gen, val, a.missing) if a.task == "seg" else validate_synth(ema, val)
        history.append({"epoch": len(history) + 1, "loss": tot / max(1, n - skipped), **res})
        (a.out_dir / f"{name}_history.json").write_text(json.dumps(history, indent=1))
        if score > best:
            best = score
            tmp = a.out_dir / f"{name}_best.tmp"
            torch.save(ema.state_dict(), tmp)
            tmp.replace(a.out_dir / f"{name}_best.pt")
        tmp = last.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "best": best, "done": done,
                    "spent": spent}, tmp)
        tmp.replace(last)
        shown = "  ".join(f"{k} {v:.4f}" for k, v in res.items() if isinstance(v, float))
        print(f"{name} epoch {len(history)} ({spent / 60:.0f} of {a.minutes:g} min)  "
              f"loss {tot / max(1, n - skipped):.4f}  {shown}  {n * a.batch / max(1e-6, t1 - t0):.0f} slices/s, "
              f"check {time.time() - t1:.0f}s" + (f"  ({skipped} unstable steps skipped)" if skipped else ""), flush=True)


if __name__ == "__main__":
    main()
