"""Version 2 of both networks. Version 1 (models.py) is unchanged.

Every input is a slice with its two neighbours, so x is (B, 12, H, W): scan 0 slices
below/middle/above, then scan 1, and so on. Scan order: T1, T2, T1CE, FLAIR.
`ac` is (B, 4): 1 where the scan is real, 0 where it is missing.

Generator2, compared with version 1
  - the decoders read the fused features at every scale, not only the deepest one
  - missing scans are really left out of the attention (version 1 still gave them weight)
  - the 3/5/7 attention filters work per channel, which pays for the extra scales
UNet2, compared with version 1
  - two levels deeper, sees neighbouring slices, and is told which scans are real
"""
import torch
import torch.nn as nn

from models import GenConv, SegConv


class Fusion(nn.Module):
    """Strongest response plus attention, over the available scans only."""

    def __init__(self, c):
        super().__init__()
        self.near = nn.ModuleList([nn.Conv2d(c, c, k, padding=k // 2, groups=c) for k in (3, 5, 7)])
        self.score = nn.Conv2d(c, c, 1)
        self.fuse = nn.Conv2d(2 * c, c, 1)

    def forward(self, feats, ac):
        f = torch.stack(feats, 1)                                     # B, 4, C, H, W
        gone = (1 - ac)[:, :, None, None, None] * 1e4
        hard = (f - gone).amax(1)
        att = torch.stack([self.score(sum(n(x) for n in self.near)) for x in feats], 1)
        soft = (torch.softmax(att - gone, 1) * f).sum(1)
        return self.fuse(torch.cat([hard, soft], 1))


class Encoder2(nn.Module):
    def __init__(self, widths):
        super().__init__()
        ins = [3] + widths[:-1]
        self.blocks = nn.ModuleList([GenConv(i, o) for i, o in zip(ins, widths)])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feats = []
        for n, b in enumerate(self.blocks):
            x = b(self.pool(x) if n else x)
            feats.append(x)
        return feats


class Decoder2(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        deep = widths[::-1]
        self.blocks = nn.ModuleList([GenConv(a + b, b) for a, b in zip(deep, deep[1:])])
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, fused):
        x = fused[-1]
        for b, skip in zip(self.blocks, fused[-2::-1]):
            x = b(torch.cat([self.up(x), skip], 1))
        return self.out(x)


class Generator2(nn.Module):
    """(B, 12, H, W) with missing scans zeroed, (B, 4) -> middle slice of all four scans."""

    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        widths = list(widths)
        self.enc = nn.ModuleList([Encoder2(widths) for _ in range(4)])
        self.fusion = nn.ModuleList([Fusion(c) for c in widths])
        self.dec = nn.ModuleList([Decoder2(widths) for _ in range(4)])

    def forward(self, x, ac):
        spec = [self.enc[i](x[:, 3 * i:3 * i + 3]) for i in range(4)]
        fused = [f([s[n] for s in spec], ac) for n, f in enumerate(self.fusion)]
        return torch.sigmoid(torch.cat([d(fused) for d in self.dec], 1))


class UNet2(nn.Module):
    """(B, 12, H, W), (B, 4) -> class scores of the middle slice (B, 4, H, W)."""

    def __init__(self, widths=(32, 64, 128, 256, 320)):
        super().__init__()
        ins = [16] + list(widths[:-1])
        self.enc = nn.ModuleList([SegConv(i, o) for i, o in zip(ins, widths)])
        self.pool = nn.MaxPool2d(2)
        deep = widths[::-1]
        self.up = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in zip(deep, deep[1:])])
        self.dec = nn.ModuleList([SegConv(2 * b, b) for b in deep[1:]])
        self.out = nn.Conv2d(widths[0], 4, 1)

    def forward(self, x, ac):
        flags = ac[:, :, None, None] * torch.ones_like(x[:, :4])
        x, skips = torch.cat([x, flags], 1), []
        for n, b in enumerate(self.enc):
            x = b(self.pool(x) if n else x)
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


def context(vol):
    """(S, 4, H, W) slices in order -> (S, 12, H, W) with neighbours. Edge slices repeat."""
    s = torch.arange(len(vol), device=vol.device)
    near = torch.stack([(s - 1).clamp(min=0), s, (s + 1).clamp(max=len(vol) - 1)], 1)
    return vol[near].transpose(1, 2).flatten(1, 2)
