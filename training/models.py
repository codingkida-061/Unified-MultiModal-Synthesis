"""The two networks from brats-utils.ipynb, layer for layer.

Generator  - notebook cell 4: four encoders, DFUM fusion at three scales, four decoders
UNet       - notebook cell 10: 2D U-Net, 4 classes (background, core, edema, enhancing)

Channel order everywhere: T1, T2, T1CE, FLAIR.

The notebook's Generator applied one availability vector to the whole batch. Here
`ac` may also be (B, 4), so every slice in a batch can have different scans missing.
The maths and the parameters are unchanged.
"""
import torch
import torch.nn as nn

# A whole brain with less enhancing tumor than this (mm3, so 0.5 ml) is taken to have none.
# Chosen on the 20 validation patients and the 25 that no split uses, never on the test ones.
MIN_ENHANCING = 500


def drop_tiny_enhancing(lab):
    """Relabel enhancing tumor (3) as core (1), in place, if the whole volume holds too little.

    `lab` is one patient's label volume with 1 mm3 voxels, as BraTS has. The website does
    the same in web/src/lib/measure.js.
    """
    if (lab == 3).sum() < MIN_ENHANCING:
        lab[lab == 3] = 1
    return lab


class GenConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.InstanceNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([GenConv(1, 16), GenConv(16, 32), GenConv(32, 64)])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feats = []
        for b in self.blocks:
            x = b(x)
            feats.append(x)
            x = self.pool(x)
        return feats


class DFUM(nn.Module):
    """Dynamic Feature Unification: hard (max) + soft (attention) fusion."""

    def __init__(self, c):
        super().__init__()
        self.att3 = nn.Conv2d(c, c, 3, 1, 1)
        self.att5 = nn.Conv2d(c, c, 5, 1, 2)
        self.att7 = nn.Conv2d(c, c, 7, 1, 3)
        self.fuse = nn.Conv2d(2 * c, c, 1)

    def forward(self, feats, ac):
        valid = [f * ac[:, i].view(-1, 1, 1, 1) for i, f in enumerate(feats)]
        hard = torch.stack(valid).max(dim=0)[0]
        att = [self.att3(f) + self.att5(f) + self.att7(f) for f in valid]
        w = torch.softmax(torch.stack(att), dim=0)
        soft = (w * torch.stack(valid)).sum(dim=0)
        return self.fuse(torch.cat([hard, soft], 1))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.blocks = nn.ModuleList([GenConv(64, 32), GenConv(32, 16)])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, feats):
        x = feats[-1]
        for b in self.blocks:
            x = b(self.up(x))
        return self.out(x)


class Generator(nn.Module):
    """x: (B, 4, H, W) with missing scans zeroed, ac: (B, 4) of 0/1 -> (B, 4, H, W)."""

    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([Encoder() for _ in range(4)])
        self.dfums = nn.ModuleList([DFUM(16), DFUM(32), DFUM(64)])
        self.dec = nn.ModuleList([Decoder() for _ in range(4)])

    def forward(self, x, ac):
        spec = [self.enc[i](x[:, i:i + 1]) for i in range(4)]
        # The notebook's decoders only read the deepest fused level (feats[-1]), so the
        # two shallower DFUMs never influence the output. Skip computing them: the
        # result is identical and training is much cheaper.
        unified = [self.dfums[2]([spec[i][2] for i in range(4)], ac)]
        return torch.sigmoid(torch.cat([d(unified) for d in self.dec], 1))


class SegConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """x: (B, 4, H, W) -> class scores (B, 4, H, W)."""

    def __init__(self):
        super().__init__()
        self.enc1 = SegConv(4, 32)
        self.enc2 = SegConv(32, 64)
        self.enc3 = SegConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = SegConv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec2 = SegConv(64, 32)
        self.out = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x = self.dec1(torch.cat([self.up1(x3), x2], 1))
        x = self.dec2(torch.cat([self.up2(x), x1], 1))
        return self.out(x)
