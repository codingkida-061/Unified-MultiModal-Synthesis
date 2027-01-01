"""Export version 2 for the browser, checked against PyTorch.

    python export2.py <weights_dir> <out_dir>
"""
import argparse
from pathlib import Path

import torch

from export_web import export
from models2 import Generator2, UNet2


class Probs(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, ac):
        return torch.softmax(self.net(x, ac), 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ac = torch.tensor([[1., 0, 1, 1], [0, 1, 0, 0]])
    x = torch.rand(2, 12, 192, 192) * ac.repeat_interleave(3, 1)[:, :, None, None]
    for net, src, dst in ((Generator2(), "synth", "generate"), (UNet2(), "seg", "segment")):
        net.load_state_dict(torch.load(a.weights / f"{src}_best.pt", map_location="cpu", weights_only=True))
        export((Probs(net) if src == "seg" else net).eval(), (x, ac), ["x", "ac"], a.out / f"{dst}.onnx")


if __name__ == "__main__":
    main()
