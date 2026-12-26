"""U-Net on a pretrained ResNet encoder, trained from sparse discs and a dense teacher map.

Six outputs: the five water classes and land, so that the network also finds the shoreline.
Input is the 0.25 m RGB image. One window of 256 pixels covers 64 m.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_OUT = 6


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class _Up(nn.Module):
    def __init__(self, below: int, skip: int, out: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(below + skip, out, 3, padding=1, bias=False), nn.GroupNorm(8, out), nn.GELU(),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.GroupNorm(8, out), nn.GELU(),
        )  # fmt: skip

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.body(torch.cat([x, skip], 1))


class CanopyNet(nn.Module):
    """ResNet encoder (18 or 34 layers) with a light decoder; 1/2 resolution head, bilinear to full size."""

    def __init__(self, depth: int = 18, pretrained: bool = False, dropout: float = 0.1):
        super().__init__()
        import torchvision.models as tv

        make = {18: tv.resnet18, 34: tv.resnet34}[depth]
        r = make(weights="IMAGENET1K_V1" if pretrained else None)
        self.depth = depth
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.stages = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.detail = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU())
        self.ups = nn.ModuleList(
            [_Up(512, 256, 160), _Up(160, 128, 96), _Up(96, 64, 64), _Up(64, 64, 48), _Up(48, 16, 32)]
        )
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(32, N_OUT, 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        """Batch statistics of the encoder stay those of the pretraining: scenes are few and unlike each other."""
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """32 numbers per pixel, the input of the last layer. ``x`` is RGB in 0..1."""
        x = (x - self.mean) / self.std
        skips = [self.detail(x), self.stem(x)]
        h = self.pool(skips[-1])
        for s in self.stages:
            h = s(h)
            skips.append(h)
        h = skips.pop()
        for up in self.ups:
            h = up(h, skips.pop())
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


def _window(n: int) -> np.ndarray:
    w = np.hanning(n + 2)[1:-1]
    return np.maximum(np.outer(w, w), 1e-3).astype(np.float32)


@torch.no_grad()
def predict(net: CanopyNet, rgb: np.ndarray, *, tile: int = 512, overlap: int = 128, flips: bool = True,
            batch: int = 4, dev: torch.device | None = None) -> np.ndarray:  # fmt: skip
    """Probabilities (H, W, 6) of a whole image from overlapping tiles, averaged over four mirror images."""
    dev = dev or device()
    net = net.to(dev).eval()
    h, w = rgb.shape[:2]
    H, W = max(h, tile), max(w, tile)
    img = np.pad(rgb, ((0, H - h), (0, W - w), (0, 0)))
    step = tile - overlap
    ys = sorted({min(y, H - tile) for y in range(0, H, step)})
    xs = sorted({min(x, W - tile) for x in range(0, W, step)})
    jobs = [(y, x) for y in ys for x in xs if img[y : y + tile, x : x + tile].any()]
    out, den = np.zeros((H, W, N_OUT), np.float32), np.zeros((H, W, 1), np.float32)
    win = _window(tile)[..., None]
    for k in range(0, len(jobs), batch):
        part = jobs[k : k + batch]
        x = np.stack([img[a : a + tile, b : b + tile] for a, b in part])
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
        p = 0
        for dims in ((), (2,), (3,), (2, 3)) if flips else ((),):
            z = net(torch.flip(x, dims) if dims else x).softmax(1)
            p = p + (torch.flip(z, dims) if dims else z)
        p = (p / (4 if flips else 1)).permute(0, 2, 3, 1).cpu().numpy()
        for (a, b), q in zip(part, p):
            out[a : a + tile, b : b + tile] += q * win
            den[a : a + tile, b : b + tile] += win
    return (out / np.maximum(den, 1e-6))[:h, :w]


def save(net: CanopyNet, path: str | Path, **meta) -> None:
    """Half-precision weights with their settings; loads without executing code."""
    state = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in net.state_dict().items()}
    torch.save({"depth": net.depth, "state": state, "meta": meta}, path)


def load(path: str | Path) -> CanopyNet:
    f = torch.load(path, map_location="cpu", weights_only=True)
    net = CanopyNet(f["depth"])
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in f["state"].items()})
    net.meta = f["meta"]
    return net.eval()


if __name__ == "__main__":
    import json
    import sys

    _w, _a, _b, _o = sys.argv[1:5]
    _p = predict(load(_w), np.load(_a), **json.loads(_o))
    np.save(_b, np.round(_p * 255).astype(np.uint8))
