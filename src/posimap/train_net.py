"""Training of the network from a handful of scenes.

Loss of one window, with ``D`` the pixels of labelled discs, ``M`` those of the teacher map and ``G`` land:

    loss = mean_D  w_c CE(y)  +  a * mean_M CE(teacher class, smoothed)  +  b * mean_G CE(land)

The teacher of a scene is the tree-model map trained on the discs of that scene alone. It carries no
information on any other scene, so a held-out scene stays unseen.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .classes import LAND
from .labels import Discs
from .net import CanopyNet, device


@dataclass
class Config:
    depth: int = 18
    steps: int = 1200
    batch: int = 16
    size: int = 256
    lr: float = 6e-4
    encoder_lr: float = 0.25  # factor on lr
    weight_decay: float = 0.02
    teacher: float = 0.4
    land: float = 0.2
    seed: int = 0
    augment: float = 1.0  # strength of the colour changes


@dataclass
class TrainingScene:
    rgb: np.ndarray
    water: np.ndarray
    land: np.ndarray
    teacher: np.ndarray  # class codes 1..5, 0 where unknown
    discs: Discs


class _Sampler:
    """Random windows: three of four around a disc (classes drawn equally), the others anywhere in the water."""

    def __init__(self, scenes: list[TrainingScene], cfg: Config):
        self.cfg, self.rng = cfg, np.random.default_rng(cfg.seed)
        self.s = []
        for s in scenes:
            y, _ = s.discs.rasterise(s.water)
            t = np.where(s.land & ~s.water, LAND, np.where(s.water, s.teacher, 0)).astype(np.uint8)
            edge = cv2.morphologyEx(t, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            t[edge] = 0  # borders of the teacher are the least certain
            rows, cols = np.nonzero(s.water[::16, ::16])
            self.s.append((s.rgb, y, t, s.discs.data, np.stack([cols, rows], 1) * 16))

    def window(self):
        r, cfg = self.rng, self.cfg
        rgb, y, t, discs, water = self.s[r.integers(len(self.s))]
        if r.random() < 0.75:
            c = r.choice(np.unique(discs[:, 3]))
            cx, cy = discs[r.choice(np.flatnonzero(discs[:, 3] == c)), :2]
        else:
            cx, cy = water[r.integers(len(water))]
        side = cfg.size * float(np.exp(r.uniform(np.log(0.75), np.log(1.4))))
        cx, cy = cx + r.uniform(-0.35, 0.35) * side, cy + r.uniform(-0.35, 0.35) * side
        a = r.uniform(0, 2 * np.pi)
        k = side / cfg.size
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k
        if r.random() < 0.5:
            m[:, 0] *= -1
        off = np.array([cx, cy]) - m @ np.array([cfg.size / 2, cfg.size / 2])
        M = np.column_stack([m, off]).astype(np.float32)
        warp = dict(dsize=(cfg.size, cfg.size), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lin, near = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        return [cv2.warpAffine(rgb, M, flags=lin, **warp)] + [cv2.warpAffine(q, M, flags=near, **warp) for q in (y, t)]

    def batch(self):
        return [np.stack(q) for q in zip(*(self.window() for _ in range(self.cfg.batch)))]


def colour_changes(x: torch.Tensor, g: torch.Generator, k: float) -> torch.Tensor:
    """Other light, other water: exposure, colour cast, gamma, a veil of scattered light, blur and noise."""
    b = len(x)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(x)

    def uni(*shape):
        return torch.rand(*shape, generator=g).to(x)

    seen = (x.sum(1, keepdim=True) > 0).float()
    x = x.clamp_min(1e-3) ** torch.exp(0.2 * k * rnd(b, 1, 1, 1))
    x = x * torch.exp(0.22 * k * rnd(b, 1, 1, 1) + 0.10 * k * rnd(b, 3, 1, 1))
    veil = uni(b, 3, 1, 1) * x.new_tensor([0.35, 0.6, 0.7]).view(1, 3, 1, 1)
    a = 0.35 * k * uni(b, 1, 1, 1) ** 2
    x = (1 - a) * x + a * veil
    soft = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    q = (uni(b, 1, 1, 1) < 0.35).float() * uni(b, 1, 1, 1)
    x = (1 - q) * x + q * soft
    return ((x + 0.012 * k * rnd(*x.shape)) * seen).clamp(0, 1)


def train(scenes: list[TrainingScene], cfg: Config | None = None, *, pretrained=True, log=print) -> CanopyNet:
    cfg = cfg or Config()
    dev = device()
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    net = CanopyNet(cfg.depth, pretrained).to(dev).train()
    enc = [p for n, p in net.named_parameters() if n.startswith(("stem", "stages"))]
    dec = [p for n, p in net.named_parameters() if not n.startswith(("stem", "stages"))]
    opt = torch.optim.AdamW(
        [dict(params=enc, lr=cfg.lr * cfg.encoder_lr), dict(params=dec, lr=cfg.lr)], weight_decay=cfg.weight_decay
    )
    plan = torch.optim.lr_scheduler.OneCycleLR(
        opt, [cfg.lr * cfg.encoder_lr, cfg.lr], total_steps=cfg.steps, pct_start=0.15
    )
    n = np.zeros(7)
    for s in scenes:
        n += np.bincount(s.discs.rasterise(s.water)[0].ravel(), minlength=7)
    w = np.where(n[1:6] > 0, 1 / np.sqrt(np.maximum(n[1:6], 1)), 0)
    w = np.append(w / w[w > 0].mean(), 1.0)
    w = torch.tensor(np.minimum(w, 3), dtype=torch.float32, device=dev)
    data, t0, mean = _Sampler(scenes, cfg), time.time(), 0.0
    for i in range(cfg.steps):
        x, y, t = data.batch()
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
        y, t = (torch.from_numpy(q).long().to(dev) - 1 for q in (y, t))
        z = net(colour_changes(x, g, cfg.augment))
        loss = F.cross_entropy(z, y, w, ignore_index=-1)
        water = torch.where(t == LAND - 1, -1, t)
        loss = loss + cfg.teacher * F.cross_entropy(z, water, w, ignore_index=-1, label_smoothing=0.1)
        ground = t == LAND - 1
        if ground.any():
            loss = loss + cfg.land * F.cross_entropy(z, torch.where(ground, t, -1), ignore_index=-1)
        if not torch.isfinite(loss):  # a window without any label
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if i % 100 == 99:
            mean = float(loss.detach())
            log(f"step {i + 1}/{cfg.steps} loss {mean:.3f} grad {float(nn_norm):.2f} {time.time() - t0:.0f} s")
    net.meta = {"config": asdict(cfg)}
    return net.eval()
