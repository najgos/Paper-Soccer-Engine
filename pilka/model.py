"""Sieć neuronowa w stylu AlphaZero: wspólny tułów z blokami rezydualnymi i dwie głowy.

    policy — 8 liczb (logity), po jednej na kierunek kanoniczny,
    value  — jedna liczba z zakresu -1..1: ocena pozycji dla gracza na ruchu.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import N_PLANES, canonical_to_actual
from .game import H, W


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PilkaNet(nn.Module):
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.channels, self.blocks = channels, blocks
        self.stem = nn.Sequential(
            nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.p_fc = nn.Linear(4 * H * W, 8)
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.v_fc1 = nn.Linear(2 * H * W, 128)
        self.v_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.body(self.stem(x))
        p = self.p_fc(self.p_conv(x).flatten(1))
        v = F.relu(self.v_fc1(self.v_conv(x).flatten(1)))
        v = torch.tanh(self.v_fc2(v)).squeeze(1)
        return p, v


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_planes(model, planes_u8, device):
    """planes_u8: numpy (n, 11, 13, 9) uint8 -> (prawdopodobieństwa kanoniczne (n,8), wartości (n,))."""
    x = torch.from_numpy(planes_u8).to(device, non_blocking=True).float()
    logits, v = model(x)
    probs = torch.softmax(logits, dim=1)
    return probs.cpu().numpy(), v.cpu().numpy()


def save_model_file(model, path, extra=None):
    data = {"channels": model.channels, "blocks": model.blocks, "model": model.state_dict()}
    if extra:
        data.update(extra)
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_model_file(path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    model = PilkaNet(data["channels"], data["blocks"]).to(device)
    model.load_state_dict(data["model"])
    model.eval()
    return model, data


class NetEvaluator:
    """Ocena pozycji siecią działającą w tym samym procesie (używane w okienku: Analiza, Graj)."""

    def __init__(self, model, device):
        self.model, self.device = model, device

    def __call__(self, states):
        from .encoding import encode_batch
        probs, vals = predict_planes(self.model, encode_batch(states), self.device)
        priors = [canonical_to_actual(probs[i], s.to_play) for i, s in enumerate(states)]
        return priors, [float(v) for v in vals]
