"""Baseline detectors.

1. :func:`nagothu_single_bus_score` -- classical single-bus ENF authentication in the
   style of Nagothu et al.: the ENF extracted from the footage is correlated with the
   ENF measured on the *camera's own* power branch; low correlation => alarm.
2. :class:`CNN1D` -- unstructured 1D-CNN on the raw multi-arm waveforms.
3. :func:`spectral_kurtosis_score` -- spectral-kurtosis detector of non-stationary
   (keyed / modulated) components on the camera branch.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import stft
from torch import nn

from models import enf


def nagothu_single_bus_score(media: np.ndarray, branch: np.ndarray, fs: float, f0: float = 50.0,
                             h_media=None, media_enf=None) -> np.ndarray:
    """``media_enf`` (B, frames), optional: precomputed media ENF (8 s / 1 s framing) used
    instead of the STFT of ``media`` for rows that are finite (E5 optical traces)."""
    hm = np.ones(len(media), int) if h_media is None else np.asarray(h_media, int)
    out = np.empty(len(media))
    eb = enf.stft_enf(branch, fs, f0, h=1)
    for b in range(len(media)):
        if media_enf is not None and np.isfinite(media_enf[b]).all():
            em = np.asarray(media_enf[b], float)
        else:
            em = enf.stft_enf(media[b], fs, f0, h=int(hm[b]))
        L = min(em.size, eb.shape[-1])
        out[b] = 1.0 - enf.pearson(em[:L], eb[b, :L])
    return out


def spectral_kurtosis_score(x: np.ndarray, fs: float, f0: float = 50.0, nperseg_s: float = 1.0,
                            band: float = 2.0) -> np.ndarray:
    """Max spectral kurtosis (Antoni's STFT estimator, complex form: SK = E|X|^4/E^2|X|^2 - 2)
    over bins within ``f0 +- band``. A pure tone gives SK=-1; keyed / beating /
    impulsive components raise it."""
    n = int(nperseg_s * fs)
    f, _, Z = stft(x, fs=fs, nperseg=n, noverlap=n // 2, axis=-1, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    sk = (P ** 2).mean(-1) / (P.mean(-1) ** 2 + 1e-30) - 2.0
    sel = np.abs(f - f0) <= band
    pm = P.mean(-1)[:, sel]
    skb = np.where(pm >= 0.1 * pm.max(-1, keepdims=True), sk[:, sel], -np.inf)  # bins carrying signal
    return skb.max(-1)


class CNN1D(nn.Module):
    """Unstructured classifier: raw waveforms of (M, C, U, media) -> attack logit."""

    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, 64, stride=4, padding=30), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 32, stride=4, padding=14), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 16, stride=4, padding=6), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 8, stride=2, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)[:, 0]


CHANNELS = ("M", "C", "U", "media")
K2_CHANNELS = (0, 1, 3)  # (M, C, media): what a K=2 verifier may use once the UPS arm is dropped


def cnn_inputs(batch: dict) -> np.ndarray:
    x = np.stack([batch["M"], batch["C"], batch["U"], batch["media"]], 1).astype(np.float32)
    return x / (x.std(-1, keepdims=True) + 1e-6)


def train_cnn(X: np.ndarray, y: np.ndarray, seed: int, epochs: int = 12, bs: int = 64,
              lr: float = 2e-3) -> CNN1D:
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = CNN1D(X.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    pos = y.mean()
    pw = torch.tensor((1 - pos) / max(pos, 1e-6))
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]), yt[idx], pos_weight=pw)
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def cnn_score(m: CNN1D, X: np.ndarray) -> np.ndarray:
    m.eval()
    return np.concatenate([m(torch.as_tensor(X[i:i + 256])).numpy() for i in range(0, len(X), 256)])
