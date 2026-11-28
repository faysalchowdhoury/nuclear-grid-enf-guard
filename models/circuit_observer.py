"""WaveletRLObserver: three-arm wavelet-scattering + RL-circuit EKF integrity observer.

Inputs per trial (all real-valued, common rate ``fs``):

* ``M``  main plant bus voltage          (attacker-independent arm)
* ``C``  camera PoE branch voltage       (arm the adversary can reach)
* ``U``  online double-conversion UPS branch voltage
* ``media`` ENF-bearing media stream (audio track / optical row signal of the footage)
* ``iC`` branch current on the camera branch (zeros if not instrumented)

Pipeline (no neural networks, no PINNs):

1. Per-arm EKF phase/frequency trackers on the complex baseband around ``f0``.
2. Multi-bus Hilbert instantaneous-frequency cross-correlator (media vs every arm).
3. Three-arm rigidity statistics: drift of every pairwise EKF phase difference,
   normalised by the CRLB-implied phase noise of the pair.
4. Coupled RL branch EKF ``v_C = g(cos d x_M + sin d xq_M) - R i - L di/dt`` whose
   innovation isolates whatever the circuit physics cannot explain.  The inter-bus gain
   and phase ``(g, d)`` are *not* estimated online: they are fixed at their commissioning
   calibration values (``g = 1, d = 0`` for co-located, calibrated sensors) through zero
   process noise and a 1e-12 prior variance.  Only ``R`` moves (slowly, around a PLAID-derived
   prior).  ``L`` starts at ``L_0 = 0``: branch inductance was not identifiable at mains
   frequency on the PLAID records and its 50 Hz drop is negligible, so it is kept only as a
   tightly constrained state (prior s.d. 2e-4) to absorb di/dt transients.
5. 1D wavelet scattering (kymatio) of that innovation -> translation-invariant,
   deformation-stable descriptors of the unexplained residual.
6. Neyman-Pearson verifier: L2-regularised logistic log-likelihood-ratio model with
   the threshold fixed on attack-free calibration data at the target false-alarm rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.signal import hilbert

from models import enf
from models.ekf import ekf_branch_rl, ekf_phase_tracker

# Import the 1D torch frontend directly: ``kymatio.torch`` also imports the 3D frontend,
# which depends on ``scipy.special.sph_harm`` (removed in recent SciPy releases).
from kymatio.scattering1d.frontend.torch_frontend import ScatteringTorch1D as Scattering1D

ARMS = ("M", "C", "U")
PAIRS = (("M", "C"), ("U", "C"), ("M", "U"))


@dataclass
class ObserverConfig:
    fs: float = 400.0
    f0: float = 50.0
    bb_fs: float = 20.0
    scat_J: int = 9
    scat_Q: int = 4
    scat_decim: int = 4  # innovation decimation before scattering (400 -> 100 Hz)
    use_media: bool = True
    use_rigidity: bool = True
    use_scattering: bool = True
    arms: tuple = ARMS
    # Commissioning calibration (attack-free, at installation): inter-bus gain/phase are
    # measured and frozen (g = 1, delta = 0 for co-located calibrated sensors); the branch
    # R, L start from a commissioning prior and may only drift very slowly, so a time-varying
    # imprint cannot be absorbed into the circuit parameters.
    rl_R0: float = 0.76   # ohm-equivalent per-unit, median of the PLAID identification
    rl_sR: float = 0.4
    rl_L0: float = 0.0
    rl_sL: float = 2e-4
    l2: float = 1e-2
    pfa: float = 0.01
    extra: dict = field(default_factory=dict)


def _block_mean(x: np.ndarray, m: int) -> np.ndarray:
    nb = x.shape[-1] // m
    return x[..., : nb * m].reshape(*x.shape[:-1], nb, m).mean(-1)


def _drift_stats(dphi: np.ndarray, fs: float):
    """Remove the static offset of a pairwise phase difference and summarise its drift."""
    t = np.arange(dphi.shape[-1]) / fs
    t = t - t.mean()
    d = dphi - dphi.mean(-1, keepdims=True)
    slope = (d * t).sum(-1) / (t * t).sum()
    resid = d - slope[..., None] * t
    return np.abs(slope) / (2 * np.pi), resid.std(-1), np.abs(d).max(-1)


class WaveletRLObserver:
    def __init__(self, cfg: ObserverConfig | None = None, n_samples: int | None = None):
        self.cfg = cfg or ObserverConfig()
        self._scat = None
        self._n = n_samples
        self.w = None
        self.mu = None
        self.sd = None
        self.thr = None

    # ------------------------------------------------------------------ features
    def _scattering(self, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        xd = x[:, :: c.scat_decim]
        n = xd.shape[-1]
        if self._scat is None or self._scat.shape != n:
            self._scat = Scattering1D(J=c.scat_J, shape=n, Q=c.scat_Q)
            self._scat.shape = n
        out = []
        with torch.no_grad():
            for i in range(0, len(xd), 64):
                s = self._scat(torch.as_tensor(xd[i:i + 64], dtype=torch.float32))
                # drop the zeroth-order path (a signed low-pass mean, not an energy); keep the
                # non-negative first- and second-order moduli
                out.append(torch.log1p(s[:, 1:].mean(-1) / 1e-3).numpy())
        return np.concatenate(out)

    def arm_tracks(self, arms: dict[str, np.ndarray]) -> dict:
        """EKF phase/frequency tracks and Hilbert IF traces for each arm."""
        c = self.cfg
        res = {}
        for k in c.arms:
            z = enf.baseband(arms[k], c.fs, c.f0, out_fs=c.bb_fs)
            tr = ekf_phase_tracker(z, c.bb_fs, q_phi=1e-7, q_f=1e-7, q_a=1e-6)
            res[k] = {
                "phi": tr["phi"],
                "f": c.f0 + tr["f"],
                "if1s": enf.hilbert_if(arms[k], c.fs, c.f0, bw=2.0),
                "snr": np.array([enf.tone_snr(a, c.fs, c.f0) for a in arms[k]]),
            }
        return res

    def features(self, batch: dict) -> tuple[np.ndarray, dict]:
        c = self.cfg
        tr = self.arm_tracks(batch)
        feats, info = [], {"tracks": tr}
        n = batch["C"].shape[-1]
        if c.use_media:
            me = media_enf_trace(batch, c.fs, c.f0)
            info["media_enf"] = me
            for k in c.arms:
                a = tr[k]["if1s"]
                # align the 8 s STFT frames with 1 s Hilbert blocks (8-block moving mean)
                a2 = np.stack([np.convolve(r, np.ones(8) / 8, mode="valid") for r in a])
                L = min(a2.shape[-1], me.shape[-1])
                rho = enf.pearson(me[:, :L], a2[:, :L])
                rmse = np.sqrt(np.mean((me[:, :L] - a2[:, :L]) ** 2, -1))
                feats += [1 - rho, np.log10(rmse + 1e-6)]
                info[f"rho_media_{k}"] = rho
        if c.use_rigidity:
            for a, b in PAIRS:
                if a not in c.arms or b not in c.arms:
                    continue
                dphi = np.unwrap(tr[a]["phi"] - tr[b]["phi"], axis=-1)
                fmis, sres, pk = _drift_stats(dphi, c.bb_fs)
                # CRLB-normalised frequency mismatch (pairwise Fisher information)
                crlb = enf.crlb_freq_var(tr[a]["snr"], n, c.fs) + enf.crlb_freq_var(tr[b]["snr"], n, c.fs)
                tz = fmis / np.sqrt(crlb)
                feats += [np.log10(fmis + 1e-9), np.log10(sres + 1e-9), np.log10(pk + 1e-9),
                          np.log10(tz + 1e-9)]
                info[f"rig_{a}{b}"] = tz
                info[f"sres_{a}{b}"] = sres
        if c.use_scattering:
            xM = batch["M"]
            xqM = np.imag(hilbert(xM, axis=-1))
            iC = batch.get("iC", np.zeros_like(xM))
            didt = np.gradient(iC, 1 / c.fs, axis=-1)
            r = np.var(batch["C"] - batch["M"], -1).mean() + 1e-9
            Bn = len(xM)
            # State [g, delta, R, L].  (g, delta) = (1, 0) are the commissioning calibration
            # values and are frozen (q = 0, prior variance 1e-12) so that a time-varying imprint
            # cannot be absorbed as a gain/phase change.  R starts at the PLAID median with a
            # loose prior and a 1e-12 random walk; L_0 = 0 (unidentifiable / negligible at 50 Hz).
            x0 = np.tile([1.0, 0.0, c.rl_R0, c.rl_L0], (Bn, 1))
            rl = ekf_branch_rl(batch["C"], xM, xqM, iC, didt, r=r, q=(0.0, 0.0, 1e-12, 1e-14),
                               x0=x0, P0=(1e-12, 1e-12, c.rl_sR ** 2, c.rl_sL ** 2))
            inn = rl["innov"]
            info["rl_state"] = rl["state"][:, -1]
            info["rl_innov"] = inn
            sc = self._scattering(inn / (np.std(batch["M"], -1, keepdims=True) + 1e-12))
            feats += list(sc.T)
            feats += [np.log10(np.mean(rl["nis"][:, n // 10:], -1) + 1e-9)]
        return np.stack(feats, 1).astype(np.float64), info

    # ------------------------------------------------------------------ NP verifier
    def fit(self, X: np.ndarray, y: np.ndarray, X_cal_h0: np.ndarray, epochs: int = 200, seed: int = 0):
        torch.manual_seed(seed)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Xt = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float64)
        yt = torch.as_tensor(y, dtype=torch.float64)
        w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=epochs, line_search_fn="strong_wolfe")
        pos = yt.mean()
        wt = torch.where(yt > 0, 0.5 / pos, 0.5 / (1 - pos))

        def closure():
            opt.zero_grad()
            logit = Xt @ w[:-1] + w[-1]
            loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(
                logit, yt, reduction="none")).mean() + self.cfg.l2 * (w[:-1] ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w = w.detach().numpy()
        self.thr = np.quantile(self.score(X_cal_h0), 1 - self.cfg.pfa)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return Z @ self.w[:-1] + self.w[-1]

    def decide(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.thr


def media_enf_trace(batch: dict, fs: float, f0: float = 50.0) -> np.ndarray:
    """Media ENF trace (8 s frames, 1 s hop) for every trial of a batch.

    ``batch["media_enf"]`` (B, n_frames), when present, holds a precomputed trace for trials
    whose media is not a waveform (E5: rolling-shutter optical ENF, extracted with the same
    8 s / 1 s framing).  Rows that are NaN fall back to the STFT of ``batch["media"]``.
    """
    nb = len(batch["media"])
    hm = batch.get("h_media", np.ones(nb, int))
    pre = batch.get("media_enf")
    rows = []
    for b in range(nb):
        if pre is not None and np.isfinite(pre[b]).all():
            rows.append(np.asarray(pre[b], float))
        else:
            rows.append(enf.stft_enf(batch["media"][b], fs, f0, h=int(hm[b]), win_s=8.0))
    L = min(r.size for r in rows)
    return np.stack([r[:L] for r in rows])


def analytic_rigidity_score(info: dict) -> np.ndarray:
    """Training-free three-arm statistic: the tampered arm breaks the two rigidity
    edges it touches while the untouched edge stays rigid (Theorem 1)."""
    t_mc, t_uc, t_mu = info["rig_MC"], info["rig_UC"], info["rig_MU"]
    return np.minimum(t_mc, t_uc) - t_mu


def localize_tampered_arm(info: dict) -> np.ndarray:
    """2-of-3 vote: the arm common to the two most-violated rigidity edges."""
    e = np.stack([info["sres_MC"], info["sres_UC"], info["sres_MU"]], 1)
    common = {frozenset((0, 1)): "C", frozenset((0, 2)): "M", frozenset((1, 2)): "U"}
    top2 = np.argsort(-e, 1)[:, :2]
    return np.array([common[frozenset(r)] for r in top2.tolist()])
