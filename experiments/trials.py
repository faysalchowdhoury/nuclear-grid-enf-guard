"""Construction of three-arm trials from real recordings.

What is real and what is modelled (also recorded in ``artifacts/data_provenance.json``):

* Main-bus arm ``M``: real mains reference waveform (ENF-WHU ``H1_ref``) plus real
  acoustic/electronic noise from ENF-free recordings (ENF-WHU ``H0``) at the arm's
  sensor SNR.
* Camera-branch arm ``C``: the same real mains waveform with an *independent* real
  noise segment (bus frequency is a system-wide quantity, so healthy branches share
  the ENF and differ only in sensor noise and branch-current drops).
* Media stream: the real ENF-WHU ``H1`` audio recorded simultaneously with ``H1_ref``
  (genuine footage), or -- under attack -- a *different* real recording (replayed
  footage).
* Attack: the adversary drives load modulation on the camera branch that imprints the
  replayed footage's ENF.  The imprinted waveform is the replayed recording's own real
  mains reference (``H1_ref`` of the donor), scaled to the injection SNR.
* UPS arm ``U`` (MODELLED -- no public online-UPS recordings exist): an online
  double-conversion inverter synchronised to bypass through a type-2 PLL
  (``wn = 2pi*0.2 rad/s, zeta = 0.707``) driven by the real main-bus phase, or
  free-running on a crystal (battery mode, 50 ppm), plus real H0 noise.
* Motor-start stress: real PLAID induction-motor currents (time-scaled 60->50 Hz),
  dropped across the branch impedance ``R i + L di/dt`` with R, L identified by the
  source-RL EKF on the real PLAID voltage/current pairs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import bilinear, lfilter, resample_poly

from models import enf

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"

FS = 400
F0 = 50.0
WIN_S = 60
N = FS * WIN_S
SNRS_DB = [-20, -15, -10, -5, 0, 5, 10]
ARM_SNR_DB = {"M": 30.0, "C": 20.0, "U": 30.0}
GATE0_MIN_RHO = 0.5  # ENF-presence criterion for media (fixed before benchmarking)


@dataclass
class Recording:
    rid: str
    ref: np.ndarray
    audio: np.ndarray
    h: int
    rho_full: float


def _fund_amp(x: np.ndarray) -> float:
    """Amplitude of the 50 Hz fundamental (narrowband RMS * sqrt 2)."""
    z = enf.analytic(x, FS, F0, bw=2.0)
    return float(np.median(np.abs(z)))


def load_enfwhu(gate0: bool = True, cache: bool = True) -> tuple[list[Recording], list[np.ndarray], dict]:
    d = PROC / "enfwhu"
    cpath = ART / "gate0_enfwhu.json"
    ids = sorted(p.stem.replace("_ref", "") for p in (d / "H1_ref").glob("*.npy"))
    meta = json.loads(cpath.read_text()) if (cache and cpath.exists()) else {}
    recs, report = [], {"n_total": len(ids), "excluded": {}, "per_recording": {}}
    for rid in ids:
        ref = np.load(d / "H1_ref" / f"{rid}_ref.npy").astype(np.float64)
        aud = np.load(d / "H1" / f"{rid}.npy").astype(np.float64)
        n = min(ref.size, aud.size)
        ref, aud = ref[:n], aud[:n]
        if n < N:
            report["excluded"][rid] = f"shorter than {WIN_S} s ({n / FS:.1f} s)"
            continue
        ref = ref / _fund_amp(ref)
        aud = aud / (aud.std() + 1e-12)
        if rid in meta.get("per_recording", {}):
            h, rho = meta["per_recording"][rid]["h"], meta["per_recording"][rid]["rho_full"]
        else:
            h = enf.select_harmonic(aud, FS, F0)
            er = enf.stft_enf(ref, FS, F0, 1)
            ea = enf.stft_enf(aud, FS, F0, h)
            rho = float(enf.pearson(er, ea))
        report["per_recording"][rid] = {"h": int(h), "rho_full": rho, "dur_s": n / FS}
        if gate0 and rho < GATE0_MIN_RHO:
            report["excluded"][rid] = f"media ENF presence test failed (rho={rho:.2f})"
            continue
        recs.append(Recording(rid, ref.astype(np.float32), aud.astype(np.float32), int(h), rho))
    noise = []
    for p in sorted((d / "H0").glob("*.npy")):
        x = np.load(p).astype(np.float64)
        # H0 recordings carry no ENF by construction of the dataset; they are used as-is
        # (no notch filtering, which would create an unrealistically clean ENF band)
        noise.append((x / (x.std() + 1e-12)).astype(np.float32))
    report["n_included"] = len(recs)
    report["n_noise_files"] = len(noise)
    report["criterion"] = (f"full-length Pearson(ENF_media, ENF_ref) >= {GATE0_MIN_RHO} "
                           "(8 s STFT frames, 1 s hop, best of harmonics 1-3)")
    if cache and not cpath.exists():
        ART.mkdir(exist_ok=True)
        cpath.write_text(json.dumps(report, indent=1))
    return recs, noise, report


# ----------------------------------------------------------------------------- UPS model
def ups_sync_phase(ref: np.ndarray, wn_hz: float = 0.2, zeta: float = 0.707) -> np.ndarray:
    """Phase of an online UPS inverter PLL-synchronised to the main-bus voltage."""
    z = enf.analytic(ref.astype(np.float64), FS, F0, bw=2.0)
    th = np.unwrap(np.angle(z))
    wn = 2 * np.pi * wn_hz
    b, a = bilinear([2 * zeta * wn, wn ** 2], [1, 2 * zeta * wn, wn ** 2], fs=FS)
    # filter the deviation from the nominal ramp (type-2 loop tracks the ramp exactly)
    t = np.arange(th.size) / FS
    ramp = 2 * np.pi * F0 * t + th[0]
    dev = th - ramp
    return ramp + lfilter(b, a, dev - dev[0]) + dev[0]


def ups_battery_phase(n: int, rng: np.random.Generator, ppm: float = 50.0) -> np.ndarray:
    df = F0 * ppm * 1e-6 * rng.uniform(-1, 1)
    return 2 * np.pi * (F0 + df) * np.arange(n) / FS + rng.uniform(0, 2 * np.pi)


# ----------------------------------------------------------------------------- motor currents
def load_motor_currents(rl_fits: dict | None = None) -> list[dict]:
    """Real PLAID induction-motor clips, time-scaled 60->50 Hz and resampled to FS.

    The time scaling reinterprets the 30 kHz record as 25 kHz (factor 60/50), i.e. the same
    machine waveform on a 50 Hz system; amplitudes are untouched.  Returned currents are
    normalised by the clip's own source-voltage peak so the RL drop is per-unit.
    """
    out = []
    for p in sorted((PROC / "plaid").glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        if str(z["type"]) not in ("Air Conditioner", "Fridge", "Fan", "Washing Machine", "Vacuum"):
            continue
        i = z["i"].astype(np.float64)
        v = z["v"].astype(np.float64)
        fs_eff = 25000
        g = gcd(fs_eff, FS)
        i4 = resample_poly(i, FS // g, fs_eff // g)
        vpk = np.percentile(np.abs(v), 99.5)
        fit = (rl_fits or {}).get(p.stem)
        out.append({"id": p.stem, "type": str(z["type"]), "i_pu": i4 / vpk, "vpk": vpk,
                    "R": None if fit is None else fit["R"], "L": None if fit is None else fit["L"]})
    return out


def place_motor(m: dict, rng: np.random.Generator, kappa: float, R: float, L: float):
    """Insert a real inrush current into a window; continue steady state by tiling the
    last 10 cycles of the real record. Returns (i_pu (N,), drop_pu (N,))."""
    i = m["i_pu"]
    cyc = int(FS / F0)
    tail = i[-10 * cyc:]
    start = int(rng.integers(5 * FS, N - 10 * FS))
    full = np.zeros(N)
    seg = np.concatenate([i, np.tile(tail, (N // tail.size) + 2)])[: N - start]
    full[start:] = seg
    full *= kappa
    didt = np.gradient(full, 1 / FS)
    return full, R * full + L * didt


# ----------------------------------------------------------------------------- trials
def _noise(noise: list[np.ndarray], rng: np.random.Generator, n: int) -> np.ndarray:
    k = int(rng.integers(len(noise)))
    x = noise[k]
    if x.size <= n:
        x = np.tile(x, n // x.size + 1)
    s = int(rng.integers(0, x.size - n + 1))
    return x[s:s + n].astype(np.float64)


def _add_sensor_noise(x: np.ndarray, snr_db: float, noise, rng) -> np.ndarray:
    # signal power of a unit-amplitude fundamental = 0.5
    sig = 0.5
    return x + np.sqrt(sig / 10 ** (snr_db / 10)) * _noise(noise, rng, x.size)


def windows_for(rec: Recording, max_w: int = 9) -> list[int]:
    nw = min(max_w, rec.ref.size // N)
    return [k * N for k in range(nw)]


H1_WINDOWS_PER_REC = 3


def make_specs(recs: list[Recording], idx: list[int], rng: np.random.Generator,
               snrs_db=SNRS_DB, ups_mode: str = "sync", motor: dict | None = None,
               attack_branch: str = "C") -> list[dict]:
    """All non-overlapping 60 s windows give attack-free (H0) trials; the first
    ``H1_WINDOWS_PER_REC`` windows of every recording also give one attack trial per SNR."""
    specs = []
    for r in idx:
        for w, off in enumerate(windows_for(recs[r])):
            base = {"rec": r, "off": off, "ups": ups_mode, "seed": int(rng.integers(2 ** 31)),
                    "motor": motor, "branch": attack_branch}
            specs.append({**base, "y": 0, "snr": None, "donor": None, "doff": None})
            if w >= H1_WINDOWS_PER_REC:
                continue
            for s in snrs_db:
                d = int(rng.choice([j for j in idx if j != r] or [r]))
                doff = int(rng.integers(0, recs[d].ref.size - N + 1))
                specs.append({**base, "y": 1, "snr": s, "donor": d, "doff": doff,
                              "seed": int(rng.integers(2 ** 31))})
    return specs


def materialize(specs: list[dict], recs: list[Recording], noise: list[np.ndarray],
                motors: list[dict] | None = None) -> dict:
    B = len(specs)
    out = {k: np.empty((B, N), np.float64) for k in ("M", "C", "U", "media", "iC")}
    out["h_media"] = np.empty(B, int)
    out["y"] = np.array([s["y"] for s in specs])
    out["snr"] = np.array([np.nan if s["snr"] is None else s["snr"] for s in specs])
    for b, s in enumerate(specs):
        rng = np.random.default_rng(s["seed"])
        rec = recs[s["rec"]]
        ref = rec.ref[s["off"]:s["off"] + N].astype(np.float64)
        if s["ups"] == "sync":
            thU = ups_sync_phase(ref)
        else:
            thU = ups_battery_phase(N, rng)
        U = np.cos(thU)
        M = ref.copy()
        C = ref.copy()
        iC = np.zeros(N)
        if s.get("motor"):
            mt = s["motor"]
            m = motors[int(rng.integers(len(motors)))]
            R = m["R"] if m["R"] is not None else mt["R"]
            L = m["L"] if m["L"] is not None else mt["L"]
            iC, drop = place_motor(m, rng, mt["kappa"], R, L)
            C = C - drop
        if s["y"] == 1:
            dn = recs[s["donor"]]
            inj = dn.ref[s["doff"]:s["doff"] + N].astype(np.float64)
            g = np.sqrt(10 ** (s["snr"] / 10))  # both refs are unit-fundamental
            if s.get("branch", "C") == "C":
                C = C + g * inj
            elif s["branch"] == "M":
                M = M + g * inj
            media = dn.audio[s["doff"]:s["doff"] + N].astype(np.float64)
            h_media = dn.h
        else:
            media = rec.audio[s["off"]:s["off"] + N].astype(np.float64)
            h_media = rec.h
        out["M"][b] = _add_sensor_noise(M, ARM_SNR_DB["M"], noise, rng)
        out["C"][b] = _add_sensor_noise(C, ARM_SNR_DB["C"], noise, rng)
        out["U"][b] = _add_sensor_noise(U, ARM_SNR_DB["U"], noise, rng)
        out["media"][b] = media / (media.std() + 1e-12)
        out["h_media"][b] = h_media
        out["iC"][b] = iC
    return out


def split(n: int, seed: int, test_frac: float = 0.3, cal_frac: float = 0.3):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    nt = int(round(test_frac * n))
    test, train = p[:nt].tolist(), p[nt:].tolist()
    nc = int(round(cal_frac * len(train)))
    return train[nc:], train[:nc], test
