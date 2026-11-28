"""E5: controlled replay injection on real rolling-shutter optical ENF (zero-shot).

This is a *controlled replay-injection experiment on real rolling-shutter optical ENF*, not
a physical compromise of a camera.  Design (fixed before any E5 result was seen):

* Source: the single matched Zenodo 3549379 pair ``MOV1_20190505_110016A.mp4`` (optical ENF
  from rolling-shutter rows) + ``74852a0e021cL_tensiunator3_20190505_110029.wav`` (mains,
  1 kHz).  Gate 0 found the optical trace leads the mains file by 14 s
  (mains time = video time - 14 s), with 663 matched seconds.
* Time axis ``tau`` = mains-file time in seconds.  The overlap is partitioned into
  ``N_WIN = 11`` non-overlapping half-open windows ``[60k, 60k + 60)``, k = 0..10.  These 11
  windows are the complete optical evaluation source; none is used for training, tuning or
  threshold calibration (models and thresholds come from ENF-WHU fit / cal splits only).
* Optical media ENF is re-extracted with the observer's media framing (8 s frames, 1 s hop)
  at the Gate 0 read-out time ``T_ro`` (no re-estimation).  Frame j of window k covers
  mains time ``[60k + j, 60k + j + 8)`` = video time ``[60k + j + 14, 60k + j + 22)``.
* Arms: M and C are the window of the real Zenodo mains waveform (resampled to 400 Hz,
  normalised to unit fundamental) with independent real ENF-WHU H0 sensor noise, as in
  E1; U is the modelled PLL-synchronised UPS phase driven by the same mains window.
* Paired design: every window gives one genuine trial (H0: optical ENF + clean mains) and,
  *reusing the same base window*, one replay trial per SNR in {0, +10} dB (H1: the media is
  replaced by a donor recording and the donor's mains reference is imprinted on C).  Donors
  are drawn only from the seed's held-out ENF-WHU ``test`` recordings (disjoint from fit and
  cal).  ENF-WHU has no video, so donor media is audio ENF: H0 and H1 media differ in
  modality as well as in content (a confound recorded in the manifest and the paper).
* Five computational seeds change donor draws and sensor-noise draws only; they are not
  independent datasets.  Uncertainty is reported with the 11 windows as the effective n.
"""
from __future__ import annotations

import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from experiments import trials as T

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
RAW = ROOT / "data" / "raw" / "zenodo_enf_video"
VIDEO = "MOV1_20190505_110016A"
MAINS = "74852a0e021cL_tensiunator3_20190505_110029.wav"
VIDEO_FILE = VIDEO + ".mp4"
WIN_S = 60
N_WIN = 11
WINDOWS = [(WIN_S * k, WIN_S * (k + 1)) for k in range(N_WIN)]  # half-open [start, end)
E5_SNRS = [0, 10]
MEDIA_WIN_S = 8.0
N_FRAMES = int(WIN_S - MEDIA_WIN_S) + 1  # 53 frames per window, as the observer's media path
OPT_CACHE = ART / "e5_optical_enf_8s.npz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate0_alignment() -> dict:
    g = json.loads((ART / "gate0_report.json").read_text())["rolling_shutter"]
    # gate0 reports optical_lag_s = -lag, lag such that mains(t_video + lag) matches video(t_video)
    return {"T_ro_ms": float(g["T_ro_estimated_ms"]), "video_minus_mains_s": int(g["optical_lag_s"]),
            "n_matched_s": int(g["n_matched_s"])}


def optical_enf_8s(recompute: bool = False) -> dict:
    """Optical ENF with 8 s frames / 1 s hop, frame starts on the integer mains-time grid."""
    al = gate0_alignment()
    if OPT_CACHE.exists() and not recompute:
        z = np.load(OPT_CACHE)
        return {"tau_start": z["tau_start"], "enf": z["enf"], "peak_ratio": z["peak_ratio"], **al}
    from data_pipeline.gate0 import load_video, rolling_shutter_enf
    sig, pts, H, _ = load_video(VIDEO)
    lag = al["video_minus_mains_s"]
    tau_start = np.arange(0, WINDOWS[-1][1] - MEDIA_WIN_S + 1, 1.0)  # 0 .. 652
    t0 = float(tau_start[0] + lag)
    t1 = float(tau_start[-1] + lag) + 0.5
    tc, e, pk = rolling_shutter_enf(sig, pts, H, al["T_ro_ms"] / 1e3, win_s=MEDIA_WIN_S, hop_s=1.0,
                                    t0=t0, t1=t1)
    assert e.size == tau_start.size, (e.size, tau_start.size)
    np.savez(OPT_CACHE, tau_start=tau_start, enf=e, peak_ratio=pk, video_t_start=tc - MEDIA_WIN_S / 2)
    return {"tau_start": tau_start, "enf": e, "peak_ratio": pk, **al}


def load_mains_400() -> np.ndarray:
    x, fs = sf.read(RAW / MAINS)
    x = np.asarray(x, np.float64)
    g = gcd(int(fs), T.FS)
    y = resample_poly(x, T.FS // g, int(fs) // g)
    return y / T._fund_amp(y)


def window_media(opt: dict, k: int) -> np.ndarray:
    a = WINDOWS[k][0]
    idx = np.searchsorted(opt["tau_start"], a)
    tr = opt["enf"][idx: idx + N_FRAMES]
    assert tr.size == N_FRAMES and opt["tau_start"][idx] == a
    return tr


def check_disjoint(windows=WINDOWS) -> bool:
    for (a0, b0), (a1, b1) in zip(windows[:-1], windows[1:]):
        if not (a0 < b0 <= a1 < b1):
            return False
    return True


def make_specs(test_idx: list[int], recs: list[T.Recording], seed: int) -> list[dict]:
    """Paired E5 specs for one seed: per window one H0 and one H1 per SNR (same base window)."""
    rng = np.random.default_rng(seed + 17)
    specs = []
    for k, (a, b) in enumerate(WINDOWS):
        specs.append({"window": k, "interval_s": [a, b], "y": 0, "snr": None, "donor": None, "doff": None,
                      "pair_id": f"w{k:02d}", "seed": int(rng.integers(2 ** 31))})
        for s in E5_SNRS:
            d = int(rng.choice(test_idx))
            doff = int(rng.integers(0, recs[d].ref.size - T.N + 1))
            specs.append({"window": k, "interval_s": [a, b], "y": 1, "snr": s, "donor": d, "doff": doff,
                          "pair_id": f"w{k:02d}", "seed": int(rng.integers(2 ** 31))})
    return specs


def materialize(specs, mains: np.ndarray, opt: dict, recs, noise) -> dict:
    B = len(specs)
    out = {k: np.empty((B, T.N), np.float64) for k in ("M", "C", "U", "media", "iC")}
    out["media_enf"] = np.full((B, N_FRAMES), np.nan)
    out["h_media"] = np.ones(B, int)
    out["y"] = np.array([s["y"] for s in specs])
    out["snr"] = np.array([np.nan if s["snr"] is None else s["snr"] for s in specs])
    for b, s in enumerate(specs):
        rng = np.random.default_rng(s["seed"])
        a = s["interval_s"][0] * T.FS
        ref = mains[a:a + T.N].copy()
        assert ref.size == T.N
        U = np.cos(T.ups_sync_phase(ref))
        M, C = ref.copy(), ref.copy()
        if s["y"] == 1:
            dn = recs[s["donor"]]
            inj = dn.ref[s["doff"]:s["doff"] + T.N].astype(np.float64)
            C = C + np.sqrt(10 ** (s["snr"] / 10)) * inj
            med = dn.audio[s["doff"]:s["doff"] + T.N].astype(np.float64)
            out["media"][b] = med / (med.std() + 1e-12)
            out["h_media"][b] = dn.h
        else:
            out["media"][b] = 0.0
            out["media_enf"][b] = window_media(opt, s["window"])
        out["M"][b] = T._add_sensor_noise(M, T.ARM_SNR_DB["M"], noise, rng)
        out["C"][b] = T._add_sensor_noise(C, T.ARM_SNR_DB["C"], noise, rng)
        out["U"][b] = T._add_sensor_noise(U, T.ARM_SNR_DB["U"], noise, rng)
        out["iC"][b] = 0.0
    return out


def wilson(p: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion with (possibly effective, non-integer) n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))
