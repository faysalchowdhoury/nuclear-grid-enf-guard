"""Gate 0 feasibility checks, run before any benchmark.

1. Sample-rate alignment: every source's native rate and the integer/rational
   resampling path to the common analysis rate.
2. Rolling-shutter row read-out timing: the read-out time T_ro of the real Zenodo
   video is *estimated from the data* by maximising the 100 Hz (2 x 50 Hz) flicker
   peak of the non-uniformly sampled row-luminance signal
   (t[n, r] = pts[n] + r * T_ro / H).  The extracted optical ENF is then matched against
   the real mains recording with a lag search; the recovered lag is compared with the
   file-name timestamps.
3. Multi-channel phase coherence: magnitude-squared coherence and ENF correlation between
   the real channels that are later used as arms / media (mains reference vs. audio for
   ENF-WHU; mains vs. optical vs. audio track for the video).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import coherence

from models import enf

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
ART = ROOT / "artifacts"
VIDEO = "MOV1_20190505_110016A"
REF = "74852a0e021cL_tensiunator3_20190505_110029.wav"
NOMINAL_LAG_S = 13.0  # 11:00:29 (mains) - 11:00:16 (video), from file names


def load_video(stem: str = VIDEO, row_group: int = 8):
    d = PROC / "video" / stem
    rm = np.load(d / "rows.npy", mmap_mode="r")  # (n, 720, COLS) uint16, memory-mapped
    rows = np.concatenate([rm[i:i + 2000].astype(np.float32).mean(-1) for i in range(0, rm.shape[0], 2000)])
    pts = np.load(d / "pts.npy")
    n, H = rows.shape
    rows = rows[:, : H // row_group * row_group].reshape(n, -1, row_group).mean(-1)
    # remove static scene: subtract a 1-s centred moving average per row (per frame index)
    k = 31
    ker = np.ones(k) / k
    base = np.apply_along_axis(lambda c: np.convolve(np.pad(c, k // 2, mode="edge"), ker, "valid"), 0, rows)
    sig = rows - base
    sig = sig / (sig.std() + 1e-9)
    audio = np.load(d / "audio_1k.npy")
    return sig, pts, H, audio


def _dtft_power(sig, t, freqs):
    # sig, t: flattened samples; freqs: (F,)
    E = np.exp(-2j * np.pi * np.outer(freqs, t))
    return np.abs(E @ (sig - sig.mean())) ** 2


def rolling_shutter_enf(sig, pts, H, T_ro, win_s=4.0, hop_s=1.0, t0=None, t1=None,
                        fgrid=np.linspace(99.0, 101.0, 201)):
    n, R = sig.shape
    rt = (np.arange(R) + 0.5) / R * T_ro  # row-group centre times within readout
    tt = pts[:, None] + rt[None, :]
    t0 = pts[0] if t0 is None else t0
    t1 = pts[-1] - win_s if t1 is None else t1
    starts = np.arange(t0, t1, hop_s)
    out, pk = [], []
    for s in starts:
        m = (pts >= s) & (pts < s + win_s)
        P = _dtft_power(sig[m].ravel(), tt[m].ravel() - s, fgrid)
        k = int(np.argmax(P))
        kk = min(max(k, 1), len(fgrid) - 2)
        a, b, c = P[kk - 1], P[kk], P[kk + 1]
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append((fgrid[kk] + d * (fgrid[1] - fgrid[0])) / 2.0)
        pk.append(P.max() / np.median(P))
    return starts + win_s / 2, np.asarray(out), np.asarray(pk)


def estimate_tro(sig, pts, H, grid_ms=np.arange(5.0, 33.5, 0.5), span_s=60.0):
    scores = []
    for T in grid_ms:
        _, _, pk = rolling_shutter_enf(sig, pts, H, T / 1e3, t1=pts[0] + span_s)
        scores.append(float(np.median(pk)))
    return float(grid_ms[int(np.argmax(scores))]), list(map(float, grid_ms)), scores


def lag_match(e_a, t_a, e_b, t_b, max_lag=40):
    """Best integer-second lag aligning ENF traces (b shifted by lag relative to a)."""
    best = (-2, 0)
    ia = {int(round(t)): v for t, v in zip(t_a, e_a)}
    for lag in range(-max_lag, max_lag + 1):
        pairs = [(ia[int(round(t)) + lag], v) for t, v in zip(t_b, e_b) if int(round(t)) + lag in ia]
        if len(pairs) < 60:
            continue
        p = np.asarray(pairs)
        r = float(enf.pearson(p[:, 0], p[:, 1]))
        if r > best[0]:
            best = (r, lag, len(pairs))
    return best


def main():
    rep = {"sample_rates": {}, "rolling_shutter": {}, "coherence": {}}
    prov = json.loads((ART / "data_provenance.json").read_text())["datasets"]
    # 1. sample-rate alignment -------------------------------------------------------------
    wh = prov["ENF-WHU"]["files"]
    fs_ref = sorted({v["fs_native"] for k, v in wh.items() if k.startswith("H1_ref/")})
    fs_aud = sorted({v["fs_native"] for k, v in wh.items() if k.startswith("H1/")})
    fs_h0 = sorted({v["fs_native"] for k, v in wh.items() if k.startswith("H0/")})
    rep["sample_rates"]["ENF-WHU"] = {"H1_ref": fs_ref, "H1": fs_aud, "H0": fs_h0, "analysis_fs": 400,
                                      "integer_decimation": all(f % 400 == 0 for f in fs_ref + fs_aud + fs_h0)}
    zfs = sf.info(RAW / "zenodo_enf_video" / REF).samplerate
    rep["sample_rates"]["Zenodo-mains"] = {"fs": zfs}
    rep["sample_rates"]["PLAID"] = {"fs": 30000, "analysis_fs": 6000, "integer_decimation": True,
                                    "time_scaled_fs_for_50Hz": 25000}
    # 2. rolling shutter -------------------------------------------------------------------
    sig, pts, H, audio = load_video()
    dts = np.diff(pts)
    T_ro, grid, scores = estimate_tro(sig, pts, H)
    tv, ev, pkv = rolling_shutter_enf(sig, pts, H, T_ro / 1e3)
    x, fs = sf.read(RAW / "zenodo_enf_video" / REF)
    em = enf.stft_enf(x, fs, 50.0, 1, win_s=4.0, hop_s=1.0)
    tm = np.arange(em.size) * 1.0 + 2.0
    # video t=0 at 11:00:16, mains t=0 at 11:00:29  => mains time = video time - 13 s
    rho, lag, npair = lag_match(em, tm, ev, tv)
    # audio track of the video (1 kHz): ENF via best harmonic
    ha = enf.select_harmonic(audio[: 120 * 1000], 1000, 50.0, hmax=4)
    ea = enf.stft_enf(audio, 1000, 50.0, ha, win_s=4.0, hop_s=1.0)
    ta = np.arange(ea.size) + 2.0
    rho_a, lag_a, _ = lag_match(em, tm, ea, ta)
    rep["rolling_shutter"] = {
        "video": VIDEO, "frames": int(len(pts)), "duration_s": float(pts[-1] - pts[0]),
        "frame_interval_mean_ms": float(dts.mean() * 1e3), "frame_interval_std_ms": float(dts.std() * 1e3),
        "variable_frame_rate": bool(dts.std() > 1e-4),
        "T_ro_estimated_ms": T_ro, "T_ro_grid_ms": grid, "T_ro_score": scores,
        "optical_enf_vs_mains_rho": rho, "optical_lag_s": -lag, "nominal_lag_s": NOMINAL_LAG_S,
        "n_matched_s": npair,
        "audio_track_harmonic": int(ha), "audio_enf_vs_mains_rho": rho_a, "audio_lag_s": -lag_a,
    }
    np.savez(ART / "video_enf_traces.npz", t_video=tv, enf_video=ev, t_mains=tm, enf_mains=em,
             t_audio=ta, enf_audio=ea, lag=lag, lag_audio=lag_a)
    # 3. multi-channel coherence on ENF-WHU (real ref vs real audio) ---------------------------
    from experiments.trials import load_enfwhu
    recs, noise, g0 = load_enfwhu(gate0=False, cache=True)  # reuse the benchmark's inclusion cache
    msc = []
    for r in recs:
        if r.rho_full < 0.5:
            continue
        f, C = coherence(r.ref, r.audio, fs=400, nperseg=4096)
        band = np.abs(f - 50 * r.h) < 0.6 if r.h * 50 < 200 else np.abs(f - 50) < 0.6
        msc.append(float(C[band].max()))
    rep["coherence"]["ENF-WHU_ref_vs_audio_MSC_at_ENF"] = {
        "median": float(np.median(msc)), "p10": float(np.percentile(msc, 10)), "n": len(msc)}
    rhos = np.array([r.rho_full for r in recs])
    rep["coherence"]["ENF-WHU_media_ref_rho"] = {"median": float(np.median(rhos)),
                                                 "frac_ge_0.5": float(np.mean(rhos >= 0.5)), "n": int(rhos.size)}
    rep["gate0_pass"] = bool(rep["sample_rates"]["ENF-WHU"]["integer_decimation"] and rho > 0.5
                             and abs(-lag - NOMINAL_LAG_S) <= 3)
    (ART / "gate0_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep["rolling_shutter"].items() if "grid" not in k and "score" not in k},
                     indent=1))
    print(json.dumps(rep["coherence"], indent=1), "\nGATE0 PASS:", rep["gate0_pass"])


if __name__ == "__main__":
    main()
