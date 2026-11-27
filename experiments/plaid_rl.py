"""Identify source-side series R, L from real PLAID voltage/current pairs.

For every downloaded PLAID clip the harmonic-source + RL EKF (``models.ekf.ekf_source_rl``)
is run on the 6 kHz-decimated real waveforms.  The identified (R, L) of the building
wiring behind each outlet are written to ``artifacts/plaid_rl_fits.json`` and later used to
drop real motor inrush currents across the camera-branch impedance (experiment E2).

Outputs also include, per clip, the innovation energy with and without the RL term
(i.e. how much of the voltage transient the circuit physics explains).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from models.ekf import ekf_source_rl

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "plaid"
ART = ROOT / "artifacts"
FS_IN, FS = 30000, 6000
INDUCTIVE = {"Air Conditioner", "Fridge", "Fan", "Washing Machine", "Vacuum"}


def load_clips(max_s: float = 3.9):
    clips = []
    for p in sorted(PROC.glob("*.npz")):
        z = np.load(p)
        n = int(max_s * FS_IN)
        if z["i"].size < n:
            continue
        i = resample_poly(z["i"][:n].astype(np.float64), 1, FS_IN // FS)
        v = resample_poly(z["v"][:n].astype(np.float64), 1, FS_IN // FS)
        clips.append({"id": p.stem, "type": str(z["type"]), "loc": str(z["location"]), "i": i, "v": v})
    return clips


def run(clips=None, use_rl: bool = True):
    clips = clips or load_clips()
    V = np.stack([c["v"] for c in clips])
    I = np.stack([c["i"] for c in clips])
    D = np.gradient(I, 1 / FS, axis=1)
    if not use_rl:
        I = np.zeros_like(I); D = np.zeros_like(D)
    res = ekf_source_rl(V, I, D, FS, 60.0, r=0.25)
    return clips, res


def main():
    clips, res = run()
    _, res0 = run(clips, use_rl=False)
    T = res["state"].shape[1]
    tail = slice(int(0.8 * T), T)
    fits = {}
    for k, c in enumerate(clips):
        R = float(np.median(res["state"][k, tail, -2]))
        L = float(np.median(res["state"][k, tail, -1])) * 1e-3
        i = c["i"]
        onset = int(np.argmax(np.abs(i) > 0.2 * np.abs(i).max()))
        win = slice(onset, min(onset + int(0.5 * FS), T))  # inrush half-second
        e_rl = float(np.mean(res["innov"][k, win] ** 2))
        e_no = float(np.mean(res0["innov"][k, win] ** 2))
        fits[c["id"]] = {"identifiable": bool(np.abs(i).max() >= 5.0 and 0.0 < R < 5.0),"type": c["type"], "location": c["loc"], "inductive": c["type"] in INDUCTIVE,
                         "R": R, "L": L, "i_peak": float(np.abs(i).max()),
                         "i_rms_tail": float(np.sqrt(np.mean(i[-FS // 2:] ** 2))),
                         "innov_mse_inrush_rl": e_rl, "innov_mse_inrush_no_rl": e_no}
    ART.mkdir(exist_ok=True)
    (ART / "plaid_rl_fits.json").write_text(json.dumps(fits, indent=1))
    good = [f for f in fits.values() if f["identifiable"]]
    Rs = np.array([f["R"] for f in good]); Ls = np.array([f["L"] for f in good])
    print(f"identifiable clips (i_peak >= 5 A, 0 < R < 5 ohm): {len(good)}")
    print(f"{len(fits)} clips  R median {np.median(Rs):.3f} ohm  IQR {np.percentile(Rs, [25, 75])}")
    print(f"L median {np.median(Ls) * 1e3:.3f} mH  IQR {np.percentile(Ls, [25, 75]) * 1e3}")
    ratio = np.array([f["innov_mse_inrush_rl"] / f["innov_mse_inrush_no_rl"] for f in fits.values()
                      if f["inductive"] and f["identifiable"]])
    print(f"inductive inrush innovation energy ratio RL/noRL median {np.median(ratio):.3f}")


if __name__ == "__main__":
    main()
