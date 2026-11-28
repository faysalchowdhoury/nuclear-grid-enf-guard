"""CRLB on ENF frequency estimation -- analytic bound and verification on real carriers.

Bound (single real tone, unknown amplitude/phase/frequency, white noise):

    Var(f_hat) >= 6 fs^2 / ((2 pi)^2 * SNR * N (N^2 - 1)),
    with the effective real-tone SNR = A^2 / (4 sigma^2) (equivalent to Kay 1993, eq. 3.41)

For K arms observing the same bus frequency with independent noise, the Fisher
information adds:  CRLB_K = (sum_k 1/CRLB_k)^-1  (= CRLB_1 / K for equal SNR).

Verification (no synthetic carriers): real ENF-WHU mains references (H1_ref) are the
carriers; real ENF-free H0 recordings (mains band removed) are the noise.  For each SNR
the frequency of 1-s segments is estimated with the periodogram-MLE (zero-padded peak +
local parabolic refinement) on the noisy carrier and compared with the estimate on the
clean carrier; the empirical variance is compared with the CRLB at the *measured*
in-band SNR.  K-arm fusion averages the per-arm estimates over K independent noise draws.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from models.enf import crlb_freq_var, tone_snr

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FS = 400.0


def mle_freq(x: np.ndarray, fs: float, f0: float = 50.0) -> float:
    """Single-tone ML frequency: maximise |DTFT| near f0 (coarse grid + Brent refinement)."""
    n = x.size
    t = np.arange(n) / fs
    xc = x - x.mean()

    def negp(f):
        return -np.abs(np.dot(xc, np.exp(-2j * np.pi * f * t))) ** 2

    g = np.linspace(f0 - 1, f0 + 1, 81)
    k = int(np.argmin([negp(f) for f in g]))
    r = minimize_scalar(negp, bounds=(g[max(k - 1, 0)], g[min(k + 1, 80)]), method="bounded",
                        options={"xatol": 1e-7})
    return float(r.x)


def verify(recs, noise, seg_s: float = 1.0, snrs_db=(0, 5, 10, 15, 20, 25, 30), n_seg: int = 300,
           Ks=(1, 2, 3), seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = int(seg_s * FS)
    out = {"seg_s": seg_s, "N": n, "fs": FS, "rows": []}
    for snr_db in snrs_db:
        errs = {K: [] for K in Ks}
        snr_meas = []
        for _ in range(n_seg):
            r = recs[int(rng.integers(len(recs)))].ref
            s = int(rng.integers(0, r.size - n))
            clean = r[s:s + n].astype(np.float64)
            f_ref = mle_freq(clean, FS)
            ests = []
            for k in range(max(Ks)):
                nz = noise[int(rng.integers(len(noise)))]
                o = int(rng.integers(0, nz.size - n))
                w = nz[o:o + n].astype(np.float64)
                sig = 0.5  # unit-amplitude fundamental
                x = clean + np.sqrt(sig / 10 ** (snr_db / 10)) * w
                if k == 0:
                    # measured effective in-band SNR A^2/(4 sigma^2) (local noise PSD)
                    snr_meas.append(tone_snr(x, FS, 50.0))
                ests.append(mle_freq(x, FS))
            for K in Ks:
                errs[K].append(np.mean(ests[:K]) - f_ref)
        snr_eff = float(np.median(snr_meas))
        row = {"snr_db_wideband": snr_db, "snr_inband_measured": snr_eff,
               "crlb_var": float(crlb_freq_var(snr_eff, n, FS))}
        for K in Ks:
            e = np.asarray(errs[K])
            mad = float(np.median(np.abs(e - np.median(e))))
            row[f"var_emp_K{K}"] = float(np.var(e))
            row[f"var_robust_K{K}"] = (1.4826 * mad) ** 2  # Gaussian-consistent MAD^2
            row[f"crlb_var_K{K}"] = row["crlb_var"] / K
            row[f"efficiency_K{K}"] = row["crlb_var"] / K / float(np.var(e))
            row[f"efficiency_robust_K{K}"] = row["crlb_var"] / K / row[f"var_robust_K{K}"]
            row[f"excess_kurtosis_K{K}"] = float(np.mean((e - e.mean()) ** 4) / np.var(e) ** 2 - 3)
        row["robust_var_ratio_K1_over_K3"] = row["var_robust_K1"] / row["var_robust_K3"]
        out["rows"].append(row)
    return out


def main():
    from experiments.trials import load_enfwhu
    recs, noise, _ = load_enfwhu()
    res = verify(recs, noise)
    ART.mkdir(exist_ok=True)
    (ART / "theory_crlb.json").write_text(json.dumps(res, indent=1))
    for r in res["rows"]:
        print({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in r.items()
               if k.startswith(("snr", "efficiency", "robust", "excess"))})


if __name__ == "__main__":
    main()
