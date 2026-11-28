"""Trial-level audit of two seed-dependent observations (descriptive; no causal claim is made
unless the arrays below establish it).

1. CRLB floor per seed and SNR: distribution of the per-trial detectability d (``floor_d``) of
   the ideal rigidity detector, and which trials drive a non-zero floor.
2. Spectral kurtosis vs. the observer at -20 dB: per-seed MDR, how the misses overlap, and the
   media-ENF quality (rho media-M) of the attacked trials each method misses.

Writes ``artifacts/anomaly_audit.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
SEEDS = [42, 101, 202, 303, 404]


def load(seed):
    D = dict(np.load(ART / "cache" / f"seed{seed}.npz", allow_pickle=True))
    return {k: D[k].item() if D[k].dtype == object and D[k].shape == () else D[k] for k in D}


def main():
    per = json.loads((ART / "results_per_seed.json").read_text())
    z = norm.ppf(0.99)
    out = {"floor": {}, "sk_vs_ours_m20": {}}
    for s in SEEDS:
        t = load(s)["test"]
        r = per[str(s)]
        fl = {}
        for snr in (-20, -15, -10, -5):
            m = (t["y"] == 1) & (t["snr"] == snr)
            d = t["floor_d"][m]
            p = norm.cdf(z - d)
            top = np.argsort(-p)[:3]
            fl[str(snr)] = {"mdr_floor": float(p.mean()), "n": int(m.sum()),
                            "d_quantiles": np.percentile(d, [0, 10, 50, 90]).round(2).tolist(),
                            "n_trials_d_below_z": int((d < z).sum()),
                            "top3_trial_miss_prob": p[top].round(3).tolist(),
                            "top3_rec_donor": [[int(t["rec"][m][i]), int(t["donor"][m][i])] for i in top]}
        out["floor"][str(s)] = fl
        # SK vs observer at -20 dB: per-trial misses from the stored thresholds are not cached, so
        # recompute ranks with the per-seed thresholds re-derived from calibration scores.
        cal = load(s)["cal"]
        th_sk = float(np.quantile(cal["sk"], 0.99))
        m = (t["y"] == 1) & (t["snr"] == -20)
        miss_sk = t["sk"][m] <= th_sk
        rho = t["rho_media_M"][m]
        out["sk_vs_ours_m20"][str(s)] = {
            "mdr_sk": r["spectral_kurtosis"]["mdr_-20"], "mdr_ours": r["ours_full_K3"]["mdr_-20"],
            "auc_sk": r["spectral_kurtosis"]["auc_-20"], "auc_ours": r["ours_full_K3"]["auc_-20"],
            "pfa_sk": r["spectral_kurtosis"]["pfa"], "pfa_ours": r["ours_full_K3"]["pfa"],
            "mdr_at_pfa1_sk": r["spectral_kurtosis"]["mdr_at_pfa1_-20"],
            "mdr_at_pfa1_ours": r["ours_full_K3"]["mdr_at_pfa1_-20"],
            "sk_threshold": th_sk,
            "sk_cal_h0_quantiles": np.percentile(cal["sk"], [50, 90, 99, 100]).round(3).tolist(),
            "sk_test_h0_quantiles": np.percentile(t["sk"][t["y"] == 0], [50, 90, 99, 100]).round(3).tolist(),
            "median_rho_media_M_sk_missed": float(np.median(rho[miss_sk])) if miss_sk.any() else None,
            "median_rho_media_M_sk_detected": float(np.median(rho[~miss_sk])) if (~miss_sk).any() else None,
        }
    out["note"] = ("Descriptive only. A mechanism is asserted in the paper only if these arrays "
                   "establish it; otherwise the seed dependence is reported as observed.")
    (ART / "anomaly_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
