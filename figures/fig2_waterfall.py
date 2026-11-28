"""Fig. 2 - Log-scale missed-detection waterfall and CRLB-implied floor.

(a) MDR at P_FA = 1% vs. injection SNR, mean over five seeds with min-max band.  Zero
    MDRs are drawn at the resolution floor 1/n_H1 (open markers).  The dashed curve is the
    MDR of an ideal matched-filter rigidity detector on arm C vs. M whose frequency
    estimates sit exactly at the CRLB (Gaussian approximation).
(b) Ablations of the observer at three SNRs.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from figures import style as S

KEYS = [("nagothu", "nagothu"), ("cnn1d", "cnn"), ("spectral_kurtosis", "sk"), ("ours_full_K3", "ours")]
ABL = [("ours_full_K3", "Full ($K$=3)"), ("ours_K2_MC", "$K$=2 (M, C)"),
       ("ours_no_scattering", "no scattering"), ("ours_rigidity_scattering_only", "no media check"),
       ("ours_analytic_rigidity", "training-free rigidity")]


def main():
    S.apply()
    R = json.loads((S.ART / "results_summary.json").read_text())
    M = R["metrics"]
    snrs = R["snrs_db"]
    nh1 = R["metrics"]["n_trials"]["test"]["mean"] - R["metrics"]["n_trials"]["test_h0"]["mean"]
    floor_res = 1.0 / (nh1 / len(snrs) * len(R["seeds"]))
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.32))
    ax = axs[0]
    for key, sty in KEYS:
        st = S.METHOD_STYLE[sty]
        mu = np.array([M[key][f"mdr_{s}"]["mean"] for s in snrs])
        lo = np.array([min(M[key][f"mdr_{s}"]["per_seed"]) for s in snrs])
        hi = np.array([max(M[key][f"mdr_{s}"]["per_seed"]) for s in snrs])
        mu_c = np.maximum(mu, floor_res)
        ax.fill_between(snrs, np.maximum(lo, floor_res), np.maximum(hi, floor_res), color=st["color"],
                        alpha=0.13, lw=0)
        pfa = 100 * M[key]["pfa"]["mean"]
        ax.plot(snrs, mu_c, color=st["color"], lw=1.6, label=f"{st['label']}  [achieved $P_{{FA}}$ {pfa:.1f}%]")
        for x, m, y in zip(snrs, mu, mu_c):
            ax.plot(x, y, st["marker"], color=st["color"], ms=5, mfc="white" if m == 0 else st["color"],
                    mec=st["color"], mew=1.1)
    fl = np.array([M["crlb_floor"][f"mdr_{s}"]["mean"] for s in snrs])
    ax.plot(snrs, np.maximum(fl, floor_res), color=S.C_FLOOR, lw=1.3, ls="--",
            label="CRLB floor, ideal rigidity detector")
    ax.axhline(floor_res, color="#bbbbbb", lw=0.6, ls=":")
    ax.text(snrs[-1], floor_res * 0.78, "resolution $1/n_{H_1}$ (open = 0 misses)", fontsize=6.0,
            color=S.INK2, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_ylim(floor_res * 0.55, 1.15)
    ax.set_xticks(snrs)
    ax.set_xlabel("Attacker injection SNR (dB)")
    ax.set_ylabel("Missed-detection rate (target $P_{FA}$=1%)")
    ax.set_title("(a) Detection waterfall, 5 seeds", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=1, fontsize=6.3, frameon=False)
    # (b) ablation dot plot
    ax = axs[1]
    sel = [-20, 0, 10]
    cols = ["#9cc2ee", "#257de0", "#1a4b8c"]
    y = np.arange(len(ABL))
    for j, (s, c) in enumerate(zip(sel, cols)):
        v = [M[k][f"mdr_{s}"]["mean"] for k, _ in ABL]
        e = [M[k][f"mdr_{s}"]["std"] for k, _ in ABL]
        ax.errorbar(v, y + (j - 1) * 0.22, xerr=e, fmt="o", color=c, ms=4.5, lw=0.9, capsize=1.5,
                    label=f"{s:+d} dB")
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in ABL], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("MDR at $P_{FA}$=1% (mean $\\pm$ s.d.)")
    ax.set_title("(b) Observer ablations", loc="left")
    ax.legend(loc="lower right", fontsize=6.4, title="SNR", title_fontsize=6.4)
    S.save(fig, "fig2_crlb_mdr_waterfall.png")


if __name__ == "__main__":
    main()
