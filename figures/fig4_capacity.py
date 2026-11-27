"""Fig. 4 - Filled-area covert-PLC capacity envelope and filter-design nomogram."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from figures import style as S
from theory import capacity as C

SEQ = ["#cfe0f7", "#9cc2ee", "#5f9de4", "#257de0", "#1a5aa6"]  # one hue, light -> dark
SCEN = {
    "regulated_tx_residential_noise": ("TX $-50$ dBm/Hz, residential $N(f)$", S.C_OURS, "-"),
    "regulated_tx_industrial_noise": ("TX $-50$ dBm/Hz, industrial $N(f)$+20 dB", S.C_OURS, "--"),
    "unconstrained_tx_residential_noise": ("TX $-30$ dBm/Hz, residential $N(f)$", S.C_NAG, "-"),
    "unconstrained_tx_industrial_noise": ("TX $-30$ dBm/Hz, industrial $N(f)$+20 dB", S.C_NAG, "--"),
}
KW = {
    "regulated_tx_residential_noise": dict(tx_dbm_hz=-50.0, industrial_db=0.0),
    "regulated_tx_industrial_noise": dict(tx_dbm_hz=-50.0, industrial_db=20.0),
    "unconstrained_tx_residential_noise": dict(tx_dbm_hz=-30.0, industrial_db=0.0),
    "unconstrained_tx_industrial_noise": dict(tx_dbm_hz=-30.0, industrial_db=20.0),
}


def main():
    S.apply()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.42))
    # (a) filled capacity density envelope vs frequency, d = 100 m
    ax = axs[0]
    fm = C.F / 1e6
    As = [0, 20, 40, 60]
    for A, col in zip(As, SEQ[::-1]):
        dens = C.capacity_density(A, d_m=100, **KW["regulated_tx_residential_noise"])
        tot = C.capacity_bps(A, d_m=100, **KW["regulated_tx_residential_noise"])
        lab = f"$A$={A} dB: {tot / 1e6:.3g} Mb/s" if tot >= 1e5 else f"$A$={A} dB: {tot / 1e3:.3g} kb/s"
        ax.fill_between(fm, 0, dens, color=col, lw=0, zorder=2, label=lab)
        ax.plot(fm, dens, color="white", lw=0.8, zorder=3)
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.0, borderaxespad=0.2)
    ax.set_xlim(2, 30); ax.set_ylim(0, 19)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("$\\log_2(1+S|H|^2/N)$  (b/s/Hz)")
    ax.set_title("(a) Capacity density, $d$=100 m", loc="left")
    # (b) total capacity vs filter attenuation
    ax = axs[1]
    Ag = np.linspace(0, 160, 321)
    for k, (lab, col, ls) in SCEN.items():
        cap = [C.capacity_bps(a, d_m=100, **KW[k]) for a in Ag]
        lw = 3.2 if k == "regulated_tx_residential_noise" else 1.4
        ax.semilogy(Ag, cap, color=col, ls=ls, lw=lw, label=lab, alpha=0.55 if lw > 2 else 1.0)
    ax.axhline(32, color=S.C_FLOOR, lw=0.9, ls=":")
    ax.text(2, 45, "$R_{\\mathrm{cmd}}$ = 32 b/s (ENF set-point stream)", fontsize=6.4, color=S.INK2)
    ax.axvspan(40, 60, color="#eeeeee", zorder=0)
    ax.text(50, 3e-3, "typical\nEMI filter", ha="center", fontsize=6.2, color=S.INK2)
    ax.set_xlim(0, 160); ax.set_ylim(1e-4, 3e9)
    ax.set_xlabel("Filter attenuation $A$ (dB)")
    ax.set_ylabel("Covert capacity $C(A)$ (b/s)")
    ax.set_title("(b) Capacity vs. attenuation", loc="left")
    # (c) nomogram: A_min vs distance
    ax = axs[2]
    dg = np.linspace(10, 500, 50)
    for k, (lab, col, ls) in SCEN.items():
        am = [C.min_attenuation(d_m=d, **KW[k]) for d in dg]
        lw = 3.2 if k == "regulated_tx_residential_noise" else 1.4
        ax.plot(dg, am, color=col, ls=ls, lw=lw, label=lab, alpha=0.55 if lw > 2 else 1.0)
    ax.axhspan(40, 60, color="#eeeeee", zorder=0)
    ax.text(255, 50, "typical EMI filter (40-60 dB)", ha="center", va="center", fontsize=6.2, color=S.INK2)
    ax.text(255, 128, "solid blue = dashed orange\n(+20 dB TX offsets +20 dB noise)", ha="center",
            fontsize=5.9, color=S.INK2)
    ax.set_xlabel("Injector-to-camera cable length $d$ (m)")
    ax.set_ylabel("$A_{\\min}$ for $C<R_{\\mathrm{cmd}}$ (dB)")
    ax.set_title("(c) Filter-design nomogram", loc="left")
    ax.set_xlim(10, 500)
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.24), fontsize=6.8)
    S.save(fig, "fig4_shannon_filter_attenuation.png")


if __name__ == "__main__":
    main()
