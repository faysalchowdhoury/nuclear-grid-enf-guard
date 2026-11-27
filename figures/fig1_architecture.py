"""Fig. 1 - Three-arm rigidity & dual-branch state-space block diagram (vertical flow)."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from figures import style as S

BLUE_F, BLUE_E = "#EAF2FC", "#257de0"
ORNG_F, ORNG_E = "#FDEEE5", "#c8561c"
GREY_F, GREY_E = "#F4F4F4", "#777777"
VIOL_F, VIOL_E = "#EFEBFC", "#6a4ce2"


def box(ax, x, y, w, h, title, body=None, fc=GREY_F, ec=GREY_E, fs=7.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x, y + h * 0.18, title, ha="center", va="center", fontsize=fs, weight="bold", color=S.INK)
        ax.text(x, y - h * 0.2, body, ha="center", va="center", fontsize=fs - 1.0, color="#333333",
                linespacing=1.15)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, weight="bold", color=S.INK)


def arrow(ax, p, q, color="#555555", style="-|>", lw=0.9, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    S.apply()
    fig = plt.figure(figsize=(7.16, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # top: plant electrical topology / threat
    box(ax, 0.5, 0.955, 0.62, 0.05, "Bulk grid ENF  $\\theta(t)=2\\pi\\int f_{\\mathrm{ENF}}(\\tau)d\\tau$",
        fc="#FFFFFF", ec="#999999", fs=8.2)
    # three arms as rigid triangle (left-centre inset)
    tri = [(0.5, 0.875), (0.37, 0.79), (0.63, 0.79)]
    ax.add_patch(Polygon(tri, closed=True, fill=False, ec="#9a9a9a", lw=1.0, ls="--"))
    for (x, y), lab, c in zip(tri, ["M  main plant bus", "C  camera PoE branch", "U  online UPS (AC-DC-AC)"],
                              [BLUE_E, ORNG_E, VIOL_E]):
        ax.plot(x, y, "o", ms=7, color=c, mec="white", mew=1.2, zorder=5)
        off = {"M": (0.016, 0.0), "C": (0.0, -0.024), "U": (0.0, -0.024)}[lab[0]]
        ax.text(x + off[0], y + off[1], lab, ha="left" if lab[0] == "M" else "center",
                va="center", fontsize=7.2, color=S.INK)
    ax.text(0.5, 0.815, "rigid edges\n$\\Delta\\phi_{kl}(t)\\approx$ const", ha="center", va="center",
            fontsize=6.6, color="#555555", style="italic")
    arrow(ax, (0.5, 0.93), (0.5, 0.885))
    # adversary
    box(ax, 0.12, 0.82, 0.2, 0.085, "Adversary (no insider access)",
        "2-30 MHz PLC command channel\n$\\rightarrow$ programmable load\nmodulation on branch C", fc=ORNG_F,
        ec=ORNG_E, fs=7.2)
    arrow(ax, (0.225, 0.80), (0.355, 0.79), color=ORNG_E, ls="--")
    box(ax, 0.88, 0.82, 0.2, 0.085, "Replayed footage",
        "false frames carry a\nrecorded ENF $\\theta'(t)$;\nimprint masks single-bus check", fc=ORNG_F, ec=ORNG_E,
        fs=7.2)

    # LEFT branch (optical media)
    xl, xr = 0.25, 0.70
    ax.text(xl, 0.715, "LEFT BRANCH  -  media / optical", ha="center", fontsize=7.6, color=S.INK2, weight="bold")
    ax.text(xr, 0.715, "RIGHT BRANCH  -  $K{=}3$ multi-bus state space", ha="center", fontsize=7.6,
            color=S.INK2, weight="bold")
    box(ax, xl, 0.65, 0.36, 0.08, "Rolling-shutter CMOS row luminance",
        "row $r$ of frame $n$ sampled at $t_{n,r}=t_n+rT_{ro}/H$\n(non-uniform; $T_{ro}$ estimated in Gate 0)",
        fc=BLUE_F, ec=BLUE_E)
    box(ax, xl, 0.535, 0.36, 0.08, "Hilbert / NUDFT ENF extractor",
        "$z(t)=x(t)+j\\mathcal{H}\\{x\\}(t)$,  $\\hat f(t)=\\frac{1}{2\\pi h}\\frac{d}{dt}\\arg z$\n"
        "100 Hz flicker $\\rightarrow$ $\\hat f_{\\mathrm{media}}(t)$", fc=BLUE_F, ec=BLUE_E)
    arrow(ax, (xl, 0.61), (xl, 0.575))

    # RIGHT branch
    box(ax, xr, 0.65, 0.48, 0.08, "$K{=}3$ synchronous DAQ: $v_M,\\ v_C,\\ v_U$ and branch current $i_C$",
        "independent sensors on the main bus, camera PoE injector, UPS output", fc=GREY_F, ec=GREY_E)
    box(ax, xr - 0.125, 0.535, 0.222, 0.08, "Per-arm phase EKF",
        "$x=[\\phi,\\ \\delta f,\\ A]$ on complex\nbaseband;  $\\hat f_k(t),\\ \\hat\\phi_k(t)$", fc=VIOL_F,
        ec=VIOL_E, fs=7.4)
    box(ax, xr + 0.125, 0.535, 0.222, 0.08, "Coupled RL-branch EKF",
        "KVL: $L\\,di/dt+Ri=\\Delta v$,  $x=[g,\\delta,R,L]$\n$v_C = g\\,\\mathrm{Re}\\{e^{-j\\delta}z_M\\} - Ri - L\\,\\dot i$", fc=VIOL_F,
        ec=VIOL_E, fs=7.4)
    arrow(ax, (xr - 0.12, 0.61), (xr - 0.12, 0.575))
    arrow(ax, (xr + 0.12, 0.61), (xr + 0.12, 0.575))
    # ODE callout

    box(ax, xr - 0.125, 0.42, 0.222, 0.08, "Three-arm rigidity test",
        "$T_{kl}=|\\overline{\\Delta f}_{kl}|/\\sqrt{\\mathrm{CRLB}_k+\\mathrm{CRLB}_l}$\n2-of-3 vote localises tampered arm",
        fc=VIOL_F, ec=VIOL_E, fs=7.4)
    box(ax, xr + 0.125, 0.42, 0.222, 0.08, "1D wavelet scattering",
        "$S_1,S_2$ of RL innovation $e_k$\n($J{=}9,\\ Q{=}4$; time-averaged)", fc=VIOL_F, ec=VIOL_E, fs=7.4)
    arrow(ax, (xr - 0.12, 0.495), (xr - 0.12, 0.46))
    arrow(ax, (xr + 0.12, 0.495), (xr + 0.12, 0.46))

    # media cross-correlator
    box(ax, 0.36, 0.30, 0.46, 0.075, "Multi-bus Hilbert IF cross-correlator",
        "$\\rho(\\hat f_{\\mathrm{media}},\\hat f_k)$, $k\\in\\{M,C,U\\}$: media checked\nagainst the rigid majority, not only arm C",
        fc="#FFFFFF", ec="#999999")
    arrow(ax, (0.34, 0.495), (0.34, 0.338))
    arrow(ax, (0.52, 0.38), (0.52, 0.338))

    # NP verifier
    box(ax, 0.5, 0.17, 0.62, 0.09, "Neyman-Pearson integrity verifier",
        "$\\Lambda(\\mathbf{s})=\\mathbf{w}^{\\top}\\mathbf{s}+b\\ \\gtrless\\ \\gamma_\\alpha$,   "
        "$\\gamma_\\alpha$: $P_{FA}=\\alpha=1\\%$ on attack-free calibration recordings",
        fc="#E9F5EE", ec="#2e7d4f", fs=8.0)
    arrow(ax, (0.36, 0.262), (0.36, 0.215))
    arrow(ax, (0.66, 0.38), (0.66, 0.215))
    arrow(ax, (xr + 0.125, 0.38), (0.80, 0.215))
    ax.text(0.5, 0.075, "Output: ALARM / AUTHENTIC  +  tampered-arm label  $\\in\\{M,C,U\\}$",
            ha="center", fontsize=8.0, color=S.INK, weight="bold")
    arrow(ax, (0.5, 0.125), (0.5, 0.09))
    # contradiction callout
    ax.text(0.015, 0.42, "Theorem 1 (compression by contradiction)\n"
            "masking needs $\\hat\\phi_C\\!\\approx\\!\\theta'$; stealth needs $\\hat\\phi_C\\!\\approx\\!\\theta$\n"
            "$\\Rightarrow\\ \\max\\{d(\\hat\\phi_C,\\theta'),d(\\hat\\phi_C,\\theta)\\}\\geq D/2$",
            ha="left", va="center", fontsize=7.0, color=ORNG_E,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=ORNG_E, lw=0.7, ls="--"))
    S.save(fig, "fig1_nuclear_observer_architecture.png")


if __name__ == "__main__":
    main()
