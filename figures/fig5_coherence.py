"""Fig. 5 - Annotated multi-bus phase-coherence matrices and ROC inset.

Phase-locking value PLV_kl = |mean_t exp(j(phi_k - phi_l))| between EKF phase tracks of
the main bus (M), camera PoE branch (C) and online UPS branch (U) over 60 s windows, for
(a) UPS synchronised to bypass, attack-free; (b) UPS on battery (free-running inverter),
attack-free; (c) UPS synchronised, ENF imprint on C at +10 dB.  Matrices average over
test windows of seed 42.  The inset shows ROC curves at -20 dB injection SNR (seed 42).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from experiments import trials as T
from figures import style as S
from models import enf
from models.ekf import ekf_phase_tracker

ARMS = ["M", "C", "U"]
NAMES = ["Main bus", "Camera PoE", "Online UPS"]


def plv_matrix(batch):
    ph = {}
    for k in ARMS:
        z = enf.baseband(batch[k], T.FS, T.F0, out_fs=20.0)
        ph[k] = ekf_phase_tracker(z, 20.0, q_phi=1e-7, q_f=1e-7, q_a=1e-6)["phi"]
    Mx = np.zeros((len(batch["M"]), 3, 3))
    for i, a in enumerate(ARMS):
        for j, b in enumerate(ARMS):
            Mx[:, i, j] = np.abs(np.mean(np.exp(1j * (ph[a] - ph[b])[:, 200:]), -1))
    return Mx


def roc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    th = np.unique(s)[::-1]
    tpr = [(s[y == 1] >= t).mean() for t in th]
    fpr = [(s[y == 0] >= t).mean() for t in th]
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


def main():
    S.apply()
    recs, noise, _ = T.load_enfwhu()
    _, _, test = T.split(len(recs), 42)
    rng = np.random.default_rng(5)
    scen = {}
    for name, kw in [("sync", dict(ups_mode="sync")), ("battery", dict(ups_mode="battery"))]:
        sp = [s for s in T.make_specs(recs, test, rng, snrs_db=[], **kw)][:40]
        scen[name] = plv_matrix(T.materialize(sp, recs, noise))
    sp = [s for s in T.make_specs(recs, test, rng, snrs_db=[10]) if s["y"] == 1][:40]
    scen["attack"] = plv_matrix(T.materialize(sp, recs, noise))
    stats = {k: {"mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "n": int(len(v))} for k, v in scen.items()}
    (T.ART / "fig5_plv.json").write_text(json.dumps(stats, indent=1))

    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.5)
    titles = ["(a) UPS synchronised, clean", "(b) UPS on battery, clean", "(c) Imprint on C (+10 dB)"]
    for p, (key, ttl) in enumerate(zip(["sync", "battery", "attack"], titles)):
        ax = fig.add_subplot(gs[0, p])
        m = scen[key].mean(0)
        sd = scen[key].std(0)
        im = ax.imshow(m, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                col = "white" if m[i, j] > 0.6 else S.INK
                ax.text(j, i, f"{m[i, j]:.2f}\n$\\pm${sd[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                        color=col)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(["M", "C", "U"]); ax.set_yticklabels(["M", "C", "U"] if p == 0 else [])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(ttl, loc="left", fontsize=8)
        if p == 2:
            for (i, j) in [(0, 1), (1, 0), (1, 2), (2, 1)]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=S.C_NAG, lw=1.4))
    cax = fig.add_axes([0.105, 0.17, 0.47, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("phase-locking value  $|\\langle e^{j(\\phi_k-\\phi_l)}\\rangle_t|$", fontsize=7.5)
    # ROC
    ax = fig.add_subplot(gs[0, 3])
    rp = json.loads((T.ART / "results_per_seed.json").read_text())["42"]["roc"]
    for key, sty in [("ours", "ours"), ("nagothu", "nagothu"), ("cnn", "cnn"), ("sk", "sk")]:
        fpr, tpr = roc(rp["y"], rp[key])
        st = S.METHOD_STYLE[sty]
        ax.plot(fpr, tpr, color=st["color"], lw=1.4, label=st["label"].split(" (")[0])
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, ls=":")
    ax.axvline(0.01, color=S.C_FLOOR, lw=0.7, ls="--")
    ax.text(0.0115, 0.97, "$P_{FA}$=1%", fontsize=6.0, color=S.INK2, va="top")
    ax.set_xscale("log"); ax.set_xlim(3e-3, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("$P_{FA}$ (log)"); ax.set_ylabel("$P_D$")
    ax.set_title("(d) ROC at $-20$ dB (seed 42)", loc="left", fontsize=8)
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.2)
    ax.set_box_aspect(1.0)
    S.save(fig, "fig5_ups_inverter_cross_bus_matrix.png")


if __name__ == "__main__":
    main()
