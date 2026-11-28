"""Fig. 3 - Wavelet scalogram & waveform decomposition stack.

(a) Real PLAID induction-motor inrush (30 kHz record decimated to 6 kHz): measured outlet
    voltage decomposed by the harmonic-source + RL EKF into the source term and the
    legitimate RL drop R i + L di/dt, with the identified R, L.
(b-d) Camera-branch arm built from a real ENF-WHU mains window, a real (time-scaled) PLAID
    motor inrush dropped across the identified branch impedance, and an adversarial imprint
    (a real donor mains recording at -10 dB).  (b) CWT scalogram of the inter-bus voltage
    difference v_M - v_C, where inrush and imprint overlap around 50 Hz; (c) scalogram of
    the coupled RL-branch EKF innovation, where the inrush is explained and the imprint
    remains; (d) imprint vs. isolated residual.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pywt
from scipy.signal import hilbert

from experiments import plaid_rl as P
from experiments import trials as T
from figures import style as S
from models import enf
from models.ekf import ekf_branch_rl


def scalogram(x, fs, fmin=20, fmax=190, n=72, dec=1):
    freqs = np.geomspace(fmin, fmax, n)
    wav = "cmor1.5-1.0"
    fc = pywt.central_frequency(wav)
    scales = fc * fs / freqs
    c, _ = pywt.cwt(x, scales, wav, sampling_period=1 / fs)
    return freqs, np.abs(c[:, ::dec])


def main():
    S.apply()
    fits = json.loads((T.ART / "plaid_rl_fits.json").read_text())
    good = {k: v for k, v in fits.items() if v["identifiable"] and v["inductive"]}
    pid = max(good, key=lambda k: good[k]["i_peak"] * (good[k]["type"] in ("Fridge", "Washing Machine")))
    clips = [c for c in P.load_clips() if c["id"] == pid]
    _, res = P.run(clips)
    c = clips[0]
    t6 = np.arange(c["v"].size) / P.FS
    st = res["state"][0, -1]
    R, L = good[pid]["R"], good[pid]["L"]

    # ---- three-arm window -------------------------------------------------------------
    recs, noise, _ = T.load_enfwhu()
    motors = [m for m in T.load_motor_currents(good) if m["id"] in good]
    rng = np.random.default_rng(7)
    r, d = 0, 5
    ref = recs[r].ref[: T.N].astype(np.float64)
    inj = recs[d].ref[: T.N].astype(np.float64) * np.sqrt(10 ** (-10 / 10))
    m = max(motors, key=lambda q: np.abs(q["i_pu"]).max())
    iC, drop = T.place_motor(m, rng, 3.0, m["R"], m["L"])
    vM = T._add_sensor_noise(ref, T.ARM_SNR_DB["M"], noise, rng)
    vC = T._add_sensor_noise(ref - drop + inj, T.ARM_SNR_DB["C"], noise, rng)
    didt = np.gradient(iC, 1 / T.FS)
    from models.circuit_observer import ObserverConfig
    oc = ObserverConfig()
    out = ekf_branch_rl(vC[None], vM[None], np.imag(hilbert(vM))[None], iC[None], didt[None],
                        r=float(np.var(vC - vM)), q=(0.0, 0.0, 1e-12, 1e-14),
                        x0=np.array([[1.0, 0.0, oc.rl_R0, oc.rl_L0]]),
                        P0=(1e-12, 1e-12, oc.rl_sR ** 2, oc.rl_sL ** 2))
    innov = out["innov"][0]
    tt = np.arange(T.N) / T.FS
    onset = int(np.argmax(np.abs(iC) > 0))
    w0, w1 = max(onset - 4 * T.FS, 0), min(onset + 16 * T.FS, T.N)

    fig = plt.figure(figsize=(7.16, 6.1))
    gs = fig.add_gridspec(4, 2, width_ratios=[1, 1.15], height_ratios=[1, 1, 1, 1], hspace=0.55, wspace=0.3)
    # (a) stack
    k0 = int(np.argmax(np.abs(c["i"]) > 0.2 * np.abs(c["i"]).max()))
    sl = slice(max(k0 - int(0.05 * P.FS), 0), k0 + int(0.25 * P.FS))
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t6[sl] * 1e3, c["v"][sl], color=S.INK, lw=0.9, label="measured $v$")
    ax.plot(t6[sl] * 1e3, res["source"][0, sl], color=S.C_OURS, lw=0.9, ls="--", label="EKF source")
    ax.set_ylabel("V"); ax.legend(loc="lower right", ncol=2, fontsize=6.2, framealpha=0.9, frameon=True)
    ax.set_title(f"(a) Real PLAID {c['type'].lower()} inrush (clip {pid})", loc="left")
    ax = fig.add_subplot(gs[1, 0], sharex=ax)
    ax.plot(t6[sl] * 1e3, c["i"][sl], color=S.C_NAG, lw=0.9)
    ax.set_ylabel("$i$ (A)")
    ax = fig.add_subplot(gs[2, 0], sharex=ax)
    ax.plot(t6[sl] * 1e3, res["drop"][0, sl], color="#6a4ce2", lw=0.9)
    ax.set_ylabel("$\\hat R i+\\hat L\\dot i$ (V)")
    ax.text(0.98, 0.1, f"$\\hat R$={R:.2f} $\\Omega$,  $\\hat L$={L * 1e3:.3f} mH", transform=ax.transAxes,
            fontsize=7, va="bottom", ha="right")
    ax = fig.add_subplot(gs[3, 0], sharex=ax)
    _, res0 = P.run(clips, use_rl=False)
    ax.plot(t6[sl] * 1e3, res0["innov"][0, sl], color="#9a9a9a", lw=0.8, label="EKF w/o RL")
    ax.plot(t6[sl] * 1e3, res["innov"][0, sl], color=S.C_OURS, lw=0.8, label="EKF with RL")
    ax.set_ylabel("innov. (V)"); ax.set_xlabel("time in PLAID record (ms)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.2, frameon=True, framealpha=0.9)
    # (b) scalogram of vM - vC
    dv = vM - vC
    f, Cb = scalogram(dv[w0:w1], T.FS, dec=4)
    f2, Cc = scalogram(innov[w0:w1], T.FS, dec=4)
    vmax = np.percentile(np.concatenate([Cb.ravel(), Cc.ravel()]), 99.5)
    ext = [tt[w0] - tt[onset], tt[w1 - 1] - tt[onset], f[0], f[-1]]
    ax = fig.add_subplot(gs[0:2, 1])
    tb = np.linspace(ext[0], ext[1], Cb.shape[1])
    ax.pcolormesh(tb, f, Cb, cmap="Blues", vmin=0, vmax=vmax, shading="auto", rasterized=True)
    ax.set_yscale("log"); ax.set_yticks([25, 50, 100, 150]); ax.set_yticklabels(["25", "50", "100", "150"]); ax.minorticks_off()
    ax.set_ylabel("Hz"); ax.grid(False)
    ax.set_title("(b) Scalogram of $v_M-v_C$: inrush + imprint", loc="left")
    ax = fig.add_subplot(gs[2, 1])
    im = ax.pcolormesh(tb, f2, Cc, cmap="Blues", vmin=0, vmax=vmax, shading="auto", rasterized=True)
    ax.set_yscale("log"); ax.set_yticks([25, 50, 100, 150]); ax.set_yticklabels(["25", "50", "100", "150"]); ax.minorticks_off()
    ax.set_ylabel("Hz"); ax.grid(False)
    ax.set_title("(c) Scalogram of RL-EKF innovation", loc="left")
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
    cb.set_label("|CWT|", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[3, 1])
    tz = tt[w0:w1] - tt[onset]
    def rms(x, w=T.FS // 4):
        return np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same"))
    ax.plot(tz, rms(dv)[w0:w1], color="#9a9a9a", lw=1.2, label="$v_M-v_C$ (inrush + imprint)")
    ax.plot(tz, rms(inj)[w0:w1], color=S.C_NAG, lw=1.2, ls="--", label="true imprint")
    ax.plot(tz, rms(innov)[w0:w1], color=S.C_OURS, lw=1.2, label="RL-EKF residual")
    # correlations over the whole 60 s window; the inrush (motor) is the confound
    rho = float(enf.pearson(inj, innov))
    rho0 = float(enf.pearson(inj, -dv))
    drop_res = float(enf.pearson(drop, innov))
    drop_dv = float(enf.pearson(drop, dv))
    ax.set_xlim(tz[0], tz[-1]); ax.set_xlabel("time from motor start (s)"); ax.set_ylabel("250 ms RMS (p.u.)")
    ax.set_ylim(0, 0.42)
    ax.legend(loc="upper left", ncol=3, fontsize=5.8, frameon=False)
    ax.set_title(f"(d) $\\rho$(imprint, res.)={rho:.2f};  $\\rho$(inrush, res.)={drop_res:.2f} "
                 f"vs {drop_dv:.2f} in $v_M-v_C$", loc="left", fontsize=8)
    S.save(fig, "fig3_inductive_transient_separation.png")
    (T.ART / "fig3_stats.json").write_text(json.dumps({"plaid_clip": pid, "R": R, "L": L,
                                                        "rho_imprint_residual": rho, "rho_imprint_dv": rho0,
                                                        "rho_drop_residual": drop_res, "rho_drop_dv": drop_dv,
                                                        "motor_clip": m["id"], "kappa": 3.0, "snr_db": -10}))


if __name__ == "__main__":
    main()
