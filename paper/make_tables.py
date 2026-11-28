"""Generate LaTeX tables and number macros for the manuscript from the artifacts.

Every number quoted in ``paper/main.tex`` comes from ``paper/generated/*.tex``, which this
script writes from ``artifacts/results_summary.json`` and the theory / Gate 0 artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "paper" / "generated"

METHODS = [("nagothu", "Single-bus ENF corr.~\\cite{nagothu2019detecting}"),
           ("cnn1d", "Unstructured 1D-CNN"),
           ("spectral_kurtosis", "Spectral kurtosis~\\cite{antoni2006spectral}"),
           ("ours_full_K3", "\\textbf{Three-arm Wavelet-EKF (ours)}")]
ABL = [("ours_K2_MC", "Ours, $K{=}2$ (arms M, C)"), ("ours_no_scattering", "Ours w/o scattering"),
       ("ours_rigidity_scattering_only", "Ours w/o media cross-check"),
       ("ours_analytic_rigidity", "Training-free rigidity statistic"), ("crlb_floor", "CRLB floor (ideal rigidity)")]


def pm(d, pct=True, nd=1):
    if d is None:
        return "--"
    m, s = d["mean"], d["std"]
    if pct:
        return f"{100 * m:.{nd}f}$\\pm${100 * s:.{nd}f}"
    return f"{m:.3f}$\\pm${s:.3f}"


def macro(name, val):
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = json.loads((ART / "results_summary.json").read_text())
    M = R["metrics"]
    snrs = R["snrs_db"]
    # ---------------- Table: E1 MDR vs SNR -------------------------------------------------
    hdr = " & ".join(f"{s:+d}" for s in snrs)
    lines = ["\\begin{tabular}{l c " + "c" * len(snrs) + "}", "\\toprule",
             f"Method & $P_{{FA}}$ (\\%) & \\multicolumn{{{len(snrs)}}}{{c}}{{MDR (\\%) at injection SNR (dB)}}\\\\",
             f"\\cmidrule(lr){{3-{2 + len(snrs)}}}", f" & & {hdr}\\\\", "\\midrule"]
    for k, lab in METHODS + ABL:
        if k not in M:
            continue
        pfa = pm(M[k]["pfa"]) if "pfa" in M[k] else "--"
        row = " & ".join(pm(M[k].get(f"mdr_{s}"), nd=1) for s in snrs)
        if k == "ours_K2_MC":
            lines.append("\\midrule")
        lines.append(f"{lab} & {pfa} & {row}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e1.tex").write_text("\n".join(lines))
    # AUC table (compact)
    lines = ["\\begin{tabular}{l " + "c" * len(snrs) + "}", "\\toprule",
             f"Method & \\multicolumn{{{len(snrs)}}}{{c}}{{AUC at injection SNR (dB)}}\\\\",
             f"\\cmidrule(lr){{2-{1 + len(snrs)}}}", f" & {hdr}\\\\", "\\midrule"]
    for k, lab in METHODS:
        row = " & ".join(f"{M[k][f'auc_{s}']['mean']:.3f}" for s in snrs)
        lines.append(f"{lab} & {row}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_auc.tex").write_text("\n".join(lines))
    # ---------------- Table: E2 motor, E3 UPS, E4 attack on M ---------------------------
    E2 = M["E2_motor"]
    lines = ["\\begin{tabular}{l l c c c c}", "\\toprule",
             "Stress & Method & $P_{FA}$ (\\%) & \\multicolumn{3}{c}{MDR (\\%) at SNR (dB)}\\\\",
             "\\cmidrule(lr){4-6}", " & & & $-10$ & $0$ & $+10$\\\\", "\\midrule"]
    for key in E2:
        tag = (f"$\\kappa{{=}}{key.split('_')[0]}$" + (", no $i_C$" if key.endswith("norl") else ""))
        for k, lab in METHODS:
            if k not in E2[key]:
                continue
            d = E2[key][k]
            lines.append(f"{tag} & {lab} & {pm(d['pfa'])} & " +
                         " & ".join(pm(d[f'mdr_{s}']) for s in (-10, 0, 10)) + "\\\\")
            tag = ""
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (OUT / "tab_e2.tex").write_text("\n".join(lines))
    E3, E4 = M["E3_ups_battery"], M["E4_attack_main_bus"]
    lab3 = {"nagothu": "Single-bus ENF corr.", "cnn1d": "1D-CNN",
            "ours_full_K3_sync_trained": "Ours $K{=}3$ (sync-mode threshold)",
            "ours_K2_fallback": "Ours $K{=}2$ fallback (drop U)",
            "ours_full_K3_recalibrated": "Ours $K{=}3$ recalibrated on battery mode"}
    lab4 = {"nagothu_branch_C": "Single-bus ENF corr. (branch C)", "trust_M_two_arm": "Two-arm, trusts M",
            "ours_full_K3": "Ours $K{=}3$"}
    lines = ["\\begin{tabular}{l l c c c}", "\\toprule",
             "Scenario & Method & $P_{FA}$ (\\%) & MDR$_{0\\,\\mathrm{dB}}$ (\\%) & MDR$_{+10\\,\\mathrm{dB}}$ (\\%)\\\\",
             "\\midrule"]
    first = True
    for k, lab in lab3.items():
        d = E3[k]
        lines.append(f"{'UPS on battery' if first else ''} & {lab} & {pm(d['pfa'])} & {pm(d['mdr_0'])} & {pm(d['mdr_10'])}\\\\")
        first = False
    lines.append("\\midrule")
    first = True
    for k, lab in lab4.items():
        d = E4[k]
        lines.append(f"{'Imprint on M' if first else ''} & {lab} & {pm(d['pfa'])} & {pm(d['mdr_0'])} & {pm(d['mdr_10'])}\\\\")
        first = False
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e34.tex").write_text("\n".join(lines))
    # ---------------- Table: theory -------------------------------------------------------
    cr = json.loads((ART / "theory_crlb.json").read_text())
    lines = ["\\begin{tabular}{c c c c c c}", "\\toprule",
             "Wideband & In-band & \\multicolumn{3}{c}{Robust efficiency $\\mathrm{CRLB}/\\widehat{\\mathrm{Var}}$} & Excess\\\\",
             "\\cmidrule(lr){3-5}", "SNR (dB) & SNR (lin.) & $K{=}1$ & $K{=}2$ & $K{=}3$ & kurtosis ($K{=}1$)\\\\",
             "\\midrule"]
    for r in cr["rows"]:
        lines.append(f"{r['snr_db_wideband']} & {r['snr_inband_measured']:.0f} & {r['efficiency_robust_K1']:.2f} & "
                     f"{r['efficiency_robust_K2']:.2f} & {r['efficiency_robust_K3']:.2f} & {r['excess_kurtosis_K1']:.0f}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_crlb.tex").write_text("\n".join(lines))
    cap = json.loads((ART / "theory_capacity.json").read_text())
    names = {"regulated_tx_residential_noise": "$-50$ dBm/Hz, residential $N(f)$",
             "regulated_tx_industrial_noise": "$-50$ dBm/Hz, industrial $N(f)$",
             "unconstrained_tx_residential_noise": "$-30$ dBm/Hz, residential $N(f)$",
             "unconstrained_tx_industrial_noise": "$-30$ dBm/Hz, industrial $N(f)$"}
    ds = ["10", "100", "400"]
    lines = ["\\begin{tabular}{l c c c c}", "\\toprule",
             "Transmitter / noise & $C(0)$ at 100 m & \\multicolumn{3}{c}{$A_{\\min}$ (dB) at $d$ (m)}\\\\",
             "\\cmidrule(lr){3-5}", f" & (Mb/s) & {' & '.join(ds)}\\\\", "\\midrule"]
    for k, lab in names.items():
        rr = cap["models"][k]
        lines.append(f"{lab} & {rr['100']['C0_bps'] / 1e6:.0f} & " +
                     " & ".join(f"{rr[d]['A_min_db']:.1f}" for d in ds) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_capacity.tex").write_text("\n".join(lines))
    # ---------------- macros -------------------------------------------------------------
    g0 = json.loads((ART / "gate0_report.json").read_text())
    rs = g0["rolling_shutter"]
    f3 = json.loads((ART / "fig3_stats.json").read_text())
    fits = json.loads((ART / "plaid_rl_fits.json").read_text())
    good = [v for v in fits.values() if v["identifiable"]]
    import numpy as np
    Rv = np.array([v["R"] for v in good])
    ratio = np.array([v["innov_mse_inrush_rl"] / v["innov_mse_inrush_no_rl"] for v in good if v["inductive"]])
    prov = json.loads((ART / "data_provenance.json").read_text())
    nfiles = sum(len(d["files"]) for d in prov["datasets"].values())
    nhash = sum(1 for d in prov["datasets"].values() for f in d["files"].values() if "sha256" in f)
    plv = json.loads((ART / "fig5_plv.json").read_text())
    nt = M["n_trials"]
    mac = ""
    mac += macro("NRecIncluded", R["gate0"]["n_included"]) + macro("NRecTotal", R["gate0"]["n_total"])
    mac += macro("NFilesHashed", nhash) + macro("NFilesListed", nfiles)
    mac += macro("NTestHzero", f"{nt['test_h0']['mean']:.0f}") + macro("NTest", f"{nt['test']['mean']:.0f}")
    mac += macro("NFit", f"{nt['fit']['mean']:.0f}") + macro("NCal", f"{nt['cal']['mean']:.0f}")
    mac += macro("TroMs", f"{rs['T_ro_estimated_ms']:.1f}") + macro("OptRho", f"{rs['optical_enf_vs_mains_rho']:.3f}")
    mac += macro("OptLag", rs["optical_lag_s"]) + macro("NomLag", f"{rs['nominal_lag_s']:.0f}")
    mac += macro("OptN", rs["n_matched_s"]) + macro("FrameStdMs", f"{rs['frame_interval_std_ms']:.2f}")
    mac += macro("AudioTrackRho", f"{rs['audio_enf_vs_mains_rho']:.2f}")
    mac += macro("MediaRhoMedian", f"{g0['coherence']['ENF-WHU_media_ref_rho']['median']:.2f}")
    mac += macro("RMedian", f"{np.median(Rv):.2f}") + macro("RQone", f"{np.percentile(Rv, 25):.2f}")
    mac += macro("RQthree", f"{np.percentile(Rv, 75):.2f}") + macro("NIdent", len(good))
    mac += macro("InnovRatio", f"{np.median(ratio):.2f}")
    mac += macro("FigThreeRhoImp", f"{f3['rho_imprint_residual']:.2f}")
    mac += macro("FigThreeRhoDropRes", f"{f3['rho_drop_residual']:.2f}")
    mac += macro("FigThreeRhoDropDv", f"{f3['rho_drop_dv']:.2f}")
    for key, nm in [("sync", "Sync"), ("battery", "Batt"), ("attack", "Att")]:
        m_ = np.array(plv[key]["mean"])
        mac += macro(f"PLV{nm}MC", f"{m_[0, 1]:.2f}") + macro(f"PLV{nm}MU", f"{m_[0, 2]:.2f}")
        mac += macro(f"PLV{nm}CU", f"{m_[1, 2]:.2f}")
    for k, nm in [("nagothu", "Nag"), ("cnn1d", "Cnn"), ("spectral_kurtosis", "Sk"), ("ours_full_K3", "Ours"),
                  ("crlb_floor", "Floor"), ("ours_K2_MC", "Ktwo"), ("ours_rigidity_scattering_only", "NoMedia"),
                  ("ours_no_scattering", "NoScat"), ("ours_analytic_rigidity", "Analytic")]:
        for s in snrs:
            tag = {-20: "mTwenty", -15: "mFifteen", -10: "mTen", -5: "mFive", 0: "Zero", 5: "pFive", 10: "pTen"}[s]
            mac += macro(f"Mdr{nm}{tag}", f"{100 * M[k][f'mdr_{s}']['mean']:.1f}")
        if "pfa" in M[k]:
            mac += macro(f"Pfa{nm}", f"{100 * M[k]['pfa']['mean']:.1f}")
    for s in snrs:
        tag = {-20: "mTwenty", -15: "mFifteen", -10: "mTen", -5: "mFive", 0: "Zero", 5: "pFive", 10: "pTen"}[s]
        mac += macro(f"Loc{tag}", f"{100 * M['localisation_attack_on_C'][f'acc_{s}']['mean']:.1f}")
    mac += macro("LocMZero", f"{100 * E4['localisation_acc_M_0']['mean']:.1f}")
    mac += macro("LocMpTen", f"{100 * E4['localisation_acc_M_10']['mean']:.1f}")
    capr = cap["models"]["regulated_tx_residential_noise"]
    mac += macro("AminHundred", f"{capr['100']['A_min_db']:.0f}") + macro("CzeroHundred", f"{capr['100']['C0_bps'] / 1e6:.0f}")
    capu = cap["models"]["unconstrained_tx_residential_noise"]
    mac += macro("AminHundredUnc", f"{capu['100']['A_min_db']:.0f}")
    capi = cap["models"]["regulated_tx_industrial_noise"]
    mac += macro("AminFourHundredInd", f"{capi['400']['A_min_db']:.0f}")
    for key, kn in [("1.0", "One"), ("3.0", "Three"), ("3.0_norl", "ThreeNoRL")]:
        for k, nm in [("nagothu", "Nag"), ("cnn1d", "Cnn"), ("spectral_kurtosis", "Sk"), ("ours_full_K3", "Ours")]:
            if k in E2[key]:
                mac += macro(f"EtwoPfa{nm}{kn}", f"{100 * E2[key][k]['pfa']['mean']:.1f}")
                mac += macro(f"EtwoMdr{nm}{kn}mTen", f"{100 * E2[key][k]['mdr_-10']['mean']:.1f}")
    for k, nm in [("nagothu", "Nag"), ("cnn1d", "Cnn"), ("ours_full_K3_sync_trained", "OursSync"),
                  ("ours_K2_fallback", "OursKtwo"), ("ours_full_K3_recalibrated", "OursRecal")]:
        mac += macro(f"EthreePfa{nm}", f"{100 * E3[k]['pfa']['mean']:.1f}")
        mac += macro(f"EthreeMdr{nm}Zero", f"{100 * E3[k]['mdr_0']['mean']:.1f}")
    for k, nm in [("nagothu_branch_C", "Nag"), ("trust_M_two_arm", "TwoArm"), ("ours_full_K3", "Ours")]:
        mac += macro(f"EfourMdr{nm}Zero", f"{100 * E4[k]['mdr_0']['mean']:.1f}")
        mac += macro(f"EfourMdr{nm}pTen", f"{100 * E4[k]['mdr_10']['mean']:.1f}")
    for k, nm in [("ours_full_K3", "Ours"), ("spectral_kurtosis", "Sk"), ("cnn1d", "Cnn"), ("nagothu", "Nag")]:
        mac += macro(f"Auc{nm}mTwenty", f"{M[k]['auc_-20']['mean']:.3f}")
        mac += macro(f"Auc{nm}mFifteen", f"{M[k]['auc_-15']['mean']:.3f}")
    (OUT / "numbers.tex").write_text(mac)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
