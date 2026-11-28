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
        for k, lab in METHODS + [("ours_no_scattering", "Ours w/o scattering")]:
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
    # E3 rows are grouped by the operational information each method receives, so every
    # comparison inside a group is matched: none / UPS state (SNMP) / state + battery-mode cal.
    lab3 = [("No UPS-state information", [
                ("nagothu", "Single-bus ENF corr."), ("spectral_kurtosis", "Spectral kurtosis"),
                ("cnn1d_sync_trained", "1D-CNN (4 ch.)"),
                ("ours_full_K3_sync_trained", "Ours $K{=}3$"),
                ("ours_no_scattering_sync_trained", "Ours $K{=}3$ w/o scattering")]),
            ("State known: drop U ($K{=}2$)", [
                ("cnn1d_K2_fallback", "1D-CNN (3 ch.: M, C, media)"),
                ("ours_K2_fallback", "Ours $K{=}2$"),
                ("ours_no_scattering_K2_fallback", "Ours $K{=}2$ w/o scattering")]),
            ("State known + battery cal.", [
                ("cnn1d_recalibrated", "1D-CNN (4 ch.)"),
                ("ours_full_K3_recalibrated", "Ours $K{=}3$"),
                ("ours_no_scattering_recalibrated", "Ours $K{=}3$ w/o scattering")])]
    lab4 = [("nagothu_branch_C", "Single-bus ENF corr. (branch C)"), ("trust_M_two_arm", "Two-arm, trusts M"),
            ("spectral_kurtosis", "Spectral kurtosis (branch C)"), ("ours_full_K3", "Ours $K{=}3$"),
            ("ours_no_scattering", "Ours $K{=}3$ w/o scattering")]
    lines = ["\\begin{tabular}{l l c c c}", "\\toprule",
             "Information & Method & $P_{FA}$ (\\%) & MDR$_{0\\,\\mathrm{dB}}$ (\\%) & MDR$_{+10\\,\\mathrm{dB}}$ (\\%)\\\\",
             "\\midrule", "\\multicolumn{5}{l}{\\emph{E3: UPS on battery (U free-running)}}\\\\"]
    for grp, rows in lab3:
        first = True
        for k, lab in rows:
            d = E3[k]
            lines.append(f"{grp if first else ''} & {lab} & {pm(d['pfa'])} & {pm(d['mdr_0'])} & {pm(d['mdr_10'])}\\\\")
            first = False
        lines.append("\\cmidrule(lr){2-5}")
    lines[-1] = "\\midrule"
    lines.append("\\multicolumn{5}{l}{\\emph{E4: imprint on the main bus M}}\\\\")
    for k, lab in lab4:
        d = E4[k]
        lines.append(f" & {lab} & {pm(d['pfa'])} & {pm(d['mdr_0'])} & {pm(d['mdr_10'])}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e34.tex").write_text("\n".join(lines))
    # ---------------- Table: E1 at matched test P_FA (ROC interpolation) ------------------
    msnr = [-20, -15, -10, -5, 0]
    lines = ["\\begin{tabular}{l " + "c" * (2 * len(msnr)) + "}", "\\toprule",
             f"Method & \\multicolumn{{{len(msnr)}}}{{c}}{{MDR (\\%) at test $P_{{FA}}=1\\%$}} & "
             f"\\multicolumn{{{len(msnr)}}}{{c}}{{MDR (\\%) at test $P_{{FA}}=3\\%$}}\\\\",
             f"\\cmidrule(lr){{2-{1 + len(msnr)}}}\\cmidrule(lr){{{2 + len(msnr)}-{1 + 2 * len(msnr)}}}",
             " & " + " & ".join(f"{s:+d}" for s in msnr + msnr) + "\\\\",
             "\\midrule"]
    for k, lab in METHODS + [("ours_no_scattering", "Ours w/o scattering"),
                             ("ours_analytic_rigidity", "Training-free rigidity statistic")]:
        a = " & ".join(pm(M[k][f"mdr_at_pfa1_{s}"]) for s in msnr)
        b = " & ".join(pm(M[k][f"mdr_at_pfa3_{s}"]) for s in msnr)
        lines.append(f"{lab} & {a} & {b}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e1_matched.tex").write_text("\n".join(lines))
    # ---------------- Table: E5 zero-shot optical replay ----------------------------------
    E5 = R["E5_video_optical"]
    lab5 = [("nagothu", "Single-bus ENF corr."), ("spectral_kurtosis", "Spectral kurtosis"),
            ("ours_analytic_rigidity", "Training-free rigidity statistic"), ("ours_full_K3", "Ours $K{=}3$")]

    def e5cell(d):
        lo, hi = d["wilson95_neff11"]
        return (f"{d['errors']}/{d['n_trials']} ({100 * d['rate']:.1f}) & {d['windows_with_any_error']}/11 & "
                f"[{100 * lo:.0f}, {100 * hi:.0f}]")

    lines = ["\\begin{tabular}{l l c c c}", "\\toprule",
             "Condition & Method & Errors / trials (\\%) & Windows & 95\\% CI (\\%)\\\\", "\\midrule"]
    for cond, name in [("pfa", "$H_0$ genuine (false alarms)"), ("mdr_0", "$H_1$ replay, 0~dB (misses)"),
                       ("mdr_10", "$H_1$ replay, $+10$~dB (misses)")]:
        first = True
        for k, lab in lab5:
            lines.append(f"{name if first else ''} & {lab} & {e5cell(E5['methods'][k][cond])}\\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (OUT / "tab_e5.tex").write_text("\n".join(lines))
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
    for key, kn in [("1.0", "One"), ("3.0", "Three"), ("3.0_norl", "ThreeNoRL")]:
        mac += macro(f"EtwoPfaNoScat{kn}", f"{100 * E2[key]['ours_no_scattering']['pfa']['mean']:.1f}")
        mac += macro(f"EtwoMdrNoScat{kn}mTen", f"{100 * E2[key]['ours_no_scattering']['mdr_-10']['mean']:.1f}")
    for k, nm in [("nagothu", "Nag"), ("spectral_kurtosis", "Sk"), ("cnn1d_sync_trained", "Cnn"),
                  ("cnn1d_K2_fallback", "CnnKtwo"), ("cnn1d_recalibrated", "CnnRecal"),
                  ("ours_full_K3_sync_trained", "OursSync"), ("ours_K2_fallback", "OursKtwo"),
                  ("ours_full_K3_recalibrated", "OursRecal"), ("ours_no_scattering_sync_trained", "NoScatSync"),
                  ("ours_no_scattering_K2_fallback", "NoScatKtwo"),
                  ("ours_no_scattering_recalibrated", "NoScatRecal")]:
        mac += macro(f"EthreePfa{nm}", f"{100 * E3[k]['pfa']['mean']:.1f}")
        mac += macro(f"EthreeMdr{nm}Zero", f"{100 * E3[k]['mdr_0']['mean']:.1f}")
        mac += macro(f"EthreeMdr{nm}pTen", f"{100 * E3[k]['mdr_10']['mean']:.1f}")
    for k, nm in [("nagothu_branch_C", "Nag"), ("trust_M_two_arm", "TwoArm"), ("ours_full_K3", "Ours"),
                  ("spectral_kurtosis", "Sk"), ("ours_no_scattering", "NoScat")]:
        mac += macro(f"EfourMdr{nm}Zero", f"{100 * E4[k]['mdr_0']['mean']:.1f}")
        mac += macro(f"EfourMdr{nm}pTen", f"{100 * E4[k]['mdr_10']['mean']:.1f}")
        mac += macro(f"EfourPfa{nm}", f"{100 * E4[k]['pfa']['mean']:.1f}")
    for k, nm in [("ours_full_K3", "Ours"), ("spectral_kurtosis", "Sk"), ("cnn1d", "Cnn"), ("nagothu", "Nag")]:
        mac += macro(f"Auc{nm}mTwenty", f"{M[k]['auc_-20']['mean']:.3f}")
        mac += macro(f"Auc{nm}mFifteen", f"{M[k]['auc_-15']['mean']:.3f}")
        ci = M[k]["auc_-20"]["ci95_seed"]
        mac += macro(f"Auc{nm}mTwentyLo", f"{ci[0]:.3f}") + macro(f"Auc{nm}mTwentyHi", f"{min(ci[1], 1.0):.3f}")
        lo, hi = M[k]["mdr_-20"]["ci95_seed"]
        mac += macro(f"Mdr{nm}mTwentyLo", f"{100 * max(lo, 0.0):.1f}") + macro(f"Mdr{nm}mTwentyHi", f"{100 * min(hi, 1.0):.1f}")
    # matched test-P_FA MDR (ROC interpolation) and calibration-set P_FA
    for k, nm in [("nagothu", "Nag"), ("cnn1d", "Cnn"), ("spectral_kurtosis", "Sk"), ("ours_full_K3", "Ours"),
                  ("ours_no_scattering", "NoScat"), ("ours_analytic_rigidity", "Analytic")]:
        for s, tag in [(-20, "mTwenty"), (-15, "mFifteen"), (-10, "mTen")]:
            mac += macro(f"MdrMatchOne{nm}{tag}", f"{100 * M[k][f'mdr_at_pfa1_{s}']['mean']:.1f}")
            mac += macro(f"MdrMatchThree{nm}{tag}", f"{100 * M[k][f'mdr_at_pfa3_{s}']['mean']:.1f}")
        mac += macro(f"CalPfa{nm}", f"{100 * M['calibration'][k]['pfa']['mean']:.1f}")
    mac += macro("PfaCnnKtwoMC", f"{100 * M['cnn1d_K2_MC']['pfa']['mean']:.1f}")
    nu = M["n_unique"]
    for k, nm in [("fit_recordings", "NUFitRec"), ("cal_recordings", "NUCalRec"), ("test_recordings", "NUTestRec"),
                  ("test_h0_windows", "NUTestHzeroWin"), ("test_h1_base_windows", "NUTestHoneBase"),
                  ("test_donor_recordings", "NUTestDonors")]:
        mac += macro(nm, f"{nu[k]['mean']:.0f}")
        mac += macro(nm + "Min", f"{min(nu[k]['per_seed']):.0f}") + macro(nm + "Max", f"{max(nu[k]['per_seed']):.0f}")
    mac += macro("NTestHonePerSnr", f"{nt['test_h1_per_snr']['mean']:.0f}")
    mac += macro("NTestHzeroTotal", f"{sum(nt['test_h0']['per_seed']):.0f}")
    mac += macro("NTestHoneTotal", f"{sum(nt['test_h1_per_snr']['per_seed']):.0f}")
    mac += macro("NFitMean", f"{nt['fit']['mean']:.0f}")
    mac += macro("NCalHzeroMin", f"{min(nt['cal']['per_seed']):.0f}") + macro("NCalHzeroMax", f"{max(nt['cal']['per_seed']):.0f}")
    # seed-level values quoted in the text (results_per_seed.json)
    ps = json.loads((ART / "results_per_seed.json").read_text())
    r42 = ps["42"]["ours_full_K3"]
    mac += macro("SeedFtTwoOursPfa", f"{100 * r42['pfa']:.0f}") + macro("SeedFtTwoOursMdr", f"{100 * r42['mdr_-20']:.0f}")
    mac += macro("SeedFtTwoOursMatch", f"{100 * r42['mdr_at_pfa1_-20']:.0f}")
    for k, nm in [("spectral_kurtosis", "Sk"), ("ours_full_K3", "Ours")]:
        v = {s: 100 * ps[s][k]["mdr_at_pfa1_-20"] for s in ps}
        mac += macro(f"SeedTwoOhTwo{nm}Match", f"{v['202']:.0f}")
        oth = [x for s, x in v.items() if s != "202"]
        mac += macro(f"SeedOther{nm}MatchMin", f"{min(oth):.0f}") + macro(f"SeedOther{nm}MatchMax", f"{max(oth):.0f}")
    aud = ART / "anomaly_audit.json"
    if aud.exists():
        au = json.loads(aud.read_text())
        mac += macro("FloorMaxTrialsBelowZ", max(f[s]["n_trials_d_below_z"] for f in au["floor"].values() for s in f))
        mac += macro("FloorTwoOhTwoMfive", f"{100 * au['floor']['202']['-5']['mdr_floor']:.2f}")
    # E5
    mac += macro("EfiveNWin", E5["n_optical_windows"]) + macro("EfiveNSeeds", E5["n_seeds"])
    mac += macro("EfiveNTrials", E5["n_trials"]) + macro("EfiveNDonors", E5["n_donor_recordings"])
    mac += macro("EfiveNCond", E5["n_paired_conditions"])
    mac += macro("EfiveNPerCond", E5["n_trials_per_condition"]["H0_genuine"])
    for k, nm in [("nagothu", "Nag"), ("spectral_kurtosis", "Sk"), ("ours_analytic_rigidity", "Analytic"),
                  ("ours_full_K3", "Ours")]:
        for cond, cn in [("pfa", "Pfa"), ("mdr_0", "MdrZero"), ("mdr_10", "MdrpTen")]:
            d = E5["methods"][k][cond]
            mac += macro(f"Efive{cn}{nm}", f"{100 * d['rate']:.1f}")
            mac += macro(f"Efive{cn}{nm}Err", d["errors"])
            mac += macro(f"Efive{cn}{nm}Win", d["windows_with_any_error"])
            mac += macro(f"Efive{cn}{nm}Hi", f"{100 * d['wilson95_neff11'][1]:.0f}")
    man = json.loads((ART / "e5_manifest.json").read_text())
    mac += macro("EfiveTroMs", f"{man['optical_source']['T_ro_ms']:.1f}")
    mac += macro("EfiveLag", man["alignment"]["video_time_minus_mains_time_s"])
    opt = np.load(ART / "e5_optical_enf_8s.npz")
    from models import enf as _enf
    from experiments import e5_optical as _e5
    mains = _e5.load_mains_400() if (_e5.RAW / _e5.MAINS).exists() else None
    if mains is not None:
        rhos = []
        for k in range(_e5.N_WIN):
            me = _enf.stft_enf(mains[k * 24000:(k + 1) * 24000], 400, 50.0, 1, win_s=8.0)
            rhos.append(float(_enf.pearson(me, _e5.window_media({"tau_start": opt["tau_start"],
                                                                   "enf": opt["enf"]}, k))))
        mac += macro("EfiveRhoMin", f"{min(rhos):.3f}") + macro("EfiveRhoMax", f"{max(rhos):.3f}")
    (OUT / "numbers.tex").write_text(mac)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
