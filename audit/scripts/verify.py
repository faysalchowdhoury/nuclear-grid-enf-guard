"""Independent audit verification (read-only on the repository; writes to the scratchpad).

Re-derives metrics from the cached trial-level arrays with code written independently of
run_benchmarks.per_snr / mdr_at_test_pfa, retrains the logistic verifiers (deterministic), and
runs E5 confound diagnostics.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, mannwhitneyu


def roc_curve(yy, ss, drop_intermediate=False):
    """sklearn-style ROC (score >= threshold), written independently."""
    thr = np.r_[np.inf, np.unique(ss)[::-1]]
    P, N = (yy == 1).sum(), (yy == 0).sum()
    tpr = np.array([((ss >= t) & (yy == 1)).sum() / P for t in thr])
    fpr = np.array([((ss >= t) & (yy == 0)).sum() / N for t in thr])
    return fpr, tpr, thr


def roc_auc_score(yy, ss):
    u = mannwhitneyu(ss[yy == 1], ss[yy == 0], alternative="two-sided").statistic
    return float(u / ((yy == 1).sum() * (yy == 0).sum()))

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
WITH_CNN = len(sys.argv) > 3 and sys.argv[3] == "cnn"
sys.path.insert(0, str(REPO))
from experiments import trials as T            # noqa: E402
from experiments import e5_optical as E5       # noqa: E402
from experiments.run_benchmarks import feature_masks  # noqa: E402  (index layout only)
from models.circuit_observer import ObserverConfig, WaveletRLObserver  # noqa: E402
from models import baselines as B  # noqa: E402

ART = REPO / "artifacts"
SEEDS = [42, 101, 202, 303, 404]
SNRS = [-20, -15, -10, -5, 0, 5, 10]
rng0 = np.random.default_rng(0)


def load(seed):
    D = dict(np.load(ART / "cache" / f"seed{seed}.npz", allow_pickle=True))
    return {k: D[k].item() if D[k].dtype == object and D[k].shape == () else D[k] for k in D}


def q99(x):
    return float(np.quantile(x, 0.99))   # same rule as the paper (numpy linear quantile)


def rates(score, thr, y, snr, snrs):
    o = {"pfa": float((score[y == 0] > thr).mean())}
    for s in snrs:
        m = (y == 1) & (snr == s)
        o[f"mdr_{s}"] = float((score[m] <= thr).mean())
    return o


def matched_mdr_sklearn(s0, s1, pfa):
    yy = np.r_[np.zeros(len(s0)), np.ones(len(s1))]
    fpr, tpr, _ = roc_curve(yy, np.r_[s0, s1], drop_intermediate=False)
    # upper envelope at each distinct fpr, then linear interpolation
    uf = np.unique(fpr)
    env = np.array([tpr[fpr == f].max() for f in uf])
    return float(1 - np.interp(pfa, uf, env))


def cluster_boot_auc(s, y, snr, rec, snr_v, B_=1000, rng=rng0):
    recs = np.unique(rec)
    out = []
    for _ in range(B_):
        pick = rng.choice(recs, len(recs), replace=True)
        idx = np.concatenate([np.where(rec == r)[0] for r in pick])
        yy, ss, sn = y[idx], s[idx], snr[idx]
        m = (yy == 0) | (sn == snr_v)
        if len(np.unique(yy[m])) < 2:
            continue
        out.append(roc_auc_score(yy[m], ss[m]))
    return np.percentile(out, [2.5, 97.5]).tolist()


def cal_boot(s_cal, rec_cal, s_test, y, snr, B_=1000, rng=rng0):
    """Threshold uncertainty from resampling the calibration *recordings*."""
    recs = np.unique(rec_cal)
    pf, md = [], []
    for _ in range(B_):
        pick = rng.choice(recs, len(recs), replace=True)
        sc = np.concatenate([s_cal[rec_cal == r] for r in pick])
        th = q99(sc)
        pf.append((s_test[y == 0] > th).mean())
        md.append((s_test[(y == 1) & (snr == -20)] <= th).mean())
    return {"test_pfa_p5_p95": np.percentile(pf, [5, 95]).tolist(),
            "mdr_m20_p5_p95": np.percentile(md, [5, 95]).tolist()}


def main():
    per = json.loads((ART / "results_per_seed.json").read_text())
    summ = json.loads((ART / "results_summary.json").read_text())
    rep = {"per_seed": {}, "mismatches": []}

    def chk(seed, name, mine, theirs, tol=1e-9):
        if theirs is None or abs(mine - theirs) > tol:
            rep["mismatches"].append([seed, name, mine, theirs])

    recs, noise, _ = T.load_enfwhu()
    obs = WaveletRLObserver(ObserverConfig())
    e5src = {"mains": E5.load_mains_400(), "opt": E5.optical_enf_8s()}
    e5diag = []
    for seed in SEEDS:
        D = load(seed)
        P = per[str(seed)]
        fit, cal, test = D["fit"], D["cal"], D["test"]
        fi, ci, ti = T.split(len(recs), seed)
        iso = {"fit_cal": len(set(fit["rec"]) & set(cal["rec"])), "fit_test": len(set(fit["rec"]) & set(test["rec"])),
               "cal_test": len(set(cal["rec"]) & set(test["rec"])),
               "test_donor_outside_test": int(np.sum(~np.isin(test["donor"][test["y"] == 1], ti))),
               "fit_donor_outside_fit": int(np.sum(~np.isin(fit["donor"][fit["y"] == 1], fi))),
               "split_matches": set(fi) == set(fit["rec"]) and set(ci) == set(cal["rec"]) and set(ti) == set(test["rec"])}
        # windows: H0 windows non-overlapping within a recording?
        ov = 0
        for r in np.unique(test["rec"]):
            offs = np.sort(test["off"][(test["rec"] == r) & (test["y"] == 0)])
            ov += int(np.sum(np.diff(offs) < T.N))
        iso["overlapping_h0_windows"] = ov
        # donor windows overlapping the base window of the same trial? (different recordings by construction)
        iso["donor_equals_base_rec"] = int(np.sum(test["donor"][test["y"] == 1] == test["rec"][test["y"] == 1]))
        y, snr = test["y"], test["snr"]
        S = {"nagothu": (test["nagothu"], cal["nagothu"]), "spectral_kurtosis": (test["sk"], cal["sk"]),
             "ours_analytic_rigidity": (test["analytic"], cal["analytic"])}
        masks = feature_masks(obs, fit["X"].shape[1])
        models = {}
        for nm in ("full_K3", "no_scattering", "K2_MC", "K2_MC_no_scattering"):
            m = masks[nm]
            ob = WaveletRLObserver(ObserverConfig()).fit(fit["X"][:, m], fit["y"], cal["X"][:, m], seed=seed)
            models[nm] = (ob, m)
            S["ours_" + nm] = (ob.score(test["X"][:, m]), ob.score(cal["X"][:, m]))
        sd = {"isolation": iso, "methods": {}}
        for nm, (st, sc) in S.items():
            th = q99(sc)
            r = rates(st, th, y, snr, SNRS)
            r["cal_pfa"] = float((sc > th).mean())
            for s in (-20, -15, -10, -5, 0):
                s0, s1 = st[y == 0], st[(y == 1) & (snr == s)]
                r[f"m1_{s}"] = matched_mdr_sklearn(s0, s1, 0.01)
                r[f"m3_{s}"] = matched_mdr_sklearn(s0, s1, 0.03)
                r[f"auc_{s}"] = float(roc_auc_score(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1]))
            if nm in ("spectral_kurtosis", "ours_full_K3", "nagothu"):
                r["auc_m20_cluster_boot95"] = cluster_boot_auc(st, y, snr, test["rec"], -20)
                r["cal_boot"] = cal_boot(sc, cal["rec"], st, y, snr)
            sd["methods"][nm] = r
            key = nm if nm in P else None
            if key:
                chk(seed, nm + ".pfa", r["pfa"], P[key]["pfa"])
                chk(seed, nm + ".cal_pfa", r["cal_pfa"], P["calibration"][key]["pfa"])
                for s in SNRS:
                    chk(seed, f"{nm}.mdr_{s}", r[f"mdr_{s}"], P[key][f"mdr_{s}"])
                for s in (-20, -15, -10, -5, 0):
                    chk(seed, f"{nm}.m1_{s}", r[f"m1_{s}"], P[key][f"mdr_at_pfa1_{s}"], 1e-6)
                    chk(seed, f"{nm}.m3_{s}", r[f"m3_{s}"], P[key][f"mdr_at_pfa3_{s}"], 1e-6)
                    chk(seed, f"{nm}.auc_{s}", r[f"auc_{s}"], P[key][f"auc_{s}"], 1e-9)
        # E2-E4 recomputation
        thr = {k: q99(v[1]) for k, v in S.items()}
        obf, mf = models["full_K3"]; obn, mn = models["no_scattering"]
        e2 = {}
        for key, Dm in D["motor"].items():
            sc = {"nagothu": Dm["nagothu"], "spectral_kurtosis": Dm["sk"],
                  "ours_full_K3": obf.score(Dm["X"][:, mf]), "ours_no_scattering": obn.score(Dm["X"][:, mn])}
            for k, v in sc.items():
                rr = rates(v, thr[k] if k in thr else None, Dm["y"], Dm["snr"], [-10, 0, 10])
                e2[f"{key}.{k}"] = rr
                chk(seed, f"E2.{key}.{k}.pfa", rr["pfa"], P["E2_motor"][key][k]["pfa"])
                chk(seed, f"E2.{key}.{k}.mdr_-10", rr["mdr_-10"], P["E2_motor"][key][k]["mdr_-10"])
            # motor trials: do any fit/cal trials contain motors? (they do not by construction)
            e2[f"{key}.n_h0"] = int((Dm["y"] == 0).sum())
        sd["E2"] = e2
        Db, Dbc = D["ups_batt"], D["ups_batt_cal"]
        obk, mk = models["K2_MC"]; obkn, mkn = models["K2_MC_no_scattering"]
        e3 = {"nagothu": rates(Db["nagothu"], thr["nagothu"], Db["y"], Db["snr"], [0, 10]),
              "spectral_kurtosis": rates(Db["sk"], thr["spectral_kurtosis"], Db["y"], Db["snr"], [0, 10]),
              "ours_full_K3_sync_trained": rates(obf.score(Db["X"][:, mf]), thr["ours_full_K3"], Db["y"], Db["snr"], [0, 10]),
              "ours_no_scattering_sync_trained": rates(obn.score(Db["X"][:, mn]), thr["ours_no_scattering"], Db["y"], Db["snr"], [0, 10]),
              "ours_K2_fallback": rates(obk.score(Db["X"][:, mk]), q99(obk.score(cal["X"][:, mk])), Db["y"], Db["snr"], [0, 10]),
              "ours_no_scattering_K2_fallback": rates(obkn.score(Db["X"][:, mkn]), q99(obkn.score(cal["X"][:, mkn])), Db["y"], Db["snr"], [0, 10]),
              "ours_full_K3_recalibrated": rates(obf.score(Db["X"][:, mf]), q99(obf.score(Dbc["X"][:, mf])), Db["y"], Db["snr"], [0, 10]),
              "ours_no_scattering_recalibrated": rates(obn.score(Db["X"][:, mn]), q99(obn.score(Dbc["X"][:, mn])), Db["y"], Db["snr"], [0, 10])}
        for k, v in e3.items():
            for kk in ("pfa", "mdr_0", "mdr_10"):
                chk(seed, f"E3.{k}.{kk}", v[kk], P["E3_ups_battery"][k][kk])
        sd["E3"] = e3
        Da = D["attackM"]
        e4 = {"nagothu_branch_C": rates(Da["nagothu"], thr["nagothu"], Da["y"], Da["snr"], [0, 10]),
              "trust_M_two_arm": rates(Da["nag_M"], q99(cal["nag_M"]), Da["y"], Da["snr"], [0, 10]),
              "spectral_kurtosis": rates(Da["sk"], thr["spectral_kurtosis"], Da["y"], Da["snr"], [0, 10]),
              "ours_full_K3": rates(obf.score(Da["X"][:, mf]), thr["ours_full_K3"], Da["y"], Da["snr"], [0, 10]),
              "ours_no_scattering": rates(obn.score(Da["X"][:, mn]), thr["ours_no_scattering"], Da["y"], Da["snr"], [0, 10])}
        for k, v in e4.items():
            for kk in ("pfa", "mdr_0", "mdr_10"):
                chk(seed, f"E4.{k}.{kk}", v[kk], P["E4_attack_main_bus"][k][kk])
        for s in (0, 10):
            m = (Da["y"] == 1) & (Da["snr"] == s)
            chk(seed, f"E4.loc_{s}", float(np.mean(Da["loc"][m] == "M")), P["E4_attack_main_bus"][f"localisation_acc_M_{s}"])
        sd["E4"] = e4
        # CNN (optional, slow)
        if WITH_CNN:
            cnn = B.train_cnn(fit["cnn_x"].astype(np.float32), fit["y"].astype(np.float32), seed, epochs=12)
            st = B.cnn_score(cnn, test["cnn_x"].astype(np.float32))
            th = q99(B.cnn_score(cnn, cal["cnn_x"].astype(np.float32)))
            rr = rates(st, th, y, snr, SNRS)
            chk(seed, "cnn1d.pfa", rr["pfa"], P["cnn1d"]["pfa"])
            chk(seed, "cnn1d.mdr_-20", rr["mdr_-20"], P["cnn1d"]["mdr_-20"])
            K2 = list(B.K2_CHANNELS)
            cnn2 = B.train_cnn(fit["cnn_x"][:, K2].astype(np.float32), fit["y"].astype(np.float32), seed, epochs=12)
            th2 = q99(B.cnn_score(cnn2, cal["cnn_x"][:, K2].astype(np.float32)))
            rr2 = rates(B.cnn_score(cnn2, Db["cnn_x"][:, K2].astype(np.float32)), th2, Db["y"], Db["snr"], [0, 10])
            chk(seed, "E3.cnn1d_K2_fallback.pfa", rr2["pfa"], P["E3_ups_battery"]["cnn1d_K2_fallback"]["pfa"])
            chk(seed, "E3.cnn1d_K2_fallback.mdr_0", rr2["mdr_0"], P["E3_ups_battery"]["cnn1d_K2_fallback"]["mdr_0"])
            sd["cnn_reproduced"] = {"E1": rr, "E3_K2": rr2}
        # ---------------- E5 diagnostics ----------------
        De = D["e5"]
        specs = json.loads(str(De["specs"]))
        sc_full = obf.score(De["X"][:, mf])
        # feature-block contributions to the logistic score (z * w), by block
        Z = (De["X"][:, mf] - obf.mu) / obf.sd
        contrib = Z * obf.w[:-1]
        blocks = {"media": slice(0, 6), "rigidity": slice(6, 18), "scattering": slice(18, 171), "nis": slice(171, 172)}
        ye = De["y"]
        bc = {b: {"H0_mean": float(contrib[ye == 0, sl].sum(1).mean()), "H1_mean": float(contrib[ye == 1, sl].sum(1).mean())}
              for b, sl in blocks.items()}
        bc["threshold"] = float(obf.thr)
        bc["score_H0_max"] = float(sc_full[ye == 0].max()); bc["score_H1_min"] = float(sc_full[ye == 1].min())
        # score with the media block removed (set to its training mean, z=0): still separable?
        Z0 = Z.copy(); Z0[:, :6] = 0
        s_nomedia = Z0 @ obf.w[:-1] + obf.w[-1]
        bc["no_media_block_H0_alarms"] = int((s_nomedia[ye == 0] > obf.thr).sum())
        bc["no_media_block_H1_misses"] = int((s_nomedia[ye == 1] <= obf.thr).sum())
        # media-feature domain shift: E5 optical H0 vs ENF-WHU test H0 (1 - rho media-M, column 0)
        bc["media_1mrho_M_E5_H0_median"] = float(np.median(De["X"][ye == 0, 0]))
        bc["media_1mrho_M_E5_H1_median"] = float(np.median(De["X"][ye == 1, 0]))
        bc["media_1mrho_M_ENFWHU_testH0_median"] = float(np.median(test["X"][y == 0, 0]))
        bc["media_1mrho_M_ENFWHU_testH0_p5_p95"] = np.percentile(test["X"][y == 0, 0], [5, 95]).tolist()
        bc["media_1mrho_M_ENFWHU_testH1_0dB_median"] = float(np.median(test["X"][(y == 1) & (snr == 0), 0]))
        # crossed conditions: (a) imprint only (optical media kept), (b) media swap only (no imprint)
        cross = []
        for s in specs:
            if s["y"] == 1:
                a = dict(s); a["y"] = 1; a["_mode"] = "imprint_only"
                b = dict(s); b["_mode"] = "media_only"
                cross += [a, b]
        bt = E5.materialize([dict(c, y=1) for c in cross], e5src["mains"], e5src["opt"], recs, noise)
        for i, c in enumerate(cross):
            if c["_mode"] == "imprint_only":   # restore genuine optical media
                bt["media_enf"][i] = E5.window_media(e5src["opt"], c["window"])
            else:                               # remove imprint: rebuild C without injection
                pass
        # media_only: regenerate C without the imprint (same noise seed)
        mo = [i for i, c in enumerate(cross) if c["_mode"] == "media_only"]
        b0 = E5.materialize([dict(cross[i], y=0) for i in mo], e5src["mains"], e5src["opt"], recs, noise)
        for j, i in enumerate(mo):
            bt["C"][i] = b0["C"][j]
        Xc, info = obs.features(bt)
        scc = obf.score(Xc[:, mf])
        from models.circuit_observer import analytic_rigidity_score
        an = analytic_rigidity_score(info)
        th_an = q99(cal["analytic"])
        for i, c in enumerate(cross):
            e5diag.append({"seed": seed, "window": c["window"], "snr": c["snr"], "mode": c["_mode"],
                           "alarm_ours": bool(scc[i] > obf.thr), "alarm_analytic": bool(an[i] > th_an)})
        sd["E5_blocks"] = bc
        # donor reuse within seed
        dn = [s["donor"] for s in specs if s["y"] == 1]
        sd["E5_donor_reuse"] = {"n_h1": len(dn), "unique": len(set(dn)),
                                "max_uses": max(dn.count(d) for d in set(dn))}
        rep["per_seed"][str(seed)] = sd
        print("seed", seed, "done; mismatches so far", len(rep["mismatches"]), flush=True)
    # E5 pooled checks from the manifest
    man = json.loads((ART / "e5_manifest.json").read_text())
    tr = man["trials"]
    e5 = {}
    for m in ("nagothu", "spectral_kurtosis", "ours_analytic_rigidity", "ours_full_K3"):
        for cond, sel in (("pfa", lambda t: t["y"] == 0), ("mdr_0", lambda t: t["y"] == 1 and t["snr"] == 0),
                          ("mdr_10", lambda t: t["y"] == 1 and t["snr"] == 10)):
            rr = [t for t in tr if sel(t)]
            err = [t[f"alarm_{m}"] if cond == "pfa" else not t[f"alarm_{m}"] for t in rr]
            k, n = sum(err), len(err)
            win_err = len({t["window"] for t, e in zip(rr, err) if e})
            ref = summ["E5_video_optical"]["methods"][m][cond]
            e5[f"{m}.{cond}"] = {"errors": k, "n": n, "windows_with_error": win_err,
                                 "matches_summary": (k == ref["errors"] and win_err == ref["windows_with_any_error"]),
                                 "wilson_neff11_reported": ref["wilson95_neff11"],
                                 "clopper_pearson_windows": [float(beta.ppf(0.025, win_err, 11 - win_err + 1)) if win_err else 0.0,
                                                             float(beta.ppf(0.975, win_err + 1, 11 - win_err))],
                                 "clopper_pearson_trials_naive": [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
                                                                  float(beta.ppf(0.975, k + 1, n - k))]}
    rep["E5_pooled"] = e5
    # donor interval overlaps across all E5 trials using the same donor
    by = {}
    for t in tr:
        if t["y"] == 1:
            by.setdefault(t["donor_rid"], []).append(t["donor_interval_s"])
    nover = 0
    for d, iv in by.items():
        iv.sort()
        for a, b in zip(iv[:-1], iv[1:]):
            nover += int(b[0] < a[1])
    rep["E5_donor_interval_overlaps"] = {"donors": len(by), "uses": sum(len(v) for v in by.values()),
                                         "max_uses_one_donor": max(len(v) for v in by.values()),
                                         "overlapping_consecutive_pairs": nover}
    rep["E5_cross"] = {}
    for mode in ("imprint_only", "media_only"):
        for snr in (0, 10):
            rr = [d for d in e5diag if d["mode"] == mode and d["snr"] == snr]
            rep["E5_cross"][f"{mode}_{snr}dB"] = {"n": len(rr), "ours_alarms": sum(d["alarm_ours"] for d in rr),
                                                 "analytic_alarms": sum(d["alarm_analytic"] for d in rr)}
    (OUT / "verify_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("MISMATCHES:", len(rep["mismatches"]))
    for m in rep["mismatches"][:40]:
        print(m)


if __name__ == "__main__":
    main()
