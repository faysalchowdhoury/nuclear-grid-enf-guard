"""Multi-seed benchmarks (seeds 42, 101, 202, 303, 404).

E1  Injection-SNR sweep (-20..+10 dB): replay attack masked by ENF imprinting on the camera
    branch.  Methods: (1) Nagothu-style single-bus ENF correlation, (2) unstructured 1D-CNN,
    (3) spectral-kurtosis detector, (4) three-arm Wavelet-EKF observer (+ ablations), and the
    CRLB-implied MDR floor of an ideal rigidity detector.
E2  Heavy inductive motor-start stress: real PLAID motor inrush currents dropped across the
    camera-branch RL impedance in *both* hypotheses; detectors keep their E1 thresholds.
E3  Online UPS isolation: UPS arm in battery (free-running) mode; false-alarm behaviour and
    the K=2 fallback.
E4  Reference-arm compromise: the adversary injects on the main-bus arm instead of the camera
    branch; tampered-arm localisation (2-of-3 rigidity vote).
E5  Zero-shot controlled replay injection on real rolling-shutter optical ENF (one matched
    Zenodo video/mains pair, 11 non-overlapping 60 s windows, paired H0/H1 design; see
    ``experiments/e5_optical.py``).  No E5 data is used for training, tuning or calibration.

All decisions use Neyman-Pearson thresholds set at PFA = 1% on attack-free calibration
trials drawn from recordings disjoint from the test recordings.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from scipy.stats import norm

from experiments import e5_optical as E5
from experiments import trials as T
from models import baselines as B
from models import enf
from models.circuit_observer import (ObserverConfig, WaveletRLObserver, analytic_rigidity_score,
                                     localize_tampered_arm)

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CACHE = ART / "cache"
SEEDS = [42, 101, 202, 303, 404]
PFA = 0.01
CHUNK = 48
CACHE_SCHEMA = 2  # 172 observer features, A^2/(4 sigma^2) tone SNR, spec metadata, E5 block
T_CRIT_4DF = 2.7764451051977987  # Student t_{0.975, 4} for the 5-seed interval


# ----------------------------------------------------------------------------- helpers
def nagothu(batch):
    return B.nagothu_single_bus_score(batch["media"], batch["C"], T.FS, T.F0, batch["h_media"],
                                      media_enf=batch.get("media_enf"))


def nagothu_ref(batch, arm="M"):
    """Two-arm variant that trusts a fixed reference arm (used in E4)."""
    return B.nagothu_single_bus_score(batch["media"], batch[arm], T.FS, T.F0, batch["h_media"],
                                      media_enf=batch.get("media_enf"))


def sk(batch):
    return B.spectral_kurtosis_score(batch["C"], T.FS, T.F0)


def crlb_floor_terms(batch, specs, recs):
    """Per-trial detectability d of the ideal rigidity detector (C vs M) at the CRLB."""
    d = np.zeros(len(specs))
    for b, s in enumerate(specs):
        if s["y"] == 0:
            continue
        ref = recs[s["rec"]].ref[s["off"]:s["off"] + T.N].astype(np.float64)
        inj = recs[s["donor"]].ref[s["doff"]:s["doff"] + T.N].astype(np.float64)
        g = np.sqrt(10 ** (s["snr"] / 10))
        f_clean = enf.hilbert_if(ref, T.FS, T.F0)
        f_att = enf.hilbert_if(ref + g * inj, T.FS, T.F0)
        dev = f_att - f_clean
        snr_c = enf.tone_snr(batch["C"][b], T.FS, T.F0)
        snr_m = enf.tone_snr(batch["M"][b], T.FS, T.F0)
        n1 = int(T.FS)
        var = enf.crlb_freq_var(snr_c, n1, T.FS) + enf.crlb_freq_var(snr_m, n1, T.FS)
        d[b] = np.sqrt(np.sum(dev ** 2) / var)
    return d


def run_features(specs, recs, noise, obs, motors=None, want_cnn=False, want_floor=False,
                 zero_current=False):
    feats, scores, cnn_x, extra = [], {"nagothu": [], "sk": [], "nag_M": []}, [], \
        {"loc": [], "analytic": [], "floor_d": [], "rho_media_M": [], "rho_media_C": []}
    t0 = time.time()
    for i in range(0, len(specs), CHUNK):
        sp = specs[i:i + CHUNK]
        b = T.materialize(sp, recs, noise, motors)
        if zero_current:
            b["iC"] = np.zeros_like(b["iC"])
        X, info = obs.features(b)
        feats.append(X)
        scores["nagothu"].append(nagothu(b))
        scores["nag_M"].append(nagothu_ref(b, "M"))
        scores["sk"].append(sk(b))
        extra["loc"].append(localize_tampered_arm(info))
        extra["analytic"].append(analytic_rigidity_score(info))
        extra["rho_media_M"].append(info["rho_media_M"])
        extra["rho_media_C"].append(info["rho_media_C"])
        if want_floor:
            extra["floor_d"].append(crlb_floor_terms(b, sp, recs))
        if want_cnn:
            x = B.cnn_inputs(b)[..., ::2]  # 200 Hz keeps the 50/100 Hz ENF bands
            cnn_x.append(x.astype(np.float16))
        print(f"    {i + len(sp)}/{len(specs)}  {time.time() - t0:.0f}s", flush=True)
    out = {"X": np.concatenate(feats), **{k: np.concatenate(v) for k, v in scores.items()}}
    assert np.isfinite(out["X"]).all(), "non-finite observer features"
    for k, v in extra.items():
        if v:
            out[k] = np.concatenate(v)
    if want_cnn:
        out["cnn_x"] = np.concatenate(cnn_x)
    out["y"] = np.array([s["y"] for s in specs])
    out["snr"] = np.array([np.nan if s["snr"] is None else s["snr"] for s in specs])
    # spec metadata, so that unique source recordings / donors can be counted from the cache
    out["rec"] = np.array([s["rec"] for s in specs])
    out["off"] = np.array([s["off"] for s in specs])
    out["donor"] = np.array([-1 if s["donor"] is None else s["donor"] for s in specs])
    return out


def thr_at(scores_h0, pfa=PFA):
    return float(np.quantile(scores_h0, 1 - pfa))


def auc(s0, s1):
    """Mann-Whitney AUC: P(score_attack > score_clean) + 0.5 P(tie)."""
    s0, s1 = np.asarray(s0), np.asarray(s1)
    if len(s0) == 0 or len(s1) == 0:
        return float("nan")
    return float(np.mean(s1[:, None] > s0[None, :]) + 0.5 * np.mean(s1[:, None] == s0[None, :]))


def mdr_at_test_pfa(s0, s1, pfa):
    """MDR at an exact empirical test false-alarm rate, by linear interpolation of the test
    ROC (step ROC over all distinct thresholds).  Separates threshold-calibration variance
    from feature separability; it uses test labels and is NOT an operational detector."""
    s0, s1 = np.asarray(s0, float), np.asarray(s1, float)
    thr = np.unique(np.concatenate([s0, s1, [np.inf]]))[::-1]
    fpr = np.array([np.mean(s0 > t) for t in thr])
    tpr = np.array([np.mean(s1 > t) for t in thr])
    fpr = np.concatenate([fpr, [1.0]])
    tpr = np.concatenate([tpr, [1.0]])
    # for ties in fpr keep the best tpr (upper ROC envelope at that false-alarm level)
    uf, inv = np.unique(fpr, return_inverse=True)
    best = np.zeros(uf.size)
    np.maximum.at(best, inv, tpr)
    return float(1.0 - np.interp(pfa, uf, best))


def per_snr(score, thr, y, snr, snrs, matched=False):
    res = {"pfa": float(np.mean(score[y == 0] > thr)), "n_h0": int((y == 0).sum())}
    for s in snrs:
        m = (y == 1) & (snr == s)
        res[f"mdr_{s}"] = float(np.mean(score[m] <= thr))
        res[f"auc_{s}"] = auc(score[y == 0], score[m])
        res[f"n_h1_{s}"] = int(m.sum())
        if matched:
            res[f"mdr_at_pfa1_{s}"] = mdr_at_test_pfa(score[y == 0], score[m], 0.01)
            res[f"mdr_at_pfa3_{s}"] = mdr_at_test_pfa(score[y == 0], score[m], 0.03)
    return res


def cal_pfa(score_cal, thr):
    return {"pfa": float(np.mean(np.asarray(score_cal) > thr)), "n_h0": int(len(score_cal))}


FEATURE_SETS = None


def feature_masks(obs: WaveletRLObserver, n_feat: int):
    """Index masks for ablations, following the order in WaveletRLObserver.features."""
    c = obs.cfg
    idx, k = {}, 0
    media = list(range(k, k + 2 * len(c.arms))); k += 2 * len(c.arms)
    media_arm = {a: [media[2 * j], media[2 * j + 1]] for j, a in enumerate(c.arms)}
    rig = {}
    for a, b in (("M", "C"), ("U", "C"), ("M", "U")):
        rig[a + b] = list(range(k, k + 4)); k += 4
    scat = list(range(k, n_feat))
    allf = list(range(n_feat))
    idx["full_K3"] = allf
    idx["K2_MC"] = media_arm["M"] + media_arm["C"] + rig["MC"] + scat
    idx["K2_MC_no_scattering"] = media_arm["M"] + media_arm["C"] + rig["MC"]
    idx["no_scattering"] = media + rig["MC"] + rig["UC"] + rig["MU"]
    idx["rigidity_scattering_only"] = rig["MC"] + rig["UC"] + rig["MU"] + scat
    return idx


N_FEAT = 172  # 6 media + 12 rigidity + 153 scattering (zeroth order excluded) + 1 NIS


# ----------------------------------------------------------------------------- main
def e5_features(seed, test_i, recs, noise, obs, e5src):
    specs = E5.make_specs(test_i, recs, seed)
    b = E5.materialize(specs, e5src["mains"], e5src["opt"], recs, noise)
    X, info = obs.features(b)
    assert np.isfinite(X).all(), "non-finite E5 features"
    return {"X": X, "nagothu": nagothu(b), "sk": sk(b), "analytic": analytic_rigidity_score(info),
            "loc": localize_tampered_arm(info), "y": b["y"], "snr": b["snr"],
            "specs": json.dumps(specs)}


def run_seed(seed, recs, noise, motors, rl_default, args, e5src):
    rng = np.random.default_rng(seed)
    fit_i, cal_i, test_i = T.split(len(recs), seed)
    obs = WaveletRLObserver(ObserverConfig())
    cpath = CACHE / f"seed{seed}.npz"
    if cpath.exists() and not args.recompute:
        D = dict(np.load(cpath, allow_pickle=True))
        D = {k: D[k].item() if D[k].dtype == object and D[k].shape == () else D[k] for k in D}
        if int(D.get("schema", 0)) != CACHE_SCHEMA:
            raise RuntimeError(f"{cpath} was written by an older pipeline; rerun with --recompute")
    else:
        D = {}
        sp_fit = T.make_specs(recs, fit_i, rng)
        sp_cal = T.make_specs(recs, cal_i, rng, snrs_db=[])
        sp_test = T.make_specs(recs, test_i, rng)
        print(f" seed {seed}: fit {len(sp_fit)} cal {len(sp_cal)} test {len(sp_test)} trials", flush=True)
        D["fit"] = run_features(sp_fit, recs, noise, obs, want_cnn=True)
        D["cal"] = run_features(sp_cal, recs, noise, obs, want_cnn=True)
        D["test"] = run_features(sp_test, recs, noise, obs, want_cnn=True, want_floor=True)
        # E2: motor-start stress on the test recordings (both hypotheses)
        D["motor"] = {}
        for kappa in args.kappas:
            mt = {"kappa": kappa, **rl_default}
            sp = T.make_specs(recs, test_i, np.random.default_rng(seed + 7), snrs_db=[-10, 0, 10], motor=mt)
            D["motor"][str(kappa)] = run_features(sp, recs, noise, obs, motors, want_cnn=True)
            if kappa == max(args.kappas):  # ablation: observer without the branch-current input
                D["motor"][str(kappa) + "_norl"] = run_features(sp, recs, noise, obs, motors, zero_current=True)
        sp_cal_m = T.make_specs(recs, cal_i, np.random.default_rng(seed + 9), snrs_db=[],
                                motor={"kappa": args.kappas[0], **rl_default})
        D["motor_cal"] = run_features(sp_cal_m, recs, noise, obs, motors)
        # E3: UPS battery mode
        sp = T.make_specs(recs, test_i, np.random.default_rng(seed + 11), snrs_db=[0, 10], ups_mode="battery")
        D["ups_batt"] = run_features(sp, recs, noise, obs, want_cnn=True)
        sp = T.make_specs(recs, cal_i, np.random.default_rng(seed + 12), snrs_db=[], ups_mode="battery")
        D["ups_batt_cal"] = run_features(sp, recs, noise, obs, want_cnn=True)
        # E4: attack on the main-bus arm
        sp = T.make_specs(recs, test_i, np.random.default_rng(seed + 13), snrs_db=[0, 10], attack_branch="M")
        D["attackM"] = run_features(sp, recs, noise, obs, want_cnn=True)
        # E5: zero-shot optical replay (features only; models/thresholds come from ENF-WHU)
        D["e5"] = e5_features(seed, test_i, recs, noise, obs, e5src)
        D["snr_convention"] = "A2_over_4sigma2"
        D["schema"] = CACHE_SCHEMA
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, **{k: np.array(v, dtype=object) for k, v in D.items()})

    snrs = T.SNRS_DB
    fit, cal, test = D["fit"], D["cal"], D["test"]
    for part in ("fit", "cal", "test"):
        assert D[part]["X"].shape[1] == N_FEAT, (part, D[part]["X"].shape)
    # recording-level isolation (Gate B): the three splits share no source recording, and every
    # donor of a split comes from that split
    rs = {p: set(D[p]["rec"].tolist()) for p in ("fit", "cal", "test")}
    assert not (rs["fit"] & rs["cal"]) and not (rs["fit"] & rs["test"]) and not (rs["cal"] & rs["test"])
    for p in ("fit", "test"):
        dn = set(D[p]["donor"][D[p]["donor"] >= 0].tolist())
        assert dn <= rs[p], f"{p} donors leak across splits"
    assert set(fit_i) == rs["fit"] and set(cal_i) == rs["cal"] and set(test_i) == rs["test"]
    h1t = test["y"] == 1
    res = {"n_trials": {"fit": int(len(fit["y"])), "cal": int(len(cal["y"])), "test": int(len(test["y"])),
                        "test_h0": int((test["y"] == 0).sum()),
                        "test_h1_per_snr": int((h1t & (test["snr"] == snrs[0])).sum())},
           "n_unique": {"fit_recordings": len(rs["fit"]), "cal_recordings": len(rs["cal"]),
                        "test_recordings": len(rs["test"]),
                        "test_h0_windows": int(len({(r, o) for r, o, y in zip(test["rec"], test["off"], test["y"])
                                                    if y == 0})),
                        "test_h1_base_windows": int(len({(r, o) for r, o, y in
                                                         zip(test["rec"], test["off"], test["y"]) if y == 1})),
                        "test_donor_recordings": int(len(set(test["donor"][h1t].tolist())))}}
    calib = {}
    # (1) Nagothu single-bus
    th = thr_at(cal["nagothu"])
    res["nagothu"] = per_snr(test["nagothu"], th, test["y"], test["snr"], snrs, matched=True)
    calib["nagothu"] = cal_pfa(cal["nagothu"], th)
    # (3) spectral kurtosis
    th_sk = thr_at(cal["sk"])
    res["spectral_kurtosis"] = per_snr(test["sk"], th_sk, test["y"], test["snr"], snrs, matched=True)
    calib["spectral_kurtosis"] = cal_pfa(cal["sk"], th_sk)
    # (2) 1D-CNN on all four channels (M, C, U, media), and the same architecture, epoch and
    # optimiser budget on the three channels (M, C, media) a K=2 verifier is allowed to see
    cnn = B.train_cnn(fit["cnn_x"].astype(np.float32), fit["y"].astype(np.float32), seed, epochs=args.cnn_epochs)
    s_cal = B.cnn_score(cnn, cal["cnn_x"].astype(np.float32))
    s_test = B.cnn_score(cnn, test["cnn_x"].astype(np.float32))
    th_cnn = thr_at(s_cal)
    res["cnn1d"] = per_snr(s_test, th_cnn, test["y"], test["snr"], snrs, matched=True)
    calib["cnn1d"] = cal_pfa(s_cal, th_cnn)
    K2CH = list(B.K2_CHANNELS)
    cnn2 = B.train_cnn(fit["cnn_x"][:, K2CH].astype(np.float32), fit["y"].astype(np.float32), seed,
                       epochs=args.cnn_epochs)
    s2_cal = B.cnn_score(cnn2, cal["cnn_x"][:, K2CH].astype(np.float32))
    th_cnn2 = thr_at(s2_cal)
    res["cnn1d_K2_MC"] = per_snr(B.cnn_score(cnn2, test["cnn_x"][:, K2CH].astype(np.float32)), th_cnn2,
                                 test["y"], test["snr"], snrs, matched=True)
    calib["cnn1d_K2_MC"] = cal_pfa(s2_cal, th_cnn2)
    # (4) ours + ablations
    masks = feature_masks(obs, fit["X"].shape[1])
    models = {}
    for name, m in masks.items():
        ob = WaveletRLObserver(ObserverConfig())
        ob.fit(fit["X"][:, m], fit["y"], cal["X"][:, m], seed=seed)
        models[name] = (ob, m)
        res[f"ours_{name}"] = per_snr(ob.score(test["X"][:, m]), ob.thr, test["y"], test["snr"], snrs,
                                      matched=True)
        calib[f"ours_{name}"] = cal_pfa(ob.score(cal["X"][:, m]), ob.thr)
    th_an = thr_at(cal["analytic"])
    res["ours_analytic_rigidity"] = per_snr(test["analytic"], th_an, test["y"], test["snr"], snrs, matched=True)
    calib["ours_analytic_rigidity"] = cal_pfa(cal["analytic"], th_an)
    res["calibration"] = calib
    # CRLB floor of the ideal rigidity detector (Gaussian approximation, matched filter)
    z = norm.ppf(1 - PFA)
    fl = {}
    for s in snrs:
        m = (test["y"] == 1) & (test["snr"] == s)
        fl[f"mdr_{s}"] = float(np.mean(norm.cdf(z - test["floor_d"][m])))
    res["crlb_floor"] = fl
    # localisation (attack on C)
    loc = {}
    for s in snrs:
        m = (test["y"] == 1) & (test["snr"] == s)
        loc[f"acc_{s}"] = float(np.mean(test["loc"][m] == "C"))
    res["localisation_attack_on_C"] = loc
    # ROC points for the figure: the hardest condition (-20 dB) against all clean test trials
    sel = (test["y"] == 0) | (test["snr"] == -20)
    ob_full, mf = models["full_K3"]
    res["roc"] = {"y": test["y"][sel].tolist(),
                  "ours": ob_full.score(test["X"][sel][:, mf]).tolist(),
                  "nagothu": test["nagothu"][sel].tolist(),
                  "cnn": s_test[sel].tolist(), "sk": test["sk"][sel].tolist()}

    ob_ns, mns = models["no_scattering"]
    # E2 motor stress: E1 thresholds, both hypotheses with real inrush
    e2 = {}
    for key, Dm in D["motor"].items():
        r = {}
        r["nagothu"] = per_snr(Dm["nagothu"], th, Dm["y"], Dm["snr"], [-10, 0, 10])
        r["spectral_kurtosis"] = per_snr(Dm["sk"], th_sk, Dm["y"], Dm["snr"], [-10, 0, 10])
        if "cnn_x" in Dm:
            r["cnn1d"] = per_snr(B.cnn_score(cnn, Dm["cnn_x"].astype(np.float32)), th_cnn, Dm["y"], Dm["snr"],
                                 [-10, 0, 10])
        r["ours_full_K3"] = per_snr(ob_full.score(Dm["X"][:, mf]), ob_full.thr, Dm["y"], Dm["snr"], [-10, 0, 10])
        r["ours_no_scattering"] = per_snr(ob_ns.score(Dm["X"][:, mns]), ob_ns.thr, Dm["y"], Dm["snr"],
                                          [-10, 0, 10])
        e2[key] = r
    res["E2_motor"] = e2
    # E3 UPS battery mode
    Db, Dbc = D["ups_batt"], D["ups_batt_cal"]
    # Operational information is matched across methods: "sync_trained" rows get none; the
    # "K2_fallback" rows know the UPS is on battery (SNMP) and drop the U channel/features;
    # the "recalibrated" rows know the state and also get battery-mode calibration recordings.
    sb_cnn = B.cnn_score(cnn, Db["cnn_x"].astype(np.float32))
    e3 = {"nagothu": per_snr(Db["nagothu"], th, Db["y"], Db["snr"], [0, 10]),
          "spectral_kurtosis": per_snr(Db["sk"], th_sk, Db["y"], Db["snr"], [0, 10]),
          "cnn1d_sync_trained": per_snr(sb_cnn, th_cnn, Db["y"], Db["snr"], [0, 10]),
          "cnn1d_K2_fallback": per_snr(B.cnn_score(cnn2, Db["cnn_x"][:, K2CH].astype(np.float32)), th_cnn2,
                                       Db["y"], Db["snr"], [0, 10]),
          "cnn1d_recalibrated": per_snr(sb_cnn, thr_at(B.cnn_score(cnn, Dbc["cnn_x"].astype(np.float32))),
                                        Db["y"], Db["snr"], [0, 10]),
          "ours_full_K3_sync_trained": per_snr(ob_full.score(Db["X"][:, mf]), ob_full.thr, Db["y"], Db["snr"],
                                               [0, 10]),
          "ours_no_scattering_sync_trained": per_snr(ob_ns.score(Db["X"][:, mns]), ob_ns.thr, Db["y"],
                                                     Db["snr"], [0, 10])}
    obk2, mk2 = models["K2_MC"]
    e3["ours_K2_fallback"] = per_snr(obk2.score(Db["X"][:, mk2]), obk2.thr, Db["y"], Db["snr"], [0, 10])
    obk2n, mk2n = models["K2_MC_no_scattering"]
    e3["ours_no_scattering_K2_fallback"] = per_snr(obk2n.score(Db["X"][:, mk2n]), obk2n.thr, Db["y"], Db["snr"],
                                                   [0, 10])
    # recalibrated K3: threshold re-set on battery-mode calibration data (UPS state known via SNMP)
    thb = thr_at(ob_full.score(Dbc["X"][:, mf]))
    e3["ours_full_K3_recalibrated"] = per_snr(ob_full.score(Db["X"][:, mf]), thb, Db["y"], Db["snr"], [0, 10])
    thbn = thr_at(ob_ns.score(Dbc["X"][:, mns]))
    e3["ours_no_scattering_recalibrated"] = per_snr(ob_ns.score(Db["X"][:, mns]), thbn, Db["y"], Db["snr"],
                                                    [0, 10])
    res["E3_ups_battery"] = e3
    # E4 attack on main bus arm
    Da = D["attackM"]
    e4 = {"nagothu_branch_C": per_snr(Da["nagothu"], th, Da["y"], Da["snr"], [0, 10]),
          "trust_M_two_arm": per_snr(Da["nag_M"], thr_at(cal["nag_M"]), Da["y"], Da["snr"], [0, 10]),
          "spectral_kurtosis": per_snr(Da["sk"], th_sk, Da["y"], Da["snr"], [0, 10]),
          "ours_full_K3": per_snr(ob_full.score(Da["X"][:, mf]), ob_full.thr, Da["y"], Da["snr"], [0, 10]),
          "ours_no_scattering": per_snr(ob_ns.score(Da["X"][:, mns]), ob_ns.thr, Da["y"], Da["snr"], [0, 10])}
    for s in (0, 10):
        m = (Da["y"] == 1) & (Da["snr"] == s)
        e4[f"localisation_acc_M_{s}"] = float(np.mean(Da["loc"][m] == "M"))
    m0 = Da["y"] == 0
    e4["localisation_h0_label_distribution"] = {a: float(np.mean(Da["loc"][m0] == a)) for a in "MCU"}
    res["E4_attack_main_bus"] = e4
    # E5 zero-shot optical replay: ENF-WHU-trained models and ENF-WHU calibration thresholds
    De = D["e5"]
    specs = json.loads(str(De["specs"]))
    assert all(s["donor"] in set(test_i) for s in specs if s["y"] == 1), "E5 donor outside the test split"
    e5_scores = {"nagothu": (De["nagothu"], th), "spectral_kurtosis": (De["sk"], th_sk),
                 "ours_analytic_rigidity": (De["analytic"], th_an),
                 "ours_full_K3": (ob_full.score(De["X"][:, mf]), ob_full.thr)}
    trials_out = []
    for b, s in enumerate(specs):
        t = {**s, "seed_run": seed, "donor_rid": None if s["donor"] is None else recs[s["donor"]].rid,
             "donor_interval_s": None if s["doff"] is None else [s["doff"] / T.FS, s["doff"] / T.FS + T.WIN_S],
             "localised_arm": str(De["loc"][b])}
        for k, (sc, thr) in e5_scores.items():
            t[f"score_{k}"] = float(sc[b])
            t[f"alarm_{k}"] = bool(sc[b] > thr)
        trials_out.append(t)
    res["E5_trials"] = trials_out
    res["E5_thresholds"] = {k: float(v[1]) for k, v in e5_scores.items()}
    return res


def e5_summary(per_seed: dict) -> dict:
    """Descriptive E5 metrics.  Unit of evidence: the 11 optical windows (paired H0/H1);
    the 5 seeds re-draw donors and sensor noise only and are not independent datasets."""
    rows = [t for r in per_seed.values() for t in r["E5_trials"]]
    methods = [k[len("alarm_"):] for k in rows[0] if k.startswith("alarm_")]
    out = {"design": "zero-shot, paired; controlled replay injection on real rolling-shutter optical ENF",
           "n_optical_windows": E5.N_WIN, "window_intervals_s": E5.WINDOWS,
           "n_seeds": len(per_seed), "n_paired_conditions": 1 + len(E5.E5_SNRS),
           "conditions": ["H0_genuine"] + [f"H1_replay_{s:+d}dB" for s in E5.E5_SNRS],
           "n_trials": len(rows),
           "n_trials_per_condition": {"H0_genuine": sum(t["y"] == 0 for t in rows),
                                      **{f"H1_replay_{s:+d}dB": sum(t["y"] == 1 and t["snr"] == s for t in rows)
                                         for s in E5.E5_SNRS}},
           "n_donor_recordings": len({t["donor_rid"] for t in rows if t["y"] == 1}),
           "n_donor_recordings_per_seed": {sd: len({t["donor_rid"] for t in r["E5_trials"] if t["y"] == 1})
                                           for sd, r in per_seed.items()},
           "uncertainty": "Wilson 95% interval with effective n = 11 windows (seeds not treated as independent)",
           "methods": {}}
    conds = [("pfa", 0, None)] + [(f"mdr_{s}", 1, s) for s in E5.E5_SNRS]
    for m in methods:
        d = {}
        for cond, yv, sv in conds:
            rr = [t for t in rows if t["y"] == yv and (sv is None or t["snr"] == sv)]
            err = [(t[f"alarm_{m}"] if yv == 0 else not t[f"alarm_{m}"]) for t in rr]
            rate = float(np.mean(err))
            per_win = [int(sum(e for e, t in zip(err, rr) if t["window"] == k)) for k in range(E5.N_WIN)]
            per_seed_rate = [float(np.mean([e for e, t in zip(err, rr) if t["seed_run"] == int(sd)]))
                             for sd in per_seed]
            d[cond] = {"rate": rate, "errors": int(sum(err)), "n_trials": len(err),
                       "windows_with_any_error": int(sum(v > 0 for v in per_win)),
                       "errors_per_window": per_win, "per_seed_rate": per_seed_rate,
                       "wilson95_neff11": E5.wilson(rate, E5.N_WIN)}
        out["methods"][m] = d
    return out


def aggregate(per_seed: dict) -> dict:
    def walk(vals):
        if isinstance(vals[0], dict):
            return {k: walk([v[k] for v in vals]) for k in vals[0] if all(k in v for v in vals)}
        if isinstance(vals[0], (int, float)):
            a = np.asarray(vals, float)
            sd1 = float(np.nanstd(a, ddof=1)) if a.size > 1 else float("nan")
            h = T_CRIT_4DF * sd1 / np.sqrt(a.size)
            # t interval over seeds; seeds share recordings, so this describes seed-to-seed spread
            return {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a)), "per_seed": a.tolist(),
                    "ci95_seed": [float(np.nanmean(a) - h), float(np.nanmean(a) + h)]}
        return None
    seeds = list(per_seed)
    vals = [{k: v for k, v in per_seed[s].items() if k not in ("roc", "E5_trials", "E5_thresholds")}
            for s in seeds]
    return walk(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--cnn-epochs", type=int, default=12)
    ap.add_argument("--kappas", type=float, nargs="*", default=[1.0, 3.0])
    args = ap.parse_args()
    recs, noise, g0 = T.load_enfwhu()
    fits = json.loads((ART / "plaid_rl_fits.json").read_text())
    good = {k: v for k, v in fits.items() if v["identifiable"]}
    rl_default = {"R": float(np.median([v["R"] for v in good.values()])),
                  "L": float(np.median([v["L"] for v in good.values()]))}
    motors = [m for m in T.load_motor_currents(good) if m["id"] in good]
    print(f"recordings {len(recs)}  noise files {len(noise)}  motor clips {len(motors)}  RL {rl_default}")
    assert E5.check_disjoint(), "E5 windows overlap"
    e5src = {"mains": E5.load_mains_400(), "opt": E5.optical_enf_8s()}
    per_seed = {}
    for s in args.seeds:
        t0 = time.time()
        per_seed[str(s)] = run_seed(s, recs, noise, motors, rl_default, args, e5src)
        print(f"seed {s} done in {time.time() - t0:.0f}s", flush=True)
        (ART / "results_per_seed.json").write_text(json.dumps(per_seed))
    summ = {"seeds": args.seeds, "pfa_target": PFA, "snrs_db": T.SNRS_DB, "window_s": T.WIN_S,
            "arm_sensor_snr_db": T.ARM_SNR_DB, "rl_default": rl_default,
            "n_recordings": len(recs), "gate0": {k: g0[k] for k in ("n_total", "n_included", "criterion")},
            "metrics": aggregate(per_seed), "E5_video_optical": e5_summary(per_seed)}
    (ART / "results_summary.json").write_text(json.dumps(summ, indent=1))
    write_e5_manifest(per_seed)
    print("wrote artifacts/results_summary.json")


def write_e5_manifest(per_seed: dict) -> None:
    opt = E5.optical_enf_8s()
    prov = json.loads((ART / "data_provenance.json").read_text())["datasets"]["ENF-Moving-Video-DB"]["files"]
    man = {
        "experiment": "E5_video_optical",
        "label": "controlled replay-injection experiment on real rolling-shutter optical ENF "
                 "(not a physical adversarial camera compromise)",
        "protocol": "zero-shot: models and thresholds trained/calibrated on ENF-WHU fit/cal only; "
                    "no training, tuning or recalibration on the Zenodo recording",
        "optical_source": {"file": E5.VIDEO_FILE, "sha256": prov[E5.VIDEO_FILE]["sha256"],
                           "trace": "artifacts/" + E5.OPT_CACHE.name,
                           "trace_sha256": E5.sha256(E5.OPT_CACHE),
                           "extraction": "rolling-shutter NUDFT of row luminance, 100 Hz flicker / 2, "
                                         "8 s frames, 1 s hop, T_ro fixed at the Gate 0 estimate",
                           "T_ro_ms": opt["T_ro_ms"]},
        "mains_source": {"file": E5.MAINS, "sha256": prov[E5.MAINS]["sha256"], "fs_native": 1000,
                         "analysis_fs": T.FS},
        "alignment": {"time_axis": "tau = mains-file time (s)",
                      "video_time_minus_mains_time_s": opt["video_minus_mains_s"],
                      "source": "artifacts/gate0_report.json (lag search, fixed before E5)",
                      "n_matched_s": opt["n_matched_s"]},
        "windows": [{"k": k, "interval_s": [a, b], "half_open": True,
                     "mains_samples": [a * T.FS, b * T.FS],
                     "optical_frame_starts_tau_s": [a, a + E5.N_FRAMES - 1]}
                    for k, (a, b) in enumerate(E5.WINDOWS)],
        "windows_disjoint": E5.check_disjoint(),
        "snr_convention": "imprint power / bus power, both references normalised to unit 50 Hz amplitude (as E1)",
        "pairing": "paired evaluation: each window is the base of its H0 trial and of its H1 trials at "
                   "0 and +10 dB (not independent sampling)",
        "donor_policy": "donor drawn uniformly from the seed's held-out ENF-WHU test recordings; donor media is "
                        "ENF-WHU audio ENF (ENF-WHU has no video); donor mains reference imprinted on C",
        "seeds": [int(s) for s in per_seed],
        "trials": [t for r in per_seed.values() for t in r["E5_trials"]],
        "thresholds_from_enfwhu_calibration": {s: r["E5_thresholds"] for s, r in per_seed.items()},
    }
    (ART / "e5_manifest.json").write_text(json.dumps(man, indent=1))
    print("wrote artifacts/e5_manifest.json")


if __name__ == "__main__":
    main()
