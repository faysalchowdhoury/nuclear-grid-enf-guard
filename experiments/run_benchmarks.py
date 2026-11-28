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


# ----------------------------------------------------------------------------- helpers
def nagothu(batch):
    return B.nagothu_single_bus_score(batch["media"], batch["C"], T.FS, T.F0, batch["h_media"])


def nagothu_ref(batch, arm="M"):
    """Two-arm variant that trusts a fixed reference arm (used in E4)."""
    return B.nagothu_single_bus_score(batch["media"], batch[arm], T.FS, T.F0, batch["h_media"])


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
    return out


def thr_at(scores_h0, pfa=PFA):
    return float(np.quantile(scores_h0, 1 - pfa))


def auc(s0, s1):
    """Mann-Whitney AUC: P(score_attack > score_clean) + 0.5 P(tie)."""
    s0, s1 = np.asarray(s0), np.asarray(s1)
    if len(s0) == 0 or len(s1) == 0:
        return float("nan")
    return float(np.mean(s1[:, None] > s0[None, :]) + 0.5 * np.mean(s1[:, None] == s0[None, :]))


def per_snr(score, thr, y, snr, snrs):
    res = {"pfa": float(np.mean(score[y == 0] > thr))}
    for s in snrs:
        m = (y == 1) & (snr == s)
        res[f"mdr_{s}"] = float(np.mean(score[m] <= thr))
        res[f"auc_{s}"] = auc(score[y == 0], score[m])
    return res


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
    idx["no_scattering"] = media + rig["MC"] + rig["UC"] + rig["MU"]
    idx["rigidity_scattering_only"] = rig["MC"] + rig["UC"] + rig["MU"] + scat
    return idx


N_FEAT = 172
ZEROTH_SCAT_COL = 18  # 6 media + 12 rigidity features precede the scattering block


def _drop_zeroth_scattering(D):
    """Caches written before the fix contain the signed zeroth-order scattering path (column 18),
    whose log is undefined for negative means.  Remove it so every set has the 172 features the
    current observer produces."""
    for v in D.values():
        if isinstance(v, dict):
            if "X" in v and v["X"].shape[1] == N_FEAT + 1:
                v["X"] = np.delete(v["X"], ZEROTH_SCAT_COL, axis=1)
            _drop_zeroth_scattering({k: w for k, w in v.items() if isinstance(w, dict)})


# ----------------------------------------------------------------------------- main
def run_seed(seed, recs, noise, motors, rl_default, args):
    rng = np.random.default_rng(seed)
    fit_i, cal_i, test_i = T.split(len(recs), seed)
    obs = WaveletRLObserver(ObserverConfig())
    cpath = CACHE / f"seed{seed}.npz"
    if cpath.exists() and not args.recompute:
        D = dict(np.load(cpath, allow_pickle=True))
        D = {k: D[k].item() if D[k].dtype == object and D[k].shape == () else D[k] for k in D}
        if "snr_convention" not in D:
            # Caches written before the effective real-tone SNR was fixed to A^2/(4 sigma^2)
            # (Kay eq. 3.41) used A^2/(2 sigma^2); the CRLB therefore doubles and the ideal
            # detector's matched-filter distance scales exactly by 1/sqrt(2).  Learned features
            # are standardised and the analytic statistic is threshold-invariant to this scale.
            D["test"]["floor_d"] = D["test"]["floor_d"] / np.sqrt(2.0)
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
        D["ups_batt_cal"] = run_features(sp, recs, noise, obs)
        # E4: attack on the main-bus arm
        sp = T.make_specs(recs, test_i, np.random.default_rng(seed + 13), snrs_db=[0, 10], attack_branch="M")
        D["attackM"] = run_features(sp, recs, noise, obs, want_cnn=True)
        D["snr_convention"] = "A2_over_4sigma2"
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, **{k: np.array(v, dtype=object) for k, v in D.items()})

    _drop_zeroth_scattering(D)
    snrs = T.SNRS_DB
    fit, cal, test = D["fit"], D["cal"], D["test"]
    res = {"n_trials": {"fit": int(len(fit["y"])), "cal": int(len(cal["y"])), "test": int(len(test["y"])),
                        "test_h0": int((test["y"] == 0).sum())}}
    # (1) Nagothu single-bus
    th = thr_at(cal["nagothu"])
    res["nagothu"] = per_snr(test["nagothu"], th, test["y"], test["snr"], snrs)
    # (3) spectral kurtosis
    th_sk = thr_at(cal["sk"])
    res["spectral_kurtosis"] = per_snr(test["sk"], th_sk, test["y"], test["snr"], snrs)
    # (2) 1D-CNN
    cnn = B.train_cnn(fit["cnn_x"].astype(np.float32), fit["y"].astype(np.float32), seed, epochs=args.cnn_epochs)
    s_cal = B.cnn_score(cnn, cal["cnn_x"].astype(np.float32))
    s_test = B.cnn_score(cnn, test["cnn_x"].astype(np.float32))
    th_cnn = thr_at(s_cal)
    res["cnn1d"] = per_snr(s_test, th_cnn, test["y"], test["snr"], snrs)
    # (4) ours + ablations
    masks = feature_masks(obs, fit["X"].shape[1])
    models = {}
    for name, m in masks.items():
        ob = WaveletRLObserver(ObserverConfig())
        ob.fit(fit["X"][:, m], fit["y"], cal["X"][:, m], seed=seed)
        models[name] = (ob, m)
        res[f"ours_{name}"] = per_snr(ob.score(test["X"][:, m]), ob.thr, test["y"], test["snr"], snrs)
    th_an = thr_at(cal["analytic"])
    res["ours_analytic_rigidity"] = per_snr(test["analytic"], th_an, test["y"], test["snr"], snrs)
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
        e2[key] = r
    res["E2_motor"] = e2
    # E3 UPS battery mode
    Db, Dbc = D["ups_batt"], D["ups_batt_cal"]
    e3 = {"nagothu": per_snr(Db["nagothu"], th, Db["y"], Db["snr"], [0, 10]),
          "cnn1d": per_snr(B.cnn_score(cnn, Db["cnn_x"].astype(np.float32)), th_cnn, Db["y"], Db["snr"], [0, 10]),
          "ours_full_K3_sync_trained": per_snr(ob_full.score(Db["X"][:, mf]), ob_full.thr, Db["y"], Db["snr"],
                                               [0, 10])}
    obk2, mk2 = models["K2_MC"]
    e3["ours_K2_fallback"] = per_snr(obk2.score(Db["X"][:, mk2]), obk2.thr, Db["y"], Db["snr"], [0, 10])
    # recalibrated K3: threshold re-set on battery-mode calibration data (UPS state known via SNMP)
    thb = thr_at(ob_full.score(Dbc["X"][:, mf]))
    e3["ours_full_K3_recalibrated"] = per_snr(ob_full.score(Db["X"][:, mf]), thb, Db["y"], Db["snr"], [0, 10])
    res["E3_ups_battery"] = e3
    # E4 attack on main bus arm
    Da = D["attackM"]
    e4 = {"nagothu_branch_C": per_snr(Da["nagothu"], th, Da["y"], Da["snr"], [0, 10]),
          "trust_M_two_arm": per_snr(Da["nag_M"], thr_at(cal["nag_M"]), Da["y"], Da["snr"], [0, 10]),
          "ours_full_K3": per_snr(ob_full.score(Da["X"][:, mf]), ob_full.thr, Da["y"], Da["snr"], [0, 10])}
    for s in (0, 10):
        m = (Da["y"] == 1) & (Da["snr"] == s)
        e4[f"localisation_acc_M_{s}"] = float(np.mean(Da["loc"][m] == "M"))
    m0 = Da["y"] == 0
    e4["localisation_h0_label_distribution"] = {a: float(np.mean(Da["loc"][m0] == a)) for a in "MCU"}
    res["E4_attack_main_bus"] = e4
    return res


def aggregate(per_seed: dict) -> dict:
    def walk(vals):
        if isinstance(vals[0], dict):
            return {k: walk([v[k] for v in vals]) for k in vals[0] if all(k in v for v in vals)}
        if isinstance(vals[0], (int, float)):
            a = np.asarray(vals, float)
            return {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a)), "per_seed": a.tolist()}
        return None
    seeds = list(per_seed)
    vals = [{k: v for k, v in per_seed[s].items() if k != "roc"} for s in seeds]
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
    per_seed = {}
    for s in args.seeds:
        t0 = time.time()
        per_seed[str(s)] = run_seed(s, recs, noise, motors, rl_default, args)
        print(f"seed {s} done in {time.time() - t0:.0f}s", flush=True)
        (ART / "results_per_seed.json").write_text(json.dumps(per_seed))
    summ = {"seeds": args.seeds, "pfa_target": PFA, "snrs_db": T.SNRS_DB, "window_s": T.WIN_S,
            "arm_sensor_snr_db": T.ARM_SNR_DB, "rl_default": rl_default,
            "n_recordings": len(recs), "gate0": {k: g0[k] for k in ("n_total", "n_included", "criterion")},
            "metrics": aggregate(per_seed)}
    (ART / "results_summary.json").write_text(json.dumps(summ, indent=1))
    print("wrote artifacts/results_summary.json")


if __name__ == "__main__":
    main()
