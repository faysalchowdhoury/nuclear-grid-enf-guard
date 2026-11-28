"""Diagnostic: naive replay (donor media, NO power-line imprint) on ENF-WHU test recordings and on
the E5 windows.  Read-only on the repository.  Thresholds/models exactly as in run_benchmarks."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO))
from experiments import e5_optical as E5  # noqa: E402
from experiments import trials as T  # noqa: E402
from experiments.run_benchmarks import feature_masks  # noqa: E402
from models import baselines as B  # noqa: E402
from models.circuit_observer import ObserverConfig, WaveletRLObserver, analytic_rigidity_score  # noqa: E402

ART = REPO / "artifacts"
recs, noise, _ = T.load_enfwhu()
obs = WaveletRLObserver(ObserverConfig())
e5src = {"mains": E5.load_mains_400(), "opt": E5.optical_enf_8s()}
out = {}
for seed in [42, 101, 202, 303, 404]:
    D = dict(np.load(ART / "cache" / f"seed{seed}.npz", allow_pickle=True))
    D = {k: D[k].item() if D[k].dtype == object and D[k].shape == () else D[k] for k in D}
    fit, cal = D["fit"], D["cal"]
    mf = feature_masks(obs, fit["X"].shape[1])["full_K3"]
    ob = WaveletRLObserver(ObserverConfig()).fit(fit["X"][:, mf], fit["y"], cal["X"][:, mf], seed=seed)
    th_nag = float(np.quantile(cal["nagothu"], 0.99))
    th_an = float(np.quantile(cal["analytic"], 0.99))
    _, _, ti = T.split(len(recs), seed)
    # same construction as E1 attack trials, but imprint gain -> 0 (snr = -300 dB)
    sp = [s for s in T.make_specs(recs, ti, np.random.default_rng(seed + 99), snrs_db=[-300]) if s["y"] == 1]
    b = T.materialize(sp, recs, noise)
    X, info = obs.features(b)
    nag = B.nagothu_single_bus_score(b["media"], b["C"], T.FS, T.F0, b["h_media"])
    r = {"n": len(sp), "ours_alarms": int((ob.score(X[:, mf]) > ob.thr).sum()),
         "nagothu_alarms": int((nag > th_nag).sum()),
         "analytic_alarms": int((analytic_rigidity_score(info) > th_an).sum())}
    # E5: donor media, no imprint
    s5 = [dict(s, y=1) for s in E5.make_specs(ti, recs, seed) if s["y"] == 1]
    b5 = E5.materialize([dict(s, snr=-300) for s in s5], e5src["mains"], e5src["opt"], recs, noise)
    X5, i5 = obs.features(b5)
    n5 = B.nagothu_single_bus_score(b5["media"], b5["C"], T.FS, T.F0, b5["h_media"], media_enf=b5["media_enf"])
    r["E5_n"] = len(s5)
    r["E5_ours_alarms"] = int((ob.score(X5[:, mf]) > ob.thr).sum())
    r["E5_nagothu_alarms"] = int((n5 > th_nag).sum())
    out[str(seed)] = r
    print(seed, r, flush=True)
tot = {k: sum(v[k] for v in out.values()) for k in out["42"]}
print("TOTAL", tot)
(Path(sys.argv[2]) / "media_only.json").write_text(json.dumps({"per_seed": out, "total": tot}, indent=1))
