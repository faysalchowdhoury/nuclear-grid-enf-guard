import json
import sys

r = json.load(open(sys.argv[1]))
for s, d in r["per_seed"].items():
    print("SEED", s, "iso", d["isolation"])
    for m in ["spectral_kurtosis", "ours_full_K3", "nagothu"]:
        x = d["methods"][m]
        print("  ", m, "auc-20", round(x["auc_-20"], 3), "clusterCI", [round(v, 3) for v in x["auc_m20_cluster_boot95"]],
              "calboot", {k: [round(v, 3) for v in vv] for k, vv in x["cal_boot"].items()})
    b = d["E5_blocks"]
    print("  E5", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items() if not isinstance(v, dict)})
    print("  E5contrib", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in b.items() if isinstance(v, dict)})
    print("  donor", d["E5_donor_reuse"])
    e2, e3 = d["E2"], d["E3"]
    print("  E2k3 pfa full/noscat/norl", round(e2["3.0.ours_full_K3"]["pfa"], 3), round(e2["3.0.ours_no_scattering"]["pfa"], 3),
          round(e2["3.0_norl.ours_full_K3"]["pfa"], 3), " E2k1 full/noscat", round(e2["1.0.ours_full_K3"]["pfa"], 3),
          round(e2["1.0.ours_no_scattering"]["pfa"], 3), " E3sync full/ns", round(e3["ours_full_K3_sync_trained"]["pfa"], 3),
          round(e3["ours_no_scattering_sync_trained"]["pfa"], 3), " E1 pfa full/ns", round(d["methods"]["ours_full_K3"]["pfa"], 3),
          round(d["methods"]["ours_no_scattering"]["pfa"], 3))
for k, v in r["E5_pooled"].items():
    print(k, v["errors"], v["n"], v["windows_with_error"], v["matches_summary"], [round(x, 3) for x in v["wilson_neff11_reported"]],
          "CPwin", [round(x, 3) for x in v["clopper_pearson_windows"]], "CPnaive", [round(x, 3) for x in v["clopper_pearson_trials_naive"]])
print(r["E5_donor_interval_overlaps"])
print(r["E5_cross"])
