import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
TH = 0.5


def inc(g):
    return {k for k, v in g["per_recording"].items() if v["rho_full"] >= TH and v.get("dur_s", 999) >= 60}


ia, ib = inc(a), inc(b)
print("repo cache included:", len(ia), " rebuild included:", len(ib))
print("only in repo:", sorted(ia - ib), " only in rebuild:", sorted(ib - ia))
dif = []
for k in a["per_recording"]:
    ra, rb = a["per_recording"][k]["rho_full"], b["per_recording"][k]["rho_full"]
    ha, hb = a["per_recording"][k]["h"], b["per_recording"][k]["h"]
    if abs(ra - rb) > 1e-3 or ha != hb:
        dif.append((k, round(ra, 3), round(rb, 3), ha, hb))
print("recordings with |drho|>1e-3 or different harmonic:", len(dif))
for d in sorted(dif, key=lambda x: -abs(x[1] - x[2]))[:12]:
    print("  ", d)
near = [(k, round(a["per_recording"][k]["rho_full"], 3), round(b["per_recording"][k]["rho_full"], 3))
        for k in a["per_recording"] if min(a["per_recording"][k]["rho_full"], b["per_recording"][k]["rho_full"]) < TH <= max(a["per_recording"][k]["rho_full"], b["per_recording"][k]["rho_full"])]
print("threshold crossings:", near)
print("repo excluded reasons sample:", list(a["excluded"].items())[:2])
