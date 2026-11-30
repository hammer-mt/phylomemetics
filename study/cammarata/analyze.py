"""python analyze.py   reads results/cammarata/{scores.npz,units.json,refs.json} and data/*_texts.json -> results/cammarata/summary.json"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE.parent / "results/cammarata"
z = np.load(R / "scores.npz"); K = list(map(str, z["keys"])); KI = {k: i for i, k in enumerate(K)}
G, A = z["gated"], z["ungated"]
units = json.load(open(R / "units.json"))["units"]; ref = {int(k): v for k, v in json.load(open(R / "refs.json")).items()}
P1 = json.load(open(HERE / "data/part1_texts.json")); P2 = json.load(open(HERE / "data/part2_texts.json"))
rng = np.random.default_rng(0)


def tex(u):
    """(key used in texts, text table, uid) for a unit."""
    return (u["id"], P1) if u["group"] == "gallery" else (u["blind"], P2)


def key(u, kind, k):
    return f"{tex(u)[0]}|{kind}|{k}"


def rates(u, M, r):
    """Strong-firing rate per arm, and the blind maximum as a share of the reference."""
    out = {a: float(np.mean([M[KI[key(u, a, k)], u["uid"]] >= .3 * r for k in range(5)])) for a in ("fire", "near", "far")}
    out["max_share"] = float(M[KI[key(u, "max", 0)], u["uid"]] / r)
    return out


def table(us, M, r_of):
    rows = [rates(u, M, r_of(u)) for u in us]
    f, n, d = (np.array([x[a] for x in rows]) for a in ("fire", "near", "far"))
    return dict(n=len(us), fire=round(float(f.mean()), 3), near=round(float(n.mean()), 3), far=round(float(d.mean()), 3),
                fire_minus_near=round(float((f - n).mean()), 3), wins=int((f > n).sum()), ties=int((f == n).sum()), losses=int((f < n).sum()),
                blind_max_beats_reference=round(float(np.mean([x["max_share"] >= 1 for x in rows])), 3),
                blind_max_median_share=round(float(np.median([x["max_share"] for x in rows])), 3)), rows


out = {}
# ---------------------------------------------------------------- Part 1
gal = [u for u in units if u["group"] == "gallery"]
pos = [u for u in gal if P1[u["id"]]["pole"] == "positive"]
out["part1"], _ = table(pos, G, lambda u: ref[u["uid"]]["ref"])
pk = [u for u in pos if u["published_peak"] > 0]
out["part1_against_published_peak"], _ = table(pk, G, lambda u: u["published_peak"])
out["part1_gate_ignored"], _ = table(pos, A, lambda u: ref[u["uid"]]["ref"])
mism = []
for u in pos:                                                              # their test has no such control: other neurons' should-fire texts
    r = ref[u["uid"]]["ref"]
    mism.append(np.mean([G[KI[f"{v['id']}|fire|{k}"], u["uid"]] >= .3 * r for v in pos if v is not u for k in range(5)]))
out["part1_other_neurons_texts_strong"] = round(float(np.mean(mism)), 4)
p = out["part1"]
d = p["fire"] - p["near"]
out["part1_verdict"] = ("replicates" if p["fire"] >= .60 and d >= .40 and p["far"] <= .05 else "fails" if d < .20 else "partial")
# ---------------------------------------------------------------- Part 2
grp = {g: [u for u in units if u["group"] == g and u["blind"] in P2] for g in ("batman", "random_pole", "random_direction")}
rows = {}
out["part2"] = {}
for g, us in grp.items():
    out["part2"][g], rr = table(us, G if g != "random_direction" else A, lambda u: ref[u["uid"]]["ref"])
    rows[g] = np.array([x["fire"] - x["near"] for x in rr])
    conf = [P2[u["blind"]].get("confidence") for u in us]
    out["part2"][g]["confidence"] = {c: conf.count(c) for c in ("high", "medium", "low")}


def perm(a, b, n=20000):
    d0 = a.mean() - b.mean(); s = np.concatenate([a, b]); h = 0
    for _ in range(n):
        q = rng.permutation(s); h += q[:len(a)].mean() - q[len(a):].mean() >= d0 - 1e-12
    return dict(diff=round(float(d0), 4), p=float((h + 1) / (n + 1)),
                ci=[round(float(x), 4) for x in np.percentile([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)], [2.5, 97.5])])


out["part2"]["batman_minus_random_direction"] = perm(rows["batman"], rows["random_direction"])
out["part2"]["batman_minus_random_pole"] = perm(rows["batman"], rows["random_pole"])
out["part2"]["random_pole_minus_random_direction"] = perm(rows["random_pole"], rows["random_direction"])
b = out["part2"]
ok = b["batman_minus_random_direction"]["diff"] >= .15 and b["batman_minus_random_direction"]["p"] < .05 and b["batman_minus_random_pole"]["diff"] >= -.10
out["part2_verdict"] = "supported" if ok else "not supported"
# other units' texts as a floor, by group
for g, us in grp.items():
    M = G if g != "random_direction" else A
    out["part2"][g]["other_units_texts_strong"] = round(float(np.mean([np.mean([M[KI[key(v, "fire", k)], u["uid"]] >= .3 * ref[u["uid"]]["ref"] for v in us if v is not u for k in range(5)]) for u in us])), 4)
# ---------------------------------------------------------------- Part 3
p3 = json.load(open(R / "part3.json"))
out["part3"] = dict(mean_gate_open_share_top12=round(float(np.mean([v["gate_open_share_top12"] for v in p3.values()])), 3),
                    units_mostly_echo=[v["label"] for v in p3.values() if v["gate_open_share_top12"] < .5],
                    mean_echo_to_open_ratio=round(float(np.mean([v["echo_to_open_ratio"] for v in p3.values()])), 3),
                    mean_sink_share=round(float(np.mean([v["sink_share"] for v in p3.values()])), 3))
json.dump(out, open(R / "summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
