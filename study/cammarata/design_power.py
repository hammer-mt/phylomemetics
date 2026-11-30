"""python design_power.py -> results/cammarata/design_power.json. Sizes the follow-up (PLAN2.md) from this run's data.
Design use only: the score below was chosen after this run's results, so its values here are not evidence."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
HERE = Path(__file__).resolve().parent; R = HERE.parent / "results/cammarata"
z = np.load(R / "scores.npz"); K = list(map(str, z["keys"])); KI = {k: i for i, k in enumerate(K)}
units = json.load(open(R / "units.json"))["units"]; P2 = json.load(open(HERE / "data/part2_texts.json")); X = json.load(open(HERE / "data/part2_explanations.json"))
G = {g: [u for u in units if u["group"] == g and u["blind"] in P2] for g in ("batman", "random_pole", "random_direction")}
ALL = [u for us in G.values() for u in us]
rng = np.random.default_rng(0)


def auc(a, b):
    return float(((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])).mean())


def parts(u):
    M = z["ungated"] if u["kind"] == "dir" else z["gated"]
    v = lambda w, arm: np.array([M[KI[f"{w['blind']}|{arm}|{k}"], u["uid"]] for k in range(5)])
    own = v(u, "fire")
    return auc(own, v(u, "near")), auc(own, np.concatenate([v(w, "fire") for w in ALL if w is not u]))   # one common pool for every group


S = {g: np.array([parts(u) for u in us]) for g, us in G.items()}
score = {g: a.mean(1) for g, a in S.items()}                            # mean of the two AUCs
out = {"per_group": {g: dict(n=len(a), vs_near=round(float(a[:, 0].mean()), 4), vs_common_pool=round(float(a[:, 1].mean()), 4),
                             score=round(float(a.mean()), 4), sd=round(float(score[g].std(ddof=1)), 4)) for g, a in S.items()}}


def power(n, shrink, reps=1500, perms=400):
    """Chance that Batman beats directions (one-sided permutation p < 0.05 and gap >= 0.03), with the observed gap shrunk."""
    a, b = score["batman"], score["random_direction"]; gap = a.mean() - b.mean(); hit = 0
    for _ in range(reps):
        x = rng.choice(a, n) - gap * (1 - shrink); y = rng.choice(b, n); d = x.mean() - y.mean()
        s = np.concatenate([x, y]); sel = np.argsort(rng.random((perms, 2 * n)), 1)[:, :n]
        null = 2 * s[sel].mean(1) - s.sum() / n
        hit += d >= .03 and (np.sum(null >= d) + 1) / (perms + 1) < .05
    return round(hit / reps, 3)


out["power_batman_beats_direction"] = {f"n={n}": {f"gap x {s}": power(n, s) for s in (1, .75, .5)} for n in (32, 40, 48)}
low = {g: (len(us), sum(X[u["blind"]]["confidence"] == "low" for u in us)) for g, us in G.items()}
d = low["random_direction"]
out["low_confidence"] = {g: dict(n=a[0], low=a[1]) for g, a in low.items()}
out["low_confidence_fisher_p_vs_direction"] = {g: float(fisher_exact([[low[g][1], low[g][0] - low[g][1]], [d[1], d[0] - d[1]]])[1]) for g in ("batman", "random_pole")}
json.dump(out, open(R / "design_power.json", "w"), indent=1); print(json.dumps(out, indent=1))
