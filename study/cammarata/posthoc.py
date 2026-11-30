"""python posthoc.py -> results/cammarata/posthoc.json. POST HOC, written after seeing analyze.py's output. Not the verdicts."""
import json
import numpy as np
from analyze import G, A, KI, key, units, ref, P2, P1, perm, R
grp = {g: [u for u in units if u["group"] == g and (g == "gallery" or u["blind"] in P2)] for g in ("batman", "random_pole", "random_direction")}
pos = [u for u in units if u["group"] == "gallery" and P1[u["id"]]["pole"] == "positive"]
M = lambda g: A if g == "random_direction" else G
out = {}
def v(u, arm, k, g): return M(g)[KI[key(u, arm, k)], u["uid"]] / ref[u["uid"]]["ref"]
for g, us in list(grp.items()) + [("gallery", pos)]:
    rows = []
    allfire = {u["uid"]: np.array([[M(g)[KI[key(w, "fire", k)], u["uid"]] / ref[u["uid"]]["ref"] for k in range(5)] for w in us if w is not u]) for u in us}
    for u in us:
        f, n, d = (np.array([v(u, a, k, g) for k in range(5)]) for a in ("fire", "near", "far"))
        rows.append(dict(fire_mean=f.mean(), near_mean=n.mean(), far_mean=d.mean(), other_mean=allfire[u["uid"]].mean(), other_rate=(allfire[u["uid"]] >= .3).mean(),
                         fire_rate_30=(f >= .3).mean(), fire_rate_50=(f >= .5).mean(), fire_rate_70=(f >= .7).mean(),
                         # how often the unit's own "fire" texts outscore the other units' texts of the same kind: rank-based, no threshold
                         auc_own_vs_other=float(np.mean([(a > b) + .5 * (a == b) for a in f for b in allfire[u["uid"]].ravel()]))))
    out[g] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]} | dict(n=len(us))
    out[g]["_rows"] = rows
# threshold-free specificity of own texts against other units' texts, per unit: is it higher in neurons than directions?
A1 = np.array([r["auc_own_vs_other"] for r in out["batman"]["_rows"]]); A2 = np.array([r["auc_own_vs_other"] for r in out["random_pole"]["_rows"]]); A3 = np.array([r["auc_own_vs_other"] for r in out["random_direction"]["_rows"]])
out["auc_own_vs_other_tests"] = {"batman_minus_direction": perm(A1, A3), "random_pole_minus_direction": perm(A2, A3), "batman_minus_random_pole": perm(A1, A2)}
for g in out:
    if isinstance(out[g], dict): out[g].pop("_rows", None)
# random directions: why does the 30% bar fail? the share of ordinary text above it
json.dump(out, open(R / "posthoc.json", "w"), indent=1)
for k, x in out.items(): print(k, x)
