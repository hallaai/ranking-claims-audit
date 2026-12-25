"""Case 2 follow-ups: uncertainty that respects shared models, the role of the 'context' block, and what n=23 can exclude."""
import json, numpy as np
Z = json.load(open("results/zoo.json")); r = np.random.default_rng(1); M = len(Z); val = np.array([z["value"][0] for z in Z]); O = {k: np.array([z[k] for z in Z]) for k in ("auc", "gauc", "gauc_rand")}
ctx = np.array(["context" in z["f"] for z in Z]); clk = np.array([z["target"] == "is_click" for z in Z]); res = {}
def pc(k, ix, close=None):
    i, j = np.triu_indices(len(ix), 1); i, j = ix[i], ix[j]; m = i != j
    if close: m &= np.abs(O["auc"][i] - O["auc"][j]) < close
    x, y = (O[k][i] - O[k][j])[m], (val[i] - val[j])[m]; return (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())   # pair order is arbitrary, so no centring
for name, ix, cl in (("all", np.arange(M), None), ("close pairs", np.arange(M), .02), ("click-trained", np.flatnonzero(clk), None), ("click-trained, with context block", np.flatnonzero(clk & ctx), None), ("click-trained, without context block", np.flatnonzero(clk & ~ctx), None)):
    for k in O:
        b = [pc(k, r.choice(ix, len(ix)), cl) for _ in range(500)]; res[f"{name}|{k}"] = [pc(k, ix, cl), *np.percentile(b, [2.5, 97.5])]; print(f"{name:38s} {k:10s} r={res[f'{name}|{k}'][0]:+.2f}  95% (models resampled) [{res[f'{name}|{k}'][1]:+.2f}, {res[f'{name}|{k}'][2]:+.2f}]")
print("adding a block to a click model: mean change of offline AUC, within-user AUC, online clicks (relative)")
D = {tuple(sorted(z["f"])): i for i, z in enumerate(Z[:63])}
for b in ("user", "context", "userhist", "item", "itemhist", "cross"):
    q = [(D[k], D[tuple(sorted(k + (b,)))]) for k in D if b not in k]; a0, a1 = np.array(q).T; e = [float((O[m][a1] - O[m][a0]).mean()) for m in ("auc", "gauc")] + [float((val[a1] / val[a0] - 1).mean() * 100)]; res["add|" + b] = e; print(f"  +{b:9s} AUC {e[0]:+.4f}  within-user AUC {e[1]:+.4f}  online clicks {e[2]:+.1f}%")
for rho in (0, .15, .3, .5, .8):
    x = r.normal(size=(200000, 23)); y = rho * x + np.sqrt(1 - rho ** 2) * r.normal(size=x.shape); x -= x.mean(1, keepdims=1); y -= y.mean(1, keepdims=1); c = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1)); res[f"power|{rho}"] = float((c <= -.1).mean()); print(f"true r={rho}: P(observe r <= -0.1 with 23 pairs) = {100*(c<=-.1).mean():.2f}%")
json.dump(res, open("results/zoo_extra.json", "w"), indent=1)
