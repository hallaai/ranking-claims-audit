"""Case 2 analysis. Pairs = (baseline model, new model). How often does 23 pairs of real, working offline metrics look like 'no correlation'?"""
import json, numpy as np
Z = json.load(open("results/zoo.json")); V = np.load("data/zoo_users.npz")["V"]; n = V.shape[1]; r = np.random.default_rng(0); out = {}
off = {k: np.array([z[k] for z in Z]) for k in ("auc", "gauc", "auc_rand", "gauc_rand")}; val = V.mean(1); c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
M = len(Z); print("models", M, "users", n)
h = r.permutation(n); a, b = h[:n // 2], h[n // 2:]; Va, Vb = V[:, a].mean(1), V[:, b].mean(1)
f = lambda r_, m, z=1.645: (float(np.tanh(np.arctanh(r_) - z / np.sqrt(m - 3))), float(np.tanh(np.arctanh(r_) + z / np.sqrt(m - 3))))
print("Fisher 90% interval at r=-0.1: n=23", f(-.1, 23), " n=46", f(-.1, 46)); out["fisher23"] = f(-.1, 23)
i, j = np.triu_indices(M, 1); sg = np.where(r.random(len(i)) < .5, 1, -1)
sets = {"all pairs": np.ones(len(i), bool), "close pairs (|dAUC|<0.02)": np.abs(off["auc"][i] - off["auc"][j]) < .02}
click = np.array([z["target"] == "is_click" for z in Z]); sets["click-trained only"] = click[i] & click[j]
for name, m in sets.items():
    print(f"\n{name}: {m.sum()} pairs")
    for k in off:
        row = {}
        for t, tn in enumerate(("click", "long_view", "like")):
            x = (off[k][i] - off[k][j])[m] * sg[m]; y = (val[i, t] - val[j, t])[m] * sg[m]
            row[tn] = c(x, y); row["sign_" + tn] = float((np.sign(x) == np.sign(y))[(x != 0)].mean())
        out.setdefault(name, {})[k] = row; print(f"  {k:10s}", {a_: round(b_, 3) for a_, b_ in row.items()})
print("\nsplit-half reliability of the online difference (half the users each):", [round(c((Va[i, t] - Va[j, t]) * sg, (Vb[i, t] - Vb[j, t]) * sg), 3) for t in range(3)])
# small studies: 23 pairs, each judged by an A/B test with m users per arm
print("\n23-pair studies: share that would report r <= 0 / median r / 5-95% range")
sd = V.std(1)
for name in ("all pairs", "close pairs (|dAUC|<0.02)"):
    P = np.flatnonzero(sets[name])
    for k in ("auc", "gauc"):
        for m in (1000, 10000, 100000, np.inf):
            rs = []
            for _ in range(4000):
                q = r.choice(P, 23, replace=False); s = np.where(r.random(23) < .5, 1, -1); ii, jj = i[q], j[q]; noise = 0 if m == np.inf else r.normal(size=23) * np.sqrt((sd[ii, 0] ** 2 + sd[jj, 0] ** 2) / m)
                rs.append(c((off[k][ii] - off[k][jj]) * s, (val[ii, 0] - val[jj, 0]) * s + noise))
            rs = np.array(rs); e = dict(neg=float((rs <= 0).mean()), med=float(np.median(rs)), lo=float(np.percentile(rs, 5)), hi=float(np.percentile(rs, 95)), inside=float((rs <= .19).mean())); out.setdefault("studies", []).append(dict(pairs=name, metric=k, users=None if m == np.inf else m, **e)); print(f"  {name:26s} {k:5s} users/arm {m:>8}: r<=0 {100*e['neg']:.0f}%  median {e['med']:.2f}  [{e['lo']:.2f}, {e['hi']:.2f}]")
# decision value: pick the best model by each offline metric
for k in off: b_ = int(np.argmax(np.where(click, off[k], -1))); print("best by", k, Z[b_]["f"], "value", val[b_].round(4), "best possible", val.max(0).round(4), "random", val[0].round(4)); out.setdefault("pick", {})[k] = [Z[b_]["f"], val[b_].tolist()]
out["best"] = val.max(0).tolist(); out["random"] = val[0].tolist(); json.dump(out, open("results/zoo_summary.json", "w"), indent=1)
