"""Paired comparison of the trained variants: AUC and log loss, users resampled together, several seeds averaged."""
import json, os, sys, numpy as np
A = np.load("data/tab1.npz"); N = len(A["video_id"]); T = ["is_click", "is_like", "long_view", "is_comment", "is_profile_enter"]
Y = np.stack([A[t] for t in T], 1); start = np.flatnonzero(A["start"]); u = A["user_id"]; BOOT = 400
def wauc(o, ties, y, W):
    """AUC for many user weightings at once; o sorts by score"""
    out = np.empty(len(W)); yo = y[o] > 0
    for i, w in enumerate(W):
        w = w[o]; neg = np.where(yo, 0, w); pos = np.where(yo, w, 0); cn = np.cumsum(neg); P, Q = pos.sum(), cn[-1]
        out[i] = (pos * (cn - neg * .5)).sum() / (P * Q) if P * Q else np.nan
    return out
def load(m, K, s, part):
    f = f"runs/{m}_K{K}_s{s}.npz"
    if not os.path.exists(f): return None
    z = np.load(f)
    if "p_" + part not in z.files: return None
    o = np.argsort(z["c_" + part], kind="stable"); return z["p_" + part][o], z["c_" + part][o]
def compare(names, K, part, ref, label):
    runs = {}; ci = None
    seeds = [s for s in range(5) if all(load(m, K, s, part if m not in ("hidden", "fake") else m) is not None or load("C", K, s, m) is not None for m in names)]
    for m in names:
        for s in seeds:
            p, c = load("C", K, s, m) if m in ("hidden", "fake") else load(m, K, s, part); assert ci is None or (c == ci).all(); ci = c; runs[m, s] = np.clip(p, 1e-6, 1 - 1e-6)
    if not seeds: return None
    y = Y[ci]; pos = ci - start[np.searchsorted(start, ci, "right") - 1]; uu = np.unique(u[ci], return_inverse=True)[1]; n = uu.max() + 1; r = np.random.default_rng(0)
    W = np.concatenate([np.ones((1, n)), r.multinomial(n, np.ones(n) / n, BOOT)]).astype(np.float32)[:, uu]
    out = dict(label=label, part=part, seeds=len(seeds), labels=len(ci), users=int(n), rows=[])
    print(f"\n== {label}: {part}, seeds {len(seeds)}, {len(ci)} labels, {n} users, reference {ref}")
    for t, name in enumerate(T):
        yt = y[:, t]; auc, ll = {}, {}
        for k, p in runs.items():
            auc[k] = wauc(np.argsort(p[:, t]), None, yt, W); l = -np.where(yt > 0, np.log(p[:, t]), np.log1p(-p[:, t])); ll[k] = l
        for m in names:
            a = np.mean([auc[m, s] for s in seeds], 0); d = a - np.mean([auc[ref, s] for s in seeds], 0); ps = [float(auc[m, s][0] - auc[ref, s][0]) for s in seeds]
            row = dict(task=name, model=m, auc=float(a[0]), d_auc=float(d[0]), lo=float(np.percentile(d[1:], 2.5)), hi=float(np.percentile(d[1:], 97.5)), per_seed=ps)
            for g, sel in (("all", pos >= 0), ("1", pos == 0), ("2-3", (pos >= 1) & (pos <= 2)), ("4-5", (pos >= 3) & (pos <= 4)), ("6+", pos >= 5)):
                L = np.mean([ll[m, s] for s in seeds], 0)[sel]; R = np.mean([ll[ref, s] for s in seeds], 0)[sel]; us = uu[sel]; dl = np.bincount(us, L - R, n); b = np.bincount(us, R, n); w = r.multinomial(n, np.ones(n) / n, BOOT)
                e = 100 * dl.sum() / b.sum(); bs = 100 * (w @ dl) / (w @ b); row["ne_" + g] = [float(e), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            out["rows"].append(row)
            if name in ("is_click", "long_view", "is_like"): print(f"{name:10s} {m:7s} AUC {row['auc']:.4f}  d {row['d_auc']:+.4f} [{row['lo']:+.4f},{row['hi']:+.4f}] seeds {[round(x,4) for x in ps]} | dNE% " + "  ".join(f"{g}:{row['ne_'+g][0]:+.2f}[{row['ne_'+g][1]:+.2f},{row['ne_'+g][2]:+.2f}]" for g in ("all", "1", "2-3", "4-5", "6+")))
    return out
if __name__ == "__main__":
    have = [m for m in "ABCEGD" if os.path.exists(f"runs/{m}_K8_s0.npz")]; R = []
    R.append(compare(have, 8, "last64", "A", "eight slates per history"))
    if "B" in have and len(have) > 2:
        R.append(compare([m for m in "BCED" if m in have], 8, "last64", "B", "same runs, position already known"))
        R.append(compare(["C", "hidden", "fake"], 8, "last64", "C", "one trained model, prefix changed at test time"))
    if os.path.exists("runs/G_K1_s0.npz"): R += [compare(["A", "G"], 1, p, "A", "paper protocol: one slate per history") for p in ("last8", "last64")]
    R.append(compare([m for m in have if m in "ABGC"], 8, "last8", "A", "eight slates per history, paper's test set"))
    json.dump([r for r in R if r], open("results_kuai.json", "w"), indent=1)
