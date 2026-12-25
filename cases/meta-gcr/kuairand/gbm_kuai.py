"""A context test with enough power, on all of KuaiRand-1K tab 1 (7.7M events) instead of 30k slates.

pointwise : user, topic, author and video-level history known before the slate starts + video attributes + hour
position  : pointwise + slot number
context   : position + what the EARLIER videos of the slate are (never how the user reacted to them)
fake      : the same context features, computed against the user's PREVIOUS slate
PLANT=x cancels a share x of the clicks that follow a video with the same topic: a positive control with a known answer."""
import os, sys, json, time, numpy as np
from catboost import CatBoostClassifier, Pool
A = np.load("data/tab1.npz"); I = np.load("data/items.npz"); v = A["video_id"]; u = A["user_id"].astype(np.int64); N = len(v); start = np.flatnonzero(A["start"]); size = np.diff(np.r_[start, N]); sl = np.repeat(np.arange(len(start)), size); pos = np.arange(N) - start[sl]; t = A["time_ms"]
tag, au, mu, dur = I["t1"][v], I["author_id"][v].astype(np.int64), I["music_id"][v].astype(np.int64), np.minimum(A["duration_ms"], 600000).astype(np.float32)
Y0 = {k: A[k].astype(np.float32) for k in ("is_click", "long_view")}
def past(key, y, a, order):
    """smoothed mean of y and count over earlier events with the same key, events of the same timestamp and user excluded"""
    o = np.lexsort((order, key)); k, s = key[o], sl[o]; g = np.r_[True, k[1:] != k[:-1]]; new = g | np.r_[True, s[1:] != s[:-1]]
    cs = np.r_[0, np.cumsum(y[o], dtype=np.float64)][:-1]; i = np.arange(N); f = np.flatnonzero(g)[np.cumsum(g) - 1]; b = np.flatnonzero(new)[np.cumsum(new) - 1]
    n = (b - f).astype(np.float32); m = ((cs[b] - cs[f]) + a * .46) / (n + a); r1, r2 = np.empty(N, np.float32), np.empty(N, np.float32); r1[o], r2[o] = m, n; return r1, r2
seq = np.arange(N)
def feats(y):
    F = []
    for key, a, order in ((u, 20, seq), (u * 100 + tag, 10, seq), (au, 20, t), (v.astype(np.int64), 20, t)): F += past(key, y, a, order)
    c = np.r_[0, np.cumsum(y, dtype=np.float64)]; b = start[sl]; us = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]); f = us[np.searchsorted(us, b, "right") - 1]; w = np.maximum(b - 50, f); F.append(((c[b] - c[w] + 5) / (b - w + 10)).astype(np.float32))
    return F
static = [tag.astype(np.float32), I["t2"][v].astype(np.float32), dur, I["upload_type"][v].astype(np.float32), I["music_type"][v].astype(np.float32), I["video_type"][v].astype(np.float32), ((t // 3600000 + 8) % 24).astype(np.float32)]
def context(shift, aff, arate):
    """compare each video with the first `pos` videos of its own slate (shift=0) or of the user's previous slate (shift=1)"""
    z = np.zeros(N, np.float32); same_prev, n_tag, n_au, n_mu, sd, sa, st, nn = (z.copy() for _ in range(8)); pt = z.copy() - 1; pd = z.copy() - 1; pa = z.copy() - 1; P = np.arange(N) - pos
    src0 = P if shift == 0 else np.where(sl > 0, start[np.maximum(sl - 1, 0)], -1); lim = P + pos if shift == 0 else P
    for q in range(0, 11):                       # q-th earlier slot
        j = src0 + q; ok = (q < pos) & (j >= 0) & (j < lim); ok &= u[np.clip(j, 0, N - 1)] == u; w = np.flatnonzero(ok); j = j[w]
        if not len(w): break
        e = (tag[j] == tag[w]) & (tag[w] > 0); n_tag[w] += e; n_au[w] += au[j] == au[w]; n_mu[w] += mu[j] == mu[w]; sd[w] += dur[j]; sa[w] += arate[j]; st[w] += aff[j]; nn[w] += 1
        last = q == pos[w] - 1; k = w[last]; same_prev[k] = e[last]; pt[k] = tag[j[last]]; pd[k] = dur[j[last]]; pa[k] = aff[j[last]]
    d = np.maximum(nn, 1); return [same_prev, n_tag, n_au, n_mu, sd / d, sa / d, st / d, pt, pd, pa]
def run(target, plant, seeds=(0,), ntrain=2500000, out=None):
    y = Y0[target].copy(); rep = np.r_[False, (tag[1:] == tag[:-1]) & (sl[1:] == sl[:-1])] & (tag > 0)
    F = feats(y); yy = y.copy()                  # history features come from the untouched log
    if plant: yy[rep & (np.random.default_rng(777).random(N) < plant)] = 0
    ucount = np.zeros(1000, int); us = u[start]; lastk = np.zeros(len(start), int); e = np.flatnonzero(np.r_[us[1:] != us[:-1], True]); b = np.r_[0, e[:-1] + 1]
    for x, z in zip(b, e): lastk[x:z + 1] = np.arange(z - x, -1, -1)
    test = np.flatnonzero(lastk[sl] < 64); tr = np.flatnonzero(lastk[sl] >= 64); tr = np.sort(np.random.default_rng(1).choice(tr, min(ntrain, len(tr)), replace=False))
    aff, ar = F[2], F[4]; C = {"context": context(0, aff, ar), "fake": context(1, aff, ar)}; base = F + static; px = pos.astype(np.float32); sets = {"pointwise": base, "position": base + [px], "context": base + [px] + C["context"], "fake": base + [px] + C["fake"]}
    if plant: sets.pop("fake"); sets.pop("pointwise")
    P = {}
    for n, L in sets.items():
        X = np.stack([x[tr] for x in L], 1); Q = np.stack([x[test] for x in L], 1); p = 0
        for s in seeds: p = p + CatBoostClassifier(iterations=400, depth=8, learning_rate=.12, border_count=128, thread_count=2, verbose=0, random_seed=s, allow_writing_files=False).fit(X, yy[tr]).predict_proba(Q)[:, 1] / len(seeds)
        P[n] = np.clip(p, 1e-6, 1 - 1e-6); del X, Q
    T = yy[test] > 0; uu = np.unique(u[test], return_inverse=True)[1]; n = uu.max() + 1; g = np.random.default_rng(0); W = g.multinomial(n, np.ones(n) / n, 1000); pp = pos[test]; rr = rep[test]; ll = {k: -np.where(T, np.log(p), np.log1p(-p)) for k, p in P.items()}
    from sklearn.metrics import roc_auc_score as AUC
    res = dict(target=target, plant=plant, train=len(tr), test=len(test), auc={k: float(AUC(T, p)) for k, p in P.items()}, ne={})
    for a_, b_ in (("position", "pointwise"), ("context", "position"), ("fake", "position"), ("context", "fake")):
        if a_ not in P or b_ not in P: continue
        for gname, m in (("all", pp >= 0), ("1", pp == 0), ("2-3", (pp > 0) & (pp < 3)), ("4-5", (pp > 2) & (pp < 5)), ("6+", pp > 4), ("repeats", rr)):
            d = np.bincount(uu[m], (ll[a_] - ll[b_])[m], n); q = np.bincount(uu[m], ll[b_][m], n); bs = 100 * (W @ d) / (W @ q); res["ne"][f"{a_} vs {b_} | {gname}"] = [float(100 * d.sum() / q.sum()), *map(float, np.percentile(bs, [2.5, 97.5]))]
    if plant: res["true_drop_pp"] = float(100 * plant * T[rr].mean() / (1 - plant)); res["learned_drop_pp"] = float(100 * (P["position"] - P["context"])[rr].mean()); 
    print(target, "plant", plant, {k: round(x, 5) for k, x in res["auc"].items()}, {k: res[k] for k in ("true_drop_pp", "learned_drop_pp") if k in res}); [print("   ", k, [round(z, 3) for z in x]) for k, x in res["ne"].items()]; sys.stdout.flush(); return res
if __name__ == "__main__":
    t0 = time.time(); R = []
    for tgt, pl in (("is_click", .3), ("is_click", 0), ("is_click", .1), ("is_click", .03), ("long_view", 0)):
        R.append(run(tgt, pl)); print(round(time.time() - t0), "s", flush=True); json.dump(R, open("gbm_kuai.json", "w"), indent=1)
