"""Case 3 on real data: does P(click | features) learned on the production log hold on randomly exposed items?
Three equal-sized training sets, same features, same later users: production log / random exposures / production log + 5% random.
Train on random exposures from 22-30 Apr, test on random exposures from 1-8 May. The production model sees the log up to 30 Apr, so nobody has a date advantage."""
import sys, json, numpy as np; sys.argv = ["x"]; sys.path.insert(0, "../booking-offline-online"); from zoo import *
d = E["d"]; log = std & (d < 20220501); ran = rn & (d < 20220501); test = rn & (d >= 20220501); tlog = std & (d >= 20220501); r = np.random.default_rng(0); yc = y["is_click"]; n = min(ran.sum(), log.sum(), 500000); print("n", n, "test", test.sum(), tlog.sum())
S = {}; pick = lambda m, k: r.choice(np.flatnonzero(m), k, replace=False)
S["production log"] = pick(log, n); S["random exposures"] = pick(ran, n); k = int(.05 * n); S["log + 5% random"] = np.r_[pick(log, n - k), pick(ran, k)]
S["log + 1% random"] = np.r_[pick(log, n - n // 100), pick(ran, n // 100)]
Q = np.flatnonzero(test); QL = np.flatnonzero(tlog); QU = np.unique(u[Q], return_inverse=True)[1]; jit2 = r.random(len(Q)); out = {}
def top(p, K=5):
    o = np.lexsort((jit2, -p, QU)); g = QU[o]; st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); ln = np.diff(np.r_[st, len(o)]); rk = np.arange(len(o)) - np.repeat(st, ln); m = (rk < K) & np.repeat(ln >= 2 * K, ln); s = o[m]; w = np.bincount(QU[s], yc[Q][s], QU.max() + 1) / K; ok = np.bincount(QU[s], minlength=QU.max() + 1) > 0; return w[ok]
base = None
for name, s in S.items():
    m = np.zeros(N, bool); m[s] = True; B = blocks(m, yc)
    # 'is this a random exposure' is given to nobody; tab is dropped because random items only appear on one tab
    X = np.concatenate([B[k] for k in ("user", "userhist", "item", "itemhist", "cross")], 1)
    M = CatBoostClassifier(iterations=200, depth=6, learning_rate=.1, border_count=64, thread_count=2, verbose=0, random_seed=0, allow_writing_files=False).fit(X[s], yc[s])
    p = M.predict_proba(X[Q])[:, 1]; pl = M.predict_proba(X[QL])[:, 1]; w = top(p); base = w if base is None else base; dd = [(w - base)[r.integers(0, len(w), len(w))].mean() for _ in range(500)]
    q = np.argsort(p); dec = [(float(p[i].mean()), float(yc[Q][i].mean())) for i in np.array_split(q, 10)]
    out[name] = dict(pred=float(p.mean()), real=float(yc[Q].mean()), pred_log=float(pl.mean()), real_log=float(yc[QL].mean()), auc=auc(p, yc[Q]), gauc=gauc(p, yc[Q], u[Q]), auc_log=auc(pl, yc[QL]), gauc_log=gauc(pl, yc[QL], u[QL]), top5=float(w.mean()), d=float((w - base).mean()), se=float(np.std(dd)), deciles=dec, top_pred=None, users=len(w))
    print(name, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in out[name].items() if a != "deciles"}, "\n   deciles", [(round(a, 3), round(b, 3)) for a, b in dec], flush=True)
rr = top(np.zeros(len(Q))); out["random order"] = dict(top5=float(rr.mean())); print("random order", rr.mean()); json.dump(out, open("results/transport.json", "w"), indent=1)
