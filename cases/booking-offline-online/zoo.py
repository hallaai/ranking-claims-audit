"""KuaiRand-Pure: a zoo of click models trained on the production log, scored twice.

offline : AUC on the later production log (what a team sees before an A/B test)
online  : value of the policy 'show each user the K best of the items he was shown AT RANDOM'. Random exposure makes this
          an unbiased estimate of what the ranker would earn, so it plays the part of the A/B test."""
import duckdb, numpy as np, time, sys
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
c = duckdb.connect(); P = "../../data/pure/pure/%s/train/0000.parquet"
q = lambda s: {k: np.asarray(v) for k, v in c.execute(s).fetchnumpy().items()}
E = q(f"select cast(user_id as int) u, cast(video_id as int) v, cast(date as int) d, cast(hourmin as int)//100 h, cast(tab as int) tab, cast(is_rand as int) r, cast(is_click as int) is_click, cast(long_view as int) long_view, cast(is_like as int) is_like, cast(play_time_ms as int) pt, cast(duration_ms as int) dur from '{P%'events'}' order by cast(time_ms as bigint), cast(source_row as bigint)")
oh = ",".join(f"coalesce(try_cast(try_cast(onehot_feat{i} as double) as int),-1) o{i}" for i in range(18))
U = q(f"select cast(user_id as int) user_id, try_cast(is_live_streamer as double) a0, try_cast(is_video_author as double) a1, try_cast(follow_user_num as double) a2, try_cast(fans_user_num as double) a3, try_cast(friend_user_num as double) a4, try_cast(register_days as double) a5, {oh} from '{P%'users'}' order by 1")
I = q(f"select cast(video_id as int) video_id, hash(author_id)%50000 b0, try_cast(video_duration as double) b1, try_cast(server_width as double) b2, try_cast(server_height as double) b3, coalesce(try_cast(music_type as double),-1) b4, coalesce(try_cast(split_part(tag,',',1) as int),-1) b5, case upload_type when 'LongImport' then 1 when 'ShortImport' then 2 else 0 end b6, date_diff('day', try_cast(upload_dt as date), date '2022-04-22') b7 from '{P%'items'}' order by 1")
uid, iid = U["user_id"].astype(np.int64), I["video_id"].astype(np.int64); nu, ni = len(uid), len(iid)
for k, ids in (("u", uid), ("v", iid)):      # ids -> dense row numbers of the feature tables
    x = E[k].astype(np.int64); j = np.minimum(np.searchsorted(ids, x), len(ids) - 1); assert (ids[j] == x).all(), k; E[k] = j
X_u = np.stack([np.nan_to_num(np.asarray(U[k], float), nan=-1) for k in U if k != "user_id"], 1); X_i = np.stack([np.nan_to_num(np.asarray(I[k], float), nan=-1) for k in I if k != "video_id"], 1)
std = E["r"] == 0; tr = std & (E["d"] < 20220422); te = std & (E["d"] >= 20220422); rn = E["r"] == 1
print("train", tr.sum(), "later log", te.sum(), "random", rn.sum(), "random before 22 Apr", (rn & (E["d"] < 20220422)).sum())
for n, m in (("train", tr), ("later log", te), ("random", rn)): print(n, {k: round(float(E[k][m].mean()), 4) for k in ("is_click", "long_view", "is_like")}, "tabs", dict(zip(*[x.tolist() for x in np.unique(E["tab"][m], return_counts=True)])))
if __name__ == "__main__" and "look" in sys.argv: sys.exit()
def te_enc(key, n, y, m, a, loo):
    """smoothed mean of y per key from rows m; leave-one-out on the training rows themselves"""
    s = np.bincount(key[m], y[m], n); k = np.bincount(key[m], minlength=n).astype(float); mu = y[m].mean()
    f = (s[key] + a * mu) / (k[key] + a); lo = (s[key] - y + a * mu) / (k[key] - 1 + a); return np.where(loo, lo, f), k[key] - loo
u, v = E["u"], E["v"]; N = len(u); y = {k: E[k].astype(np.int8) for k in ("is_click", "long_view", "is_like")}
def blocks(m, yy):
    """feature blocks; every history feature uses only rows m (leave-one-out inside m)"""
    e = lambda key, n, a: te_enc(key, n, yy.astype(float), m, a, m)
    ur, uk = e(u, nu, 20); ir, ik = e(v, ni, 20); tg = X_i[v, 5].astype(int) + 1; ut, uc = e(u.astype(np.int64) * 80 + tg, nu * 80, 10); au = np.unique(X_i[:, 0], return_inverse=True)[1]; ar, ak = e(au[v], au.max() + 1, 20)
    B = {"user": X_u[u], "context": np.stack([E["tab"], E["h"], np.minimum(E["dur"], 6e5)], 1)[:, :2], "userhist": np.stack([ur, uk], 1), "item": X_i[v][:, 1:], "itemhist": np.stack([ir, ik, ar, ak], 1), "cross": np.stack([ut, uc], 1)}
    return {k: x.astype(np.float32) for k, x in B.items()}
def auc(p, t):
    o = np.argsort(p, kind="stable"); s = p[o]; r = np.empty(len(p)); i = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    r[o] = np.repeat((i[:-1] + i[1:] - 1) / 2, np.diff(i)); n1 = t.sum(); return (r[t > 0].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(t) - n1))
def gauc(p, t, g):
    """AUC inside each user, weighted by impressions"""
    o = np.lexsort((p, g)); p, t, g = p[o], t[o].astype(float), g[o]; key = np.r_[True, (p[1:] != p[:-1]) | (g[1:] != g[:-1])]; st = np.flatnonzero(key); ln = np.diff(np.r_[st, len(p)])
    gs = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); gl = np.diff(np.r_[gs, len(p)]); rk = np.repeat(st + (ln - 1) / 2, ln) - np.repeat(gs, gl); gi = np.repeat(np.arange(len(gs)), gl)
    n1 = np.bincount(gi, t); n0 = gl - n1; s = np.bincount(gi, rk * t); ok = (n1 > 0) & (n0 > 0); a = (s[ok] - n1[ok] * (n1[ok] - 1) / 2) / (n1[ok] * n0[ok]); return np.average(a, weights=gl[ok])
R = np.flatnonzero(rn); RU = u[R]; jit = np.random.default_rng(5).random(len(R))
def topk(p, K=5):
    """per user: mean outcome of the K best-scored randomly shown items (ties broken at random)"""
    o = np.lexsort((jit, -p, RU)); g = RU[o]; rk = np.arange(len(o)) - np.repeat(*(lambda s: (s, np.diff(np.r_[s, len(o)])))(np.flatnonzero(np.r_[True, g[1:] != g[:-1]]))); s = o[rk < K]
    return np.stack([np.bincount(RU[s], y[k][R][s], nu) / K for k in y], 1).astype(np.float32)
if __name__ == "__main__":
    import itertools, json; t0 = time.time(); names = ["user", "context", "userhist", "item", "itemhist", "cross"]
    rng = np.random.default_rng(0); spec = []
    for r in range(1, 7):
        for f in itertools.combinations(names, r): spec.append((f, "is_click", 1.0))
    for f in (names, names[:5], ["item", "itemhist"], ["item", "itemhist", "cross"], ["user", "item"], ["userhist", "itemhist"]):
        spec += [(tuple(f), "is_click", .05), (tuple(f), "is_click", .3), (tuple(f), "long_view", 1.0), (tuple(f), "is_like", 1.0)]
    BL = {t: blocks(tr, y[t]) for t in y}; T = np.flatnonzero(tr); Q = np.flatnonzero(te); out = []; V = []; PQ = []
    for i, (f, t, fr) in enumerate(spec):
        X = np.concatenate([BL[t][k] for k in f], 1); s = T if fr == 1 else np.sort(rng.choice(T, int(len(T) * fr), replace=False))
        m = CatBoostClassifier(iterations=120, depth=6, learning_rate=.15, border_count=64, thread_count=2, verbose=0, random_seed=i, allow_writing_files=False).fit(X[s], y[t][s])
        pq = m.predict_proba(X[Q])[:, 1]; Xr = X[R]
        pr = m.predict_proba(Xr)[:, 1]; w = topk(pr); V.append(w); PQ.append(pq.astype(np.float32)); has = np.bincount(RU, minlength=nu) > 0
        d = dict(f=f, target=t, frac=fr, auc=auc(pq, y["is_click"][Q]), gauc=gauc(pq, y["is_click"][Q], u[Q]), auc_rand=auc(pr, y["is_click"][R]), gauc_rand=gauc(pr, y["is_click"][R], RU), value=w[has].mean(0).tolist(), pred_rand=float(pr.mean()), pred_later=float(pq.mean())); out.append(d)
        print(i, "+".join(f), t, fr, " ".join(f"{k}={d[k]:.4f}" for k in ("auc", "gauc", "auc_rand", "gauc_rand", "pred_rand")), "value", np.round(d["value"], 4), round(time.time() - t0), flush=True)
    json.dump(out, open("results/zoo.json", "w")); np.savez("data/zoo_users.npz", V=np.array(V)[:, has], has=has)
