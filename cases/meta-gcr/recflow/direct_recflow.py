"""RecFlow, 37 days of exposures. The log has no display order, so only a set-level question can be asked:
does a video do worse when more of the other shown videos share its category? Compared within user x category x slate size (x week)."""
import glob, numpy as np, pandas as pd, pyarrow.feather as pf
Y = ["effective_view", "long_view", "like"]; parts = []
def cat(t): return next(c for c in t.schema.names if c.strip() == "category_level_one"), next(c for c in t.schema.names if c.strip() == "category_level_two")
for di, f in enumerate(sorted(glob.glob("data/realshow/*.feather"))):
    t = pf.read_table(f, memory_map=True); c1, c2 = cat(t); d = {k: t[k].to_numpy() for k in ["user_id", "request_id", *Y]}
    d["c1"] = t[c1].to_numpy(); d["c2"] = t[c2].to_numpy(); o = np.argsort(d["request_id"], kind="stable"); d = {k: x[o] for k, x in d.items()}
    s = np.cumsum(np.r_[True, d["request_id"][1:] != d["request_id"][:-1]]) - 1; n = np.bincount(s)[s]
    r = dict(u=d["user_id"].astype(np.int64), day=np.full(len(s), di, np.int8), n=np.minimum(n, 15).astype(np.int8))
    for c in ("c1", "c2"):
        x = d[c].astype(np.int64); k = s.astype(np.int64) * 100003 + x % 100003; _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        r["same_" + c] = np.minimum(cnt[inv] - 1, 9).astype(np.int8); r[c] = x.astype(np.int32)
    for y in Y: r[y] = d[y].astype(np.int8)
    parts.append(r)
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; del parts
print("rows", len(D["u"]), "users", len(np.unique(D["u"])), "size counts", np.bincount(D["n"]))
CH = [np.flatnonzero(D["u"] % 10 == i) for i in range(10)]
def slope(yn, xn, cn, blkdiv):
    """fixed-effect slope of y on x inside cells; users are the unit of resampling. Users are handled in ten chunks to save memory."""
    As, Bs = [], []
    for ix in CH:
        ix = ix[(D["n"][ix] >= 2) & (D["n"][ix] <= 10)]
        blk = D["day"][ix].astype(np.int64) // blkdiv; u = D["u"][ix]; cell = (D[cn][ix].astype(np.int64) * 16 + D["n"][ix]) * 64 + blk
        o = np.lexsort((cell, u)); y = D[yn][ix][o].astype(np.float64); x = D[xn][ix][o].astype(np.float64); cell = cell[o]; u = u[o]
        g = np.cumsum(np.r_[True, (cell[1:] != cell[:-1]) | (u[1:] != u[:-1])]) - 1; mx = np.bincount(g, x) / np.bincount(g); d = x - mx[g]
        uu = np.unique(u, return_inverse=True)[1]; As.append(np.bincount(uu, d * y)); Bs.append(np.bincount(uu, d * d))
    A, B = np.concatenate(As), np.concatenate(Bs); r = np.random.default_rng(0)
    bs = [(lambda i: A[i].sum() / B[i].sum())(r.integers(0, len(A), len(A))) for _ in range(300)]
    return A.sum() / B.sum(), np.std(bs)
base = {y: D[y][(D["n"] >= 2) & (D["n"] <= 10)].mean() for y in Y}
for c in ("c1", "c2"):
    for name, div in (("user x category x size", 99), ("+ 3-day period", 3), ("+ same day", 1)):
        for y in Y:
            e, s = slope(y, "same_" + c, c, div); b = base[y]
            print(f"{c} | {name:24s} | {y:15s} base {100*b:.2f}%  per extra same-category video {100*e:+.3f} pp (se {100*s:.3f})  relative {100*e/b:+.2f}%", flush=True)
