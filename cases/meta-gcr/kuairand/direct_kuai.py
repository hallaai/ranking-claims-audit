"""Model-free: does a same-topic video earlier in the slate change engagement with this one?

Compare within the same user, topic and slate position, so that taste and position cannot explain the difference.
Standard errors come from resampling users."""
import numpy as np, pandas as pd
A = np.load("data/tab1.npz"); I = np.load("data/items.npz"); v = A["video_id"]; u = A["user_id"].astype(np.int64)
sid = np.cumsum(A["start"]) - 1; first = np.flatnonzero(A["start"]); pos = np.arange(len(v)) - first[sid]
tag = I["t1"][v]
prev = np.r_[False, (tag[1:] == tag[:-1]) & (sid[1:] == sid[:-1])] & (tag > 0)
anyp = np.zeros(len(v), bool)
for lag in range(1, 10): anyp[lag:] |= (tag[lag:] == tag[:-lag]) & (sid[lag:] == sid[:-lag]) & (tag[lag:] > 0)
m = (pos >= 1) & (pos < 8) & (tag > 0)
def within(y, t, cell, users):
    """treated minus control inside each cell, weighted by the overlap; returned per user for the bootstrap"""
    d = pd.DataFrame({"c": cell, "u": users, "t": t, "y": y})
    g = d.groupby(["u", "c", "t"], sort=False).y.agg(["sum", "size"]).unstack("t", fill_value=0)
    n0, n1, s0, s1 = (g[(a, b)].to_numpy(float) for a, b in (("size", False), ("size", True), ("sum", False), ("sum", True)))
    ok = (n0 > 0) & (n1 > 0); w = n0[ok] * n1[ok] / (n0 + n1)[ok]; diff = w * (s1[ok] / n1[ok] - s0[ok] / n0[ok])
    uu = g.index.get_level_values("u").to_numpy()[ok]; k = pd.DataFrame({"u": uu, "a": diff, "w": w, "b": w * s0[ok] / n0[ok]}).groupby("u").sum()
    a, ww, b = k.a.to_numpy(), k.w.to_numpy(), k.b.to_numpy(); r = np.random.default_rng(0)
    bs = [(lambda i: a[i].sum() / ww[i].sum())(r.integers(0, len(a), len(a))) for _ in range(400)]
    return a.sum() / ww.sum(), np.std(bs), b.sum() / ww.sum(), int(d.t.sum())
half = np.zeros(len(v), np.int64)
if __name__ == "__main__":
    # period: 50 blocks of a user's own events, so that drifting taste is held roughly constant too
    un, st, cnt = np.unique(u, return_index=True, return_counts=True); rank = np.arange(len(v)) - np.repeat(st, cnt); block = (rank * 20 // np.repeat(cnt, cnt)).astype(np.int64)
    for label, t in (("previous video has the same topic", prev), ("any earlier video in the slate has the same topic", anyp)):
        for cname, cell in (("user x topic x position", tag.astype(np.int64) * 10 + pos), ("+ period", (tag.astype(np.int64) * 10 + pos) * 100 + block)):
            for y in ("is_click", "long_view", "is_like"):
                e, s, b, n = within(A[y][m].astype(np.float32), t[m], cell[m], u[m])
                print(f"{label} | {cname} | {y}: base {100*b:.2f}%  effect {100*e:+.3f} pp (se {100*s:.3f})  relative {100*e/b:+.2f}%  treated {n}")
