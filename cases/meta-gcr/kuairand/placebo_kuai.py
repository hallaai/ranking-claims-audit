"""Placebo for direct_kuai.py. A later video cannot have caused the reaction to this one (if row order is display order),
so 'the NEXT video has the same topic' should show no effect. If it shows the same one, the effect is not a prefix effect."""
import numpy as np
from direct_kuai import *
nxt = np.r_[(tag[1:] == tag[:-1]) & (sid[1:] == sid[:-1]), False] & (tag > 0)
size = np.bincount(sid)[sid]
un, st, cnt = np.unique(u, return_index=True, return_counts=True); rank = np.arange(len(v)) - np.repeat(st, cnt); block = (rank * 20 // np.repeat(cnt, cnt)).astype(np.int64)
# same videos, topic and position for both: middle rows of slates with exactly 6 videos
m = (size == 6) & (pos >= 1) & (pos <= 4) & (tag > 0)
rng = np.random.default_rng(1)
# order-free null: topics permuted among a user's own events in the same period
key = u * 100 + block; o = np.lexsort((rng.random(len(v)), key)); base = np.argsort(key, kind="stable"); perm = np.empty(len(v), np.int64); perm[base] = o
tp = tag[perm]; Ap = {y: A[y][perm] for y in ("is_click", "long_view", "is_like")}
prevp = np.r_[False, (tp[1:] == tp[:-1]) & (sid[1:] == sid[:-1])] & (tp > 0)
for cname, blk in (("user x topic x position", 0), ("+ period", block)):
    for y in ("is_click", "long_view", "is_like"):
        for label, t, tg, yy in (("previous", prev, tag, A[y]), ("next (placebo)", nxt, tag, A[y]), ("events shuffled in period (null)", prevp, tp, Ap[y])):
            mm = m & (tg > 0); cell = (tg.astype(np.int64) * 10 + pos) * 100 + blk
            e, s, b, n = within(yy[mm].astype(np.float32), t[mm], cell[mm], u[mm])
            print(f"{cname} | {y:10s} | {label:34s} base {100*b:.2f}%  effect {100*e:+.3f} pp (se {100*s:.3f})  treated {n}")
