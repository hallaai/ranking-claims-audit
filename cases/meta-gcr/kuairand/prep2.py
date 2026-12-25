import os, duckdb, numpy as np
from huggingface_hub import hf_hub_download
if not os.path.exists("data/kuai2/item_features_mapped.csv"):   # see DATA.md
    hf_hub_download("RuihaoZhang/KuaiRand-1k", "item_features_mapped.csv", repo_type="dataset",
                    revision="69344b394642cb79afcaaa3b3bf8c6683a1e4dac", local_dir="data/kuai2")
c = duckdb.connect(); c.execute("SET memory_limit='2GB'")
f = c.execute("""SELECT video_id, author_id, music_id, video_duration dur, upload_type, music_type, video_type,
 TRY_CAST(split_part(tag,',',1) AS INT) t1, TRY_CAST(split_part(tag,',',2) AS INT) t2 FROM read_csv('data/kuai2/item_features_mapped.csv', quote='"') ORDER BY video_id""").fetchnumpy()
f = {k: np.ma.filled(np.ma.asarray(v), 0).astype(np.int32) for k, v in f.items()}
hi = max(int(f["video_id"].max()), 4371899) + 1; ix_ = f["video_id"].astype(np.int64); f = {k: (lambda z: (z.__setitem__(ix_, x), z)[1])(np.zeros(hi, np.int32)) for k, x in f.items()}
np.savez("data/items.npz", **f)
A = np.load("data/tab1.npz"); v = A["video_id"]; d = A["duration_ms"]
b = f["dur"][v]
rng = np.random.default_rng(0); s = rng.integers(0, len(v), 400000)
print("duration in the log against the feature file: median log duration by bucket")
for k in range(16):
    m = b[s] == k
    if m.sum() > 200: print(k, m.sum(), np.percentile(d[s][m], [5, 50, 95]).astype(int))
sh = rng.permutation(len(s)); 
def within(b): return sum(np.var(np.log1p(d[s][b == k])) * (b == k).mean() for k in range(16) if (b == k).any())
print("within-bucket variance of log duration", within(b[s]), "shuffled ids", within(b[s][sh]))
# order test
st = np.flatnonzero(A["start"]); n = np.diff(np.r_[st, len(v)]); ok = st[n == 6][:400000]; ix = ok[:, None] + np.arange(6)
for name, x in (("first tag", f["t1"][v[ix]]), ("author", f["author_id"][v[ix]])):
    r = {}
    for lag in range(1, 6):
        a, bb = x[:, :-lag], x[:, lag:]; r[lag] = round(100 * float(((a == bb) & (a > 0)).mean()), 3)
    p = np.array([rng.permutation(6) for _ in range(len(x))]); y = np.take_along_axis(x, p, 1)
    print(name, "same at lag, %:", r, "| shuffled rows:", round(100 * float(((y[:, :-1] == y[:, 1:]) & (y[:, 1:] > 0)).mean()), 3))
for c_ in ("is_click", "long_view", "is_like", "is_comment", "is_profile_enter"): print(c_, "by row position", (100 * A[c_][ix].mean(0)).round(2))
print("play zero share by position", (100 * (A["play_time_ms"][ix] == 0).mean(0)).round(1))
# does the whole slate fit before the next one? watch time of a slate against the gap to the next timestamp
