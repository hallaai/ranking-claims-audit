"""KuaiRand-1K: keep tab-1 events as compact arrays, one slate = one run of equal (user, timestamp)."""
import os, duckdb, numpy as np
from huggingface_hub import hf_hub_download
REV = "b86438794b71ac3ebb95d96e167f52d22edccda7"   # see DATA.md
os.makedirs("data/kuai", exist_ok=True)
for f in ("log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv", "user_features_1k.csv", "README.md", "LICENSE"):
    if not os.path.exists("data/kuai/" + f):
        hf_hub_download("numberbeat6/kuairand", f, repo_type="dataset", revision=REV, local_dir="data/kuai")
con = duckdb.connect(); con.execute("SET memory_limit='3GB'; SET preserve_insertion_order=true; SET threads=2")
cols = "user_id,video_id,time_ms,is_click,is_like,is_comment,is_profile_enter,long_view,play_time_ms,duration_ms,is_rand"
parts = []
for f in ("log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv"):
    parts.append(con.execute(f"SELECT {cols} FROM read_csv('data/kuai/{f}') WHERE tab=1").fetchnumpy())
    print(f, len(parts[-1]["user_id"]))
A = {}
for c in cols.split(","):
    x = np.concatenate([np.asarray(p[c]) for p in parts])
    A[c] = x.astype({"time_ms": np.int64, "play_time_ms": np.int32, "duration_ms": np.int32, "video_id": np.int32, "user_id": np.int16}.get(c, np.int8))
del parts
o = np.argsort(A["user_id"], kind="stable")        # stable: raw order is kept inside a user
A = {k: v[o] for k, v in A.items()}
same = A["user_id"][1:] == A["user_id"][:-1]
print("time nondecreasing inside a user:", (np.diff(A["time_ms"])[same] >= 0).mean())
A["start"] = np.r_[True, ~(same & (np.diff(A["time_ms"]) == 0))]
np.savez("data/tab1.npz", **A)
n = np.diff(np.r_[np.flatnonzero(A["start"]), len(o)]); print("events", len(o), "slates", len(n), "mean size", n.mean())
