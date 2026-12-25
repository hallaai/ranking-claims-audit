"""KuaiRand-1K, tab 1. Small transformers that differ only in what a candidate may see.

A  pointwise          history + itself
B  position           A + its slot number
G  GCR as published   A + earlier candidates of the slate (last 4 of 8 blocks)
C  context+position   G + slot number
D  fake context       C, but the earlier candidates come from another user's slate
E  counts             B + two hand-made numbers: how many earlier candidates share the topic / music
"""
import argparse, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
H = 200; TASKS = ["is_click", "is_like", "long_view", "is_comment", "is_profile_enter"]; HB = 1 << 16
A = np.load("data/tab1.npz"); I = np.load("data/items.npz")
vid = A["video_id"]; N = len(vid); u = A["user_id"].astype(np.int64)
start = np.flatnonzero(A["start"]); size = np.diff(np.r_[start, N]); su = u[start]
def h(x, s): return ((x.astype(np.int64) * 2654435761 + s) % 4294967291 % (HB - 1) + 1).astype(np.int32)
mins = (A["time_ms"] // 60000 + 480) % 1440
FE = np.stack([h(vid, 1), h(I["author_id"][vid], 2), h(I["music_id"][vid], 3) if "music_id" in I.files else 0 * vid,
               I["t1"][vid], I["t2"][vid], I["dur"][vid], I["upload_type"][vid], I["music_type"][vid], I["video_type"][vid],
               (mins // 30).astype(np.int32), A["is_rand"].astype(np.int32)], 1).astype(np.int32)
SZ = [HB, HB, HB, 80, 80, 20, 40, 10, 6, 48, 2]
Y = np.stack([A[t] for t in TASKS], 1).astype(np.int8)
ratio = np.digitize(A["play_time_ms"] / np.maximum(A["duration_ms"], 1000), [.02, .1, .25, .5, .8, 1.0, 1.5])
ACT = (Y[:, 0] + 2 * Y[:, 1] + 4 * Y[:, 2] + 8 * Y[:, 3] + 16 * Y[:, 4]).astype(np.int32) * 8 + ratio
AGE = A["time_ms"]
# Positive control: PLANT=0.3 turns 30% of clicks into non-clicks when the previous video of the slate has the same first topic.
# History inputs (ACT) stay untouched. A model that can use context must then show it.
PLANT = float(os.environ.get("PLANT", 0)); tag_ = I["t1"][vid]
REP = np.r_[False, (tag_[1:] == tag_[:-1]) & ~A["start"][1:].astype(bool)] & (tag_ > 0)
if PLANT: Y[REP & (np.random.default_rng(777).random(N) < PLANT), 0] = 0
def windows(K, hold=64):
    """training: non-overlapping [history 200 | K slates]; test: the last `hold` slates of each user, 8 at a time, and one at a time for the last 8"""
    tr, te8, te1 = [], [], []
    for x in np.unique(su):
        s = np.flatnonzero(su == x); f0 = start[s[0]]
        cut = len(s) - hold
        if cut < 8: continue
        i = np.searchsorted(start[s], f0 + H)
        while i + K <= cut:
            tr.append((s[i], K)); i = np.searchsorted(start[s], start[s[i + K - 1]] + size[s[i + K - 1]] + H)
        te8 += [(s[j], 8) for j in range(cut, len(s), 8)]; te1 += [(s[j], 1) for j in range(len(s) - 8, len(s))]
    return np.array(tr), np.array(te8), np.array(te1)
def batch(w, rng=None):
    K = int(w[0, 1]); B = len(w); st = start[w[:, 0]]; end = start[w[:, 0] + K - 1] + size[w[:, 0] + K - 1]; L = int((end - st).max())
    hi = st[:, None] - H + np.arange(H); ok = (hi >= 0) & (u[np.maximum(hi, 0)] == u[st][:, None]); hi = np.where(ok, hi, 0)
    ci = np.minimum(st[:, None] + np.arange(L), N - 1); cm = np.arange(L) < (end - st)[:, None]
    sl = np.searchsorted(start, ci, "right") - 1; pos = ci - start[sl]
    age = np.clip(np.log2(1 + (AGE[st][:, None] - AGE[hi]) / 60000), 0, 19).astype(np.int64)
    return dict(hf=FE[hi], ha=ACT[hi], hm=ok, age=age, cf=FE[ci], cm=cm, sl=sl, pos=np.minimum(pos, 11), y=Y[ci], ci=ci, usr=u[st])
class Block(nn.Module):
    def __init__(s, d):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.q = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)); s.dr = nn.Dropout(.1)
    def forward(s, x, m, fake=None):
        q, k, v = s.q(s.n1(x)).chunk(3, -1)
        x = x + s.dr(s.o(F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], attn_mask=m[:, None]).squeeze(1)))
        return x + s.dr(s.f(s.n2(x)))
class Net(nn.Module):
    def __init__(s, mode, d=64, blocks=8):
        super().__init__(); s.mode = mode
        s.e = nn.ModuleList(nn.Embedding(n, d) for n in SZ); s.act = nn.Embedding(256, d); s.age = nn.Embedding(20, d); s.hp = nn.Embedding(H, d); s.usr = nn.Embedding(1000, d); s.cand = nn.Parameter(torch.zeros(d))
        s.slot = nn.Embedding(12, d); s.cnt = nn.Embedding(12, d); s.cn2 = nn.Embedding(12, d)
        s.b = nn.ModuleList(Block(d) for _ in range(blocks)); s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, len(TASKS)))
        for m in s.modules():
            if isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=.02)
    def forward(s, b, mode=None):
        mode = mode or s.mode; t = lambda k: torch.from_numpy(b[k])
        hf, cf = t("hf").long(), t("cf").long(); B, L = cf.shape[:2]
        us = s.usr(t("usr"))[:, None]
        hx = sum(e(hf[..., i]) for i, e in enumerate(s.e)) + s.act(t("ha").long()) + s.age(t("age")) + s.hp(torch.arange(H)) + us
        cx = sum(e(cf[..., i]) for i, e in enumerate(s.e)) + s.cand + us
        sl, pos = t("sl"), t("pos")
        if mode in "BCDE": cx = cx + s.slot(pos)
        same = (sl[:, :, None] == sl[:, None, :]); earlier = same & (torch.arange(L)[:, None] > torch.arange(L)[None])
        if mode == "E":
            for k, c in ((3, s.cnt), (2, s.cn2)):
                f = cf[..., k]; cx = cx + c(((f[:, :, None] == f[:, None, :]) & (f[:, :, None] > 0) & earlier).sum(-1).clamp(max=11))
        hm, cm = t("hm"), t("cm"); T = H + L; m = torch.zeros(B, T, T, dtype=torch.bool)
        m[:, :H, :H] = torch.ones(H, H, dtype=torch.bool).tril() & hm[:, None]; m[:, H:, :H] = hm[:, None]
        i = torch.arange(T); m[:, i, i] = True; m2 = m
        if mode in "GCD": m2 = m.clone(); m2[:, H:, H:] |= earlier & cm[:, None]
        x = torch.cat([hx, cx], 1); half = len(s.b) // 2
        if mode == "D":   # a second copy of the candidates, taken from the next example of the batch, plays the prefix
            fx = torch.cat([hx, torch.roll(cx - s.slot(pos), 1, 0) + s.slot(pos)], 1)
        for j, bl in enumerate(s.b):
            if j < half:
                x = bl(x, m)
            elif mode == "D":
                if j == half: fk = torch.roll(x[:, H:], 1, 0)
                y = torch.cat([x, fk], 1); M = torch.zeros(B, T + L, T + L, dtype=torch.bool); M[:, :T, :T] = m; M[:, T:, :H] = False
                M[:, H:T, T:] = earlier & torch.roll(cm, 1, 0)[:, None]; k = torch.arange(T + L); M[:, k, k] = True
                y = bl(y, M); x, fk = y[:, :T], y[:, T:]
            else: x = bl(x, m2)
        return s.head(x[:, H:])
def amp(net, b, mode=None):
    with torch.autocast("cpu", dtype=torch.bfloat16): p = net(b, mode)
    return p.float()
def predict(net, W, mode=None, bs=64):
    net.eval(); P, C = [], []
    with torch.no_grad():
        for i in range(0, len(W), bs):
            b = batch(W[i:i + bs]); p = torch.sigmoid(amp(net, b, mode)).numpy(); P.append(p[b["cm"]]); C.append(b["ci"][b["cm"]])
    net.train(); return np.concatenate(P).astype(np.float32), np.concatenate(C)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--mode"); a.add_argument("--seed", type=int, default=0); a.add_argument("--K", type=int, default=8); a.add_argument("--steps", type=int, default=0); a.add_argument("--out", default="runs"); z = a.parse_args()
    tr, te8, te1 = windows(z.K); torch.manual_seed(z.seed); rng = np.random.default_rng(z.seed); tr = tr[rng.permutation(len(tr))]
    if z.steps: tr = tr[:z.steps * 32]
    net = Net(z.mode); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4, fused=True); t0 = time.time(); ls = []
    for i in range(0, len(tr) - 31, 32):
        b = batch(tr[i:i + 32]); cm = torch.from_numpy(b["cm"]); lo = F.binary_cross_entropy_with_logits(amp(net, b)[cm], torch.from_numpy(b["y"]).float()[cm]); opt.zero_grad(set_to_none=True); lo.backward(); opt.step(); ls.append(lo.item())
        if i // 32 % 200 == 0: print(z.mode, z.seed, i // 32, len(tr) // 32, round(np.mean(ls[-100:]), 4), round(time.time() - t0), "s", flush=True)
    if not z.steps:
        os.makedirs(z.out, exist_ok=True); r = {}
        for n, W in (("last64", te8), ("last8", te1)): p, c = predict(net, W); r["p_" + n] = p; r["c_" + n] = c
        if z.mode == "C" and z.K == 8:      # same trained model, prefix hidden or replaced at test time only
            for n, md in (("hidden", "B"), ("fake", "D")): r["p_" + n], r["c_" + n] = predict(net, te8, md)
        np.savez(f"{z.out}/{z.mode}_K{z.K}_s{z.seed}.npz", **r); print("done", z.mode, z.seed, round(time.time() - t0), "s", flush=True)
    else: print("windows", len(tr), len(te8), len(te1))
