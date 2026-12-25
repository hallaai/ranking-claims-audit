"""Positive control: clicks were cancelled with probability PLANT after a video with the same topic. Did the context model learn it, and does the prefix now matter?"""
import os, sys, json; import numpy as np
P = float(sys.argv[1]); os.environ["PLANT"] = str(P); import model_kuai as m
B = np.load(f"plant{P}/B_K8_s0.npz"); C = np.load(f"plant{P}/C_K8_s0.npz"); y = m.Y[:, 0]; R = m.REP; U = m.u
def al(z, k): o = np.argsort(z["c_" + k], kind="stable"); return z["p_" + k][o, 0], z["c_" + k][o]
pb, c = al(B, "last64"); pc, _ = al(C, "last64"); ph, _ = al(C, "hidden"); t = y[c] > 0; r = R[c]; uu = np.unique(U[c], return_inverse=True)[1]; n = uu.max() + 1; g = np.random.default_rng(0); w = g.multinomial(n, np.ones(n) / n, 500)
ll = lambda p: -np.where(t, np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1)))
def ne(a, b, s): d = np.bincount(uu[s], (ll(a) - ll(b))[s], n); q = np.bincount(uu[s], ll(b)[s], n); e = 100 * (w @ d) / (w @ q); return [round(float(100 * d.sum() / q.sum()), 3), *np.round(np.percentile(e, [2.5, 97.5]), 3).tolist()]
o = dict(plant=P, rows=len(c), repeat_share=float(r.mean()), real_rate_repeat=float(t[r].mean()), true_drop=float(P * t[r].mean() / (1 - P)), learned_drop=float((ph - pc)[r].mean()), other_rows_shift=float((ph - pc)[~r].mean()), pointwise_pred_repeat=float(pb[r].mean()), context_pred_repeat=float(pc[r].mean()),
         ne_C_vs_B_all=ne(pc, pb, np.ones(len(c), bool)), ne_C_vs_B_repeat=ne(pc, pb, r), ne_C_vs_hidden_repeat=ne(pc, ph, r)); print(json.dumps(o, indent=1)); json.dump(o, open(f"plant{P}.json", "w"), indent=1)
