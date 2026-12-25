"""Draws the figures of the case READMEs from the saved results. Run from the repository root."""
import csv, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A, B, INK, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "xtick.color": SUB, "ytick.color": SUB, "axes.labelcolor": SUB, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})
# 1. feature blocks: offline gain against online gain
r = json.load(open("cases/booking-offline-online/results/zoo_extra.json")); N = {"cross": "user × topic history", "itemhist": "video history", "userhist": "user history", "item": "video attributes", "user": "user profile", "context": "tab and hour"}
f, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for a, k, fmt, t in ((ax[0], 1, "{:+.3f}", "Offline: change in within-user AUC"), (ax[1], 2, "{:+.1f}%", "Online value: change in clicks")):
    v = [r["add|" + b][k] for b in N]; a.barh(range(len(N)), v, height=.55, color=A); a.set_title(t); a.axvline(0, color=SUB, lw=.8); a.set_yticks(range(len(N)), N.values()); a.invert_yaxis() if a is ax[0] else None; a.xaxis.set_visible(False); a.spines["bottom"].set_visible(False); a.spines["left"].set_visible(False); a.tick_params(length=0)
    s = max(map(abs, v)); a.set_xlim(min(0, min(v)) - s * .22, s * 1.22)
    for i, x in enumerate(v): a.text(x + (s * .03 if x >= 0 else -s * .03), i, fmt.format(x), va="center", ha="left" if x >= 0 else "right", color=INK)
f.tight_layout(); f.savefig("cases/booking-offline-online/results/blocks.png", dpi=160); plt.close(f)
# 2. calibration on randomly shown videos
r = json.load(open("cases/exposure-bias/results/transport.json")); f, a = plt.subplots(figsize=(6.4, 4.4))
a.plot([0, .8], [0, .8], color=SUB, lw=1, ls=(0, (4, 3))); a.text(.545, .575, "perfect", color=SUB, rotation=39, ha="center")
for n, c, l, (x, y) in (("production log", A, "trained on the production log", (.50, .13)), ("random exposures", B, "trained on random exposures", (.02, .47))):
    d = r[n]["deciles"]; a.plot([p for p, _ in d], [q for _, q in d], color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=l)
a.set_xlim(0, .8); a.set_ylim(0, .66); a.grid(color=GRID, lw=.8); a.set_axisbelow(True); a.set_xlabel("predicted click rate (ten equal groups)"); a.set_ylabel("real click rate"); a.set_title("Click rate on randomly shown videos"); a.legend(frameon=False, loc="upper left"); a.tick_params(length=0)
f.tight_layout(); f.savefig("cases/exposure-bias/results/calibration.png", dpi=160); plt.close(f)
# 3. simulator: over-promise against log size
R = list(csv.DictReader(open("cases/exposure-bias/results/logsize.csv"))); f, a = plt.subplots(figsize=(6.4, 3.9))
for P, c, l in (("2", B, "log never repeats a topic"), ("1", A, "log repeats topics sometimes")):
    q = [x for x in R if x["logger"] == P]; X = [int(x["L"]) for x in q]; Y = [float(x["over_own"]) for x in q]; a.plot(X, Y, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=l)
    for i in (0, -1): a.text(X[i], Y[i] + .45, f"{Y[i]:.1f}%", ha="center", color=INK)
a.set_xscale("log"); a.set_xticks([1000, 5000, 20000, 100000], ["1,000", "5,000", "20,000", "100,000"]); a.minorticks_off(); a.set_ylim(-.3, 11); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_xlabel("logged slates used for training"); a.set_ylabel("over-promise, %"); a.set_title("How much the model over-promises on its own slates (simulator)"); a.legend(frameon=False, loc="upper right"); a.tick_params(length=0)
f.tight_layout(); f.savefig("cases/exposure-bias/results/overpromise.png", dpi=160)
