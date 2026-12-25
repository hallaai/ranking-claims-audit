# Case: Booking.com, "offline performance is just a health check"

*A case in [ranking-claims-audit](../../).*

**Verdict: the observation is plausible, and I can reproduce it. The reading "offline metrics tell you little" is too broad.** Among models that are close to each other, ordinary offline AUC barely predicts online value (r = 0.15). The same models scored on a small slice of random traffic are ranked almost correctly (r = 0.87). The weak link is the data the metric is computed on.

## The claim

*150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com* (Bernardi, Mavridis, Estevez, KDD 2019) compares offline gains with A/B results and reports a Pearson correlation of −0.1, 90% interval (−0.5, 0.19). Secondary summaries put the number of models at 23; I could not open the full paper from this environment, so I treat 23 as approximate.

## The test

Booking's data is private. The test uses KuaiRand-Pure (27,285 users), which holds both a production log and 1.19 million **randomly chosen** exposures of the same videos.

1. Train 87 click models on the production log (9–21 April), with different feature blocks, amounts of data and targets.
2. **Offline score:** AUC on the later production log, which is what a team sees before an A/B test.
3. **Online value:** clicks per slot if each user got the 5 best-scored of the videos shown to them at random. Exposure was random, so this is a fair estimate of what the ranking would earn. It stands in for the A/B test; it is not one.

## Results

**Correlation between the offline gain and the online gain, over pairs of models** (95% interval, models resampled):

| Offline metric | All pairs | Close pairs (AUC gap under 0.02) |
|---|---|---|
| AUC, production log | 0.81 (0.67 to 0.88) | **0.15** (0.03 to 0.28) |
| Within-user AUC, production log | 0.65 (0.44 to 0.78) | 0.02 (−0.46 to 0.39) |
| Within-user AUC, random exposures | 0.94 (0.89 to 0.97) | **0.87** (0.79 to 0.93) |

The last row uses the same exposures as the online value, so part of its advantage is built in. Splitting users in half gives online differences that agree at 0.99, so noise in the online value is not what separates the rows.

**Close pairs are the realistic case**, because teams test a candidate against an already decided baseline. A study of 23 such pairs would report r ≤ 0 about 26% of the time.

**What an r of −0.1 over 23 pairs can rule out.** If the true correlation were 0.5, a value this low would appear in 0.2% of studies. If it were 0.15, in 13%. So Booking's number does exclude a strong link, but not a weak positive one.

**Why the metric misleads.** Average effect of adding one feature block to a click model:

![Offline and online gain by feature block](results/blocks.png)

- *Tab and hour* give the largest offline gain and almost nothing online. They describe the moment, not the video, so they hardly change which video goes first.
- *User × topic history* is nearly invisible offline and the most valuable online.
- A model with user history alone has an AUC of 0.678 and orders videos no better than chance: it gives every video of a user the same score.
- Within-user AUC, the usual remedy, did **not** help here, because one user's log mixes tabs with very different click rates.

**The target matters too.** Models trained on likes earned more likes (up to 0.71% against 0.49% for random order) and *fewer* clicks than random order. This matches Booking's own warning about proxy metrics.

## What to do with it

- Before trusting an offline gain, ask whether the feature can change the order of candidates inside one request.
- Compute the offline metric on a small random-traffic slice.
- Do not judge offline metrics by a correlation over a couple of dozen close launches.

## Limits

- One short-video app, not travel; clicks, not bookings.
- Randomly shown videos are weaker than real candidates, so the size of the online gains does not carry over.
- The 87 models share features and code, so they are far from independent. The intervals resample models to reflect that.
- The online value here is measured far more precisely than a conversion-rate A/B test. In Booking's setting, noise could matter much more.

## Run it

```bash
pip install -r ../../requirements.txt
(cd ../.. && python download_pure.py)
mkdir -p data
python zoo.py            # about 30 min on 2 CPU cores
python zoo_analyse.py
python zoo_extra.py
```
