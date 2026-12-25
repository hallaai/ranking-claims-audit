# Case: "exposure bias has limited practical impact" (Meta GCR, section 4.3.1)

*A case in [ranking-claims-audit](../../).*

**Verdict: true only if the log contains the situations the model will create.** With a log that sometimes repeats topics, the problem nearly disappears as data grows. With a log from a system that never repeats a topic, more data does not remove it. A small share of random traffic, or one retraining round on the model's own slates, does.

## The claim

*Generative Contextual Ranking* (Meta AI, arXiv 2612.25623) trains on slates built by an earlier system, then serves slates it builds itself. The paper gives three reasons why this mismatch should matter little, and no experiment:

1. the candidate set is closed;
2. learned conditionals, such as "engagement drops after redundant content", hold whichever system built the slate;
3. the horizon is short.

## Test 1: a simulator with a known truth

A context model is fitted on logged slates, then builds its own. I compare what it **promises** on those slates with what they really earn. The pool is always closed (40 items, 12 topics), so argument 1 holds by design.

![Over-promise by log size](results/overpromise.png)

*6 slots, 20,000 logged slates; gain is measured over a pointwise ranking:*

| Log | Over-promise | Real gain | Possible gain | After one round on own slates |
|---|---|---|---|---|
| repeats topics sometimes | 0.3% | 6.7% | 6.9% | 6.8% |
| never repeats a topic | 4.9% | 5.1% | 6.9% | 6.8% |
| never repeats, plus fatigue the model cannot express | 8.0% | 5.6% | 9.6% | 9.7% |

- **Argument 1 (closed set) is not enough.** The set is closed in every row.
- **Argument 2 fails where the log is blind.** The conditional is a fact of the world, but the model cannot learn "a repeat hurts" from a log without repeats. With weak context effects (g = 0.05) the whole gain vanished: −0.02% instead of a possible 2.3%.
- **Argument 3 (short horizon) is not the main lever.** Over-promise went 3.6%, 5.8%, 9.4%, 0.4% for 3, 6, 10 and 20 slots. It drops at 20 because with only 12 topics the log is forced to repeat. Coverage explains it; length does not.
- **The remedy is cheap.** Replacing 10% of the log with random slates cut the over-promise from 4.7% to 0.9%. At 1% the change was within noise.

This matters because production feeds usually *do* have diversity rules, so their logs are blind in exactly this way.

## Test 2: real data

Does "P(click | features)" learned on a production log hold when another system picks the videos? KuaiRand-Pure has both kinds of exposure. All models train on 400,649 rows up to 30 April and are tested on 785,410 random exposures from 1–8 May.

![Calibration on random exposures](results/calibration.png)

| Trained on | Predicted click rate | Real | Within-user AUC | Clicks per slot, best 5 |
|---|---|---|---|---|
| production log | 43.8% | 18.1% | 0.562 | 0.231 |
| log + 1% random | 40.5% | 18.1% | 0.574 | 0.234 |
| log + 5% random | 35.5% | 18.1% | 0.590 | 0.242 |
| random exposures | 17.6% | 18.1% | 0.648 | 0.287 |

Random order earns 0.181. The production-log model still ranks usefully, but promises more than twice the real rate. The reverse is also true: the model trained on random exposures predicts 21% on the production log, where the real rate is 44%, and ranks it worse (AUC 0.635 against 0.697). Neither set of conditionals travels.

**This is a harder shift than Meta's.** GCR reorders candidates that an upstream ranker already chose; here the videos are random. Test 2 shows that conditionals do not transfer automatically. It does not measure the size of the problem at Meta.

## Limits

- The simulator is mine. It shows when the argument breaks, not that it breaks at Meta.
- The fitted model has the right form and knows item quality exactly, which flatters it.
- Test 2 is about which videos are shown, not about the order inside a slate.

## Run it

```bash
pip install -r ../../requirements.txt
gcc -O3 -march=native -ffast-math -o expo expo.c -lm
bash expo_grid.sh ./expo results                        # about 10 min
(cd ../.. && python download_pure.py)
python transport.py                                     # about 5 min
```
