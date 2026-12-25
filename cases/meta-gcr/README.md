# Case: Meta GCR, does slate context help a reranker?

*A case in [ranking-claims-audit](../../).*

**Verdict: on public KuaiRand-1K, knowing which videos came earlier in the slate adds nothing measurable to click prediction, and the test would have found a large effect (about 5 points after a topic repeat), though not a small one.** This says nothing against Meta's online result, which comes from their own traffic.

> **Correction, 25 December 2026.** The first version of this case drew the same conclusion from small transformers. A positive control showed that those models could not detect context even when I planted a strong effect, so they were no evidence at all. I also claimed that a position embedding reproduces the paper's "gain grows with position" pattern; the stronger test does not support that, and I withdraw it. Details are [below](#what-was-wrong-with-the-first-version).

## The claim

*Generative Contextual Ranking* (Meta AI, arXiv 2612.25623) builds a feed one slot at a time and scores each item given the items already placed.

- Online, against a generator–evaluator reranker: watch time +0.60%, reported as significant.
- Offline, on Meta's data, the gain over a pointwise model beyond position 5 is 7–10 times the gain at position 1.
- On public KuaiRand (their Table 4), about +0.001 click AUC over a pointwise baseline, from one seed and one epoch.

A slot-by-slot model also learns *position*, and earlier items hint at the user's *current interests*. The question is whether the content of the slate itself matters.

## The test

Gradient-boosted trees, trained on 2.5 million impressions and tested on the last 64 slates of each user. All models know the user's history before the slate, the video and the hour.

| Model | Also sees |
|---|---|
| position | slot number |
| **context** | slot number + the earlier videos of this slate: topic repeats, same author or music, durations, how much the user likes their topics |
| **fake context** | slot number + the same features computed from the user's *previous* slate |

**Positive control.** I cancelled a share of the clicks that follow a video on the same topic, then asked the models to find it.

## Results

Change in log loss on clicks against the *position* model (negative is better), 95% interval, users resampled:

| Data | Model | All slots | Slot 6 and later |
|---|---|---|---|
| planted drop of 16.2 points | context | **−0.69%** (−0.76 to −0.62) | −0.83% (−1.00 to −0.65) |
| planted drop of 5.4 points | context | **−0.10%** (−0.14 to −0.06) | −0.17% (−0.25 to −0.08) |
| planted drop of 1.6 points | context | −0.01% (−0.04 to +0.02) | −0.11% (−0.18 to −0.03) |
| **real clicks** | **context** | **+0.006%** (−0.025 to +0.035) | −0.05% (−0.12 to +0.03) |
| real clicks | fake context | −0.07% (−0.11 to −0.04) | −0.16% (−0.26 to −0.07) |

Long views give the same picture: context +0.004% (−0.031 to +0.039), fake context −0.05% (−0.09 to −0.02).

**Sensitivity.** An effect of about 5 points after a topic repeat is clearly found; one of 1.6 points is not. So the result rules out large effects of this kind, not small ones.


- **Real context adds nothing to click prediction**, at any slot.
- **Fake context helps slightly**, and more in later slots. Recent slates carry a little information about the user's current interests. A gain that grows with position can therefore appear without any interaction inside the slate.

**A direct count finds a small effect.** Within the same user, topic, slot and period, a video that follows one on the same topic is clicked 0.56 points less (standard error 0.11, base rate 47%). The placebo, where the *next* video shares the topic, gives −0.10 (0.12). So repetition probably does cost about half a point, on the 7% of impressions it touches. That is too little to improve prediction.

## RecFlow cannot answer this question

RecFlow, a natural dataset for the job, does not record display order: its `index` field is only the rerank and rank indices packed together. Only an order-free question is possible. One more shown video of the same broad category goes with 0.9–1.8% fewer effective views; the same *narrow* category goes with 1.0–2.2% more. These are associations, not causal effects.

## Where context would pay off: a simulator

With a known truth, relative to a pointwise ranking and with 6 slots:

| Context strength | Kind of context | Repeat penalty | Greedy, context model | Beam search |
|---|---|---|---|---|
| weak (0.04) | topic pairs only | 0.0% | 0.3% | 0.9% |
| medium (0.08) | topic pairs only | 0.0% | 1.2% | 2.4% |
| medium (0.08) | repeats only | 0.15% | 0.15% | 0.2% |
| strong (0.2) | topic pairs only | 0.0% | 5.9% | 9.0% |
| strong (0.2) | repeats only | 0.9% | 0.9% | 0.9% |

- If the only context effect is boredom with repeats, a one-line penalty captures all of it.
- If topics help or hurt each other in richer ways, a context model wins, and greedy decoding leaves a third to two thirds of the beam-search gain behind.
- The context has to be learned. With mixed context of strength 0.04, a greedy context model was *worse* than pointwise until it had seen about 10,000 examples of each topic pair.

## What was wrong with the first version

I trained matched transformers (width 64, one pass over about 30,000 training windows, close to the paper's public setup) and found that hiding the earlier videos did not change the results. With a planted drop of 16.1 points after a repeat, the same architecture learned a drop of 0.001 points. It would have reported "no context effect" whatever the data said.

The paper's public experiment uses a model of similar size and training budget, so it may have the same blind spot. I have not run their code, so this is a question, not a finding. The old numbers stay in `results/results_kuai.json` for the record.

## Limits

- One public dataset with 1,000 users. The paper itself calls KuaiRand's row order a "position proxy"; I found no sign of sorting, but display order is not documented.
- The context features are hand-made. A richer interaction could escape them.
- Prediction quality is tested here, not the value of a reranked feed.

## Run it

```bash
pip install -r ../../requirements.txt
python kuairand/prep.py && python kuairand/prep2.py    # downloads and prepares the data
python kuairand/gbm_kuai.py                            # main test, about 45 min on 2 CPU cores
python kuairand/direct_kuai.py && python kuairand/placebo_kuai.py
gcc -O3 -march=native -o sim simulator/sim.c -lm && bash simulator/grid.sh ./sim results
python recflow/direct_recflow.py                       # needs RecFlow files, see DATA.md
```

The first version: `kuairand/model_kuai.py`, `kuairand/analyse_kuai.py`; its positive control: `kuairand/plant_eval.py`.
