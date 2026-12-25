# ranking-claims-audit

**Do the reasons behind published ranking and recommender claims hold up? Checked on public data, on a CPU.**

**[Open the interactive page](https://hallaai.github.io/ranking-claims-audit/)**

Industry papers report real wins. The *explanation* for a win is often argued rather than tested. Each case here takes one such explanation, finds the simplest rival, and runs the control that separates them.

This is independent work on public data. It does not reproduce any company's system and cannot refute an online A/B result.

## Cases

| Claim | Verdict | Key number |
|---|---|---|
| [Meta GCR](cases/meta-gcr/): scoring an item in the context of the slate improves prediction | **Not visible on public KuaiRand-1K**, in a test that detects a planted 5-point drop | log-loss change +0.006% (−0.025 to +0.035) |
| [Booking.com](cases/booking-offline-online/): offline gains hardly correlate with business gains | **Reproduced for close models, but fixable** with a slice of random traffic | r = 0.15 on the production log, 0.87 on random exposures |
| [Meta GCR](cases/exposure-bias/): training on another system's slates has limited impact | **Only if the log contains the situations the model will create** | over-promise 0.3% against 4.9% |

**The common thread:** in two of the three cases the limit was the *log*, not the model. A little random traffic was the cheapest remedy in both.

## Rules I follow

1. State the claim from the original paper, and say so when I could not read it in full.
2. Name the simplest rival explanation before running anything.
3. **Run a positive control.** A test that finds nothing must first show it can find something. The first version of the GCR case skipped this and had to be [corrected](cases/meta-gcr/#what-was-wrong-with-the-first-version).
4. Use placebos, and intervals that resample users or models.
5. Say what the test cannot show.

## Run it

```bash
pip install -r requirements.txt
```

Each case lists its own commands. Everything ran on 2 CPU cores with 8 GB of memory. Data is downloaded from public copies on Hugging Face and is not stored here; [DATA.md](cases/meta-gcr/DATA.md) lists the KuaiRand-1K and RecFlow sources. KuaiRand-Pure comes from `valeriol29/KuaiRand-Star`; its row counts match the official description (1,436,609 + 1,186,059).

By [Sergei Aleshkin](https://github.com/hallaai).
