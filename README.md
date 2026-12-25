# ranking-claims-audit

**CPU-scale audits of industrial ranking & reranking claims — isolating the real
effect from the artifact.**

Big recommender and ranking papers report wins (online A/B lifts, offline AUC/NE
gains). The number is usually real; the *attribution* often isn't. A gain credited to
a clever mechanism can instead come from position, exposure logging, extra
features/layers, or plain seed noise. This repo takes one claim at a time and runs the
control the original paper didn't — all on **2 CPU cores, no GPU**, on public data.

Every case follows the same four steps:

1. **Claim** — what the paper says the mechanism buys, stated against the right target.
2. **Suspected confound** — the simpler thing that could produce the same number.
3. **Controlled test** — matched models/analyses that differ *only* in the mechanism,
   plus a placebo and a known-truth simulator where possible.
4. **Breakpoint** — the conditions under which the mechanism actually starts to matter.

This is independent re-analysis on public data, not a reproduction of any company's
production system or A/B test. An offline CPU study can't refute an online lift; it can
say whether the *offline* evidence supports the stated cause.

## Cases

| # | Case | Claim under test | Finding (short) |
|---|------|------------------|-----------------|
| 1 | [**meta-gcr**](cases/meta-gcr/) | Meta's *Generative Contextual Ranking*: scoring each item in the context of items already placed beats pointwise | On public KuaiRand the context pathway adds ~0 over pointwise+position — hiding or scrambling the prefix of a trained contextual model changes predictions by 0–4 decimals. The "gain grows with position" shape is reproduced by a position embedding alone. A known-truth simulator locates where context and beam search *would* matter. |

*(more to come — e.g. Booking.com's A/B methodology claims, exposure-bias corrections.)*

## Method notes

- **Matched architectures.** Models differ only in the candidate attention mask, so a
  gap is the mechanism, not capacity.
- **Test-time ablations.** Hide or scramble the input the mechanism depends on, on the
  *same trained model*, to see whether it was ever used.
- **Within-unit contrasts + bootstrap.** Effects measured within user × context ×
  position, resampling users for CIs, so taste and position can't masquerade as the
  effect.
- **Known-truth simulator.** When field data can't separate causes, a simulator with a
  defined true value shows where each policy wins.

## Credits

Independent analysis by [@hallaai](https://github.com/hallaai). Data comes from public
mirrors; each case's `DATA.md` lists sources, revisions, and the checks against the
original papers.
