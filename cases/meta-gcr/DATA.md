# Data provenance

None of the datasets are stored in this repository. The scripts download them and
rebuild the arrays. Two things are worth stating plainly.

## The official RecFlow share link did not work from here

The task started from the official RecFlow share
(`rec.ustc.edu.cn/share/...`). That host is **blocked by the network this ran on**
(HTTP 403 from the proxy), so the official file was never downloaded. Instead the
data was taken from public mirrors on the Hugging Face Hub and **checked against the
numbers printed in the papers** before any experiment was run. Anyone with access to
the official site should prefer it; the mirror is only a convenience.

## KuaiRand-1K

- Logs: `numberbeat6/kuairand`, revision `b86438794b71ac3ebb95d96e167f52d22edccda7`
  (`log_standard_4_08_to_4_21_1k.csv`, `log_standard_4_22_to_5_08_1k.csv`).
- Item features: `RuihaoZhang/KuaiRand-1k`, revision
  `69344b394642cb79afcaaa3b3bf8c6683a1e4dac` (`item_features_mapped.csv`). IDs there
  are remapped but dense; durations line up with the logs (checked in `prep2.py`).

Check against the source (KuaiRand paper, Gao et al.):
- `log_standard_4_08_to_4_21_1k.csv` = 5,055,984 rows ✓
- `log_standard_4_22_to_5_08_1k.csv` = 6,657,061 rows ✓
- tab==1 events = 7,717,601, over 991 users.

## RecFlow

- `qi6776/Recflow`, revision `14938f3abdefe5d5dd575916d5741b6c8b367f55`,
  file `recflow/realshow.tar.gz` (37 daily `.feather` files of impressions).

Check against the paper (Liu et al., ICLR 2025):
- impressions = 38,245,315 rows ✓ (exact)
- label totals are within 0.1–1.6% of the paper's (e.g. effective_view
  14,407,432 vs 14,407,527). The small gap is disclosed, not hidden; it does not
  affect any conclusion here, all of which are within-user contrasts.

Never load `.pkl` files from third-party mirrors.
