# Milestone 3: subject-level Wilcoxon tests

Unit = subject (test accuracy averaged over 3 seeds), 9 paired differences per row, exact two-sided Wilcoxon signed-rank test, Holm correction over n within each block. Smallest possible p with 9 subjects: 0.0039.

### finetune - scratch, alignment from the calibration trials only (main)

| n | mean Δ (pp) | median Δ (pp) | subjects better | p | p (Holm) |
|---|---|---|---|---|---|
| 8 | +19.11 | +19.33 | 9/9 | 0.0039 | 0.0234 |
| 16 | +18.00 | +17.25 | 9/9 | 0.0039 | 0.0234 |
| 32 | +15.17 | +15.16 | 9/9 | 0.0039 | 0.0234 |
| 64 | +11.09 | +11.00 | 9/9 | 0.0039 | 0.0234 |
| 128 | +5.45 | +6.83 | 8/9 | 0.0117 | 0.0234 |
| 240 | +0.28 | +0.12 | 5/9 | 0.9102 | 0.9102 |

### finetune - align, alignment from the calibration trials only (main)

| n | mean Δ (pp) | median Δ (pp) | subjects better | p | p (Holm) |
|---|---|---|---|---|---|
| 8 | +4.71 | +4.40 | 8/9 | 0.0078 | 0.0234 |
| 16 | +6.02 | +4.28 | 8/9 | 0.0078 | 0.0234 |
| 32 | +9.13 | +8.91 | 9/9 | 0.0039 | 0.0234 |
| 64 | +12.72 | +10.88 | 9/9 | 0.0039 | 0.0234 |
| 128 | +16.42 | +15.05 | 9/9 | 0.0039 | 0.0234 |
| 240 | +21.27 | +19.10 | 9/9 | 0.0039 | 0.0234 |

### finetune - scratch, alignment per session (M2 protocol)

| n | mean Δ (pp) | median Δ (pp) | subjects better | p | p (Holm) |
|---|---|---|---|---|---|
| 8 | +21.26 | +20.49 | 9/9 | 0.0039 | 0.0234 |
| 16 | +19.03 | +16.78 | 9/9 | 0.0039 | 0.0234 |
| 32 | +17.50 | +16.44 | 9/9 | 0.0039 | 0.0234 |
| 64 | +12.02 | +12.85 | 9/9 | 0.0039 | 0.0234 |
| 128 | +6.51 | +4.63 | 9/9 | 0.0039 | 0.0234 |
| 240 | +0.84 | +0.46 | 5/9 | 0.5703 | 0.5703 |

### finetune - align, alignment per session (M2 protocol)

| n | mean Δ (pp) | median Δ (pp) | subjects better | p | p (Holm) |
|---|---|---|---|---|---|
| 8 | +2.87 | +1.16 | 5/9 | 0.2500 | 0.2500 |
| 16 | +5.17 | +5.21 | 8/9 | 0.0117 | 0.0234 |
| 32 | +9.08 | +7.87 | 8/9 | 0.0078 | 0.0234 |
| 64 | +13.93 | +12.15 | 9/9 | 0.0039 | 0.0234 |
| 128 | +17.98 | +15.63 | 9/9 | 0.0039 | 0.0234 |
| 240 | +22.09 | +20.02 | 9/9 | 0.0039 | 0.0234 |
