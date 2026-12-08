# Phase 3 · Seed42 H200 VAL

| Arm | Role / mode | Span | Box AP50–95 | Mask AP50–95 | Six-class Mask AP | Support-weighted Mask AP |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| J0 | MASTER Standard | E200_LAST | 34.92% | 29.98% | 25.40% | 19.56% |
| C0 | MASTER Standard | E200_LAST | 35.00% | 31.01% | 27.33% | 20.52% |
| C1 | MASTER Standard | E200_LAST | 31.02% | 28.39% | 25.87% | 19.44% |
| C2 | MASTER Standard | E200_LAST | 38.66% | 32.52% | 28.26% | 21.06% |
| C5 | MASTER Standard | E200_LAST | — | — | — | — |
| J0 | MASTER Standard | E175_E200_MEAN | 33.86% | 29.56% | 25.45% | 19.63% |
| C0 | MASTER Standard | E175_E200_MEAN | 34.73% | 31.51% | 26.89% | 20.25% |
| C1 | MASTER Standard | E175_E200_MEAN | 31.18% | 28.05% | 25.58% | 19.02% |
| C2 | MASTER Standard | E175_E200_MEAN | 38.05% | 32.04% | 27.93% | 20.86% |
| C5 | MASTER Standard | E175_E200_MEAN | — | — | — | — |

- C5 HOLD · No tested complete donor control preserved the frozen exposures, validity and geometry or the exact cross-batch N-slot marginal.

Support-weighted AP is the mean of the seven class APs weighted by frozen GT instances. E175–E200 is the mean of the six scheduled checkpoint measurements. Native AP/P/R use the named role and operating mode. Fixed TP/FP/FN and size recall use confidence at least 0.25 and matched IoU at least 0.50. Best uses Box + Mask AP50–95 in Standard mode for each role, with later epochs winning ties. E200 MASTER Standard is the primary endpoint.

Comparisons describe one seed and the frozen VAL population.
