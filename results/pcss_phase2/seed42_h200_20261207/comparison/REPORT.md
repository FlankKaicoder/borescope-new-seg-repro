# PCSS Phase 2 VAL 汇总

执行状态为 **COMPLETE**。协议计划为 5 臂和 800 个原生 VAL pass。

| 臂 | 状态 | 提交更新 | 提交 Epoch | 已提交 VAL pass |
| --- | --- | ---: | ---: | ---: |
| C0 J1-FP32 | COMPLETE | 4200 | 200 | 160 |
| C1 A-only-FP32 | COMPLETE | 4200 | 200 | 160 |
| C2 AN-FP32 | COMPLETE | 4200 | 200 | 160 |
| C3 MS-PCSS | COMPLETE | 4200 | 200 | 160 |
| C4 Dynamic-PCSS | COMPLETE | 4200 | 200 | 160 |

## MASTER Standard

| 臂 | 区间 | Box AP50–95 | Mask AP50–95 七类 | 六类 | 支持度加权 | Burn | corrosion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | E200 Last | 35.00% | 31.01% | 27.33% | 20.52% | 8.47% | 16.97% |
| C1 | E200 Last | 31.02% | 28.39% | 25.87% | 19.44% | 10.26% | 14.80% |
| C2 | E200 Last | 38.66% | 32.52% | 28.26% | 21.06% | 11.22% | 16.40% |
| C3 | E200 Last | 33.34% | 29.24% | 26.32% | 19.15% | 8.79% | 14.83% |
| C4 | E200 Last | 34.91% | 32.02% | 28.88% | 20.97% | 10.66% | 14.74% |
| C0 | E175–200 mean | 34.73% | 31.51% | 26.89% | 20.25% | 8.52% | 16.55% |
| C1 | E175–200 mean | 31.18% | 28.05% | 25.58% | 19.02% | 9.78% | 14.12% |
| C2 | E175–200 mean | 38.05% | 32.04% | 27.93% | 20.86% | 10.82% | 16.64% |
| C3 | E175–200 mean | 32.56% | 29.08% | 26.41% | 19.07% | 8.87% | 13.91% |
| C4 | E175–200 mean | 34.20% | 31.42% | 28.35% | 20.84% | 10.51% | 14.93% |

Support-weighted AP is the mean of the seven class APs weighted by frozen GT instances. E175–E200 is the mean of the six scheduled checkpoint measurements. Native AP/P/R use the named role and operating mode. Fixed TP/FP/FN and size recall use confidence at least 0.25 and matched IoU at least 0.50. Best uses Box + Mask AP50–95 in Standard mode for each role, with later epochs winning ties. E200 MASTER Standard is the primary endpoint.

本汇总直接读取封存回执。科研解释与阶段决策以独立审计为准。
