# Phase 4 双种子冻结 VAL 汇总

E200 MASTER Standard Mask AP50–95（%）

| 臂 | Seed42 | Seed142 | 双种子均值 | 样本标准差 |
| --- | ---: | ---: | ---: | ---: |
| J0 | 29.98 | 32.46 | 31.22 | 1.75 |
| C0 | 31.01 | 28.99 | 30.00 | 1.43 |
| C1 | 28.39 | 28.70 | 28.55 | 0.22 |
| C2 | 32.52 | 30.55 | 31.53 | 1.39 |

Seed 内配对差值（百分点）

| 差值 | Seed42 | Seed142 | 双种子均值 | 样本标准差 |
| --- | ---: | ---: | ---: | ---: |
| C0 − J0 | 1.03 | -3.47 | -1.22 | 3.18 |
| C2 − C0 | 1.50 | 1.56 | 1.53 | 0.04 |
| C2 − C1 | 4.13 | 1.85 | 2.99 | 1.61 |
| C2 − J0 | 2.54 | -1.91 | 0.31 | 3.15 |

Seed142 执行状态

- J0 COMPLETE，4200 次更新，160 份 VAL 回执。
- C0 COMPLETE，4200 次更新，160 份 VAL 回执。
- C1 COMPLETE，4200 次更新，160 份 VAL 回执。
- C2 COMPLETE，4200 次更新，160 份 VAL 回执。

样本标准差以两个种子为统计单位。两个种子的结果只支持描述性比较。

Support-weighted AP is the mean of the seven class APs weighted by frozen GT instances. E175–E200 is the mean of the six scheduled checkpoint measurements. Native AP/P/R use the named role and operating mode. Fixed TP/FP/FN and size recall use confidence at least 0.25 and matched IoU at least 0.50. Best uses Box + Mask AP50–95 in Standard mode for each role, with later epochs winning ties. E200 MASTER Standard is the primary endpoint.
