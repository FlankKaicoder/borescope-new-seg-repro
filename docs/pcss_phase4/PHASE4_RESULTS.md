# Phase 4 Seed142 跨随机种子验证结果

以冻结 VAL 的 E200 MASTER Standard Mask AP50–95 为主指标。双种子均值和样本标准差仅在两个有效端点均存在时报告。

| 臂 | Seed42 E200 | Seed142 E200 | 双种子均值 | 样本 SD | Seed42 后期均值 | Seed142 后期均值 |
|---|---:|---:|---:|---:|---:|---:|
| J0 | 29.98 | 32.46 | 31.22 | 1.75 | 29.56 | 30.88 |
| C0 | 31.01 | 28.99 | 30.00 | 1.43 | 31.51 | 28.80 |
| C1 | 28.39 | 28.70 | 28.55 | 0.22 | 28.05 | 28.55 |
| C2 | 32.52 | 30.55 | 31.53 | 1.39 | 32.04 | 30.80 |

所有数值单位为 %。后期均值对 E175 至 E200 的六个计划点等权。

## 同一种子内的配对增益

| 主指标差值 | Seed42 | Seed142 | 双种子均值 | 样本 SD |
|---|---:|---:|---:|---:|
| C0 − J0 | +1.03 | -3.47 | -1.22 | 3.18 |
| C2 − C0 | +1.50 | +1.56 | +1.53 | 0.04 |
| C2 − C1 | +4.13 | +1.85 | +2.99 | 1.61 |
| C2 − J0 | +2.54 | -1.91 | +0.31 | 3.15 |

配对差值单位为百分点，保留各种子的负收益。两个种子提供描述性重复性证据。

## Seed142 执行与其他口径

- J0 COMPLETE，4,200 次有效更新，160 份正式 VAL。
- C0 COMPLETE，4,200 次有效更新，160 份正式 VAL。
- C1 COMPLETE，4,200 次有效更新，160 份正式 VAL。
- C2 COMPLETE，4,200 次有效更新，160 份正式 VAL。

MASTER 与 EMA 的 Best 分别使用同一检查点的 Standard Box AP50–95 加 Mask AP50–95，平分取较晚 Epoch。Last 指 E200。实例加权类别 AP 按 VAL GT 数量加权，六类敏感性排除 Tip curl。

[Best／Last](../../results/pcss_phase4/seed142_h200_20261208/comparison/val_best_and_last.csv) · [逐类及固定阈值统计](../../results/pcss_phase4/seed142_h200_20261208/comparison/val_per_class_by_epoch.csv) · [尺度召回及训练曲线](../../results/pcss_phase4/seed142_h200_20261208/comparison/) · [机器验收](../../results/pcss_phase4/seed142_h200_20261208/FINAL_ACCEPTANCE.json)
