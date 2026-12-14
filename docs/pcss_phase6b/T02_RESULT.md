# PCSS-P6-C02 · A0 加 TRAIN 域蒸馏

2026-12-15 02:09:16 至 03:05:41 CST，Seed42 J0 下游第 2/8 臂。[准入](T02_A0_B05.md)、[Smoke](T02_SMOKE01.md)、[历史配对](../../results/pcss_phase6b/c02/init_pair01/PASS.json)和[全程验真](../../results/pcss_phase6b/c02/formal01/verification.json)通过。两组在 4,200 个原生六张量与增强轨迹、优化器、精度保护、时钟、训练人口和评价协议一致。处理因素为 COCO 之后追加的一次 TRAIN 内 DINOv2 P4 蒸馏，含额外域内学习量。原始对照为 Phase 5 R3，历史与本次的供包方式及日志形式有差异。

| VAL 指标 | A0 COCO | A0 B05 | B05 减 COCO |
|---|---:|---:|---:|
| MASTER Best 轮次 | 200 | 175 | |
| Best Mask AP50–95 | 34.395% | 36.110% | +1.715 pp |
| Best Box AP50–95 | 34.651% | 39.571% | +4.920 pp |
| Best 去 Tip Mask | 30.413% | 30.512% | +0.099 pp |
| Last Mask | 34.395% | 34.538% | +0.143 pp |
| 末六点 Mask | 33.440% | 34.801% | +1.361 pp |
| 末六点去 Tip Mask | 29.426% | 30.258% | +0.832 pp |
| EMA Best Mask | 34.129% | 35.753% | +1.624 pp |
| EMA Last Mask | 34.129% | 34.471% | +0.342 pp |
| Best Burn Mask | 16.061% | 13.993% | −2.068 pp |
| Best corrosion Mask | 16.533% | 14.832% | −1.701 pp |
| 固定阈值 TP / FP | 125 / 93 | 138 / 131 | +13 / +38 |
| 恰好 125 TP 最少 FP | 73 | 66 | −7 |
| FP ≤ 93 最多 TP / 实际 FP | 125 / 73 | 132 / 91 | +7 / +18 |
| FP ≤ 70 最多 TP / 实际 FP | 123 / 70 | 129 / 69 | +6 / −1 |

[按角色全表](../../results/pcss_phase6b/c02/reference01/source_spans.csv) · [完整轨迹](../../results/pcss_phase6b/c02/formal01/trajectory.csv) · [分类](../../results/pcss_phase6b/c02/formal01/classes.csv) · [工作点](../../results/pcss_phase6b/c02/reference01/paired_operating.csv) · [分组](../../results/pcss_phase6b/c02/reference01/paired_groups.csv)。工作点均取 MASTER Standard 联合 Best，0.25 固定点与按 VAL 分数全组可达的诊断点分开报告。历史对照逐图只用 B01 已还原的 MASTER Best。

## 解释及选择

- Best 的七类均值明显增加，但仅 3 个实例的 Tip curl 从 58.29% 到 69.70%，单独贡献约 1.63 pp。去 Tip 后 Best 只多 0.10 pp，Last 低 0.08 pp。末六点去 Tip 仍增加 0.83 pp。不能把 1.72 pp 写成各类普遍改善。
- 在 93 FP 上限内，命中组从 62 增至 66，11 组净改善、9 组下降，等组平均召回 +2.63 pp。Burn 从 23/81 到 21/81，命中组 13→14，平均组召回 −2.90 pp，tiny 4/31→3/31。corrosion 34/109→37/109，命中组 13→14，平均组召回 +3.89 pp，large 2/19→5/19。两边并未实际用完相同误报数，所以也给出 70 FP 上限。恰好 125 TP 时 Burn 20、corrosion 35，分别比历史少 3、多 1。固定点下 corrosion 多检 4 个，误报却从 37 到 67。部署工作点尚未确定。
- **B05 入围**。Best、尾段、低误报预算均有支持，额外学生推理结构为零。保留两关键类 AP 和部分 Burn 检出的风险，进入[唯一额外密集头对照](T03_DENSE.md)。仍只基于一个下游种子和一次上游训练的开发集证据。

## 资源和恢复

4,200 次有效更新，0 AMP 跳步。监督 3,385 秒，程序 3,377.92 秒，训练段 1,942.11 秒，评价约 865 秒，峰值分配 8,485,560,832 B、保留 9,021,947,904 B。原生身份与 Smoke E005 一致。160 份评价和 80 份逐图深验通过，原生同分排序保留。额外 29 份日志 616,192 B，供包 4,200 次，无拒绝。

Windows 包 c02-formal-01 共 607 项 2,247,681,356 B，压缩 2,022,160,777 B，SHA256 `b4763e90877b682e15367e6be9133f595f556a2e632a781a15e343d1e9eb80dc`。41 份状态与 80 份预测 CRC 通过，CPU 复核 E000、E005、E175、E195、E200。恢复 525 项 222,435,430 B 独立检查。c02-audit-01 另有 35 项，包 SHA256 `d7bb5cb8584c3a9a0776774a7c056240ab4a0492e8258d7c18ba671da3e72445`。两个角色 Best 与 Mask 峰在 E175，Last 在 E200。后续对照只使用账本、预测、原始初始化、E000 与端点，保留 E195 恢复窗口，无其余中间训练状态留服依赖。
