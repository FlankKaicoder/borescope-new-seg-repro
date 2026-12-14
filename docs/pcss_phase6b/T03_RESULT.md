# PCSS-P6-C03 · 密集头训练对照与基础配置取舍

**关闭 Dense-only，选定 T02。** [预先约定](T03_DENSE.md)的主效应、末段与等召回均不支持改用 Dense-only。以下为相同 A0、B05、Seed42 的 H200 正式比较。移除 one-to-one 和把 one-to-many 损失系数固定为 1 是共同变化，不单独归因。两者均用 one-to-many 推理。

| V1 VAL 指标 | T02 原生 | T03 Dense-only | 变化 |
|---|---:|---:|---:|
| MASTER 联合 Best 轮 | 175 | 200 | |
| Best Mask AP50–95 | 36.110% | 32.024% | −4.086 pp |
| Best 去 Tip | 30.512% | 29.044% | −1.467 pp |
| Best Box AP50–95 | 39.571% | 33.602% | −5.969 pp |
| Last Mask | 34.538% | 32.024% | −2.514 pp |
| E175 至 E200 均值 | 34.801% | 31.652% | −3.149 pp |
| EMA Best Mask | 35.753% | 32.136% | −3.617 pp |
| EMA Last Mask | 34.471% | 32.136% | −2.335 pp |
| Best Burn Mask | 13.993% | 12.300% | −1.693 pp |
| Best corrosion Mask | 14.832% | 16.762% | +1.930 pp |
| 固定 0.25 TP / FP | 138 / 131 | 114 / 88 | −24 / −43 |
| 同为 125 TP 的 FP | 66 | 174 | +108 |
| 93 FP 上限 TP / 实际 FP | 132 / 91 | 114 / 76 | −18 / −15 |
| 70 FP 上限 TP / 实际 FP | 129 / 69 | 113 / 69 | −16 / 0 |

[完整配对](../../results/pcss_phase6b/c03/reference01/paired_spans.csv) · [工作点](../../results/pcss_phase6b/c03/reference01/paired_operating.csv) · [组间变化](../../results/pcss_phase6b/c03/reference01/paired_groups.csv) · [六项历史与新增汇总](../../results/pcss_phase6b/c03/overview01/overview.html)。各诊断点使用本次 VAL 选择的可达阈值，不能据此宣称部署阈值已确定。T03 的两角色 Best 均与 Last 重合。只按 Mask 取峰，MASTER 在 E195 为 32.357%，EMA 在 E175 为 33.018%。

固定点 FP 减少伴随漏检上升。在 93 FP 上限内，命中组从 66 减至 56，4 组改善、17 组下降。Burn 从 21 降到 19，tiny 均 3。corrosion AP 提升，但此预算下从 37 降到 32，large 从 5 降到 0。同为 125 TP 时 Burn 与 corrosion 各多 1 个，误报分别达到 67、68 个。即使只比较实际 69 FP 的相同点，T03 总检出仍少 16 个。

## 审计与恢复

[训练机制配对](../../results/pcss_phase6b/c03/fairness01/FAIRNESS.json)与[全量复核](../../results/pcss_phase6b/c03/formal01/verification.json)通过。4,200 步、零跳步，160 份评价，80 份逐图深验。5 路供包共 4,200 批，无读取拒绝。监督进程 3,059 秒，训练段 1,490.67 秒。峰值分配 7,546,375,680 B，保留 8,080,326,656 B。与两路 CPU 回放并行时主机内存 high 事件增加到 690，max、oom 与 oom_kill 均为 0。后续择空闲窗口轮转。

Windows c03-formal-01 的 607 件原始大小 2,074,184,590 B，归档 1,868,561,831 B，SHA256 `010e002c6865a4320d12a775ab57309a5677c4d9fc7a82a0e59f521641e4d843`。41 份状态及 80 份逐图压缩件均验 CRC，CPU 抽恢复 E000、E005、E195、E200，Windows 独立恢复 525 件。c03-audit-01 补入日志、排序和摘要 35 件，SHA256 `04233802aa43a3ffe0348100f10b9e7f3126d0eeb11e322d20420a6eaa4d96ab`。保留 E000、E100、E175、E195、E200 和所有预测与回执。后续三臂不依赖其他 Dense 训练中间状态。
