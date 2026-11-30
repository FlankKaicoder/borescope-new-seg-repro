# J1-H200 与 PCSS 两臂 E5–E50 对照审计

2026-11-30，北京时间。实验编号 PCSS-V04-J1-H200-EARLY-AUDIT-20261130。只读比较现有 J1-H200、Pilot-A、Pilot-AN 的 E5/E10/…/E50。每轮 MASTER/EMA × Standard/Fixed，合计 120 份已完成的正式 VAL 回执。训练、参数更新、新 VAL、TEST、Lambda 调整和续训均为 0。

**Pilot-A 在 E50 出现明确的同轮性能落后。** 相对 J1，四种口径的 Box、Mask AP50 和 AP50–95 共 16 个指标全部下降。同一期 J1 在四模式的这些指标都从 E45 上升，训练轮数短不足以解释 Pilot-A 的回落。Pilot-A 在 E45 曾全面领先同轮 J1，E5–E50 的逐点评价均值也未普遍降低。该结果定性为当前单种子的阶段性落后，长期表现仍待验证。

**Pilot-AN 的 E50 结果随指标变化。** Standard 的两个角色均改善 Box 和 Mask AP50–95。四种口径的 Box 和 Mask AP50 均低于 J1，Fixed 的 AP50–95 接近 J1，方向随角色和任务而变。E50 MASTER Standard 的 AP50–95 优势主要来自 VAL 只有 3 例的 Tip curl。现有结果支持 Standard AP50–95 改善与 AP50 落后的并存，整体主任务效应仍需后续证据。

## E50 同轮指标

单元格为 **J1 / Pilot-A / Pilot-AN**，单位为 %。J1 AP50 来自控制台的三位有效数字，保留显示精度。AP50–95 和两臂 PCSS AP50 来自结构化原始回执。

| E50 模式 | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 |
|---|---:|---:|---:|---:|
| MASTER Standard | 32.8 / 21.93 / 31.18 | 15.89 / 10.72 / 17.03 | 30.9 / 19.60 / 28.75 | 12.54 / 9.54 / 14.20 |
| EMA Standard | 32.8 / 23.25 / 31.75 | 15.69 / 11.22 / 16.97 | 31.3 / 20.80 / 28.95 | 11.70 / 10.70 / 14.20 |
| MASTER Fixed | 26.2 / 11.25 / 20.17 | 13.57 / 6.27 / 12.81 | 25.9 / 10.40 / 20.11 | 10.75 / 5.63 / 10.23 |
| EMA Fixed | 26.1 / 13.11 / 21.17 | 13.45 / 6.83 / 12.89 | 26.1 / 11.91 / 20.61 | 10.00 / 6.62 / 10.25 |

| E50 模式 | A − J1 Box AP50–95 | A − J1 Mask AP50–95 | AN − J1 Box AP50–95 | AN − J1 Mask AP50–95 |
|---|---:|---:|---:|---:|
| MASTER Standard | −5.17 pp | −2.99 pp | +1.15 pp | +1.67 pp |
| EMA Standard | −4.47 pp | −1.00 pp | +1.27 pp | +2.50 pp |
| MASTER Fixed | −7.30 pp | −5.12 pp | −0.77 pp | −0.53 pp |
| EMA Fixed | −6.62 pp | −3.38 pp | −0.56 pp | +0.25 pp |

Pilot-AN 的 Box/Mask AP50 比 J1 分别低约 1.05–6.03 / 2.15–5.79 个百分点。Pilot-A 分别低约 9.55–14.95 / 10.50–15.50 个百分点，均远超 J1 控制台舍入幅度。[三臂统一 CSV](tables/normalized_metrics.csv) · [逐轮三组差值](tables/pairwise_deltas.csv)

### Precision、Recall 与固定计数

| E50 MASTER Standard | Box P / R | Mask P / R | Box TP / FP / FN | Mask TP / FP / FN |
|---|---:|---:|---:|---:|
| J1 | 57.01% / 26.91% | 58.38% / 26.88% | 42 / 50 / 254 | 42 / 50 / 254 |
| Pilot-A | 43.78% / 22.58% | 42.03% / 21.55% | 33 / 27 / 263 | 33 / 27 / 263 |
| Pilot-AN | 48.59% / 34.43% | 59.47% / 26.23% | 40 / 38 / 256 | 40 / 38 / 256 |

P/R 列沿用原生评价返回的工作点。计数列定义为置信度 ≥0.25、匹配 IoU ≥0.50。该计数下 AN 的 MASTER 比 J1 少 2 个 Mask TP 和 12 个 FP，EMA 少 3 个 Mask TP 和 10 个 FP。AN 的原生 MASTER Standard Box Recall 上升，固定阈值下的 TP 同期少 2 个。[四模式 P/R 与 TP/FP/FN](tables/normalized_metrics.csv)

## 早期曲线与时间范围

E45 的 Pilot-A MASTER Standard Box/Mask AP50–95 比同轮 J1 高 5.78/5.85 pp。E50 转为低 5.17/2.99 pp。同一段 J1 的 MASTER Standard Box/Mask AP50–95 分别上升 7.46/3.91 pp，Pilot-A 分别下降 3.49/4.94 pp。E5–E50 的十个采样点简单平均，Pilot-A MASTER Standard Box/Mask 为 6.61%/5.70%，J1 为 5.93%/5.38%。

Pilot-AN 从 E35 到 E50 四个连续采样点，在 MASTER Standard 和 EMA Standard 的 Box、Mask AP50–95 均高于同轮 J1。四点的 MASTER Standard 平均差为 Box +5.62 pp、Mask +2.99 pp。E50 收益较 E40 或 E45 缩窄。这些相邻时点来自同一训练轨迹。[MASTER Standard](tables/curves_master_standard.png) · [EMA Standard](tables/curves_ema_standard.png) · [MASTER Fixed](tables/curves_master_fixed.png) · [EMA Fixed](tables/curves_ema_fixed.png)

## 七类 AP 与 Pilot-A E45→E50

以下是 E50 MASTER Standard 的 AP50–95，单位为 %。全量表同时涵盖其他模式、轮次和七类 AP50。

| 类别 | VAL GT | Box J1 / A / AN | Mask J1 / A / AN |
|---|---:|---:|---:|
| Burn | 81 | 1.72 / 1.19 / 1.82 | 1.06 / 1.20 / 0.84 |
| Crack | 24 | 1.12 / 1.35 / 3.74 | 0.15 / 0.35 / 0.05 |
| Dent | 37 | 20.65 / 13.96 / 18.34 | 15.00 / 10.53 / 14.80 |
| Material missing | 32 | 21.87 / 29.87 / 26.28 | 20.56 / 27.17 / 25.57 |
| Tears | 10 | 25.57 / 11.76 / 20.38 | 22.33 / 10.13 / 19.02 |
| Tip curl | 3 | 33.31 / 9.39 / 44.29 | 23.32 / 10.02 / 34.93 |
| Corrosion | 109 | 6.95 / 7.50 / 4.37 | 5.34 / 7.39 / 4.21 |

把 Tip curl 的已记录 AP 从非加权宏平均去掉，AN − J1 的 E50 MASTER Standard Box/Mask AP50–95 差值由 +1.15/+1.67 pp 变为 −0.49/+0.01 pp。Pilot-A 则由 −5.17/−2.99 pp 变为 −2.04/−1.28 pp。该复算只改算术类别集合，保留原评价结果。[840 行七类 AP](tables/normalized_per_class.csv) · [逐类配对差值](tables/pairwise_per_class_deltas.csv)

- **AP 回落。** Pilot-A E45→E50 四模式的 Mask AP50–95 下降 4.94–5.28 pp。MASTER Standard 中 Tip curl、Dent、Tears 的 Mask AP50–95 分别下降 19.06、9.43、6.97 pp，在七类宏平均中分别贡献 −2.72、−1.35、−1.00 pp。去掉 Tip curl 后，四模式仍分别下降 0.43–2.74 pp。
- **固定阈值覆盖收缩。** MASTER 的 Mask TP/FP/FN 从 58/98/238 到 33/27/263，EMA 从 58/98/238 到 40/29/256。Corrosion 的 Mask TP 在 MASTER/EMA 分别减少 16/15，Dent 分别减少 14/9。Tip curl 每个角色从 2 个 TP 降到 0 个检测。固定精度提高与召回下降同时出现。
- **训练证据。** 两个五轮窗口的辅助 ROI 均为 552。E41–E45 到 E46–E50，平均 YOLO loss 从 338.30 降到 331.02，活跃步平均 PCSS loss 从 1.0468 降到 0.9796，AMP Skip 均为 0。现有证据能描述 AP 和固定覆盖的回落，置信度变化的原因、过拟合和后续恢复仍待验证。

[Pilot-A E45→E50 专项报告](pilot_a_e45_to_e50.md) · [四模式变化表](tables/pilot_a_e45_e50.csv) · [逐类变化表](tables/pilot_a_e45_e50_per_class.csv)

## 口径与身份核验

- **训练。** 两条 Pilot 分别与 J1 首 1,050 个有效步骤逐步对比了原生 A 张量、Batch32/尾批、增强、冻结匹配及 H200 学习率，均一致。J1 E11 原恢复记录的 30 个废弃步按有效 Journal 排除。三臂的 COCO、原生模型初始化及 J1 投影 SHA 一致。[训练与评价配置对账](j1/pilot_parity.json)
- **评价。** 三臂均为冻结 VAL 154 张、296 个 GT，七类支持逐项相同。对每个角色、模式和轮次比对完整配置，FP32、img640、Batch32、两个 workers、Standard conf=0.001、Fixed conf=0.25、NMS IoU=0.70、固定匹配 IoU=0.50 等字段匹配。J1 E5/E10 使用评价器 SHA 08a26f6b…，E15–E50 用 d56ef3d5…。这两个版本的原生 NativeValidation 数值路径相同，差异为评价后关闭 VAL loader。PCSS 的 7332fdfe… 引用修复后的原生代码并在同一次 Pass 补录 AP50 等字段。三组评价器 SHA 各自与原回执绑定。[J1 Journal 来源](j1/provenance.json) · [PCSS 源回执核验](pcss_receipts_verification.json)
- **Checkpoint。** 两条 Pilot 的 20 份计划 Epoch 检查点二进制重新计算 SHA，与各自四个 Pass 的 Checkpoint 和 MASTER/EMA 状态 SHA 对应。J1 原目录的 E5–E50 滚动体已退役。E5/E10 从恢复保留副本复核字节 SHA，E15–E50 使用验证通过的 Journal 记录核对 Checkpoint、角色状态和指标文件 SHA。此次未加载 Checkpoint 张量。[J1 副本 SHA](j1/checkpoint_archive_verification.json)
- **AP50。** J1 结构化 JSON 保存 AP50–95，控制台保存 AP50。按两阶段的提交顺序与四个任务顺序绑定控制台块，逐项匹配总体 P/R、AP50–95、七类支持和逐类 AP50–95 的显示值，40/40 成功。E5 的实测零值保留。任何需要 J1 AP50 全精度的差值均受三位有效数字限制。[AP50 日志行和原始 SHA](j1/console_ap50.json) · [归档与来源 SHA-256](file_manifest.csv)

结论适用 Seed42、冻结 VAL 和 H200 学习率前 50 轮。当前可确认 Pilot-A 的终点落后和 Pilot-AN 对指标与工作点的敏感性。跨种子和后续 Epoch 的表现仍待验证。本轮在离线审计后停止。
