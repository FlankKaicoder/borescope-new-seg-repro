# PCSS v0.4 H200 续训结果与 E171 HOLD

Pilot-A 完成 E200 并验收通过。Pilot-AN 在 E171 的第二批触发 YOLO 损失非有限，最新可恢复检查点为 E170。三臂同轮对比截至 E170，E200 仅有 J1-H200 与 Pilot-A 的实测结果。

## 运行、恢复与验收

| 实验臂 | 最后完整检查点 | 续训已提交更新 | 续训正式 VAL | AMP Skip | 状态 |
|---|---:|---:|---:|---:|---|
| Pilot-A | E200 / 4200 | 3,150 | 120 | 0 | PASS |
| Pilot-AN | E170 / 3570 | 2,521，其中 E171 首步 3571 只有账本 | 96 | 0 | HOLD 于 3572 |

两臂按 Pilot-A → Pilot-AN 串行恢复各自的原始 E50 完整检查点。隔离 Smoke 对 MASTER、Decoder、EMA、BN、AdamW、LambdaLR、GradScaler、Python/NumPy/Torch CPU/CUDA RNG 和后端标志完成逐项哈希核对。两臂在 E50 均为 EMA 1050、Decoder 975 次更新，AdamW 状态覆盖 298 个参数张量，MASTER/EMA 各有 270 个 BN 缓冲。原 DataLoader 每轮独立播种，E50 尾批后没有跨轮存活的 worker。用原 Journal 和封存 H200 ReplayTrace 重建 E51 首批，Update1051 三组 LR 均为 **0.007525**，与 J1-H200 实际账本一致。冻结科学配置与原 H200 LR 保持不变，TEST 访问为 0。 [隔离 Smoke](evidence/recovery_smoke/SMOKE_PASS.json) · [A 恢复](evidence/pilot_a/RESTORE.json) · [AN 恢复](evidence/pilot_an/RESTORE.json)

- **E55 VAL 工程恢复。** Pilot-AN 默认 AF_UNIX 路径长 108 字节，两个 worker 的 8 个初始预取项均在发送前失败，未送达任何 VAL 数据批次。保留原 `BEGIN` 和失败日志，从 E55/1155 完整状态恢复。将 IPC 路径缩短至 98 字节，绑定原评价请求完成四个 E55 Pass，并从 Update1156 继续。105 个已提交更新均保留。 [E55 恢复回执](evidence/pilot_an/RECOVERY_E055.json) · [VAL 重试声明](evidence/pilot_an/val/retry_055_MASTER_STANDARD.json)
- **E171 数值 HOLD。** Update3571 已完成 AdamW、GradScaler 和 EMA 更新并落盘。随后 Update3572 的 `finite_loss(forward)` 在第一项 YOLO 检查处报 `Nonfinite J1 yolo`，位置在反传、Scaler、AdamW 和 EMA 更新前。无法从日志判定是 NaN 还是 Inf，后续损失项的有限性也没有读数。完整恢复边界止于 Update3570，E171 无完整检查点。GPU 已空闲，未重试。 [数值 HOLD 原始回执](evidence/RECOVERY_HOLD.json) · [终态验收](evidence/pilot_an/HOLD_E171_RECEIPT.json)
- **失败批次。** E171 批次索引 1，Batch32、LR 0.001585、53 个增强后 GT、5 个配对 ROI，其中 Dent 2 个、Material missing 3 个。相同批次与 LR 下，Pilot-A 和 J1 的 YOLO 损失为 179.0179 和 176.3778。证据指向该批次与 AN 当时状态或计算路径的组合，无法定位具体算子，亦无法区分历史权重、BN 轨迹与 FP16 前向的影响。失败发生在 GradScaler 参与之前。 [封存批次身份](evidence/pilot_an/HOLD_E171_RECEIPT.json)

## 三臂同轮 E170

AP 单位为百分比。J1 的 AP50 来自经绑定的原始控制台，只保留三位有效数字。AP50–95 和 PCSS AP50 来自结构化回执。VAL 为 154 张图、296 个 GT。

| 评价 | 实验臂 | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 |
|---|---|---:|---:|---:|---:|
| MASTER Standard | J1-H200 | 57.10 | 31.67 | 56.20 | 28.45 |
| | Pilot-A | 54.88 | 31.97 | 52.16 | 28.57 |
| | Pilot-AN | 59.66 | **35.09** | 56.73 | **29.28** |
| EMA Standard | J1-H200 | 58.50 | 33.33 | 56.40 | 29.28 |
| | Pilot-A | 56.35 | 32.74 | 52.61 | 29.21 |
| | Pilot-AN | 60.70 | **35.77** | 58.61 | **31.03** |
| MASTER Fixed | J1-H200 | 49.50 | 28.76 | 49.20 | 26.10 |
| | Pilot-A | 48.76 | 29.29 | 47.46 | 26.90 |
| | Pilot-AN | 51.10 | **30.45** | 48.57 | **26.93** |
| EMA Fixed | J1-H200 | 49.80 | 30.28 | 49.50 | 27.08 |
| | Pilot-A | 49.22 | 30.05 | 47.63 | 27.33 |
| | Pilot-AN | 52.84 | **31.85** | 50.88 | **28.76** |

AN 相对 J1 在 E170 四个口径的 Box AP50–95 高 **1.57–3.42 个百分点**，Mask AP50–95 高 **0.82–1.74 个百分点**。MASTER Fixed 的 Mask AP50 低 0.63 个百分点，其余三口径 Mask AP50 高 0.53–2.21 个百分点。相对 A，AN 在四个口径的 Mask AP50–95 高 0.02–1.82 个百分点。在 E150–E170 五个已评价时点，AN−J1 的平均 Mask AP50–95 四个口径均为负，范围 −1.45 至 −0.06 个百分点。E170 的优势是同轮观察，优势持续性仍未得到支持。 [逐轮绝对差与相对差](pairwise_deltas.csv)

固定计数为置信度 ≥0.25、同类匹配 IoU ≥0.50。下表的 P/R 为评估器在 MASTER Standard 或 EMA Standard 输出的原生值。固定计数及其派生 P/R 在数据表中独立列出。

| 角色 | 实验臂 | 原生 Box P / R % | 原生 Mask P / R % | Box TP / FP / FN | Mask TP / FP / FN |
|---|---|---|---|---|---|
| MASTER | J1-H200 | 73.72 / 50.23 | 73.08 / 49.32 | 121 / 78 / 175 | 119 / 80 / 177 |
| | Pilot-A | 68.61 / 51.38 | 67.34 / 50.41 | 119 / 69 / 177 | 112 / 76 / 184 |
| | Pilot-AN | 66.74 / 54.10 | 63.07 / 51.71 | 127 / 87 / 169 | 120 / 94 / 176 |
| EMA | J1-H200 | 85.55 / 47.98 | 87.19 / 47.30 | 124 / 87 / 172 | 121 / 90 / 175 |
| | Pilot-A | 72.55 / 50.36 | 69.86 / 48.55 | 121 / 81 / 175 | 114 / 88 / 182 |
| | Pilot-AN | 67.62 / 59.09 | 61.07 / 58.07 | 131 / 82 / 165 | 126 / 87 / 170 |

AN 的 E170 原生 Mask P 在两个角色下降，R 上升。固定阈值下，MASTER 的 Mask TP/FP 相对 J1 增 1/14，EMA 的 TP 增 5、FP 减 3。结论依赖角色和操作点。 [四口径原始归一表](normalized_metrics.csv)

### 七类及 Tip curl

MASTER Standard Mask AP50–95，单位为百分比。

| 类别 | GT | J1 E170 | A E170 | AN E170 | J1 E200 | A E200 |
|---|---:|---:|---:|---:|---:|---:|
| Burn | 81 | 7.13 | 9.73 | 9.50 | 9.54 | 11.36 |
| Crack | 24 | 9.21 | 5.02 | 6.80 | 8.81 | 4.32 |
| Dent | 37 | 34.49 | 37.15 | 35.29 | 36.30 | 34.44 |
| Material missing | 32 | 39.44 | 38.55 | 38.34 | 38.77 | 40.53 |
| Tears | 10 | 49.30 | 45.83 | 47.47 | 49.51 | 45.69 |
| Tip curl | 3 | 39.90 | 50.01 | 52.06 | 42.04 | 54.85 |
| corrosion | 109 | 19.68 | 13.69 | 15.47 | 17.63 | 16.47 |

Tip curl 保留于七类原生评价，辅助监督曝光为 0。E170 MASTER Standard 下，AN 相对 J1 的 Tip curl Mask AP50–95 高 12.16 个百分点。去掉该类后的六类宏平均是敏感性分析，AN 相对 J1 的 Mask AP50–95 在四个口径均降 **0.15–1.08 个百分点**，相对 A 仍升 **0.48–1.11 个百分点**。E200 的 A 相对 J1 呈现 Tip curl Mask AP50–95 +12.81、Box AP50–95 −7.81 个百分点。三例的支持量及 Box/Mask 方向差异限制了对该类负迁移的判断。 [七类完整结果](normalized_per_class.csv) · [Tip curl 敏感性](tip_curl_sensitivity.csv) · [E200 逐类](j1_and_a_best_and_last_per_class_e200.csv)

## E200 Last 和各角色 Best

| 评价 | J1 E200 Box AP50 / AP50–95 | A E200 Box AP50 / AP50–95 | J1 E200 Mask AP50 / AP50–95 | A E200 Mask AP50 / AP50–95 |
|---|---|---|---|---|
| MASTER Standard | 60.90 / 35.09 | 59.46 / 33.46 | 57.10 / 28.94 | 55.19 / 29.66 |
| EMA Standard | 61.70 / 35.00 | 61.09 / 33.80 | 57.10 / 28.98 | 54.91 / 29.68 |
| MASTER Fixed | 52.20 / 32.24 | 54.63 / 31.23 | 50.30 / 26.94 | 48.76 / 27.57 |
| EMA Fixed | 52.10 / 32.09 | 54.46 / 31.35 | 50.20 / 26.97 | 48.95 / 27.66 |

Pilot-AN 的四条 E200 计划记录均为 HOLD、指标留空。Pilot-A 相对 J1 的 E200 Mask AP50–95 四口径高 **0.63–0.72 个百分点**，Mask AP50 低 **1.25–2.19 个百分点**，Box AP50–95 低 **0.74–1.63 个百分点**。Box AP50 在 Standard 降 0.61–1.44 个百分点，在 Fixed 升 2.36–2.43 个百分点。去掉 Tip curl，A 的六类 Mask AP50–95 四口径均降 **0.59–1.29 个百分点**。MASTER 的固定 Mask 计数从 122/110/174 变为 124/101/172，EMA 从 122/103/174 变为 125/98/171。由 AP50 和 AP50–95 可确认阈值聚合表现分化，单个 IoU 阈值的变化仍需原始曲线。 [E200 三臂状态表](e200_three_arm_status.csv) · [E175–E200 逐轮差](j1_and_a_e175_e200_deltas.csv)

Best 采用每个角色的 Standard Box AP50–95 + Mask AP50–95，分数相同取较晚评价。Fixed 使用各角色在同一 Best Epoch 的结果。共同窗口用于同轮比较。

| 范围 | 实验臂 | MASTER Best Epoch | MASTER Box / Mask AP50–95 % | EMA Best Epoch | EMA Box / Mask AP50–95 % |
|---|---|---:|---|---:|---|
| E5–E170 | J1-H200 | 165 | 34.49 / 28.94 | 170 | 33.33 / 29.28 |
| | Pilot-A | 165 | 33.36 / 28.87 | 165 | 33.23 / 29.66 |
| | Pilot-AN | 170 | 35.09 / 29.28 | 170 | 35.77 / 31.03 |
| E5–E200 | J1-H200 | 195 | 35.37 / 28.80 | 195 | 35.54 / 28.87 |
| | Pilot-A | 195 | 33.85 / 30.70 | 190 | 34.58 / 29.62 |

[共同窗口 Best](best_and_last.csv) · [完整 H200 Best 和 Last](j1_and_a_best_and_last_e200.csv) · [各指标峰值](metric_peaks.csv)

## 训练轨迹、资源与证据

E46–E50 到 E166–E170 的五轮均值，J1/A/AN 的 YOLO + 8 SupCon 分别从 354.59/355.73/351.07 降至 236.46/238.28/233.01。A/AN 在活跃配对批的 PCSS 损失均值由 0.978/0.982 降至 0.491/0.554。A 在 E200 的单轮主任务损失均值为 218.90，活跃配对 PCSS 损失均值为 0.430。AN MASTER Standard 的 Mask AP50–95 在 E85/E90/E95 为 15.41%/4.53%/18.25%，EMA Standard 对应 15.51%/4.58%/16.00%。同一阶段的 Box AP50–95 幅度较小，显示早中期 Mask 曲线有明显波动。 [共同窗口训练与梯度](training_by_epoch.csv) · [J1/A E171–E200 训练](training_by_epoch_e171_e200_j1_and_a.csv) · [已观测损失曲线](training_losses_available.png)

| 续训段记录 | Pilot-A | Pilot-AN |
|---|---:|---:|
| 观测范围 | E51–E200 | E51–E170 与成功的 E171 首步 |
| 活跃 Decoder 更新 / 空配对步 | 2,926 / 224 | 2,345 / 176 |
| 活跃 ROI | 16,794 | 13,379 |
| N 图像槽 / BN 逐位一致检查 | 0 / 不适用 | 12,222 / 2,345 |
| 峰值 allocated / reserved MiB | 6990 / 7390 | 6748 / 7166 |
| 进程起点到验收前终点 | 3 小时 09 分 33 秒 | 2 小时 41 分 21 秒，含 E55 工程暂停 |

同段 E51–E170 的单步中位耗时 A 为 230 ms、AN 为 278 ms。A 的 4,200 个训练位置与 J1 冻结输入逐步一致。三臂共同完整的 3,570 个训练位置在 LR、Batch、原生张量、几何回放、匹配及封存 N 参考上一致。A 与 AN 的 ROI 和类别曝光逐步一致至 3571。J1 未执行 N。四种口径的 VAL 成员 SHA 一致，J1 早期两次轮端使用的原评价器版本差异及后续同配置回执在来源清单保留。 [数据核验](data_checks.json) · [J1 来源](evidence/j1_provenance.json)

![MASTER Standard AP 轨迹](master_standard_available_ap.png)

[MASTER Standard 全指标](curves_master_standard.png) · [MASTER Fixed](curves_master_fixed.png) · [EMA Standard](curves_ema_standard.png) · [EMA Fixed](curves_ema_fixed.png) · [逐类 Mask 曲线](mask_ap50_95_by_class_master_standard.png)

## 可用于论文的结论边界

在 Seed42、冻结 VAL 和既定 H200 协议下，A-only 辅助的 E200 七类 Mask AP50–95 小幅高于 J1，且 Box AP50–95 和 Mask AP50 同时降低。六类敏感性分析显示收益依赖三例 Tip curl 的贡献。AN 在最后同轮 E170 高于 A 的七类及六类 Mask AP50–95，并在七类 Box 与 Mask AP50–95 上高于 J1。对 J1 的六类 Mask AP50–95 低于基线，且 E150–E170 五个评价点的均值没有优势。AN 随后在 E171 发生主任务前向非有限，完整 H200 效果和稳定性没有观测。该单种子结果支持将配对分支的局部同轮优势作为有待复核的观察，现有证据不足以宣称 PCSS 有稳定的整体收益，也不足以解释数值失败机制。

E55–E200 汇总按计划列出 360 行，336 行有原始回执，AN 的 E175–E200 共 24 行保留 HOLD 状态。PCSS 本轮实际完成 216 个新 VAL Pass，J1 直接复用已封存结果。检查点保留每个已完成正式 VAL 边界与最后完整恢复状态，非评价轮保留校验回执并采用滚动二进制留存。 [E55–E200 汇总](e55_e200_validation_summary.csv) · [原始 SHA256](evidence/terminal_sources.sha256) · [交接](../../../docs/pcss_v04/PCSS_V04_H200_CONTINUATION_HANDOFF_20261130.md)
