# PCSS v0.4 50 Epoch Pilot 结果

Seed42，λ=24。Pilot-A 和 Pilot-AN 分别从独立 Fresh COCO 开始，Decoder、J1 投影及原生初始化状态相同。逐步核验 1,050 组 TRAIN 指纹、增强、同源 N 回放、ROI、类别曝光和 H200 前缀学习率一致。四个正式 VAL 模式以同一锁定评价器在 E5–E50 共执行 80 次。[锁定协议](../../../docs/pcss_v04/PCSS_V04_PILOT_PROTOCOL_20261130.md) · [机器验收](PILOT_COMPLETE.json)

## 同轮 E50 和 Best

以下数值按百分比表示，括号为 Pilot-AN 减 Pilot-A 的百分点。四模式全部复用本轮实际报告。

| E50 验证模式 | Mask AP50–95 | Mask AP50 | Box AP50–95 | Box AP50 |
|---|---:|---:|---:|---:|
| MASTER Standard | 9.54 → 14.20（+4.66） | 19.60 → 28.75（+9.15） | 10.72 → 17.03（+6.31） | 21.93 → 31.18（+9.25） |
| MASTER Fixed | 5.63 → 10.23（+4.60） | 10.40 → 20.11（+9.70） | 6.27 → 12.81（+6.53） | 11.25 → 20.17（+8.92） |
| EMA Standard | 10.70 → 14.20（+3.50） | 20.80 → 28.95（+8.14） | 11.22 → 16.97（+5.74） | 23.25 → 31.75（+8.50） |
| EMA Fixed | 6.62 → 10.25（+3.63） | 11.91 → 20.61（+8.71） | 6.83 → 12.89（+6.07） | 13.11 → 21.17（+8.06） |

Best 按每臂每个角色的 Standard Box AP50–95 与 Mask AP50–95 之和选择。两臂可在不同 Epoch 达到 Best。

| 臂 | 角色 | Best Epoch | Box AP50–95 | Mask AP50–95 | 合计 |
|---|---|---:|---:|---:|---:|
| Pilot-A | MASTER | 45 | 14.20% | 14.49% | 28.69% |
| Pilot-AN | MASTER | 50 | 17.03% | 14.20% | 31.24% |
| Pilot-A | EMA | 45 | 15.39% | 15.68% | 31.07% |
| Pilot-AN | EMA | 50 | 16.97% | 14.20% | 31.16% |

Pilot-AN 在 E50 的四种口径中兼有 Box 和 Mask 提升。观察整条曲线时，MASTER Standard Mask 的差值在 E30、E40、E45、E50 分别为 −4.44、+9.78、−1.66、+4.66 个百分点。按各自最高 Mask AP50–95 比较，Pilot-A 的 MASTER 和 EMA 分别高 0.28 和 1.49 个百分点。Pilot-AN 的 Box 优势使其两角色的 Best 合计更高，EMA 合计只差约 0.09 个百分点。[Standard 曲线](comparison/val_ap_standard.png) · [Fixed 曲线](comparison/val_ap_fixed.png) · [全轮 VAL 原始表](comparison/validation_curves.csv) · [逐轮差值](comparison/validation_deltas.csv)

## 七类和 Tip curl

| 类别 | VAL GT | A Mask AP50–95 | AN Mask AP50–95 | Mask 差值（百分点） | A Box AP50–95 | AN Box AP50–95 | Box 差值（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Burn | 81 | 1.20% | 0.84% | −0.36 | 1.19% | 1.82% | +0.63 |
| Crack | 24 | 0.35% | 0.05% | −0.30 | 1.35% | 3.74% | +2.39 |
| Dent | 37 | 10.53% | 14.80% | +4.27 | 13.96% | 18.34% | +4.38 |
| Material missing | 32 | 27.17% | 25.57% | −1.60 | 29.87% | 26.28% | −3.59 |
| Tears | 10 | 10.13% | 19.02% | +8.89 | 11.76% | 20.38% | +8.62 |
| Tip curl | 3 | 10.02% | 34.93% | +24.91 | 9.39% | 44.29% | +34.90 |
| Corrosion | 109 | 7.39% | 4.21% | −3.17 | 7.50% | 4.37% | −3.13 |

此表口径为 E50 MASTER Standard。Tip curl 未进入辅助目标，VAL 仅有 3 个 GT。在固定阈值的 Box 与 Mask 统计中，Tip curl 都从 A 的 TP/FP/FN 0/0/3 变为 AN 的 1/0/2。只取其余六类对既有 AP 做非加权平均时，Mask 和 Box AP50–95 的 E50 差值分别为 +1.29 和 +1.55 个百分点。该复算用于量化小样本类别对总体差值的影响。Dent 和 Tears 的改善与 Burn、Crack、Material missing、Corrosion 的 Mask 下降同时存在。[全轮七类 AP50 和 AP50–95](comparison/validation_per_class.csv) · [Tip curl 原始 A](pilot_a/val/validation_050_MASTER_STANDARD.json) · [Tip curl 原始 AN](pilot_an/val/validation_050_MASTER_STANDARD.json)

## TRAIN、显存与耗时

| 项目 | Pilot-A | Pilot-AN |
|---|---:|---:|
| 更新／辅助活跃步／空配对步 | 1,050 / 975 / 75 | 1,050 / 975 / 75 |
| 辅助有效 ROI | 5,643 | 5,643 |
| 去重 N 前向图数 | 0 | 5,169 |
| 初五轮有效步平均 PCSS Loss | 2.0616 | 1.9897 |
| 末五轮有效步平均 PCSS Loss | 0.9796 | 0.9835 |
| 全臂平均裁剪前联合梯度 L2 | 177.30 | 180.87 |
| 全臂 PyTorch 峰值 allocated / reserved | 6,126.29 / 6,476 MiB | 6,152.03 / 6,676 MiB |
| 更新计时累计 | 298.94 s | 359.06 s |
| 墙钟含数据准备、Checkpoint 与 VAL | 3,746.71 s | 3,819.32 s |

两臂 Burn、Crack、Dent、Material missing、Tears、Corrosion 的有效曝光均为 430、758、1,400、1,170、557、1,328，Tip curl 辅助曝光为 0。Pilot-AN 的 975 个 N 前向批都通过了 BN 缓冲逐位核验。两臂联合梯度每步均触及 Clip10，AMP Skip 均为 0。记录的更新计时覆盖数据转移和 CUDA 更新，均值差约 +20.1%；全程墙钟差约 +1.94%。[逐 Epoch 训练、类别、梯度和资源表](comparison/train_epochs.csv) · [完整逐步日志 A](pilot_a/steps.jsonl) · [完整逐步日志 AN](pilot_an/steps.jsonl)

## 结论范围

固定 λ、Seed42、H200 学习率前 50 轮和当前 VAL 上，A/N 输入的 E50 结果优于 A-only，Box 指标也同步改善。跨 Epoch 的波动、各自 Best 的 Mask 排名以及 Tip curl 的三例支持限制了外推。现有比较回答两种 PCSS 输入的单种子 Pilot 差异。训练效果跨种子、相对无 PCSS 主项以及 200 Epoch 长程表现仍待验证。

两臂已串行验收。102 份完整检查点二进制留在服务器，Git 保留其 SHA-256 回执、全量训练和验证日志与表格。TEST 为 0，任务在 50 Epoch Pilot 结束后停止。[完整自动验收与比较报告](comparison/PILOT_REPORT.md) · [SHA-256 清单](file_manifest.csv) · [Git 交接](../../../docs/pcss_v04/PCSS_V04_PILOT_HANDOFF_20261130.md)
