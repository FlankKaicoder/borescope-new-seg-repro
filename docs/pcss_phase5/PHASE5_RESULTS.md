# Phase 5 YOLO26 迁移结果

Seed42 正式矩阵为 **COMPLETE**。冻结 TRAIN 668 张、1,266 个实例。每次 VAL 使用 154 张、296 个实例。已核验 480 份 one-to-many 正式 VAL 回执。one-to-one 含 24 行端点记录，对应 16 份独立回执。TEST 访问为 0。

## 主指标

MASTER Standard 使用原生 one-to-many。Best 由 Box + Mask AP50–95 的 Fitness 选定，同分取后。E175–E200 为六个固定检查点的均值。表中数值均为百分数。

| 架构 | 臂 | Best Epoch | Best Box | Best Mask | E200 Box | E200 Mask | E175–E200 Box | E175–E200 Mask |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11 | J0 | 160 | 34.62 | 30.91 | 34.92 | 29.98 | 33.86 | 29.56 |
| YOLO11 | J1 | 175 | 35.01 | 32.60 | 35.00 | 31.01 | 34.73 | 31.51 |
| YOLO11 | PCSS | 185 | 37.95 | 33.42 | 38.66 | 32.52 | 38.05 | 32.04 |
| YOLO26 | J0 | 200 | 34.65 | 34.39 | 34.65 | 34.39 | 33.57 | 33.44 |
| YOLO26 | J1 | 195 | 36.37 | 34.83 | 35.22 | 33.63 | 34.40 | 33.52 |
| YOLO26 | PCSS | 200 | 36.52 | 34.93 | 36.52 | 34.93 | 35.24 | 33.11 |

## 同种子比较

YOLO11 的 J0、J1、PCSS 分别使用已验收的 J0、C0、C2。历史 C2 的 MASTER Best 在 E185，Box AP50–95 为 37.95%，Mask AP50–95 为 33.42%。

差值单位为百分点。Best 比较使用各臂按同一规则选出的检查点。

| 比较 | Best Box | Best Mask | E200 Mask | 后期均值 Mask | Best 去 Tip curl Macro6 Mask | Best Burn Mask | Best Corrosion Mask | Best Tip curl Mask |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26 − YOLO11 J0 | +0.04 | +3.49 | +4.42 | +3.88 | +5.98 | +6.61 | +1.89 | -11.46 |
| YOLO26 − YOLO11 J1 | +1.36 | +2.23 | +2.62 | +2.01 | +3.44 | +1.98 | +0.07 | -5.00 |
| YOLO26 − YOLO11 PCSS | -1.43 | +1.52 | +2.42 | +1.07 | +2.84 | -0.10 | -0.81 | -6.44 |
| YOLO26 J1 − J0 | +1.72 | +0.44 | -0.77 | +0.08 | +0.55 | -5.07 | +0.08 | -0.21 |
| YOLO26 PCSS − J1 | +0.15 | +0.10 | +1.31 | -0.41 | -0.75 | -0.44 | +0.26 | +5.19 |

## 单因素权重对照

另从同一 COCO 权重训练 PCSS λ12，保留 SupCon ×8、A/N 配对、原生双头损失和精度策略。冻结决策同时考虑 λ24 的后期 Mask 轨迹、六类结果和后期共享梯度幅度。

| 方法 | MASTER Best | Best Box | Best Mask | 后期 Box | 后期 Mask | Best Macro6 Mask |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26 PCSS λ12 | E200 | 35.90 | 31.10 | 34.78 | 30.90 | 28.89 |
| YOLO26 PCSS λ24 | E200 | 36.52 | 34.93 | 35.24 | 33.11 | 30.21 |
| YOLO11 C2 λ24 | E185 | 37.95 | 33.42 | 38.05 | 32.04 | 27.37 |

λ12 相对同架构 λ24 的 Best Box 与 Mask 差值分别为 -0.62 和 -3.83 pp。对照核验 4,200 次同一输入和配对更新。这组结果支持保留 λ24。晚期梯度比例来自四个固定批次，适合作为提出降权候选的依据。

[λ12 对照表](../../results/pcss_phase5/seed42_h200_20261210/pcss_lambda12/val_best_and_last.csv) · [λ12 证据](../../results/pcss_phase5/seed42_h200_20261210/pcss_lambda12/CLOSEOUT.json)

## 待审计模型

分割优先候选为 **YOLO26 PCSS λ24 MASTER E200**。在同一检查点，相较 YOLO11 C2 的 Best Box 差值为 -1.43 pp，Best Mask 差值为 +1.52 pp。该候选的 Macro6 Mask、实例数加权 Mask、Burn Mask 与 Corrosion Mask 分别为 30.21%、22.20%、10.55%、16.87%。实例数加权结果是描述统计。

同一权重的 one-to-one Standard Box/Mask AP50–95 为 33.67% / 31.31%。两个视图保留各自的原生后处理。

架构对比只覆盖同一 Seed42 与冻结回放。单个种子上的差值和类级变化属于描述性证据。PCSS 的方法迁移、最终候选与进一步实验由独立科研审计判定。

## 执行和工程记录

| 臂 | 正式状态 | 已核验更新 | 正式 VAL | 总耗时 (h) | 峰值显存分配 (GiB) | 峰值显存保留 (GiB) |
|---|---|---:|---:|---:|---:|---:|
| J0 | COMPLETE | 4,200 | 160 | 2.61 | 7.91 | 8.41 |
| J1 | COMPLETE | 4,200 | 160 | 2.67 | 7.90 | 8.88 |
| PCSS | COMPLETE | 4,200 | 160 | 4.39 | 8.75 | 9.28 |
| PCSS λ12 | COMPLETE | 4,200 | 160 | 4.46 | 8.75 | 9.28 |

正式固定配置使用 SupCon ×8、PCSS ×24 与Proto26.cv2 局部 FP32、原生语义头首个 Conv→BN→SiLU 局部 FP32。三臂均从官方 COCO 权重重新初始化。E5 恢复探针两次从同一 PCSS Smoke 检查点恢复，通过一次真实 U106 更新得到一致的 MASTER、EMA 与损失。该探针比较两次独立恢复执行，连续轨迹由正式逐步日志提供。

固定尺寸 ONNX CPU 对齐结果为 **PASS**，使用 MASTER E200 的 one_to_many。RK3588 与 Jetson 的板端结果为待验证。
同一检查点的 one-to-one 导出也记录为 **HOLD**。

在固定 TRAIN 图像上，dense ONNX 在 0.001 和 0.25 置信度下分别保留 49 和 2 个预测，类别与二值掩膜均一致。one-to-one 在该图的两个阈值保留结果同样匹配，完整 Top-300 张量仍未通过逐元素对齐。[工程回执](../../results/pcss_phase5/seed42_h200_20261210/ONNX_TRAIN_PARITY.json)

640 FP32 融合推理图的参数量和估算 FLOPs 为 YOLO11 2,835,933 / 9.64 GFLOPs、YOLO26 2,690,249 / 9.09 GFLOPs。估算范围为原生图，端侧时延待实机测量。

[Box/Mask PR 和 F1](../../results/pcss_phase5/seed42_h200_20261210/selected_val/val_pr_f1.pdf) · [Box 混淆矩阵](../../results/pcss_phase5/seed42_h200_20261210/selected_val/val_box_confusion.pdf)

[VAL Best/Last](../../results/pcss_phase5/seed42_h200_20261210/val_best_and_last.csv) · [one-to-one 端点](../../results/pcss_phase5/seed42_h200_20261210/val_e2e_best_and_last.csv) · [类级差值](../../results/pcss_phase5/seed42_h200_20261210/val_classes_increments.csv) · [交接](PHASE5_HANDOFF.md)
