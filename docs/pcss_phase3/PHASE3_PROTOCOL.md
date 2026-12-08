# PCSS Phase 3 原生基线与同源配对消融协议

Phase 2 已通过独立科研审计。引用基线为 `d39f6e12d4f3f262efba9440134d6415adbe9d28`，最终候选为 C2 单尺度固定权重 PCSS-AN。Phase 3 实验编号为 `PCSS-V04-PHASE3-SEED42-H200-20261208`。

| 臂 | 训练方法 | 辅助输入及权重 |
|---|---|---|
| J0 | 原生 YOLO11n-seg | 仅 A 和原生 Polygon 监督 |
| C5 | J1 + 单尺度 PCSS-Shuffled | SupCon 8，Proto.cv2 PCSS 24 |

两臂从独立 Fresh COCO E000 开始，Seed42、H200 各 4,200 个有效更新。每步比对 C2 的 native batch、ReplayTrace、有效更新身份和 LR。沿用冻结 TRAIN/VAL、Batch32/尾批28、imgsz640、原生 AdamW 三组规则、AMP、Clip10、EMA 与已验收 Proto.cv2 Conv→BN→SiLU 局部 FP32 补丁。

J0 构造原生模型及优化器，前向和反传只计算 YOLO 损失。TRAIN 数据生产器只生成 A 图与原生标签回放。阶段入口会拒绝 J0 读取冻结 N 图片。在 Fresh E000 核对原生权重和三组优化器签名，并通过真实一轮 TRAIN Smoke 后启动正式 H200。

C5 沿用 C2 的 Proto.cv2、N stop-gradient、A 当前 BN 统计、ROIAlign 16×16、1.3× ROI 与 CE+Dice。从 EXP18 封存的 TRAIN 受体与供体分配证据复用确定性的同类不同源关系。供体 ROI 映射在冻结训练前核验，逐批保留 A、Polygon 目标字节、类别权重与实际曝光。记录 N 图像数量及受体和供体在随机增强后的有效支持。相同来源组、相同 N 文件、有效性导致的曝光改变或关键公平性审计失败均阻止 C5 正式启动。Phase 1 的 496/497 仅作为已有证据。

真实 Smoke 无 VAL。正式每 5 Epoch 保存 E000 之后的完整 MASTER、EMA、AdamW、Scheduler、GradScaler、RNG 与 backend 回执，运行 MASTER/EMA × Standard/Fixed 四口径冻结 VAL。E200 MASTER Standard Mask AP50–95 为主指标，E175–E200 六个计划点等权。MASTER 与 EMA 独立按同一检查点的 Standard Box AP50–95 + Mask AP50–95 选择 Best，平分取较晚 Epoch，Last 固定 E200。保留逐类 AP、排除 Tip curl 的六类宏均值、按实例数加权的非标准类别 AP、固定阈值 TP/FP/FN 与尺度召回。

borescope7 独立系统盘目录用于执行，逐臂流式归档至 `E:\autodlwenjian\exp18\pcss-phase3-pair-ablation-20261208`。历史实验保持冻结。非有限、OOM、AMP Skip、输入或配对身份差异进入 HOLD，保留已提交状态及故障证据。TEST、第二种子、YOLO26 迁移与新增方法不在本轮授权内。

[机器配置](../../configs/pcss_phase3/phase3_seed42.json) · [已验收 Phase 2 协议](../pcss_phase2/PHASE2_PROTOCOL.md)
