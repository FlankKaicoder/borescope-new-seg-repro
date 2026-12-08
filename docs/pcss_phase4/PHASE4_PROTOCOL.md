# Phase 4 Seed142 跨随机种子验证协议

Phase 3 审计基线为 `0d49856f7dd30bbe40599dd2ee2ae7cf9ebf2917`。J0 Seed42 原生基线与 Phase 2 的 C0、C1、C2 保持冻结。C2 是进入本轮时选定的方法候选。C5 保持 HOLD，配对审计保全。

| 实验臂 | 训练目标 | 辅助权重 |
|---|---|---:|
| J0 | 原生 YOLO11n-seg | — |
| C0 | YOLO + Polygon SupCon | 8 |
| C1 | C0 + 单尺度 PCSS A-only | 24 |
| C2 | C0 + 单尺度 PCSS-AN | 24 |

四臂从各自 Fresh COCO E000 开始，统一 Seed142、200 Epoch、4,200 次有效更新。沿用冻结 TRAIN/VAL、Batch32/尾批28、imgsz640、AdamW、H200 学习率计划、AMP、Clip10、EMA 和 Proto.cv2 局部 FP32。C1/C2 使用原 16×16 ROIAlign、1.3× 外扩、CE+Dice 和冻结类别权重。C2 的 N 路使用 A 当步 BN 统计、不更新 BN 缓冲并停止梯度。Tip curl 继续排除在 PCSS 辅助选择之外，仍参与原生实例分割和七类评价。

## Seed142 身份

重新运行原生训练数据增强和顺序生成。匹配采用相同资产、约束和求解器，tie-break 种子与本轮一致。CPU 审计逐批封存增强张量、ReplayTrace、选择、共享 A/N 目标及曝光，不保留 H200 的整套大二进制副本。逐步重建的临时包必须匹配 Seed142 清单。与 Seed42 对照同位置的顺序和张量，以及同 Epoch 同源样本的几何与颜色增强。Seed142 只以本轮实际曝光验收。

原生初始化沿用 Fresh COCO 加随机新层的方式，独立检查 Seed142 的 native、Projection、Decoder 状态及 AdamW 参数归组。四臂 native 初值相同，C0/C1/C2 Projection 初值相同，C1/C2 Decoder 初值相同。J0 无 Projection、Decoder 或 N。C0 与 C1 的模型前向只输入 A。C1/C2 共享同一对选择、Polygon 目标和类别权重。

训练前先完成本轮 Seed142 全量回放、E000 初始化预验与四臂独立真实 TRAIN Smoke，每臂 21 次更新，Smoke 不做 VAL。正式顺序固定 J0 → C0 → C1 → C2，每臂重新从 Fresh COCO 初始化。身份不一致、OOM、非有限或 AMP Skip 保留现场并停止受影响训练。VAL 结果不参与配置或方法修改。

首次部署在 GPU 使用前因两份历史依赖的换行符触发逐字节身份核验。第二次部署只恢复这两份封存文件的原始字节，记录 Git 与封存 SHA256，重新执行相同核验。首次部署独立保留。

## 评价与存储

保存 E000 和每 5 Epoch 的完整 MASTER、EMA、AdamW、Scheduler、GradScaler、RNG、BN 与 backend。复用四口径正式 VAL，主指标为 E200 MASTER Standard Mask AP50–95，后期均值取 E175–E200 六个计划点。MASTER 和 EMA 分别以同一 Standard 检查点的 Box AP50–95 + Mask AP50–95 选 Best，平分取较晚 Epoch，Last 为 E200。

结果包括逐种子值、均值、样本标准差及每个种子内的 C0−J0、C2−C0、C2−C1、C2−J0 增益。六类敏感性排除 Tip curl，实例加权类别 AP 使用冻结 VAL GT 支持数，保留全部逐类指标、固定阈值 TP/FP/FN 和尺度召回。负收益纳入汇总。两个种子提供重复性读数，当前报告不作统计显著性推断。

borescope7 系统盘的独立运行目录保存正式结果。每臂闭合后流式归档至 `E:\autodlwenjian\exp18\pcss-phase4-seed142-20261208`，逐成员核验并追加总索引。运行仅轮转本次由冻结清单可重建的已消费临时 TRAIN 包。历史文件、冻结数据与论文仓库保持原位。授权范围为这四臂，TEST、第三种子与 YOLO26 不进入本轮。

[机器配置](../../configs/pcss_phase4/phase4_seed142.json) · [Seed42 审计结果](../pcss_phase3/PHASE3_RESULTS.md)
