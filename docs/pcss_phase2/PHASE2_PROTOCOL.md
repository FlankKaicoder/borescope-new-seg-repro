# PCSS Phase 2 五臂 Seed42 H200 协议

用户已传达 ChatGPT 对 Phase 1 提交 `58d503a725cf0b18876b0268f60091bfad704877` 的独立科研 Gate PASS，并授权本矩阵。Phase 1 关闭。旧 Pilot-AN HOLD 和 AN-FP32 E200 修复轨迹继续冻结。

| 臂 | 训练目标 | Proto.cv2 | Neck P3 |
| --- | --- | ---: | ---: |
| C0 | J1-FP32 | — | — |
| C1 | A-only-FP32 | 24 | — |
| C2 | AN-FP32 | 24 | — |
| C3 | MS-PCSS | 12 | 12 |
| C4 | Dynamic-PCSS | 当前批梯度限幅，最大 24 | — |

各臂独立 Fresh COCO，Seed42，从 E0 开始。所有 A 路及真实存在的 N 路从第一步采用同一个已验收的 Proto.cv2 Conv→BN→SiLU 局部 FP32 补丁，转回进入模块时的 dtype。其余保留 FP16 AMP、原生 AdamW、Clip10、EMA、SupCon 8、H200 调度和 batch32/尾批28。E200 目标每臂 4,200 次有效更新。

C3 使用冻结 16×16、1.3 倍 ROI 和同一目标，分别计算 stride 8 P3 与 stride 4 Proto.cv2 的有符号 A−N ROI 特征差。独立同结构 Decoder 权重 12+12，N 不增加前向次数，不保留图，BN 继续复用当前 A 统计。以两层各自的插值足迹记录共同 Valid 支持变化，同一目标及冻结匹配人口用于两层损失。

C4 从同一次 A/N 前向图，按当前 GradScaler scale 分别取得原始 YOLO 和 PCSS 对 Proto.cv2 参数的 VJP。使用反缩放 FP32 范数，计算停止梯度的 `min(24, norm(YOLO) / (norm(PCSS) + 1e-12))`。随后一次真实联合反向、Clip10 和 AdamW。空配对保持 Decoder grad=None、AdamW/EMA inactive。Smoke 核对 float16 中间反向和合并分支舍入误差，固定容差见实现与回执。

## 输入与保留

- TRAIN/VAL、训练回放、选择、类权重、原生 VAL 均复用历史锁。TEST 禁止。
- 实测单 RTX 3080 Ti 12 GiB。仓库外隔离运行目录建立于 AutoDL 系统盘；各臂从独立进程启动。只有当前臂临时可复现 TRAIN 包在自己的输出中按历史事务回执退役。计划边界和历史实验均持久保存。
- 正式前先在五臂各自隔离的 Fresh E0 完成一轮真实 TRAIN Smoke，覆盖空配对、活跃配对、活跃后空配对和尾批。Smoke 无 VAL。正式臂重新 Fresh COCO。
- E000 及每 5 Epoch 保存全状态，包括 MASTER、EMA、AdamW、Scheduler、GradScaler、RNG、BN 和 Backend。四种 VAL 为 MASTER/EMA × Standard/Fixed，E200 MASTER Standard Mask AP50–95 为主指标。Best 沿用 Standard Box AP50–95 + Mask AP50–95；Last 为 E200。
- 非有限、OOM、AMP Skip、身份不一致按协议 HOLD，保留已提交产物、失败日志、当前批包和失败位置。共用输入或身份失败会影响后续臂。
- 所有机读证据和脱敏图表提交 GitHub，完整二进制和逐步过程归档至 `E:\autodlwenjian\exp18\pcss-phase2-five-arm-20261207`。不启动第二个种子、Shuffled、组合臂或 YOLO26 迁移。

[冻结机器配置](../../configs/pcss_phase2/phase2_seed42.json)
