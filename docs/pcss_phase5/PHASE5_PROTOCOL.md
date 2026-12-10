# Phase 5 Seed42 YOLO26n-seg 迁移协议

基线 726240577fbf8f23d52b3d1d73b08b5562a0c0ec。按已批准顺序运行 J0、J1、PCSS，默认固定 8×SupCon、24×同源 AN PCSS。固定 Seed42 冻结回放、七类、640、Batch32/尾 28、AdamW、FP16 AMP、Clip10 和 H200 每臂 4200 次有效更新。原生 Segment26、Proto26 多尺度融合、sem_masks、双路 TAL、detach、每完成 Epoch 更新一次的 E2E 权重均保留。PCSS 读出实测 Proto26.cv2，N 路使用 A 当前 BN 统计，在 cv2 后截止。SupCon 采用实测 Neck P3。

固定 Ultralytics 8.4.117。Segment26 读取第 16、19、22 层的 P3/P4/P5，通道分别为 64、128、256，stride 为 8、16、32。SupCon 从第 16 层的 `64×80×80` 特征做 Polygon 加权池化。Proto26 将 P4/P5 对齐至 P3 后求和，经融合和上采样形成 `64×160×160` 的 cv2 特征，再生成 32 个原型。PCSS 只对对齐的 cv2 使用有符号 A−N 差异和既有 CE+Dice。原生语义辅助头读取上采样前的多尺度和，仅训练 A 路时执行。

原生 one-to-many 使用 TAL top-k 10，one-to-one 使用 top-k 7 与第二阶段 top-k 1。One-to-one 接收 detach 后的共享特征与原型输出，保有自身头部的训练梯度。one-to-many 的权重按原生调度从 0.8 衰减至 0.1，one-to-one 取其补数。前期和后期诊断按实际 Epoch 权重比较共享域梯度，避免把双头标量损失与共享主任务梯度等同。

官方 COCO 分割权重来自 Ultralytics assets v8.4.0，SHA256 361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f。学习率沿用已验收 H200，同步记录两路原生损失、o2m/o2o、语义损失与逐步资源。原生 AMP 为初始配置，若实测定位到局部数值故障，由明确的新固定精度权限同应用于受影响对照。

首次正式 J0 在 U2756 的训练前向中止。由完整 E130 恢复后，隔离环境逐位复现 U2731–U2755，定位到 `model.23.proto.semseg.0.conv` 的两个 FP16 负无穷。随后的语义分支使两路语义损失均变为 NaN。Box、分类、L1、实例分割和 Proto26.cv2/cv3 在该批保持有限。修复配置仅在 A 路训练时将首个原生语义 Conv→BN→SiLU 放在 FP32，输出转回 AMP dtype。按同一封存批次验证后，在新运行目录重新完成三臂 E1/E5 验证和正式 E000；原运行作为失败证据留存。

采用首个语义块 FP32 的第二次 J0 在 U1986 暴露了独立的 Proto26.cv2 卷积溢出。相同状态、相同批次和既有 Phase 2 cv2 包装器验证通过后，正式三臂从 E000 统一采用两个局部 FP32 块。cv2 仍在原 SiLU 输出边界恢复 FP16，N 路沿用 A 当前批 BN 统计。保留同一网络、原生损失及数据预算。[两次故障的取证、修复与封存](PHASE5_NUMERICAL_REPAIR.md)

真实 E1 验证连续至 E5，用冻结 TRAIN U13/U21/U355/U2060 比较梯度范数及余弦。每次实际更新及恢复均核验完整状态；若有证据只允许一次按原计划减半，统一受影响臂。前期小样本 VAL 不用于早停。正式 E000 重新起步。

主指标同一 MASTER Best 的 one-to-many Standard Mask AP50–95，Best Fitness 为 Standard Box+Mask AP50–95，平分取后。每五轮保留两角色、Standard/Fixed 共四个正式 VAL；E175–200 六点、各自 Best/Last、同一权重的 one-to-one 端点随报告提交。相关 Seed42 YOLO11 C2 基准为 37.95% Box、33.42% Mask。本阶段优先完成精度；ONNX 基础导出与设备兼容性独立完成，板端缺席不阻塞。

正式矩阵结束后根据 VAL Best、后期轨迹与实测瓶颈，最多另启一次单因素 H200，优先 PCSS 24→12，若明确 SupCon 为瓶颈可 8→4。若基线满意或证据不足结束矩阵。TEST 不进入阶段，论文仓库冻结。每臂独立流式验真归档，禁止清理历史资产。

核心三臂验收后，补充臂冻结为 PCSS λ12。λ24 的 MASTER Best 相较 YOLO11 C2 的 Mask 提高 1.52 pp、Box 低 1.43 pp，相较同架构 J1 的后期 Mask 均值低 0.41 pp。Proto26.cv2 在 E175、E200 的真实 TRAIN 诊断中具有较高的辅助梯度比，同时余弦均为正。这为检验更低固定权重提供依据。补充臂只改变 PCSS 权重，并独立验真初始化、Smoke 和完整训练账本。[冻结决策与输入哈希](../../configs/pcss_phase5/optional_pcss12_seed42.json)

每个 YOLO26 候选先按联合 Fitness 确定其 MASTER Best。对照表保留各候选同一检查点的完整指标。分割优先的推荐按照该检查点的 Mask AP50–95 排序，同分比较 Box AP50–95。论文同时报告联合 Fitness、E200、后期均值、去除 Tip curl 的敏感性和 one-to-one 端点，保留 YOLO11 C2 的检测参考。最终方法选择与 TEST 使用由独立审计决定。
