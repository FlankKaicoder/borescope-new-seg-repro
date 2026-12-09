# Phase 5 Seed42 YOLO26n-seg 迁移协议

基线 726240577fbf8f23d52b3d1d73b08b5562a0c0ec。按已批准顺序运行 J0、J1、PCSS，默认固定 8×SupCon、24×同源 AN PCSS。固定 Seed42 冻结回放、七类、640、Batch32/尾 28、AdamW、FP16 AMP、Clip10 和 H200 每臂 4200 次有效更新。原生 Segment26、Proto26 多尺度融合、sem_masks、双路 TAL、detach、每完成 Epoch 更新一次的 E2E 权重均保留。PCSS 读出实测 Proto26.cv2，N 路使用 A 当前 BN 统计，在 cv2 后截止。SupCon 采用实测 Neck P3。

官方 COCO 分割权重来自 Ultralytics assets v8.4.0，SHA256 361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f。学习率沿用已验收 H200，同步记录两路原生损失、o2m/o2o、语义损失与逐步资源。原生 AMP 为初始配置，若实测定位到局部数值故障，由明确的新固定精度权限同应用于受影响对照。

真实 E1 验证连续至 E5，用冻结 TRAIN U13/U21/U355/U2060 比较梯度范数及余弦。每次实际更新及恢复均核验完整状态；若有证据只允许一次按原计划减半，统一受影响臂。前期小样本 VAL 不用于早停。正式 E000 重新起步。

主指标同一 MASTER Best 的 one-to-many Standard Mask AP50–95，Best Fitness 为 Standard Box+Mask AP50–95，平分取后。每五轮保留两角色、Standard/Fixed 共四个正式 VAL；E175–200 六点、各自 Best/Last、同一权重的 one-to-one 端点随报告提交。相关 Seed42 YOLO11 C2 基准为 37.95% Box、33.42% Mask。本阶段优先完成精度；ONNX 基础导出与设备兼容性独立完成，板端缺席不阻塞。

正式矩阵结束后根据 VAL Best、后期轨迹与实测瓶颈，最多另启一次单因素 H200，优先 PCSS 24→12，若明确 SupCon 为瓶颈可 8→4。若基线满意或证据不足结束矩阵。TEST 不进入阶段，论文仓库冻结。每臂独立流式验真归档，禁止清理历史资产。
