# PCSS v0.4 50 Epoch Pilot 执行协议

2026-11-30，北京时间。科研基线为 Git `8b2380f55c072849f3d70b874c0b40942462947f`。用户授权 Pilot-A → Pilot-AN 串行运行，各 50 Epoch。Pilot-A 必须完成并验收，Pilot-AN 才可独立从 Fresh COCO 启动。

| 项目 | 本轮锁定值 |
|---|---|
| 数据 | 冻结原生 TRAIN 前 50 个 H200 Epoch，Seed42，668 张／轮，20×32 加 28 张原生尾批 |
| 模型与主任务 | 原生 YOLO11n-seg + 8 × J1 SupCon，图像 640，初值来自已固定 COCO 文件 |
| 更新 | 1,050 次／臂；H200 200 Epoch 学习率计划前缀；AdamW，AMP FP16，Clip10 |
| PCSS | λ=24，1.3 倍 ROI，16×16 ROIAlign，六类冻结权重，CE + 当前类别 Dice；Ignore 屏蔽两项，Tip curl 仅参与主任务 |
| Pilot-A | `F_A` |
| Pilot-AN | `F_A − stop_gradient(F_N)`，N 复用同批 A 的 FP32 有偏 BN 统计量，N 前后缓冲逐位一致 |
| VAL | E5 至 E50 每五轮四次 MASTER/EMA × Standard/Fixed，同一原生锁定 FP32 评价器，154 张／296 GT |
| 上限 | 2,100 次逻辑更新、80 个计划 VAL pass，TEST 为 0，完成后等待审计与用户决策 |

A/N 的原始数据、变换、共同配对及 N 回放按冻结记录逐批核对。Pilot-AN 的每步输入指纹在其更新前与已验收 Pilot-A 对账。两臂有同一 Decoder 参数结构、种子和初值 SHA；独立构建原生模型、投影、优化器、scaler 和 EMA。空配对批的 Decoder 梯度为 None，只推进 J1 与全局 EMA。

每次更新记录 PCSS CE、Dice、总损失、逐类选择与有效 ROI、有效 N、全局与分域裁剪前后梯度、学习率、AMP Skip、PyTorch 峰值显存和耗时。每轮保存完整 MASTER / EMA / AdamW / scheduler / scaler / RNG 检查点，写盘后核对 SHA、逻辑步和角色状态。每个正式 VAL job 各有与检查点和评价器绑定的原生指标 JSON，保留总体及七类 Box/Mask AP50、AP50–95、P/R、固定阈值计数和 Tip curl。Best 独立按各角色 Standard Box+Mask AP50–95 决定，同分优先晚轮；E50 检查点为 Last。

OOM、非有限、AMP Skip、TRAIN 身份、VAL 身份或检查点不一致时写 HOLD 并停止序列。保护冻结资产和此前实验，运行与评价缓存进入独立 Pilot 目录。服务器保留完整二进制和日志，交接绑定 SHA-256。
