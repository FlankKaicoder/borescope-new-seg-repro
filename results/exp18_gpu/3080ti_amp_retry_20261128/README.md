# EXP18 RTX 3080 Ti AMP Smoke 重试通过

2026-11-28 北京时间 18:58:06 至 18:59:02，耗时 55.6 秒。`AMP_FEASIBILITY_PASS`，17/17 个固定用例通过。服务器实际 checkout 为 `/root/autodl-tmp/borescope-exp18-3080ti-amp-r2`，固定 `14ffdaa08824ac55a65988505c2bb0a02493ca6f`。部署后验证了临时目录保留以及原写入、删除和留出集访问保护。启动前七份封存 TRAIN 包逐字节复核通过。[部署预检](CHECKOUT_RECEIPT.json) · [退出回执](PROCESS_EXIT.json) · [实际日志](amp_smoke.log)。

## 显存

单卡 RTX 3080 Ti，12 GiB，初始空闲 11.63 GiB。表中均为 GiB，按实验臂列出已完成用例中的极值。

| 实验臂 | 用例 | 最高 Torch allocated | 最高 Torch reserved | 设备采样最低空闲 | 初始空闲减 reserved 的最低余量 |
|---|---:|---:|---:|---:|---:|
| J1 | 3 | 4.86 | 5.26 | 5.99 | 6.37 |
| A1-True | 7 | 7.23 | 7.55 | 3.71 | 4.08 |
| A1-Shuffled | 7 | 7.23 | 7.55 | 3.71 | 4.08 |

两臂的 allocated 峰值均出现在 step 355（16 个 N 图像槽）。reserved 峰值和设备采样最低空闲均出现在 step 2129（25 个匹配）。两个余量判据的最小值均超过 1 GiB。设备每例采样 3–47 次，极短峰值可能落在采样间隔内。结论适用于七个固定 TRAIN 批次的 AMP 联合计算图。[逐例结果](smoke.json) · [独立显存复核](RETRY_AUDIT.json)。

## 梯度、BN 与配对

- **梯度。** 17 例损失及经 AMP unscale 的梯度通过有限性检查。10 个活跃辅助用例的 N 输出梯度范数均大于零，范围为 `0.0030951`–`0.0073222`。空匹配用例 step 2071、984 在两条 A1 臂均无状态头梯度，J1 整臂无状态头。各例联合反向前后参数哈希一致，AdamW 状态为空。本轮记录 N 输出范数与参数梯度判据，主模型和状态头的分域范数及各损失分量梯度未计量。
- **BN。** 17 例中每层 BN 的 `num_batches_tracked` 恰好增加 1，反向前后 BN 缓冲区相同。两条 A1 臂逐步的 BN 缓冲摘要完全一致。真实梯度由一次联合反向验证，Connected BN 的统计路径未单独做组件 Autograd。
- **True/Shuffled。** 两臂状态头初值一致，三臂原生模型和 J1 投影通过初始化身份检查。七组的匹配摘要、YOLO/SupCon 损失摘要、池化后 A/N 特征摘要及 BN 缓冲摘要均逐字节相同。五组有匹配时，辅助状态损失均随 N 索引置换产生差异，绝对差 `2.44e-6`–`1.51e-4`。两组空匹配的状态损失均为 0。初始状态下的差异用于验证配对路径，实验效果仍需后续正式比较。[初值、配对及梯度数据](RETRY_AUDIT.json)。

## 调用账本

| 调用 | amp01 HOLD | amp02 PASS | 累计 |
|---|---:|---:|---:|
| 完成用例 | 0 | 17 | 17 |
| CUDA 初始化 | 1 | 1 | 2 |
| 模型构造、COCO 加载、stride 前向 | 各 1 | 各 3 | 各 4 |
| 封存 TRAIN 包反序列化 | 7 | 7 | 14 |
| A 全网 / N 前缀 / 联合反向 | 0 / 0 / 0 | 17 / 10 / 17 | 17 / 10 / 17 |
| Component Autograd、Optimizer Update、VAL、TEST | 各 0 | 各 0 | 各 0 |

首次 HOLD 的审计、调用日志和失败结果 SHA-256 前后一致。重试输出为 `/root/autodl-tmp/exp18_gpu_engineering_v2/amp02`，独立终验为同级 `amp02_control/RETRY_AUDIT.json`。重试调用符合冻结预算，结束后 GPU 计算进程数为 0。[重试调用账本](attempts.jsonl) · [首次 HOLD](../3080ti_amp_smoke_20261128/README.md) · [证据 SHA-256](SHA256.csv)。

本阶段止于 AMP Smoke。4,200 批回放和既有 CPU 测试未重跑。λ 标定、正式训练、VAL、TEST 均为 0，正式 λ 为 null。FP32、真实更新/恢复和正式训练容量仍是独立验收项。
