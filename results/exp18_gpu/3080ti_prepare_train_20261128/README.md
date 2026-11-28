# EXP18 固定 TRAIN 批次封存

2026-11-28 18:33:43 至 18:34:48，北京时间。`prepare-train` 返回 0，生成 `PREPARED_TRAIN_PASS`。独立字节复核通过，七份成品合计 600,324,139 B（约 572.51 MiB）。执行代码固定为 `a28201be141bc2f19c1011c84f96e6908454904c`。

| 步 | Epoch | 批内位置 | A 图像 | N 图像 | 共同匹配 S | A 输入来源 |
|---:|---:|---:|---:|---:|---:|---|
| 355 | 17 | 19 | 32 | 16 | 18 | 定向重建 |
| 932 | 45 | 8 | 32 | 13 | 15 | 定向重建 |
| 984 | 47 | 18 | 32 | 0 | 0 | 定向重建 |
| 2064 | 99 | 6 | 32 | 9 | 12 | R5 归档 `batch_005.pt` |
| 2071 | 99 | 13 | 32 | 0 | 0 | R5 归档 `batch_012.pt` |
| 2079 | 99 | 21 | 28 | 6 | 6 | R5 归档 `batch_020.pt` |
| 2129 | 102 | 8 | 32 | 14 | 25 | 定向重建 |

Epoch 和批次位置从 1 开始。[批次 SHA-256 清单](TRAIN_PACKET_SHA256.csv)分列 R5 原始成员和 EXP18 成品的字节数、SHA-256、冻结 Epoch Seed、原账本记录、原生数据、增强轨迹、匹配和 N 回放摘要。

### 恢复和重建

- **三份历史 R5 A 输入。** 先验证 `E:/autodlwenjian/exp17/r5/cache-01.tar.gz` 的整包 SHA-256。仅提取指定成员，传输前后及执行完成后均核对原始成员字节。三份原件合计 129,500,927 B，各在 CPU 反序列化一次。对应的三份 EXP18 成品把原生 A 和该步准备的 N、匹配等资料新封装，成品 SHA 单独登记。[归档提取回执](R5_EXTRACTION_RECEIPT.json) · [服务器传输回执](TRANSFER_RECEIPT.json)。
- **四份定向重建 A 输入。** 固定 Seed42，以各步冻结的 Epoch Seed 初始化 CPU Generator。原生 loader 使用两名 fork worker，沿用 PyTorch 根据该 Generator 派生的工作进程种子和固定版本 Ultralytics 的 `seed_worker`，并沿用冻结增强配置。每个目标 Epoch 消费 21 批以保持既定采样顺序，四轮共消费 84 批，各轮只输出指定批次。数据集初始化沿用冻结的 668 张 TRAIN 源和独立标签缓存。未重跑 4,200 批或既有 CPU 测试。[批准范围](prepare_train_approval.json) · [执行日志](prepare_train.log)。
- **七份 EXP18 成品。** 准备时核对原生 A 张量摘要、增强轨迹、匹配和 N 回放记录。截至前 2,100 步的六个用例另通过 J1/R5 历史对照。最后按 `train_packets.json` 逐项重读文件字节，核对大小、成品 SHA 和冻结原记录绑定。字节复核阶段未反序列化成品。[独立复核回执](VERIFICATION_RECEIPT.json) · [进程退出回执](PROCESS_EXIT.json)。

### 封存入口

- 服务端 manifest 为 `/root/autodl-tmp/exp18_gpu_engineering_v2/prep01/train_packets.json`，SHA-256 为 `e03252b36fc1beff41d9d573a78d9c699f7c60bf08697465893a0aa95a7a7190`。
- 服务端独立复核为 `/root/autodl-tmp/exp18_gpu_engineering_v2/prep01_control/VERIFICATION_RECEIPT.json`。七份 `.pt` 留在服务端，证据元数据在本地按原字节保存。[原始 manifest](train_packets.json) · [本地证据 SHA-256](SHA256.csv)。

阶段在 `prepare-train` 完成后停止，等待 ChatGPT 独立审查。CUDA 初始化、真实模型构造、真实权重或 Checkpoint 载入、GPU Smoke、训练、VAL、TEST 均为 0。正式 λ 为 null。
