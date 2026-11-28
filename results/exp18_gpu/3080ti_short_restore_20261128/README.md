# EXP18 三臂 AMP 短程更新与 Checkpoint 恢复

**判定：PASS，等待独立审查。** 工程状态为 `AMP_SHORT_RESTORE_PASS_PENDING_REVIEW`。J1、A1-True、A1-Shuffled 均完成短程更新、EMA 和单步重放。恢复点与回读后的完整状态一致，末步连续与恢复分支的完整状态哈希和逐步指标一致。单卡 RTX 3080 Ti 的最低设备空闲和 allocator 余量均高于 1 GiB。运行未触发 OOM、非有限值或 AMP 跳过更新。

运行代码为 `6d7addcd2c03d29f876198d4414ffec3b7809e37`。服务器 checkout 为 `/root/autodl-tmp/borescope-exp18-3080ti-short-restore`，运行目录为 `/root/autodl-tmp/exp18_gpu_engineering_v2/short_restore01`，控制回执位于同级 `short_restore01_control`。2026-11-28 21:33:29 至 21:34:41（UTC+8），进程用时 71.93 秒。候选 λ=10.198122024536133 仅用于两条临时 A1 路径。正式 λ=null，FP32 判定维持 `FP32_NUMERICAL_HOLD`，正式训练仍待授权。

## 输入与预算

逐字节复核三个 TRAIN 包、manifest、冻结匹配账本和 COCO 初始化权重。三份包的 A 字节出自 R5 历史缓存，N 和匹配取自同批次的 EXP18 封存。三臂共用 Seed42，临时优化器采用 H200 前三个逻辑更新的学习率，表中源步号标识输入。第一次更新前的 YOLO 和 SupCon 损失三臂一致，两条 A1 的状态头初值一致。

| 逻辑步 | 封存源步 | A 图像 | N 图像 | 共同配对 S | 包 SHA-256 |
|---:|---:|---:|---:|---:|---|
| 1 | 2064 | 32 | 9 | 12 | `073f42f56c179d869b95668c6f23fc391fcb4babc8573d0f7040d7337cc83a3b` |
| 2 | 2071 | 32 | 0 | 0 | `841a3bfafefb1f3492439611004b156913738d7566c89d51b81159034dee7353` |
| 3 | 2079 | 28 | 6 | 6 | `97acc5a38bcfaa3fe2c336c12f55d42e7c20bfc8aaf0e227a6ab45bfed067c85` |

旧草案的步骤文字合计 15 次更新，调用预算表上限为 12 次。执行前选定已封存的 2064、2071、2079，覆盖活跃批、空配对批和尾批。每臂连续更新三步，在第 2 步取恢复点，在同一原生 Trainer 进程回读并重做第 3 步。每臂保存初始、连续第 1–3 步及重放第 3 步，共五份状态。三臂各自从已核对的 COCO 权重初始化，使用独立的 Optimizer、EMA、Scaler 和 Scheduler。

| 调用 | 预算 | 实际 |
|---|---:|---:|
| A 全网前向 | 12 | 12 |
| N Connected BN 前缀前向 | 6 | 6 |
| 组件求导 | 0 | 0 |
| 联合反向、AdamW 更新、EMA 更新 | 各 12 | 各 12 |
| CUDA 初始化 | 1 | 1 |
| 原生模型构造、COCO 权重加载、构造期 stride 前向、EMA 克隆 | 各 3 | 各 3 |
| TRAIN 包加载 | 3 | 3 |
| 临时 Checkpoint 写入、全部张量回读核验 | 各 15 | 各 15 |
| 从磁盘读取并应用恢复点 | 3 | 3 |
| 正式训练、VAL、TEST | 各 0 | 各 0 |

[冻结配置](SHORT_PROFILE.json) · [调用账本](attempts.jsonl) · [进程退出回执](PROCESS_EXIT.json)。

## 恢复、梯度与 EMA

| 实验臂 | 第 2 步恢复 | 第 3 步重放 | 连续分支状态头更新 | 临时 Checkpoint |
|---|---|---|---:|---:|
| J1 | 完整状态一致 | 完整状态与指标一致 | 0（无状态头） | 5 |
| A1-True | 完整状态一致 | 完整状态与指标一致 | 2 | 5 |
| A1-Shuffled | 完整状态一致 | 完整状态与指标一致 | 2 | 5 |

完整状态哈希覆盖主模型、BN buffers、EMA 及更新计数、AdamW moments 与参数映射、Scheduler、GradScaler、CPU/CUDA RNG、后端设置、训练模式、数据和匹配游标、代码与协议绑定。每份 Checkpoint 发布回执前已完整 `weights_only=True` 回读。独立审计再次核对 15 份负载的文件 SHA 和位置，并复核恢复与重放的各项状态哈希。

全部联合反向的主梯度有限，裁剪后的联合范数符合 Clip10。12 次实际 AdamW 更新均由 step hook 核实，AMP scale 保持 1.0。A 的 BN buffers 每次按预期更新一次，N 使用各自 A 来源的 Connected BN 统计完成前缀，running buffers 保持不变。空配对批 2071 的两条 A1 状态头均无梯度，状态头权重、EMA 权重及 AdamW slot 的组合哈希保持一致，同批主任务继续更新。

[运行结果](short_result.json) · [独立核验](SHORT_RESTORE_VERIFICATION.json) · [J1 重放](j1/comparison.json) · [True 重放](a1_true/comparison.json) · [Shuffled 重放](a1_shuffled/comparison.json)。

## 显存与磁盘

| 实验臂 | 峰值 allocated（GiB） | 峰值 reserved（GiB） | 最低设备采样空闲（GiB） | 最低 allocator 余量（GiB） |
|---|---:|---:|---:|---:|
| J1 | 4.562 | 4.752 | 6.506 | 6.881 |
| A1-True | 6.688 | 7.074 | 4.182 | 4.559 |
| A1-Shuffled | 6.688 | 7.074 | 4.182 | 4.559 |

执行前可用显存 11.633 GiB，项目盘可用 42.880 GiB。最大单份序列化状态为 46,662,323 B（44.501 MiB）。15 份 Checkpoint 共 630,351,282 B，完整运行目录共 630,547,602 B（601.337 MiB），低于 8 GiB 工程上限。Checkpoint 文件留在隔离服务器目录，仓库保留 SHA、大小和对应回执。正式训练容量 Gate 待独立审查。[预检](PREFLIGHT_RECEIPT.json) · [显存原始记录](memory.jsonl)。

## 验证范围

本次真实 GPU 验证覆盖同进程、回读第 2 步并重做一个固定批次。跨进程冷启动、V2 滚动槽和 Journal 的真实 GPU 故障恢复、正式训练数据流及长期数值行为仍待验证。临时 Checkpoint 的产物类型为 `native_short_probe`，仅用于本次工程探针。正式训练、VAL、TEST、本轮 λ 标定和 FP32 GPU 对照调用均为 0。

## CPU 回归

Windows 使用本地 Torch 2.8.0+cpu，在禁止 CUDA 初始化的条件下运行 39 项合成及相关回归，38 项通过，1 项因 Linux flock 平台限制跳过，用时 669.379 秒。服务器先前使用现有 CUDA 版 Torch 做 CPU 回归，CUDA 始终未初始化，新增两项与 Linux flock 用例均通过，7 项 V2 用例因要求 CPU-only build 被环境门槛阻止，随后改用本地 CPU-only 版本执行。两次日志均留存。[CPU-only 回归](CPU_ONLY_REGRESSION.log) · [首次服务器 CPU 日志](CPU_REGRESSION.log)。
