# EXP18 H200 正式训练运行交接

## 2026-11-29 三臂训练完成

2026-11-29 14:24:00（Asia/Shanghai），串行监督器退出码 0。三臂均验收 200 Epoch，共 12,600 次逻辑有效更新、480 个 VAL pass、9 份永久 Checkpoint。三臂 AMP Skip 均为 0，TEST 访问为 0。Best/Last 文件及引用 SHA、BN、E0 独立初始化和完整 Journal 已核验。

E200 MASTER Standard 结果与对应实验臂的 20 秒 NVML 设备显存采样如下。显存采样覆盖两个 A1 的整臂运行，J1 的采样约从 E20 开始。

| 实验臂 | Box mAP50–95 | Mask mAP50–95 | Box Recall | Mask Recall | 设备显存最高采样值 |
|---|---:|---:|---:|---:|---:|
| J1 | 35.09% | 28.94% | 54.35% | 50.57% | 7,114 MiB |
| A1-True | 33.06% | 29.28% | 51.52% | 50.49% | 9,670 MiB |
| A1-Shuffled | 34.55% | 29.22% | 54.87% | 50.91% | 9,674 MiB |

两个 A1 的状态头初值与 λ 相同。三臂在 4,200 步的 A 输入、增强、匹配账本和学习率对账一致，两个 A1 的 N 输入也在 4,200 步逐步一致。所有 VAL 仅留存指标汇总。三臂滚动 Checkpoint 已按 V2 退役，E0/E100/E200 和 Best/Last 保留。HOLD 历史及 E5/E10 原结果仍保存在恢复控制目录，项目盘最终有效可用 27.77 GiB。

[J1](../../results/exp18_gpu/formal_h200_seed42_20261128/j1_HANDOFF.md) · [A1-True](../../results/exp18_gpu/formal_h200_seed42_20261128/a1_true_HANDOFF.md) · [A1-Shuffled](../../results/exp18_gpu/formal_h200_seed42_20261128/a1_shuffled_HANDOFF.md) · [总验收回执](../../results/exp18_gpu/formal_h200_seed42_20261128/FORMAL_COMPLETE_VERIFIED.json)

## 2026-11-29 VAL worker 修复与 E10 续训

J1 在第 240 步暂停。E5/E10 的八个正式 VAL 已提交，16 个 VAL 数据加载 worker 留在训练进程下。修复版 41e09fe 在评价结束或异常时调用原生 loader.close()，保留原有两个 worker 和评价配置。服务器 37 项 CPU 回归通过，连续八次合成评价和一次模拟异常的 18 个 worker 均正常退出。

00:12:48 在同一执行 ID 下重新启动监督器 50189，J1 进程 50206 从 E10 第 210 步冷恢复。第 211–240 步的 30 个回放 SHA 全部等于原 Journal。原 Journal 前缀及 E5/E10 的八份 VAL 汇总逐字节保留。续训后的首个 VAL 是已计划的 E15，四个 pass 均完成，结束后观察到的残留 VAL worker 为 0。00:19:18 复核 J1 已进入 E16，完成第 324 次更新，E15 第 315 步 Checkpoint 已提交。三臂继续由服务器串行监督器执行，TEST 为 0。

原 HOLD 文件以原字节保留为正式运行目录下的 HOLD_607bd65f6342.json。恢复控制目录为 /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42_control/val_worker_resume_20261129，其 hold_snapshot 保留原 Journal、E5/E10 Checkpoint 和汇总、E11/E12 缓存及控制记录，共 74 份文件。原始 J1 存储身份继续用于既有记录，从 E15 开始的评价使用修复版评价器 SHA。[恢复与 E15 回执](../../results/exp18_gpu/formal_h200_seed42_20261128/VAL_WORKER_RECOVERY_E15.json)

启动于 2026-11-28 23:45:04（Asia/Shanghai）。经用户批准，在服务器 RTX 3080 Ti 上按 J1 → A1-True → A1-Shuffled 串行执行，三臂各 200 Epoch、4200 有效更新。每 5 Epoch 计划四个 VAL pass，各保留一份指标汇总。两条 A1 共用 λ=10.198122024536133，TEST 封存。

| 项目 | 运行身份 |
|---|---|
| 部署提交 | d9db5c7615b894000776d27e0f6690e7033ac3a7 |
| 执行 ID | fb8e98a4df34480b911d5c3eedb1fdb7 |
| 授权 SHA-256 | 1177e57cb7952ed8b29deed02e1663a0f1fc8be151366d00635d1a91571f857e |
| 服务器工作树 | /root/autodl-tmp/borescope-exp18-formal-d9db5c7 |
| 运行目录 | /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42 |
| 启动回执与监督日志 | /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42_control |
| 启动时有效空闲 | 41,112,723,456 B（38.29 GiB） |

## 运行状态

已启动后台串行监督器。正式三臂各自从冻结 COCO 状态初始化。查看完成状态以运行目录 FORMAL_COMPLETE.json 和监督目录 PROCESS_EXIT.json 为准，HOLD.json 指向失败现场。

23:51:31 左右完成 J1 E5 的全部四个 VAL pass，用时约 6 分 26 秒。J1 前 105 次有效更新已提交，重启前后对应记录的 105 个逐步重放哈希全部一致。四份汇总各覆盖 154 张图和 296 个实例，独立复核与 Journal 绑定的文件 SHA，每份约 9.1 KiB。四个 pass 的 Box/Mask mAP50–95 均为 0，保留为 E5 早期观测。E5 Best 记录已提交，后台监督器继续执行 H200。TEST 为 0。[启动与 E5 回执](../../results/exp18_gpu/formal_h200_seed42_20261128/LAUNCH_AND_E5.json)

## 前两次启动记录

- a05b160 投递并校验通过。命令行执行和包导入创建了两份授权类型，导致模型构造前退出。实际更新和 VAL 均为 0。f50b1ff 修正入口，原目录保留为 formal_h200_seed42_preupdate_a05b160。
- f50b1ff 完成 J1 E0/E5 Checkpoint 和 105 次有效更新。首个 VAL 在数据加载阶段因原生扫描器所需的内存版本字段缺失停止，评价前向和提交均为 0。d9db5c7 修正标签扫描，服务器 35 项定向 CPU 测试通过。原目录保留为 formal_h200_seed42_e5_loader_f50b1ff。两次尝试的日志和相应控制目录一并保留。
- 新运行从冻结 COCO 初值重新启动。正式 H200 配置文件与 a05b160 逐字节一致。
