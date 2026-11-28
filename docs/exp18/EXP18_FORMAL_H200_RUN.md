# EXP18 H200 正式训练运行交接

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
