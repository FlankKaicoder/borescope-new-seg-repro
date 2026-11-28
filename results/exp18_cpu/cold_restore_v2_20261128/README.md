# EXP18 A1-Shuffled 跨进程恢复与 V2 双槽 CPU 验收

**`V2_COLD_RESTORE_CPU_PASS_GPU_PENDING`**。工程代码为 `7f407cbf21a98d2f6040e9549cbaced6d94ffe1d`，承接上一轮三臂短程恢复证据 `804c4fb`。本轮在服务器 Linux 独立目录使用合成 Torch CPU 状态和真实 V2 持久化机制验证跨进程行为。独立的原生探针仍需 GPU 许可。正式 λ=null，真实模型构造、真实张量加载、CUDA、真实前向/反向/更新、正式训练、VAL、TEST 均为 0。

## 封存输入

服务器只读按字节核对 **2064、2071、2079** 三份 TRAIN 包与封存 manifest，各包 SHA 绑定到 R5 A 原始归档成员、A 原生数据记录、N 回放及 EXP18 匹配摘要。在既有服务器 checkout 运行 stdlib-only 哈希核验，Torch 和 Ultralytics 均未导入。三步的 A/N 图像数量为 32/9、32/0、28/6，共同配对数为 12、0、6。 [逐包校验回执](TRAIN_BYTES.json)。

## Linux 三进程对照

| 进程 | 实际中断或结果 | CPU 验收 |
|---|---|---|
| P1 | `UPDATE_EXECUTED(3)` 后、G3 建代前，子进程被 SIGKILL | Journal 中最后执行步为 3，持久化锚点仍是 G2，保留 G0/G1/G2 |
| P2 | 全新进程取得 V2 flock，恢复 G2、重做步 3，`CHECKPOINT_COMMIT(3)` 后、旧槽退役前再次 SIGKILL | G2 所有恢复状态域一致，重做前后步 3 状态与更新证据指纹逐项一致，G1/G2/G3 均已提交 |
| P3 | 全新进程冷恢复 G3，完成 V2 退役事务 | G3 状态完整一致，最终保留 G0 与 G2/G3，两槽完整，唯一退役负载为 G1。G1 的代际目录、Checkpoint 回执与 Journal 仍可核对 |

合成状态身份包括 MASTER、EMA、BN、AdamW moments 和更新计数、Scheduler、Scaler、CPU RNG、后端、模型模式与包游标。两次重启用不同的合成种子初始化，再从盘恢复。实测 3 个逻辑有效步、4 个物理合成更新、2 次完整磁盘冷恢复。空配对的状态头、EMA 和 AdamW slot 验证通过。日志显示 4 次独占 Checkpoint 发布及完整张量回读。 [进程与状态回执](CPU_LINUX_FINAL/positive/RESULT.json) · [末步证据](CPU_LINUX_FINAL/positive/journal.jsonl)。

## HOLD 与预算

- 孤儿代（负载已写、Journal 缺少 `CHECKPOINT_COMMIT`）及挂起退役（已有 `RETIRE_BEGIN`、缺少 `RETIRE_COMMIT`）均在进入 setup 前 HOLD，既有文件及调用账本 SHA 不变。破损 Journal 尾行同样在进入 setup 前拒绝。无许可主管与 worker 入口、错误阶段的工程 Checkpoint 及正式训练入口均被拒绝。 [孤儿代 HOLD](CPU_LINUX_FINAL/orphan/HOLD.json) · [挂起退役 HOLD](CPU_LINUX_FINAL/pending_retire/HOLD.json)。
- 预注册账本逐进程验收。未来 GPU 上限为 4 次 A 前向、3 次 N 前缀、各 4 次联合反向/AdamW/EMA、4 次发布和完整回读、2 次已提交状态加载，组件求导与正式训练/VAL/TEST 为 0。CPU 日志中的 CUDA、原生模型、COCO 和 TRAIN 包加载槽位只是调用预约演练。真实运行计数另列为 0。 [逐次预约](CPU_LINUX_FINAL/positive/attempts.jsonl) · [CPU 守卫回执](CPU_LINUX_FINAL/positive/P3_CPU_GUARD.json)。
- 原生入口按工程许可绑定短程审计、代码与 TRAIN SHA，核对 XFS 项目和驱动，沿用独立模型/运行根。GPU 现场门槛为每进程起始空闲 9 GiB、reserved 上限 8 GiB、最低实际与 allocator 余量各 1 GiB。Checkpoint 单件上限 64 MiB，工程目录上限 1 GiB，V2 正式保存周期和正式容量 Gate 沿用冻结配置。显存及真实状态逐位恢复等待 GPU 验证。 [批准的设计](../../../docs/exp18/EXP18_COLD_RESTORE_V2_PROTOCOL_DRAFT.md)。

最终 Linux 选择性回归 33 项，本地 Torch CPU-only V2 回归 5 项。前两次 Linux 验收在合成测试的调用参数和临时目录初始化中遇到故障，已修复，原日志与失败现场保留。 [Linux 最终日志](CPU_LINUX_FINAL.log) · [本地 V2 回归](CPU_V2_REGRESSION.log) · [首次日志](CPU_LINUX.log) · [第二次日志](CPU_LINUX_R2.log)。
