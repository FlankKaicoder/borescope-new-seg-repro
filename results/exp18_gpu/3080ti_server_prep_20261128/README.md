# EXP18 3080 Ti 服务器准备交接

2026-11-28，北京时间。G0-R 基础设施验收通过，项目状态为 `EXP18_3080TI_ENGINEERING_REVIEW_READY_GPU_PENDING`。

| 检查 | 实测结果 |
|---|---|
| GPU 管理面 | 一张 RTX 3080 Ti，12,288 MiB 总量，11,912 MiB 空闲，无计算进程，驱动 `595.71.05` |
| 静态环境 | Python `3.12.3`、Torch `2.8.0+cu128`、Ultralytics `8.4.117`。七份冻结框架源码 SHA-256 一致 |
| 独立 checkout | `/root/autodl-tmp/borescope-exp18-3080ti-gate`，分支 `codex/exp18-3080ti-gate`，固定提交 `a28201be141bc2f19c1011c84f96e6908454904c`，工作区干净 |
| 封存配置 | 七个固定用例与草案一致，分别通过 H100 和 H200 V2 配置身份校验 |
| 实际输出根 | `/root/autodl-tmp/exp18_gpu_engineering_v2` 已建立，验收时为空。继承 XFS 项目 `3857`，设备 `8:16` |
| 有效可用容量 | 48,395,202,560 B（45.07 GiB）和 361,233,159 inode，超过 32 GiB 及本次工程输出预估的 4,096 inode |
| Linux 探针 | 文件和目录 `fsync`、原子重命名、占用锁拒绝第二进程、终止合成子进程后重新取锁。重命名前和发布后未提交两种故障均保住已提交双槽 |

checkout 使用经 SHA-256 校验的 4,821,257 B Git bundle，仅在服务端新仓库落盘 874 个跟踪路径。共享基点对象通过 `/root/autodl-tmp/borescope-new-seg-repro/.git/objects` 只读取得，这个对象库仍是 checkout 的依赖。三个历史 checkout 的 HEAD 和带分支的 porcelain 状态 SHA-256 均与原 G0 一致。

容量取项目输出目录和同设备合成普通文件两次 `statvfs` 的较小值。前者有 `PROJINHERIT`，报告 50 GiB，总量明显低于普通文件视角的设备总量。后者无 `PROJINHERIT`，报告设备可用 953,827,790,848 B。容器的 `Q_XGETQUOTA` 仍无法列出各项软硬限额，本回执核实的是当前有效容量。该读数用于固定 TRAIN 包准备和 AMP Smoke 的工程容量预检。正式训练容量仍待真实状态和输出体积验收。[XFS 挂载与统计路径](https://github.com/torvalds/linux/blob/v5.15/fs/xfs/xfs_super.c) · [项目用量折算](https://github.com/torvalds/linux/blob/v5.15/fs/xfs/xfs_qm_bhv.c)。

Linux 探针使用合成字节。两个被终止的进程由探针自行启动，探针文件及两类中断遗留物均保留供复核。此处测试的是进程中断和本机文件系统语义。真实状态序列化和恢复仍按独立 GPU 工程 Gate 验收。

## 回执与下一阶段

- [G0-R 基础设施回执](G0_R_ENGINEERING_RECEIPT.json)、[Linux 探针](LINUX_STORAGE_PROBE.json)、[checkout 回执](CHECKOUT_RECEIPT.json)、[服务器最终复测](SERVER_POSTCHECK.json)及 [SHA-256 清单](SHA256.csv)。
- 两份 G0-R 和 Linux 回执均已落在服务端 `/root/autodl-tmp/exp18_linux_probe_20261128T101501Z_d0a503b1/`。独立阶段审批需绑定对应回执 SHA、固定 checkout 和草案 SHA。
- 下一步审查 `prepare-train`。其预算为三份 R5 历史 A 输入、四个指定 TRAIN Epoch 的定向重建，以及至多七份 CPU 包。按第 2064、2071、2079 批的固定 SHA 定向取出历史文件。准备完成且 manifest 封存后，再单独审查 `amp-smoke`。[工程接口和预算](../../../docs/exp18/EXP18_3080TI_ENGINEERING_HANDOFF.md) · [R5 归档复核](../3080ti_engineering/R5_ARCHIVE_RECHECK.json)。

本轮 CUDA 初始化、真实模型构造、真实张量加载、TRAIN 像素回放、前后向、更新、VAL 和 TEST 均为 0。正式 λ 为 null。H200 正式训练待批准。
