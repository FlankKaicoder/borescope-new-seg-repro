# EXP18 正式三臂训练前验证报告

**结论为 HOLD，状态 `EXP18_FINAL_PRETRAINING_VALIDATION_HOLD`。** A1-Shuffled 的真实 CUDA 跨进程恢复通过，三臂 H200 配置和共同系数已冻结。当前 XFS 项目可用 **41.882 GiB**，不足以用现有逐图预测格式的规划上界保障 480 个 VAL pass 全量留存。现有源码还缺少将原生训练、V2 缓存、正式评价与导出接通的生产入口。尚未达到 `EXP18_FORMAL_TRAINING_READY_PENDING_USER_APPROVAL`。

本轮正式训练、正式 Claim、正式 VAL、TEST 均为 **0**。历史 `FP32_NUMERICAL_HOLD` 保留，FP32 GPU 诊断调用为 0。临时 CUDA 状态单独留存在工程目录。2026-11-28 22:16:11 至 22:17:23（UTC+8）执行了一次已批准的冷恢复探针。

## 真实 CUDA AMP 冷恢复

从独立 checkout `00254b6e85dbc063763383f9a1d191d258d9c6b0`，在 RTX 3080 Ti 12 GiB 上复用 2064、2071、2079 三个封存批次。外层首次启动脚本在 CPU 预检阶段因函数导入别名失败，CUDA 调用为 0。保留该日志并修正别名后，以同一已冻结代码及证据启动唯一一次真实探针。

| 进程 | 验证结果 |
|---|---|
| P1 | 执行 1–3 步，封存 G0/G1/G2。在步 3 已刷盘记录、G3 尚未创建时 SIGKILL |
| P2 | 冷启动恢复 G2，重做步 3 的训练状态和更新证据逐位复现。G3 提交后、旧槽退役前 SIGKILL |
| P3 | 冷启动恢复 G3，无追加前向或更新。仅退役本轮 G1 负载，保留 G0、G2、G3 和 G1 旧回执 |

MASTER、EMA、AdamW、GradScaler、BN buffers、CPU/CUDA RNG、Scheduler、模型模式、数据/匹配游标与 Journal 绑定均逐项一致。独立审计逐项比对两次恢复、末步原执行及唯一一次重放。2071 的空配对仍冻结 A1 状态头、EMA-head 和 AdamW slot，主任务正常更新。

预算实际为 **4 A、3 N、4 联合反向、4 AdamW、4 EMA、4 Checkpoint 发布/完整回读、2 次已提交状态冷恢复、2 次 SIGKILL、1 次工程负载退役**。另外实际 CUDA 初始化、模型构造、COCO 加载、构造期 stride 前向、EMA 克隆各 3 次。组件求导、正式训练、VAL、TEST 为 0。峰值 allocated **6.655 GiB**，reserved **7.291 GiB**，设备最低采样空闲 **3.965 GiB**，allocator 最低余量 **4.342 GiB**。两项余量均超过 1 GiB，reserved 未超过 8 GiB 上限。进程用时 72.16 秒。

[CUDA 独立核验](results/exp18_gpu/3080ti_cold_restore_20261128/COLD_VERIFICATION.json) · [两次冷恢复回执](results/exp18_gpu/3080ti_cold_restore_20261128/P2_RESTORE.json) · [第二次回执](results/exp18_gpu/3080ti_cold_restore_20261128/P3_RESTORE.json) · [调用账本](results/exp18_gpu/3080ti_cold_restore_20261128/attempts.jsonl) · [首次预检日志](results/exp18_gpu/3080ti_cold_restore_20261128/launch.stderr)。

## 容量结论

实测初始 G0 为 **23,471,912 B**，含 AdamW moments 的 G1/G2/G3 每份 **46,662,707 B（44.501 MiB）**。所有真实检查点均在 XFS 项目 3857 下保存和核验。本轮还从既有已验签本地归档恢复 **200 个 TRAIN 账本分片和完整 summary，共 211,275,234 B** 到服务器独立输入目录，所有成员按原 SHA 校验。只读测试现有原生入口能解析第 1／200 Epoch 的记录。未重跑 4,200 批，未读取原始图像或修改历史资产。

XFS `statvfs` 在带 `PROJINHERIT` 的项目目录上实际显示总额 **50 GiB**，分片恢复后可用 **44,970,143,744 B（41.882 GiB）**，可用 inode **361,122**。同设备不带该标记的既有普通文件测到设备层约 866.94 GiB 空闲，核算使用项目层的较小值。历史直接 quota 字段查询被容器权限拒绝，项目有效额度由当前项目级文件系统读数核验。

| 类别 | GiB | 核算依据 |
|---|---:|---|
| 9 份永久状态 | 0.391 | 本轮真实最大序列化字节，向上取块 |
| 最多 6 份滚动状态及 1 份发布峰值 | 0.304 | 同一实测完整格式 |
| 最多 6 个 Best 权重与 1 个发布临时权重，加 6 个 Last 权重 | 0.218 | 历史同类 Best/Last 实际文件大小 |
| 两轮每臂缓存，共 6 轮，并计一个正常或重建中的 Epoch | 9.233 | 两个 R5 A 缓存实测，真实封存 EXP18 A/N 包开销，4200 步封存 N 数量 |
| Journal 及重放空间，120 份诊断 | 0.460 | 分别预留 Journal 行与每次诊断空间 |
| manifest、日志和临时文件 | 1.000 | 工程预留 |
| 上述小计 | **11.607** | 实测与预留的分项见机器回执 |
| 480 个 VAL pass 的逐图留存规划量 | **98.729** | 154 图/次，既定 `max_det=300`、stride-4 mask 网格、无损编码和匹配记录 |
| 再计 V2 的 8 GiB 或总峰值 20% 取较大值 | **132.403 合计** | 当前额度无法覆盖规划量 |

VAL 规划按接近未压缩的记录体积计算。**实际 gzip 占用未知**。73,920 个逐图记录只从固定规模推算，未运行任何 VAL。实际配额在扣除其他项目和 8 GiB 保留空间后，最多还可用 **22.275 GiB** 存储 VAL，平均 **47.52 MiB/pass**。R5 归档保留常规汇总 JSON（最大 6,400 B），其格式没有 EXP18 的逐图无损 masks、IoU 矩阵和匹配身份，无法证明现有配额满足全量留存。故容量 Gate 为 `FORMAL_STORAGE_HOLD`。

[容量和逐项字节](results/exp18_gpu/3080ti_cold_restore_20261128/FORMAL_CAPACITY.json) · [现场项目配额与 VAL 元数据](results/exp18_gpu/3080ti_cold_restore_20261128/LIVE_STORAGE_AND_VAL.json) · [TRAIN 分片恢复](results/exp18_gpu/3080ti_cold_restore_20261128/FORMAL_RUNTIME_REPLAY.json) · [归档字节观察](results/exp18_gpu/3080ti_cold_restore_20261128/ARCHIVE_SIZE_METADATA.json)。

## 正式 Lambda、协议与 SHA

正式 H200 冻结配置在 `configs/exp18/formal_h200`。三臂串行顺序 **J1 → A1-True → A1-Shuffled**，每臂独立 fresh COCO、Seed42、200 Epoch、4,200 次有效更新、Batch32／尾批28、相同 TRAIN 数据/采样/增强和 H200 LR 日程。共用 SupCon=8、AMP、全局 Clip10、AdamW。A1 两臂使用 R5 Connected BN，保留各真实来源统计与匹配后索引。

| 臂 | 正式 λ | 配置 SHA-256 |
|---|---:|---|
| J1 | A1 关闭 | `584136a8937392febba0c1f6c29e62cfd06cad600b79ed1db59cd2f512e969ee` |
| A1-True | 10.198122024536133 | `ae5d3a46f69703ee14a5eee00c0ebeede59375e8ba61652f9b2ec9ecc053c404` |
| A1-Shuffled | 10.198122024536133 | `abdf7c4e09db8f191dfda40955084fd078ec9298ec9e24e5e408a20ed4441410` |

共同 λ 的 FP32 位串为 `41232b82`。绑定标定结果 SHA `cf9c971c87db824c1293d172e44d135d9008f3c3c5bc5f1817e720474b101c39` 和独立复算 SHA `f1f51c072993bdb16d5c9c052722522e87b9b72203c8bb3489fe8295e36ba650`。CPU 工程基线和 H100 备用文件保留原始 null 状态。冻结值与执行授权各自有独立字段。

共享协议文件 SHA 为 `8327fff8f91b606d3b9ec0c3255c3738a407ede6a77a4bf7cc3098f2f9e6695e`。训练及继承源码清单摘要为 `ffc953b875b31db5931c5248fbae406b251ed817a93de89dc2f865cb7b481504`。共享文件绑定 TRAIN release、4200 步增强与匹配账本、原始运行完整 summary、Fresh COCO 文件和 native/projection 初始状态。固定 VAL 元数据 SHA 对应 154 图、296 个实例，VAL-only 配置不含 TRAIN 输入。每 5 Epoch 按 MASTER/EMA × standard/fixed 评价，三臂共 480 个 pass。永久 Checkpoint 为 E0/E100/E200，每臂两个滚动槽。正式目录和三臂子路径已配置，服务器实查正式根目录尚不存在。TEST 继续封存。

[共享协议](configs/exp18/formal_h200/protocol.json) · [三臂配置 SHA](configs/exp18/formal_h200/SHA_BINDINGS.json) · [训练源码清单](configs/exp18/formal_h200/source.json) · [配置验证回执](results/exp18_gpu/3080ti_cold_restore_20261128/FORMAL_CONFIG_VERIFICATION.json)。

## 正式入口检查和放行建议

新增只读核验入口 `python -B -S -m tools.exp18.formal_preflight verify`。4 项新增定向测试通过，覆盖三臂字段及 λ、系数被替换时拒绝、项目额度和 73,920 条记录的计算、正式入口在框架导入前拒绝。此前 Smoke、标定、4200 批 CPU 回放和通用 CPU 测试均引用旧证据。

现有生产代码的实际阻断位于两处。正式 `NativeAdapter` 仍调用旧 append-only 容量检查，并将 `epoch_cache` 按全程留存生产。V2 具有双槽和两轮合成验证，但 `run_native_v2` 仍需要由生产入口注入原生两轮包提供器、真实评价和 Last 导出等回调。当前 `python -m tools.exp18 train` 的授权校验则只接受 CPU 科学协议并拒绝训练。本轮独立冷探针通过，正式代码路径的这些接口仍须在放行前接通。

**放行建议为 HOLD。** 待解决的实际条件为提供足额有效配额或有证据的正式逐图留存上限，以及接通使用同一正式配置的原生 V2 生产入口。CUDA 短程恢复、标定、封存数据和三臂配置的已通过结论有效。正式训练授权字段为 false，本轮已停止在预训练验证。

[定向测试](results/exp18_gpu/3080ti_cold_restore_20261128/FORMAL_CONFIG_TESTS.log) · [最新交接](docs/latest_handoff.md)。
