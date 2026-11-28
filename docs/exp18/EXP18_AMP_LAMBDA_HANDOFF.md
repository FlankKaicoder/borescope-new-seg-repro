# EXP18 TRAIN-only AMP 共同 λ 标定交接

2026-11-28，北京时间。工程实现和合成 CPU 验收完成，测试源码为 `2c4c204cc9222194c43ea84094c1175961b87151`。真实 CPU 批次准备已通过 `PREPARED_LAMBDA_TRAIN_PASS`。独立获准的 GPU 标定完成，`AMP_LAMBDA_CANDIDATE_PENDING_REVIEW`，共同候选 10.198122024536133。正式 `lambda_state=null`，`FP32_NUMERICAL_HOLD` 保留，FP32 GPU 诊断暂停。 [六份封存包](../../results/exp18_cpu/amp_lambda_prepare_20261128/README.md) · [标定结果和复核](../../results/exp18_gpu/3080ti_lambda_amp_20261128/README.md)

## 固定输入和执行顺序

| 每个权重状态的步序 | A | 去重 N | S | 输入 |
|---|---:|---:|---:|---|
| 2060 | 32 | 12 | 12 | R5 `epoch_098/batch_001.pt` |
| 2059 | 32 | 2 | 2 | R5 `epoch_098/batch_000.pt` |
| 2064 | 32 | 9 | 12 | EXP18 原封存包 |
| 2068 | 32 | 2 | 4 | R5 `epoch_098/batch_009.pt` |
| 2076 | 32 | 11 | 14 | R5 `epoch_098/batch_017.pt` |
| 2079 | 28 | 6 | 6 | EXP18 原封存尾批 |

顺序为 Fresh COCO → J1 MASTER E5（105）→ E50（1050）→ E100（2100）。机器配置绑定四份源文件 SHA、各自 MASTER SHA、A 成员 SHA、封存 TRAIN manifest、六批增强轨迹、N 回放和匹配指纹。J1 CPU 读取只使用 checkpoint 的 MASTER、BN Buffers 和投影。每张图严格恢复该状态和 Seed42 的同一 RNG 快照，状态头始终来自 `exp18:state-head:v1:42` 的无偏置 64→1 初始化。历史优化器、EMA、scaler 和训练游标均不用于标定。 [机器可读配置](../../results/exp18_cpu/amp_lambda_20261128/PROFILE.json) · [原方案与权重来源](EXP18_GPU_ENGINEERING_PROTOCOL_DRAFT.md)

## 执行入口与许可

使用 `python -B -m tools.exp18.amp_lambda`。审批沿用 EXP18 工程能力文档格式 `EXP18_ENGINEERING_APPROVAL_V1`，绑定独立阶段、配置 SHA、启动代码提交、输出、预算、G0-R、XFS 探针和 TRAIN manifest。许可文件的 SHA 经 `--approval-sha256` 单独传入。

| 入口 | 必需参数和产物 |
|---|---|
| `describe` | 只读输出固定配置与 `profile_sha256`，不导入 Torch。 |
| `extract-cache` | 批次准备获准后，指定 `--archive` 和新 `--output`，仅按成员白名单及 SHA 复制四份 R5 A 的原始字节。文件名为 `r5_step_<step>.pt`。 |
| `prepare-lambda-train` | 指定独立 `--approval`、`--approval-sha256`、`--output` 及许可中绑定的 `--historical-dir`。CPU 恢复四份 A 并按冻结记录准备 N 和匹配，引用两份原封存包。提交四份成品的 `train_packets.json` 及六份来源的 `lambda_packets.json`。 |
| `calibrate-amp` | 指定独立 `--approval`、`--approval-sha256` 和新 `--output`。另绑定 `lambda_packets`、既有 `amp_feasibility` 和 `amp_smoke_reference`。通过预检后才初始化 CUDA。 |
| `audit` | 用 `--result <lambda_result.json>` 离线重验 SHA、全矩阵调用顺序、显存和逐名梯度，再复算共同区间及候选。 |

CPU 准备上限为 4 次历史 A 读取、4 次成品写入、0 次 Epoch 重建。AMP 标定上限为一次 CUDA 初始化、一次模型构造、一次 COCO 加载、一次 stride 探测、一次原生 EMA 克隆、三次 J1 历史文件和六次封存 TRAIN 包 CPU 载入。每图一次快照恢复、一次 A 和一次 N、三次组件求导。满额合计 **24 A / 24 N / 72 VJP**。联合反向、参数更新、EMA 更新、训练、VAL、TEST 均为 0。所有物理调用先记账再执行。

## 计算与判据

同一图采用原生 CUDA FP16 autocast，保留 YOLO TAL、SupCon、FP32 归约及 R5 Connected BN。只在 N 的 own-ROI 池化之后改变索引。两臂共用张量、匹配集合和权重。A 的 BN 计数恰加一次，N 及 VJP 不写 BN Buffers，N 不消耗模型 RNG。每图按 `main / a1_true / a1_shuffled` 顺序求导，对返回梯度按固定 scale 1.0 显式还原。记录裁剪前数据及 N 梯度，`.grad` 为空。每图核验参数、BN 和输入身份。

主项 `YOLO + 8·SupCon` 与两臂各自的未加权 A1 梯度按名导出为 FP32 NPZ。CPU FP64 复算 Backbone 0–10 和 Neck 11–16 的范数、比值及余弦。状态头和投影排除在比例判据外，Neck16 和状态头单报。三历史状态与两臂的六个 Backbone 中位数定义 1%–3% 区间。四个状态、六批、两臂和两个域都适用 10% 单例上限。Fresh 只参与单例上限。候选从 `0.02 / geometric_mean(m)` 投影到共同区间，取区间内最近的正有限 FP32 值，最终按精确边界比较核验，并记录约束所在状态、步、臂和域。

Backbone 主梯度为零、历史中位数为零、Neck 主零辅正、任一非有限值、无交集或无正有限 FP32 候选均 HOLD。辅助零进入中位数但不给单例上界。Neck 主辅均零记为空约束。工程身份、梯度连通、BN/RNG 或预算异常保留已有证据并 HOLD，不发布候选。

显存沿用单卡 RTX 3080 Ti 12 GiB 的双 1 GiB 余量规则。设备最低采样空闲 ≥1 GiB，Torch reserved 峰值 ≤ 启动时设备空闲 −1 GiB。按历史空闲 11.63 GiB，后者约 10.63 GiB，以现场启动前实测为准。A、N、各梯度分量及图释放后记录 allocated、reserved 和设备空闲。OOM 或原生 TAL 回退触发 HOLD。标定临时盘上限 4 GiB，沿用 G0 空间预检。

成功的未来输出为 `AMP_LAMBDA_CANDIDATE_PENDING_REVIEW`，封存 `lambda_result.json`、24 份逐图回执、72 份梯度及其 SHA、调用账本和显存账本。检查失败写 `hold.json`，记录已完成用例和物理调用。候选须另审；本阶段不发布正式配置。

## 工程实现轮验收

在服务器独立 CPU 临时目录验收 **36 项**，含 **8 项新增测试**。覆盖复用的两批与新准备四批的组合身份、共享图与单臂损失等值、三次 VJP、BN/RNG 及无更新、梯度域、无共同区间、无正 FP32 值、封存证据被改动和显存/调用账本复算。PyTorch CUDA 初始化入口被拦截，退出时 `cuda_initialized=False`。

工程实现轮只执行合成 CPU 测试。 [CPU 日志](../../results/exp18_cpu/amp_lambda_20261128/CPU_REGRESSION.log) · [验收 SHA 回执](../../results/exp18_cpu/amp_lambda_20261128/CPU_REGRESSION_RECEIPT.json) · [证据 SHA 清单](../../results/exp18_cpu/amp_lambda_20261128/SHA256SUMS)
