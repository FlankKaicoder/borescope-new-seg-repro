# EXP18 3080 Ti 工程验收交接

当前状态为 `FP32_NUMERICAL_HOLD`。基础设施 `G0_R_ENGINEERING_PASS`，固定 TRAIN 包 `PREPARED_TRAIN_PASS`。AMP 独立尝试在 `14ffdaa` 重试通过 17/17，后续独立 FP32 验证在 J1 step 2064 触发显存 HOLD；已完成的唯一配对在 step 2071 超梯度相对 L2 容差。[FP32 交接](../../results/exp18_gpu/3080ti_fp32_20261128/README.md) · [AMP 重试交接](../../results/exp18_gpu/3080ti_amp_retry_20261128/README.md)。V2 基点 `7b72c2570e2b7d04e927d69b31d40be444341d5e` 上的分支是 `codex/exp18-3080ti-gate`。科学配置沿用 J1、A1-True、A1-Shuffled、H200、Seed42、Batch32、640 输入、Connected BN、AMP、Clip10。正式 λ 保持 null。

## G0 修订依据

R5 在单张 RTX 3080 Ti 12 GiB 正式完成 2,100 次更新。日志的高水位为 8,691,384,832 B allocated（8.09 GiB）和 9,338,617,856 B reserved（8.70 GiB）。R5 最大 25 个 N 图像槽，EXP18 的封存账本最大 16。现有卡作为 AMP 首选。旧 G0 的 12,288/11,912 MiB 实测和原回执原样保留。原静态 20 GiB 要求在本修订中由同卡实测替代。R5 的数字用于设计压力用例，EXP18 的真实训练峰值须另验。

工程用量判据为每个用例设备采样的空闲至少 1 GiB，且初始空闲减 Torch reserved 高水位至少 1 GiB。allocated、reserved 与设备采样分别记账。开始前核对无其他 compute 进程，每次只运行一臂模型、一张图，并用同一固定初始状态复位各用例的模型、BN 和 RNG。CUDA/OOM、身份、梯度、余量任一异常进入 HOLD。采样可能错过极短峰值，报告只就预选用例作结论。

## 接口与调用预算

| 阶段 | 交付代码 | 当前授权 |
|---|---|---|
| 描述草案 | `python -B -m tools.exp18.engineering3080 describe`。校验封存 CSV，生成固定案例及哈希 | 允许，只读 |
| 冻结 TRAIN 数据准备 | `prepare-train`。三个 R5 A 旧包、四个定向 Epoch，验证七份 A/N、增强、匹配和原记录 SHA。只发布选定的七份 CPU 包 | 用户批准并已完成。[封存回执](../../results/exp18_gpu/3080ti_prepare_train_20261128/README.md) |
| 首轮真实 AMP | `amp-smoke`。复用原生 YOLO、J1 SupCon、原 Connected BN 和 A1。按臂串行，各臂内部按固定表顺序。做一次处置用联合反向，无 optimizer update | 首次尝试 HOLD，获批重试 17/17 PASS |
| 独立 FP32 数值 | 2071、2064、2079 三臂双精度，另含 A/A 与局部 BN VJP | 用户已批准，J1 step 2064 显存 HOLD，完成 1/10 对照 |
| 原生 V2 恢复 | 接入原生 callback、指纹、Checkpoint/Journaling 及已批准的回调接口。原正式入口继续要求正式授权，尚无正式执行配置 | GPU、真实恢复和正式训练均未授权 |

AMP 预算为 CUDA 初始化 1、A 全网 17、N 前缀 10、联合反向 17、最多 3 次模型构造/3 次 COCO 加载/3 次 stride 前向。七份已封存 TRAIN 输入每份反序列化一次后跨实验臂复用。组件 Autograd、optimizer update、VAL、TEST 均为 0。每次真实调用预留预算并持久化尝试记录。授权下运行时，每臂只构造一次，True/Shuffled 使用相同的 A/N 和 BN 身份，Shuffled 只改池化后索引。诊断系数 1 只出现在 AMP 计算图，正式配置保持 null。

三个 R5 A 包按源归档和成员 SHA 校验后定向复制。四个重建批次使用原 Epoch seed 和冻结 TRAIN loader，准备阶段使用冻结 TRAIN 构建 dataset/cache 元数据。AMP 原生 trainer 初始化也复用冻结 TRAIN 的 dataset 元数据。两阶段均拦截 VAL 和 TEST。七个用例与封存账本一致，成品逐成员字节复验通过。[机器可读草案](../../configs/exp18/amp_3080ti_draft.json) · [批次来源和 SHA](../../results/exp18_gpu/3080ti_prepare_train_20261128/TRAIN_PACKET_SHA256.csv)。

## 准备结果与后续条件

1. **固定 TRAIN 包已封存。** 第 2064、2071、2079 批的 R5 原始成员从 `E:/autodlwenjian/exp17/r5/cache-01.tar.gz` 恢复，原 SHA 精确一致。第 355、932、984、2129 批完成定向重建，增强与匹配 SHA 一致。入口采用 `/root/autodl-tmp/exp18_gpu_engineering_v2/prep01/train_packets.json` 及其固定 SHA。[独立复验回执](../../results/exp18_gpu/3080ti_prepare_train_20261128/VERIFICATION_RECEIPT.json)。
2. **服务器 checkout 和工程存储通过。** 独立稀疏 checkout 固定在 `a28201be141bc2f19c1011c84f96e6908454904c`。历史三个 checkout 的 HEAD 和状态摘要一致。对实际输出目录核实 XFS 项目继承，有效可用 45.07 GiB 和 361,233,159 inode。Linux 合成探针通过两种进程中断测试。[G0-R 回执](../../results/exp18_gpu/3080ti_server_prep_20261128/G0_R_ENGINEERING_RECEIPT.json)。
3. **可审核入口。** 阶段审批 JSON 的独立 SHA 随执行参数提供，绑定阶段、代码 commit、草案 SHA、输出根和 GPU UUID。G0 修订回执需记录同一代码、GPU、挂载和期内有效的至少 32 GiB 余量，以及可用 inode 和预计 inode 上界。Linux 文件探针回执需绑定同一挂载。AMP 同时绑定准备完成的包 manifest SHA。`amp01` 与 `amp02` 各自绑定独立审批，失败与成功的物理调用已按两次尝试汇总。
4. **正式研究后续。** 独立 FP32 验收 HOLD，余下双精度矩阵和已观察梯度偏差待审。原定六批 TRAIN-only 共同 λ、真实更新/EMA/Checkpoint、最长 105 步恢复、真实 VAL 上界及正式容量仍为独立 Gate。

两次 AMP 累计封存包反序列化 14、CUDA 初始化 2、COCO 加载 4、模型构造 4、stride 前向 4。A 全网前向、N 前缀前向和联合反向分别为 17、10、17，全部来自重试。Optimizer update、λ 标定、正式训练、VAL 和 TEST 均为 0。

[工程结果和测试](../../results/exp18_gpu/3080ti_engineering/README.md) · [V2 原交接](../../EXP18_STORAGE_V2_HANDOFF.md)。
