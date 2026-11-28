# EXP18 3080 Ti 工程验收交接

当前状态为 `EXP18_3080TI_ENGINEERING_REVIEW_READY_GPU_PENDING`。基础设施验收为 `G0_R_ENGINEERING_PASS`。[服务器准备回执和复核说明](../../results/exp18_gpu/3080ti_server_prep_20261128/README.md)。V2 基点 `7b72c2570e2b7d04e927d69b31d40be444341d5e` 上的分支是 `codex/exp18-3080ti-gate`。科学配置沿用 J1、A1-True、A1-Shuffled、H200、Seed42、Batch32、640 输入、Connected BN、AMP、Clip10。正式 λ 保持 null。

## G0 修订依据

R5 在单张 RTX 3080 Ti 12 GiB 正式完成 2,100 次更新。日志的高水位为 8,691,384,832 B allocated（8.09 GiB）和 9,338,617,856 B reserved（8.70 GiB）。R5 最大 25 个 N 图像槽，EXP18 的封存账本最大 16。现有卡作为 AMP 首选。旧 G0 的 12,288/11,912 MiB 实测和原回执原样保留。原静态 20 GiB 要求在本修订中由同卡实测替代。R5 的数字用于设计压力用例，EXP18 的真实训练峰值须另验。

工程用量判据为每个用例设备采样的空闲至少 1 GiB，且初始空闲减 Torch reserved 高水位至少 1 GiB。allocated、reserved 与设备采样分别记账。开始前核对无其他 compute 进程，每次只运行一臂模型、一张图，并用同一固定初始状态复位各用例的模型、BN 和 RNG。CUDA/OOM、身份、梯度、余量任一异常进入 HOLD。采样可能错过极短峰值，报告只就预选用例作结论。

## 接口与调用预算

| 阶段 | 交付代码 | 当前授权 |
|---|---|---|
| 描述草案 | `python -B -m tools.exp18.engineering3080 describe`。校验封存 CSV，生成固定案例及哈希 | 允许，只读 |
| 冻结 TRAIN 数据准备 | `prepare-train`。三个 R5 A 旧包、四个定向 Epoch，验证七份 A/N、增强、匹配和原记录 SHA。只发布选定的七份 CPU 包 | 单独审批，未运行 |
| 首轮真实 AMP | `amp-smoke`。复用原生 YOLO、J1 SupCon、原 Connected BN 和 A1。按臂串行，各臂内部按固定表顺序。做一次处置用联合反向，无 optimizer update | 单独审批，未运行 |
| 原生 V2 恢复 | 接入原生 callback、指纹、Checkpoint/Journaling 及已批准的回调接口。原正式入口继续要求正式授权，尚无正式执行配置 | GPU、真实恢复和正式训练均未授权 |

AMP 预算为 CUDA 初始化 1、A 全网 17、N 前缀 10、联合反向 17、最多 3 次模型构造/3 次 COCO 加载/3 次 stride 前向。七份已封存 TRAIN 输入每份反序列化一次后跨实验臂复用。组件 Autograd、optimizer update、VAL、TEST 均为 0。每次真实调用预留预算并持久化尝试记录。授权下运行时，每臂只构造一次，True/Shuffled 使用相同的 A/N 和 BN 身份，Shuffled 只改池化后索引。诊断系数 1 只出现在 AMP 计算图，正式配置保持 null。

三个 R5 A 包按源归档和成员 SHA 首先校验字节，才允许定向复制。四个重建批次使用原 Epoch seed 和冻结 TRAIN loader。该准备阶段还须使用冻结 TRAIN 构建同一 dataset/cache 元数据。AMP 原生 trainer 初始化也复用冻结 TRAIN 的 dataset 元数据。两阶段均拦截 VAL 和 TEST，允许的原始输入范围须随阶段审定。具体用例按 [机器可读草案](../../configs/exp18/amp_3080ti_draft.json) 固定，七个已封存的 JSON/GZIP 元数据记录均重新核对。TRAIN 像素与真实包张量本轮均未读取或重建。

## 准备结果与后续条件

1. **三份历史 A 缓存已定位。** `E:/autodlwenjian/exp17/r5/cache-01.tar.gz` 整包和第 2064、2071、2079 批成员的字节 SHA-256 均已确认。解包和定向上传随 `prepare-train` 独立审批。[归档复核](../../results/exp18_gpu/3080ti_engineering/R5_ARCHIVE_RECHECK.json)。
2. **服务器 checkout 和工程存储通过。** 独立稀疏 checkout 固定在 `a28201be141bc2f19c1011c84f96e6908454904c`。历史三个 checkout 的 HEAD 和状态摘要一致。对实际输出目录核实 XFS 项目继承，有效可用 45.07 GiB 和 361,233,159 inode。Linux 合成探针通过两种进程中断测试。[G0-R 回执](../../results/exp18_gpu/3080ti_server_prep_20261128/G0_R_ENGINEERING_RECEIPT.json)。
3. **可审核入口。** 阶段审批 JSON 的独立 SHA 随执行参数提供，绑定阶段、代码 commit、草案 SHA、输出根和 GPU UUID。G0 修订回执需记录同一代码、GPU、挂载和期内有效的至少 32 GiB 余量，以及可用 inode 和预计 inode 上界。Linux 文件探针回执需绑定同一挂载。AMP 同时绑定准备完成的包 manifest SHA。任何一个必要回执缺失都拒绝执行。此分支交付尚无批准文件。
4. **正式研究后续。** AMP feasibility PASS 后，FP32 数值、原定六批 TRAIN-only 共同 λ、真实更新/EMA/Checkpoint 和最长 105 步恢复分别验收。真实 VAL 上界及正式容量仍是独立 Gate。FP32 在 3080 Ti 超限时再按实测决定资源，用另批准的方案处理。

迄今完成代码、CPU 测试、封存元数据复核及服务器准备。CUDA、真实 YOLO 模型构造、真实 Checkpoint 张量加载、TRAIN 像素回放、前后向、更新、VAL 和 TEST 都为 0。真实 GPU 验证与正式训练须独立放行。

[工程结果和测试](../../results/exp18_gpu/3080ti_engineering/README.md) · [V2 原交接](../../EXP18_STORAGE_V2_HANDOFF.md)。
