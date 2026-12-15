# R01 官方训练器 U32 的 Seed142 条件复验

2026-12-16 · 本文记录适配协议与本地 CPU 核验。R01 的正式结论以后续独立回执为准。

## 复验问题

[条件额度记录](../../scripts/pcss_phase7/replication/round01.json)以 B02 完整臂及其与 T02 的对照结果作为触发依据。R01 在 Seed142 下复现 [B02 的 U32 方案](B02_U32.md)，唯一主对照为同种子 T06。论文中应分别报告 B02 减 T02 和 R01 减 T06 的差值，按同一口径列出 MASTER、EMA 的联合 Best 和 Last，并核对 Burn、corrosion 与去掉 Tip curl 后的六类表现。两个种子能检验方向是否重复，不能单独证明跨设备泛化或某个组件的因果作用。L1 和 Smoke 仅用于工程准入。

[实现](../../scripts/pcss_phase7/replication/official.py)复用原始 [U32](../../scripts/pcss_phase7/baselines/u32.py) 与 [供数模块](../../scripts/pcss_phase7/baselines/u32_data.py)，核对两份源文件与 B02 已归档策略中的 SHA256。独立进程内仅在 R01 上下文绑定 Seed142、初态和供应。离开上下文即恢复 B02 的绑定。保留 Ultralytics 8.4.117 的训练循环、AdamW 解析、63 批预热、线性衰减、EMA、两处局部 FP32 保护、AMP 初始倍率 1 及原生 TAL。batch 与 nbs 均为 32，末批 28，每轮 21 次真实更新。200 轮合计 4,200 次，禁用早停、额外验证和原生终点重载。

## 身份与时钟

| 环节 | 核验依据 |
|---|---|
| T06 正式起点 | 使用指定的 COCO Nano 和同一份历史 B05 前缀。七类 MASTER 与 EMA 的 E000 状态摘要均须为 `8326460c96ff8b0c73e0f8a1df6dd6fa77db0135de4d9faeb58651f1f26707a7`，与 [T06 工程回执](../../results/pcss_phase6b/d06/smoke_check01/verification.json)一致。 |
| 随机状态 | 进程 `PYTHONHASHSEED`、配置 seed 和 decoder_seed、Trainer seed、扫描器均为 142。单进程 RANK 为 −1，官方 seed 加 1 再加 RANK 后仍为 142。构图后 CPU 随机状态摘要须为 `58e432ab9ac84ef7ea6012ca83739ef2cd4541952500c980bf344a58137f92d0`。 |
| 数据范围 | 冻结 TRAIN 清单 668 张、1,266 个标注。只读扫描器的配置显式改为 seed 142、workers 0。官方数据集接口仅接收这份训练清单和内存中的占位入口。使用独立验证器读取冻结 VAL 154 张、296 个实例，保持 FP32 与原评价摘要。不提供 TEST 路径。 |
| 数据流 | 每轮依照 `exp14-a11-full:v1:142:<从零起算的轮号>` 派生种子，重置 Python、NumPy、Torch CPU 和独立 DataLoader 生成器。逐轮清空缓冲并重建变换，E191 至 E200 关闭 Mosaic。200 轮主序摘要为 `ca1d5806b6fc60379efd8f64132692a3cc83f8ec7646882ed172d80c2d95bd41`。 |
| 归档解释 | 策略保留 T06 A0 的 `native_sha256` 为 `609c4312261fcd692424e3c973d4c591c72a72ade720245a7c6ef0d5c68c033c`。U32 的真实六张量和轨迹摘要在 DONE 的 `observed_native_sha256` 中独立核对。预计 133,600 个主位置和 380,760 个供体抽样位置，不能据此推断可见实例数量。 |

## 工程接入及故障边界

- 计量入口在原生初始化前调用 `install(cfg)`。L1 的历史 profile 含辅助臂计数，J0 按原准入规则归零，再与 T06 全配置核对。一次性 `probe(cfg, root)` 不保存权重，不访问 VAL。下游先执行 `prepare_options(args, policy)`，再使用 `dual.wrap_execute(official.execute)`。模块不认领额度。
- 归档路由为 R01 的独立 `smoke01/j0` 与 `formal/j0`。两盘配置单独记录，状态与回执到数据盘，日志、预测和评价留系统盘。依照 B02 Smoke 的 50,000,590 B 状态和 9,691,496 B 预测量，正式门槛估算为系统盘 12,087,984,128 B、数据盘 3,380,609,024 B。正式准入依据 R01 自己的 Smoke 与当时两盘实测。
- E005 后执行连续 U106 和回载 U106 的严格对照。正式前 105 步复现 Smoke，E005 再核双角色摘要。每五轮保存完整状态及四项评价回执。恢复只接受同一认领、同一策略和最新提交边界的精确 SHA256，重新构造后核对未闭合后缀。孤立检查点、缺失评价回执或账本冲突保留并暂停。不得覆盖或重认领。
- Windows 的 `official.compare(smoke=True)` 核对短程供数和更新。正式闭环后 `official.compare()` 仅读取 T06 与 R01 的 POLICY、START、DONE 和逐步账本，以及独立归档摘要，返回供发布的汇总。AP 与应用指标由 A04 的完整臂对照负责。

## 本地 CPU 验收

在 Torch 2.8.0+cpu 环境运行 `python -B -m scripts.pcss_phase7.replication.official` 可重复整数序列、合成账本及物理路径自检。结果为 `PASS_CPU_ONLY`，未调用优化器。额外检查包括以下项目。

- 归档的 B02 和 T06 各 4,200 步通过身份与账本核对。Seed42 整数加载器逐批复现 B02 正式主序，R01 拒绝误用 B02 顺序。两臂的原生损失调度时钟逐步相同。
- 本机 8.4.117 原生变换使用内存合成样本，前五轮合计 3,340 个主位置和 10,020 个供体位置。首轮与 E006 重建可复现。E190 仍有供体，E191、E196、E200 的供体均为零。
- 双盘模拟清单覆盖 607 个成员，路径与设备冲突被拒绝。内存合成的 105 步和 4,200 步候选账本通过离线接口。以上未做真实训练、模型前向、文件恢复或 GPU 试跑，不能替代实际的 L1、Smoke、恢复与跨盘验真。
