# Phase 6B–6E 工作交接

2026-12-14 · 进行中。独立分支基于第三轮治理验收。见[执行口径](EXECUTION.md)与[历史边界](P00_HISTORY.md)。

P00 连接和输入预检通过。已用历史主机密钥确认同一实例，匿名汇总见[资源记录](../../results/pcss_phase6b/p00_history/preflight.json)。Windows 私有根在长期归档的 `exp18/pcss-phase6-final-20261214`。B03 工作台入口为 `b03/index.html`，回收目录为 `b03/returns`。先盲审再看标注，未审不转为高质量。

B01 已按原生评价摘要复现 J0 E200、J1 E195、J2 λ24 E200，[逐图验收与误差分解](B01_FROZEN_VAL.md)通过。J2 等 125 TP 的 FP 多于 J0，少于 J1。B02 GPU 隔离诊断已验证，B02 与 B04 的 CPU 回放进行中。正式下游 0/8，预训练 0/1。尚未选定架构、预训练或曝光策略，无新数据版本。本轮未访问项目 TEST。

## B03 审核工作台

[说明与恢复步骤](B03_REVIEW.md)。首批 TRAIN 70 图，VAL 72 图。Chrome 验证可保存、导出和导入。仅用真实 returns 输入生成新汇总，未审 1,562 例，当前不变更 V1。P00 归档工具的六项合成测试通过，见[归档操作](P00_HISTORY_ARCHIVE.md)。

## B02 与 B04 SupCon

[五配方和优化器](B02_DIAGNOSTICS.md)及[复现](B02_REPRODUCE.md)通过。固定五轮中，S 使 6,330 次真实增强曝光的过滤从 158 降至 58。训练计划仍为 V1、scale 单因素、原优化器。S 改变辅助曝光人口，需要按种子重冻。[SupCon 诊断](b02/B04_SUPCON.md)未发现更换连续交集的充分证据。PCSS 逐步与全局策略待双种子收口。

## B05 · 2026-12-15

[外部审计](B05_EXTERNAL.md)与[四路探针](B05_PROBE.md)已完成。DINOv2 相对 Nano 的跨组留出 ROI 分类宏 F1 +12.01 pp、局部 IoU +3.58 pp，极小 Burn 未同步获益。支持优先做单一蒸馏路线的工程核验，不把探针结果转写为 AP。CA² 等外部图像不进入正式训练。下游与预训练仍为 0/8、0/1。

## B04 · 同源曝光

[完整双种子审计](B04_PCSS_EXPOSURE.md)与[复现](B04_PCSS_REPRODUCE.md)。A0 严格重排保持每步分类预算、K、N、活跃状态。两种子均覆盖实例 494→519，组 314→327。全局方案无新增独立覆盖且增加 tiny Burn 单图集中，停止这一方向。仅让严格重排进入 S 真实供包检查。风险样本不增加自身预算，保留来源邻接风险披露。尚未正式训练。

## B05 工程与 B06 收口

- [蒸馏准入](DISTILL_PROTOCOL.md)和[三步恢复实测](DISTILL_SMOKE.md)完成。第 2 步到第 3 步完整状态一致。Smoke 权重被正式移植入口拒绝。两份已验真脚本保留文件末尾的空行，避免改变其协议散列。
- [事前预算](B06_BUDGET.md)、[四结构实测](B06_RESULTS.md)完成。Small、P2 在原始执行下有 OOM，经主存转存后通过固定 B32 探针。P2 将短边小于 8 的 12 个目标的正样本数从 48 提到 80，无额外 GT 命中。四个 ONNX 原始张量在容差内。低置信度后处理顺序对三种结构有差异，整条推理链尚无等价结论。
- Windows 新封存 240 个文件共 65,433,499 字节。归档 b06-research-01 SHA256 为 `1eae44742de1e55bb1cf6faa26d1504826cd1d06c1ffbecf6bf96166436f694e`。逐项验真、恢复 4,939,451 字节蒸馏状态与 ZIP CRC、登记两份索引。未授权该归档用于服务器删除。

## Phase 6C 入口

[初始与首轮验收](REPLAY_S.md)、[四回执复验](../../results/pcss_phase6b/engine/preflight.json)和隔离 U1 通过。历史 J0 E200 的四份完整评价摘要逐项相同。工程链不消耗正式名额。首次新臂和预算依据见 [T01](T01_RECIPE_S.md)，仍然要求双端完整清单、5 轮独立 Smoke 与 U106 续跑一致才能正式启动。四个评价回执全部保留，每 5 轮两份 Standard 逐图输出按臂压缩。轮转仅支持已完成且已验证的正式臂，见[操作与保护](P00_HISTORY_ROTATION.md)。隔离测试不等同于实际轮转。

## Phase 6C · T01

[五轮工程验收](T01_SMOKE.md)通过。Windows 深验回执、独立 U106、E005 恢复与索引均通过。采用同一封存的策略和执行器准入第一臂。

2026-12-15 00:40 CST 已登记 T01 正式 J0 Seed42。第 1/8 个名额，预训练 0/1。实测系统盘 19,266,752,512 B，高于准入所需的 14,730,395,648 B。不得重复发起同一名额。正式臂结束后核对全程 4,200 步、160 份回执、80 份逐图及完整状态，按完整结果作候选决策。

## PCSS-P6-RS-02 · 两个种子与严格曝光

[配方差异](REPLAY_S_H200.md)、[严格曝光与风险](B04_PCSS_RECIPE_S.md)、[实际首轮供包](../../results/pcss_phase6b/b04/s_strict_stream.json)。对应 Python 入口为 replay_s.produce、b04.build_plan、b04.publish 与 replay_s.stream。新清单先在 Windows 以原生摘要独立读回，再按每个种子 201 个成员和冻结摘要发布。两种子实际回放各 21 批，共 299 个 ROI、268 个 N 槽，逐项匹配原生 A 和轨迹，随机状态未变化。该检查没有运行模型，不能代替训练时的 GPU 负载、梯度和全程验收。

双种子 Windows 包 b04-s-strict-01 已逐项复核，共 1,222 个成员 48,189,273 B，包 SHA256 为 `dd0520cb378a29d58b01319f6afd72860f1c7df52fe0461ffb0d2cccfccd310d`。恢复抽验 Seed142 E001，更新两张总表。PCSS 若入选 S，先检查最大 N 和最大 ROI 两处的 GPU 实测。补充 [Dense-only 接口](../../scripts/pcss_phase6b/dense/README.md)，当前仅完成本地接口核查。T01 之外无新增正式训练。

## PCSS-P6-RS-03 与唯一正式预训练

[A0 历史回放](REPLAY_A0_H200.md)与[严格同源预算](B04_A0_NATIVE.md)已在两个种子通过。[真实 N 首轮](../../results/pcss_phase6b/b04/a0_strict_stream.json)分别有 92/85 和 130/113 个 ROI/N 槽，各 21 步，父进程 RNG 不变。Windows 包 b04-a0-strict-01 共 1,222 件 47,029,523 B，SHA256 `fef685c19d05bb4f6b0086ad66cc6badb51de10bb0c53a0e2291431a047df526`，恢复抽验 E075 并完成双表登记。全程 N 实际曝光仍须按正式日志检查。

[唯一上游](C02_DISTILL_RESULT.md)完成，预训练 1/1，禁止再启。移植成功不代表 AP 收益。T01 已结束，完整逐图回放按原生 NumPy 置信度同分排序复核中。

## Phase 6C · T01 结论和 T02 准入

[T01](T01_RESULT.md)全程核验通过，MASTER Best Mask 33.687%，较历史 A0 低 0.708 pp。固定点误报减少但 125 TP 的误报多 9，Burn 走低。[对照总览](../../results/pcss_phase6b/c01/overview01/overview.csv)。决定采用 [T02](T02_A0_B05.md) 的原配方做正式蒸馏初始化对照。当前已启下游 1/8，预训练 1/1。

## T02 J0 Seed42 B05

[工程验收](T02_SMOKE01.md)通过。新鲜 E000 正式启动占第 2/8 次，预训练 1/1。截至本次 Smoke，95 个已结束的监督进程中，GPU 作业共占 1.567 小时，含失败与工程开销。见[资源快照](../../results/pcss_phase6b/engine/resources02/resources.json)。

## T01 轮转和 T02 正式启动

[首个实际轮转](../../results/pcss_phase6b/c01/rotation01.json)完成。逐项清理 37 个中间训练状态，逻辑 1,850,021,830 B，系统盘净增 1,849,831,424 B，数据盘不变。独立回查其余 570 件、两个角色 Best/Last 对应权重、E000、E195、预测和回执，索引状态确认。额外包 c01-audit-01 保存 35 项日志、排序与摘要，5,977,927 B，SHA256 `2b6764add6ad2d96e5a1084868118622f15217212fb7c30566ed6c355f632da3`。

2026-12-15 02:09:16 CST 正式启动 T02，CLAIM 序号 2/8，余 6，预训练 1/1。系统盘 18,548,797,440 B，要求 14,310,965,248 B。双种子 A0 同源回放在低优先级 CPU 进程独立生成逐步身份，用于核对 PCSS 实际曝光。此项不进行模型训练。

## Dense-only 适配器

[真实零更新](C03_DENSE_L1.md)通过，完整 H200 未启动。与 T02 共享全部保留张量，E000 恢复、合成输出和代表性训练输入已核验。T02 已完成 H200，正进行深验。下游 2/8，预训练 1/1。

## T02 结论及 T03 准入

[T02 全程](T02_RESULT.md)核验及历史对照通过。MASTER Best 36.110%，去 Tip 仅 +0.099 pp，末六点去 Tip +0.832 pp，93 FP 上限多 7 TP，Burn 少 2 TP。[T03](T03_DENSE.md)用同初态和原生输入仅比较密集头训练机制。仍须实际 Smoke。下游已启 2/8。
