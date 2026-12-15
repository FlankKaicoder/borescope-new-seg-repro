# Phase 6B–6E 最终交接

**2026-12-15 · PCSS-P6-E02-FINAL · COMPLETE_VAL_ONLY**。[科研总报告](FINAL_REPORT.md) · [验收与资源](E02_ACCEPTANCE.md) · [选模锁定](E00_SELECTION.md) · [导出及恢复](E01_EXPORT.md) · [证据索引](../../results/pcss_phase6b/e00/evidence01/EVIDENCE.json) · [最终回执](../../results/pcss_phase6b/e00/closure01.json)

P00、B01～B06、Phase 6C 到 6E 均已收口。正式下游 8/8，预训练 1/1。双种子 MASTER 联合 Best Mask AP50–95 均值为 J0 35.083%、J1 34.683%、J2 31.118%。交付 A0、B05 的原生 J0，Seed42 T02 MASTER E175，Seed142 T06 E180 作复现。保留所有负向结果。没有下一次正式启动。B03 无专业回执，全部未审。历史边界和 TEST 冻结继续有效，未进行板卡部署。

Windows 38 包验真，八臂恢复、双索引和在服保护清单核对完成。GPU 监督墙钟 10.291 小时，轮转 299 件，服务器无计算任务。收口摘要 SHA256 为 bb68c93f5839924927442e519c3d23c021dc8947bd2b394b0e2b543ab374f06d。

---

## 执行过程原始记录

下文按当时进度保留，早期“进行中”、待验收和剩余名额均由上面的最终状态取代。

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

## T03 J0 Seed42 B05

[工程验收](T03_SMOKE01.md)通过。全新 E000 正式启动占第 3/8 次，预训练 1/1。Dense-only 共用张量、首轮更新输入与 L1 一致。T02 轮转因独立 CPU 回放占用实验工作目录而暂缓，41 份状态全部保留。

## T03 启动及 Phase 6D 复核准备

2026-12-15 03:26:49 CST 开始 T03，CLAIM 序号 3/8。实测系统盘 16,194,744,320 B，所需 13,958,643,712 B。原生 A0 输入与 B05 前缀不变，E005 连续性核对通过。T02 首次轮转在逐文件占用检查时停止，未删除，等待 CPU 供包完成后的空闲窗口。首次盘面快照之后还有新实验写盘，轮转最终回执中跨期的可用空间变化须与单次删除的计量区分。

[离线对照](../../scripts/pcss_phase6b/analysis/README.md)补充训练头、目标函数与精确 TP 汇总。B01 三臂回归、非匹配头及近似召回负例、独立模拟轮转准入均通过。[曝光审计](../../scripts/pcss_phase6b/b04/FORMAL_AUDIT.md)与两种训练头的合成账本交叉核对通过，另有 [Dense 峰值入口](../../scripts/pcss_phase6b/dense/PEAK.md)。均仅为工程准备，尚未形成最终方案或算法收益结论。

## 原生 J2 工程峰值

[两种子四处峰值](D00_PEAK.md)均通过，最大实测保留 8,646,557,696 B。无参数更新。T03 H200 已结束，尚在做独立复核和完整审计。预训练 1/1，下游 3/8。

## Phase 6C 完成与 Phase 6D 冻结

[T03](T03_RESULT.md)的配对、深验和归档通过。联合 Best 32.024%，低于 T02，93 FP 上限内少 18 TP。[最终基础配置](FINAL_BASIS.md)冻结为 T02。T04 和 T05 分别验证 Seed42 的 SupCon 和严格配对 PCSS，T06～08 复核 Seed142。五个名额全部锁定。此前数字与结论仅为 VAL 证据。

## T04 J1 Seed42 B05

[工程验收](T04_SMOKE01.md)通过。全新 E000 正式启动占第 4/8 次，预训练 1/1。同一阶段按既定次序先完成其余各臂的独立 Smoke，等待严格回放结束后，空闲窗口轮转 T02、T03。不改变正式训练顺序。

## T05 J2 Seed42 B05

[工程验收](T05_SMOKE01.md)通过。全新 E000 正式启动占第 5/8 次，预训练 1/1。已独立核对 105 步主输入、增强和训练时钟。逐步核对严格预算、N 槽及同种子投影初值。本项只作工程准入，正式启动序号以 CLAIM 为准。

## T06 J0 Seed142 B05

[工程验收](T06_SMOKE01.md)通过。全新 E000 正式启动占第 6/8 次，预训练 1/1。已独立核对 105 步主输入、增强和训练时钟。本项只作工程准入，正式启动序号以 CLAIM 为准。

## T07 J1 Seed142 B05

[工程验收](T07_SMOKE01.md)通过。全新 E000 正式启动占第 7/8 次，预训练 1/1。已独立核对 105 步主输入、增强和训练时钟。本项只作工程准入，正式启动序号以 CLAIM 为准。

## T08 J2 Seed142 B05

[工程验收](T08_SMOKE01.md)通过。全新 E000 正式启动占第 8/8 次，预训练 1/1。已独立核对 105 步主输入、增强和训练时钟。逐步核对严格预算、N 槽及同种子投影初值。本项只作工程准入，正式启动序号以 CLAIM 为准。

## 双种子独立回放

[回执与核对范围](D00_REPLAY.md)。两个种子的独立 TRAIN 回放均完成 200 轮。共核对 8,400 步原生增强与曝光预算，四个极值批次一致。严格同源日程继续用于 T05、T08。完整训练结束后再逐行核对九个字段，区分独立供包一致性和检测性能。

## T02 与 T03 轮转

[执行窗口](D00_ROTATE.md)。T02、T03 与十个已结束工程任务共移除 83 项，逻辑 4,632,049,934 B，窗口实测净增 4,631,396,352 B。双索引与服务器回查通过。T02 的早期操作因目录占用停在移除前，本次重新测量净变化。保留最近两份恢复状态及两角色端点。

## T04 启动与累计计量

[累计记录](D00_ACCEPTANCE.md)。启动前 GPU 监督进程共用 3.820 小时。T04 从 E000 独立启动，用第 4/8 个名额。Windows 当前 25 包、4,954 个成员回查完成，未进行最终验收。

## T04 · Seed42 J1 SupCon 完成

[T04 独立验收](T04_RESULT.md)通过。Seed42 的 SupCon 相对 T02，MASTER Best Mask AP 降 1.230 pp 至 34.880%，Last 和末六点均降低。去 Tip 的 Best 高 0.222 pp，Box AP50–95 高 1.219 pp。125 TP 时误报 66→56。93 FP 上限内 TP 从 132 增至 138，Burn 21→22，corrosion 37→43。 这一种子支持等召回下减少误报。Burn 的 Mask AP 下降，tiny 仍为 3/31。93 FP 上限内总体命中组从 66 降至 63，收益并未覆盖更多组。保留两种方向的结果，T05 按冻结计划在此基础上加入严格同源 PCSS，第二种子独立复核。

## T05 · Seed42 J2 SupCon 与 PCSS 完成

[T05 独立验收](T05_RESULT.md)通过。Seed42 的 J2 联合 Best 和 Last 均为 E200，MASTER Mask AP 31.122%。J2 相对 J1 的 Best 为 −3.757 pp、去 Tip 为 −2.998 pp，末六点为 −3.971 pp。完整方法相对 J0 的 Best 为 −4.988 pp。 同为 125 TP，误报由 J1 的 56 增至 72。93 FP 上限内 J1→J2 总 TP 138→132，Burn 22→23，tiny Burn 仍为 3/31。corrosion 43→40，large 6→3，命中组从 14 降到 11。虽有局部收益，当前种子不支持额外加入 PCSS。独立回放 4,200 步一致，[三臂公平性](../../results/pcss_phase6b/d05/fairness01/FAIRNESS.json)通过。按原计划从 T06 开始 Seed142 的三臂，不据此重设系数或曝光。

## T06 · Seed142 J0 完成

[T06 独立验收](T06_RESULT.md)通过。Seed142 J0 的 MASTER 联合 Best 在 E180，Mask AP 34.055%。E200 为 34.184%，单独的 Mask 峰在 E190。与 Seed42 的同配置 J0 相比，联合 Best 相差约 2.05 pp，去 Tip 后只差约 0.20 pp。 本臂固定用作 Seed142 的 J0。125 TP 时误报 52 个，93 FP 上限内实际为 131 TP、85 FP，Burn 21/81，corrosion 38/109，其中 tiny Burn 3/31、large corrosion 2/19。跨种子差异只用来描述波动，T07 和 T08 分别按同种子比较。沿用联合 Best，不改用 E190 选模。

## T07 · Seed142 J1 SupCon 完成

[T07 独立验收](T07_RESULT.md)通过。Seed142 的 SupCon 相对 T06，MASTER Best 为 34.486%，变化 +0.431 pp。末六点 +0.568 pp，Last −0.448 pp。125 TP 时误报从 52 增至 85，93 FP 上限内总 TP 从 131 降至 127。 同一误报上限内 Burn 从 21 到 20，tiny 从 3 到 2。corrosion 从 38 到 36，large 从 2 到 4，腐蚀命中组数从 10 到 12。两个种子的 Best 和等召回误报变化方向相反。去掉 Tip 后两种子 Best 增量同向但较小。保持 T08 已通过 Smoke 的原配置，完成最后一次正式启动。

## T08 · Seed142 J2 SupCon 与 PCSS 完成

[T08 独立验收](T08_RESULT.md)通过。Seed142 的 J2 在 MASTER E195 取得联合 Best，Mask AP 31.114%。相对 J1，Best −3.372 pp，Last −2.618 pp，末六点 −3.639 pp。完整方法相对 J0 的 Best −2.942 pp。 93 FP 上限内 J1→J2 总 TP 127→118，Burn 20→23，tiny 2→3，corrosion 36→34。125 TP 时误报 85→124。[两种子三臂公平性](../../results/pcss_phase6b/d08/fairness01/FAIRNESS.json)与[全部八臂证据](../../results/pcss_phase6b/e00/evidence01/EVIDENCE.json)已核对。完整 PCSS 供包与独立 CPU 记录一致。八次下游名额已用完，正式训练结束，进入模型选择和交付。

## 交付候选

[选模冻结](E00_SELECTION.md)与[CPU 导出验收](E01_EXPORT.md)。T02 MASTER E175 已导出 FP32 ONNX。154 图全部通过，271 对掩膜在共用后处理下完全一致。Windows 独立恢复两个 J0 种子的四个 Best/Last 完整状态。仍待独立授权的端侧评估。
