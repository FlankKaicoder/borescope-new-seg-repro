# B04 PCSS · 回放复核与换配方接口

B04 的当前输出限于 TRAIN 监督审计。会改变模型参数的操作不在这些命令中。所有相对脚本名从工作树根调用，使用 Python 3.12 分析环境和 `-B`。下文把 Windows 私有归档中的 `exp18` 目录记为 `$X`，本轮 `$X/pcss-phase6-final-20261214` 记为 `$A`。输出位置须独立、未占用。所有身份清单、画板、逐例表、具体来源、逐步选择及完整候选只保存在私有盘。

## 既有 A0 材料

1. [screen.py](../../scripts/pcss_phase6b/b04/screen.py) 限定 TRAIN V1 和 ALIGNED 原配对身份，复用 [Phase 6A 筛查实现](../../scripts/pcss_phase6/coverage_pairs.py)。旧风险清单与已核准但未获得 Seed42 曝光者构成 73 项。以排序后的 521 个可信 Polygon 为序，用其是否在这 73 项中生成二进制串，再转换为十六进制私有范围参数。脚本同时核对两组成员集合的 SHA256。只读获准的派生 TRAIN 图像、同源 N 和两侧 Valid，禁止写回。私有 `b04/pairs.json` 以独立传输回执验证。
2. [bridge.py](../../scripts/pcss_phase6b/b04/bridge.py) 在固定环境复用原 CPU 原生实现。从受保护的有效 TRAIN 资产、封存回放读取。Seed42 通过 Phase 3 的 compact Trace 及实例变换逐格复算。Seed142 以原生 DataLoader 和相同的闭合匹配重算。对每个候选记录来源槽位、正 P3 格数、目标中心、背景中心、无效目标中心和该目标字节 SHA256。A0 的两个种子不因最终使用新配方而改写。
3. 运行 `python -B -m scripts.pcss_phase6b.b04.bridge --seed 42 --start 1 --end 1 --out <新目录>` 进行首轮检查。Seed142 额外提供 `--replay142 <历史Seed142封存目录>`。其余三个分片分别使用 `--start 2`、`--start 3`、`--start 4`，均配 `--stride 3 --end 200`。每片有独立目录，私有 `b04/bridge/s{seed}e{start}/` 保存 `geometry.jsonl.gz` 与 `PASS.json`。三个进程并行时每轮耗时之和不等于墙钟时间。父进程和单个子进程 RSS 峰值也不能简单相加为机器峰值。
4. 初次首轮运行触发 Matplotlib 删除自身新建字体缓存锁的守卫异常。观察器保持原始拦截并记录事件，定位后将新缓存字体预热置于原 guard 开始前，核实缓存目录属于本分片。正式回放仍在原 guard 内完成，仅接受所有事件为零的分片。首次历史解包扫描识别到 Seed142 包内额外 `sample-01` 的第 1 轮，因重复轮号停止。最终解包只读取正式清单下的 200 轮，未把临时记录并入。私有 `source01` 为中止现场，`source02` 为完成件。

以下命令按各阶段独立运行。已有输出只复核，不重复创建。首次生成的默认前缀对应本轮已用版本。复现至新位置时给 `evidence` 指定 `--name source03`，给 `audit` 指定 `--history source03 --name repeat01`。

```powershell
& $py -B -m scripts.pcss_phase6b.b04.evidence --exp18 $X
& $py -B -m scripts.pcss_phase6b.b04.audit --exp18 $X --seed 42
& $py -B -m scripts.pcss_phase6b.b04.audit --exp18 $X --seed 142
& $py -B -m scripts.pcss_phase6b.b04.closeout --exp18 $X
& $py -B -m scripts.pcss_phase6b.b04.closeout --exp18 $X --verify
```

只复验原始交付时使用最后一行。该命令重新绑定 A0 的原始回执、两种子候选、A 和目标身份、逐步预算、来源槽位和风险标记，核对已保存的匿名验证表。不重新计算新的重分配候选。仅查看某一既有种子时使用 `--single 42` 或 `--single 142`。

由公开汇总生成或复核图表时使用 `python -B -m scripts.pcss_phase6b.b04.figure`。图表按列独立比例尺显示，均从零开始。

## 复用到新配方

原生增强发生变化时，禁止套用已保存的 A0 步骤表。固定同一 TRAIN 人口，先从该配方当前种子的真实原生管线获得独立的 200 轮。A0 的低曝光参照保持 9 次。换配方仅沿用严格策略，不用新回放再次寻找曝光预算或筛选性能。

- `adapter.project_batch(prepared, index, step, seed)` 接收尚未解码 N 的 CPU 基准，输出一条当步候选、历史选择及目标摘要。步号从 1 开始，轮号及批号从 0 开始。固定 N 元数据与共同有效几何，不调用 GPU 或模型。上一行的 `prepared` 由原 `prepare_exposure` 传入。
- 完整清单由 [replay_s.ledger](../../scripts/pcss_phase6b/replay_s/ledger.py) 复核 200 轮，每轮 21 步。Windows 离线运行 `python -B -m scripts.pcss_phase6b.b04.build_plan --exp18 $X --native-root <已验真原生目录> --native-sha256 <源SEALED摘要> --name <独立批次>`。默认使用 B03 基准快照，仅适用于无新裁决回执的状态。已有回执需先完成审核汇总，改传 `--opinion <新汇总目录名> --opinion-sha256 <pcss_review摘要>`。出现历史已选位置的新禁用条件时会阻断供包，不得跳过禁用记录回退。初审 ACCEPT 不解除本轮自动告警冻结。
- 新目录的 `plan/SEALED.json` 绑定原生清单、配方、配对、审核表、逐轮及全程选择摘要。每轮独立核验文件字节、逐行语义及各步目标顺序，重新计算全程绑定后生成 `VERIFIED.json`。训练进程只可消费已独立验真的清单。首次或后续更换数据、审核或配方时重新核实资格，旧清单不自动继承。
- `adapter.read_plan_epoch(root, manifest_sha256, epoch)` 仅读 21 个顺序计划，与相同种子原生清单核对。供包入口 `adapter.rebind_batch(context, prepared, plan_row, seed=…, epoch=…, batch_index=…, assets=…, geometry=…)` 在隔离 CPU 工作者内借用历史稀疏 N 重放，临时替换匹配函数，离开作用域随即恢复。新的 `TruePlan` 只保存同源位置和 N 行映射，不含乱序供体。保持原生六张量、原目标、ROI/N 数、各类曝光与随机状态的适用检查。新目标逐个绑定当前回放，不要求与被替换实例有相同像素。
- E1 的 `identity_row` 专供原位置包与新适配器比较，已限制 E1 和原始选择。该探针不证明重排后的真实 N 支持、损失、反向、资源或恢复。真正启用前仍须在冻结配方完成相应工程验收。未完成双种子绑定和工程验收时，不对正式性能与硬件成本作结论。

## 夹具

给 `B04_FIXTURE_PARENT` 指定本轮私有 `b04` 目录，执行 `python -B -m unittest -v scripts.pcss_phase6b.b04.checks`。七项测试包括硬性禁用、初审无法解除风险、单步预算错配、跨步成对交换、N 槽去重、纯同源行映射，以及模拟 200 轮清单的读回与损坏拒绝。测试不调用训练、模型或服务器。
