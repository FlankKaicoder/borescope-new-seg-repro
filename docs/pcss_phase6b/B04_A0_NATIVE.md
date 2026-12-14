# B04 · A0 原生双种子严格同源计划

2026-12-15 · Windows 离线复核 · `PASS_OFFLINE_ONLY`

两个种子在新原生 TRAIN 账本上重建的严格计划，逐步复现了[前次 A0 审计](B04_PCSS_EXPOSURE.md)的严格选择。共核对 8,400 步、201,827 个候选位置。原生张量与增强轨迹摘要、有序候选、原配对、严格选中实例的次序、图像槽位和逐个目标摘要均无差异。

沿用 [Recipe-S](B04_PCSS_RECIPE_S.md) 使用的 [build_plan](../../scripts/pcss_phase6b/b04/build_plan.py) 和固定 9 次低曝光参照。两个种子的 A0 实测第 10 百分位也是 9。只求解[逐步严格策略](B04_PCSS_PROTOCOL.md)，未运行新的全局重排，未迁移 S 的选择位置。本次未在服务器上供包，未做 GPU 前向、反向、训练、评价或部署测试。

## 与旧 A0 对照

| 全程计数 | 42 原配对 | 42 严格 | 142 原配对 | 142 严格 |
|---|---:|---:|---:|---:|
| 候选机会 | 100,867 | 100,867 | 100,960 | 100,960 |
| ROI / N 图像 | 22,437 / 20,470 | 22,437 / 20,470 | 22,618 / 20,681 | 22,618 / 20,681 |
| 活跃步 / 总步 | 3,901 / 4,200 | 3,901 / 4,200 | 3,930 / 4,200 | 3,930 / 4,200 |
| 实例 / 图像 / 代理来源组 | 497 / 334 / 316 | 519 / 345 / 327 | 495 / 332 / 314 | 520 / 345 / 327 |
| 自动风险项曝光 | 1,875 | 1,875 | 1,929 | 1,929 |
| 低于 9 次的实例 | 68 | 15 | 69 | 11 |
| tiny Burn 次数 / 实例 / 来源组 | 28 / 3 / 3 | 60 / 8 / 4 | 39 / 3 / 3 | 71 / 8 / 4 |
| corrosion 实例 / 来源组 | 195 / 72 | 199 / 72 | 195 / 72 | 200 / 72 |
| corrosion 最大组占比 | 5.67% | 6.65% | 5.84% | 6.70% |

Seed42 在 326 步调入、调出各 338 个 ROI，其中 263 步更换了 N 来源，换入、换出各 272 个图像位置。Seed142 在 312 步调入、调出各 325 个 ROI，其中 254 步更换了 N 来源，换入、换出各 266 个位置。两边逐步 ROI、N 和各类次数差均为零。相同预算下监督像素总量仍会变化。

[两种子共同覆盖](../../results/pcss_phase6b/b04/cross_seed.csv)从 494 个实例增至 519 个。tiny Burn 新增 5 个实例均来自同图，corrosion 来源组未增加且最大组占比上升。曝光覆盖不能替代独立样本数量或性能证据。

**B03 边界。** 两份计划生成前后及独立核对时，返回目录含隐藏项均为空。基准快照 SHA256 为 `d80aa230cf930ee0acd0a71f47c590c9b4e7521d1e0e78ed3fde58d8806c3072`。521 项仍为未审，自动风险项原位冻结。按已核对的[来源邻接统计](../../results/pcss_phase6b/b04/source_adjacency.csv)，调入 ROI 中分别有 66、71 个与风险项同图。自动标记不能代替人工否决，未审项不能据此宣称高质量。若出现新回执，先核对准入和禁用名单，禁止通过回退旧计划重新使用已禁用位置。

## 峰值检查位置

按全程最大 ROI、最大 N 分别选取。并列时优先选择另一维负载更高的一步，再取较早步号。[peak.boundary](../../scripts/pcss_phase6b/b04/peak.py) 已在本地核对四处原生清单、计划、步骤及预算，各批均为 32 张 A 图。下表步号、轮次、批次均从 1 起。

| 种子 | 步号 | 轮次 / 批次 | ROI / N | 后续入口附加参数 |
|---|---:|---:|---:|---|
| 42 | 355 | 17 / 19 | 18 / 16 | `--step 355 --expect-slots 16` |
| 42 | 2129 | 102 / 8 | 25 / 14 | `--step 2129 --expect-rois 25` |
| 142 | 901 | 43 / 19 | 22 / 15 | `--step 901 --expect-rois 22` |
| 142 | 1157 | 56 / 2 | 17 / 16 | `--step 1157 --expect-slots 16` |

Seed42 的 U3120 同为 16 N，只有 16 ROI。Seed142 的 U2031 同为 22 ROI，只有 10 N。各维峰值不保证涵盖最高显存组合。真实同源 N 供包与梯度、显存、恢复仍以相应独立回执为准。

## 清单、结果与复核方法

Windows 本轮私有目录中，种子对应 `b02/rs_a0_42_merged01`、`b02/rs_a0_142_merged01`。新计划在 `b04/a0_seed42_01/plan` 和 `b04/a0_seed142_01/plan`，每个目录有 200 个压缩成员、200 份逐轮回执及 1 份清单。传输和供包核对下表中的原生及计划两份 `SEALED.json` 的文件 SHA256。

| 种子 | 原生清单 SHA256 | 计划清单 SHA256 |
|---|---|---|
| 42 | `65f44b4939fd73293764f6887c32923ebfa2c6753d5b9215ecd350e05d47d4fc` | `2e0230544cc6e958606a73f315af5fa39acf5be0ef7e72717ced207585c3d433` |
| 142 | `f2bf99c503f213045d4acc0e1109d5357bba40e72ea35d7d1c2b1f8ac4ccc6a2` | `532bacb5e78b1bfd2f68707d484775eda88c200cbd46cae22b3ecdaaa4475c56` |

| 种子 | 独立核对 | 生成回执 | 总预算 | 各类及尺度 |
|---|---|---|---|---|
| 42 | [CHECKED](../../results/pcss_phase6b/b04/a0_native_42/CHECKED.json) | [VERIFIED](../../results/pcss_phase6b/b04/a0_native_42/VERIFIED.json) | [预算表](../../results/pcss_phase6b/b04/a0_native_42/budgets.csv) | [分层表](../../results/pcss_phase6b/b04/a0_native_42/by_class_scale.csv) |
| 142 | [CHECKED](../../results/pcss_phase6b/b04/a0_native_142/CHECKED.json) | [VERIFIED](../../results/pcss_phase6b/b04/a0_native_142/VERIFIED.json) | [预算表](../../results/pcss_phase6b/b04/a0_native_142/budgets.csv) | [分层表](../../results/pcss_phase6b/b04/a0_native_142/by_class_scale.csv) |

1. 按[复现说明](B04_PCSS_REPRODUCE.md)用独立新目录运行 `build_plan`。生成器按原生配方逐轮验真，生成清单后重新读回全部步骤与目标。
2. 本次另在 Windows 中调用 [audit.bind](../../scripts/pcss_phase6b/b04/audit.py) 复查旧四分片，按[既有回执](../../results/pcss_phase6b/b04/verification.json)核实旧计划。逐批将 `build_plan.bind_native` 生成的对象及候选顺序与旧分片比较。按原生顺序取出原配对及严格选择的实例、槽位和目标摘要，逐项与旧私有日程对照。逐轮检查新计划回执与清单条目相符。
3. [bind_candidate_plan](../../scripts/pcss_phase6b/b04/schedule.py) 的输入含来源身份。使用旧回放包摘要和新原生配方摘要分别复算，均匹配各自封存值。两种结果写在 `CHECKED.json` 的 `historical_binding_sha256` 和 `native_binding_sha256`。供包的 `--plan-sha` 必须使用上表计划清单的文件摘要。
4. 旧表剔除未重算的 `global_once` 后，每个种子的 5 行预算、200 行分层与新表逐行一致。公开结果仅含汇总、摘要和峰值位置。逐实例、交换记录和训练计划均留存私有目录。
