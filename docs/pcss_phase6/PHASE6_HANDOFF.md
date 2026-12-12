# Phase 6A 交接与验收入口

`PCSS-PHASE6A-AUDIT-20261213` · `CPU_AUDIT_COMPLETE_PENDING_INDEPENDENT_REVIEW`

工作分支 `codex/pcss-phase6-data-quality-thesis`，基线 `4db68fdb01130b6b353920d74fa6839af9226992`。2026-12-13 完成许可的 CPU 数据审计与研究建议。历史 Phase 1–4 沿用既有判断，Phase 5 与本次解释仍待独立科研审计。未进行正式训练、模型推理、数据修订、配对重建、服务器清理、模式切换、TEST 访问或论文仓库写入。

**建议保留 V1，优先补评价证据与专家盲审。** 固定 E100 SupCon 三对平均 +1.239 pp。YOLO11 H200 的 PCSS 相对 C0 两个七类终点 +1.50、+1.56 pp，相对 J0 为 +2.54、−1.91 pp。YOLO26 同架构完整方法 Best 比 J0 高 0.54 pp，比 J1 高 0.10 pp，去 Tip curl 后相对 J0 低 0.20 pp。只支持有条件的正向发现。保持两个方法章节，不增加新路线。

## 证据导航

| 文档 | 主要用途 |
|---|---|
| [协议](PHASE6_PROTOCOL.md) | 独立实验身份、只读边界、缺类规则 |
| [数据和评价体系](DATASET_QUALITY_AUDIT.md) | 白名单、JSON 逐行转换、来源组、历史基线的留一检验 |
| [分布研究](DATASET_DISTRIBUTION_ANALYSIS.md) | 类别、尺度、形态、密度、集中度、特征层和召回界限 |
| [图像与标注](ANNOTATION_REVIEW_REPORT.md) | 实看记录、局部对比、平移敏感性、复核问题 |
| [PCSS 覆盖](PCSS_COVERAGE_ANALYSIS.md) | 521 个可信候选、497/495 个曾曝光目标、四份训练账本与 A/N 风险 |
| [评价可靠性](EVALUATION_RELIABILITY.md) | 2,262 份回执、端点和固定点、AP 证据缺项、重评脚本与预算 |
| [V2 建议](DATASET_V2_DECISION.md) | 原数据补证、独立修订与后续最小矩阵 |
| [论文逻辑](THESIS_RESEARCH_LOGIC.md) | 六章叙事、反例、答辩问题与实机验证 |

**最关键的三个限制。** VAL 154 图实际只有 89 个视觉组，Tip curl 只有两个组。跨划分无符合历史联合规则的重复，仍有 7 对高灰度相关画面需核查来源。极小 Burn 和大面积 corrosion 具有不同的分辨率、标注与曝光难点。未发现足以重建 Phase 2–5 AP 的逐图记录，不能报告配对区间或等召回比较。两类漏检的规模也无法由单个密集场景解释。旧基线的逐图结果单列，不转移到新模型。

## 核验结果

原图和几何分析在独立目录重跑。公开质量表、八组统计图的格式、1,147 个实例面板、22 个近重复对照页、497 个 A/N 面板和 2,833 条审查页链接均已检查。两次逐例表有 6 个浮点梯度均值末位不同，最大绝对差 9.54×10⁻⁷。复核时仅对这四个梯度字段允许 10⁻⁶ 绝对差，其他字段精确比较。没有改变筛查、分组或汇总。首轮遇到两个无纯外环的 TRAIN Crack，重算后保留空值并列入复核，未舍弃实例。组容量界限通过 1,385 组穷举，评价脚本通过 3 项离线合成测试。

## 机器与归档

只读检查时服务器 CPU 可用，系统盘和数据盘分别余约 5.8、8.9 GiB。GPU 工具无执行权限，未推断实际挂载或调整计费。SSH 端口更换后通过已知相同 ED25519 密钥进行严格校验。服务器负载限于读取、内存校验和 CPU 统计，未写入审查资料。原图、原始 JSON 和私有结果仅在 Windows 本轮独立归档产生副本。

Windows 实验归档 `exp18/pcss-phase6a-audit-20261213/` 内，从 `README.md` 或 `review/index.html` 开始。`inputs04/` 是通过核验的限定副本，`identity/`、`distribution/`、`quality/`、`context/` 为逐例分析，`coverage/` 有 497 张配对审查图和复现说明，`evaluation/` 有只读快照、复跑和检查日志。`replication/` 是影像分析复跑，保留失败日志和早期草稿，勿将复跑重复计数。私有 `SHA256SUMS` 以该归档为根。公开[代码](../../scripts/pcss_phase6/)、[汇总表和八组 PNG/PDF](../../results/pcss_phase6/)与[公开清单](../../results/pcss_phase6/SHA256SUMS)以仓库为根，不含样本对照表。

## 复现

本轮 Windows Python 3.12.16、NumPy 2.5.5、OpenCV 5.1.0、Pillow 13.0.0、Matplotlib 3.11.2，使用 Windows Arial 和中文字体。统一从仓库根运行。下例中的 `$a` 是新的私有目录，`$pub` 是新的汇总根，`$evaluation` 和 `$roi` 分别指向历史 Exp00–12 的 results/evaluation 和 Phase 1 的 probe-01/results。若复用已封存的限定副本，直接指定 `$data`，跳过采集。使用已验证主机密钥，拒绝未知服务器。不得重用已存在的输出。

```powershell
$p = "scripts/pcss_phase6"
$data = "$a/inputs04"
python -B "$p/collect.py" $data --host $hostAlias
python -B "$p/distribution_val_groups.py" --evaluation $evaluation --roi $roi --private "$a/distribution"
$gt = "$a/distribution/val_gt_instance_audit.csv"
python -B "$p/identity.py" $data $gt "$a/identity" "$pub/quality"
python -B "$p/distribution_checks.py"
python -B "$p/distribution.py" --roi $roi --geometry "$a/identity/geometry.csv" --private "$a/distribution" --output "$pub/distribution"
python -B "$p/quality.py" $data "$a/identity" "$a/quality" "$pub/quality"
python -B "$p/context_audit.py" $data "$a/identity" "$a/quality" $gt "$a/context" "$pub/quality"
python -B "$p/review.py" $data "$a/identity" "$a/quality" "$a/review" "$pub/quality"
python -B "$p/quality_plot.py" $a "$pub/quality"
```

`collect.py` 可选 `--train-cache` 复用已有 TRAIN 图像，仍在两端核验哈希。`coverage/REPRODUCE.md` 在私有归档提供基于指定历史输入的命令，公开分析入口见[覆盖报告](PCSS_COVERAGE_ANALYSIS.md)。回执重统计和未来补评为两组独立脚本，见[评价报告](EVALUATION_RELIABILITY.md)。对本次发布物运行 `python -B scripts/pcss_phase6/verify_delivery.py`，具备本次完整私有归档时可再加 `--archive <归档根>`。SHA256 清单自身不计入清单，原有仓库的全局索引由 Git 追踪。

## 下一项独立决策

先决定是否授权 YOLO26 Seed42 J0 与 λ24 的两个 E200 MASTER Standard VAL，各一次，若要隔离 PCSS 加 J1 E195。原生逐图导出和共享重抽工具已经离线检查，尚未在真实权重上执行。并行准备专家对同部位、边界、实例粒度与独立来源的核对。第三方确认前不修订数据，仍不开放 TEST 或新训练。
