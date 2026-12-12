# Phase 6A 评价可靠性与错误分析

**本轮能确认收益依赖比较对象和评价口径。** YOLO11 在 H200 两个种子的终点，完整方法相对 SupCon 单独使用均有正增量。相对原生模型则一正一负。YOLO26 的完整方法在同架构 Best 提高 0.54 pp，排除 Tip curl 后变为 −0.20 pp，固定置信度下少了 23 个 FP，也少了 7 个 TP。现有证据不足以证明可靠的普遍提升。Phase 5 科研审计仍待独立判断。

## 1. 证据范围与可计算边界

只读核验 Phase 2 至 5 的正式运行目录、VAL 及 one-to-one 端点文件清单，并与 Windows 各臂归档成员清单和验真记录比较。14 臂的 2,240 份主视图与 22 份额外 one-to-one 回执逐份 SHA256 一致，均有相同冻结 VAL 身份和评价器指纹。主视图的 Box、Mask AP50–95、检查点与角色状态摘要也与仓库轨迹一致。核对范围为成员清单、回执、论文补充证据和汇总表，未重新解压校验全部训练权重。[证据清单](../../results/pcss_phase6/evaluation/inventory.csv) · [验证摘要](../../results/pcss_phase6/evaluation/verification.json)

| 来源 | 唯一正式臂 | 主视图回执 | one-to-one 回执 |
|---|---:|---:|---:|
| Phase 2 · C0–C4 | 5 | 800 | 0 |
| Phase 3 · J0 | 1 | 160 | 0 |
| Phase 4 · Seed142 | 4 | 640 | 0 |
| Phase 5 · 原三臂与 λ12 | 4 | 640 | 22 |

[正式评价代码](../../tools/exp18/formal_v2_outputs.py) 的 SummaryStats 逐图计算并汇总。历史代码虽有 [PredictionWriter](../../tools/exp18/validation.py)，正式路径保留的是上述汇总，save_json 和 save_txt 均关闭。归档未发现可还原逐图置信度、预测类别、GT 关联及 10 个 IoU 阈值匹配状态的成套记录。[论文曲线](../../results/pcss_phase5/seed42_h200_20261210/selected_val/PAPER_VAL.json) 只有一个完整方法检查点的插值结果和 Box 混淆矩阵。Exp02.2 的逐例错误来自另一基线，本节仅复用其 VAL 成员、类别、分组和面积信息。另见[旧基线固定点留一分析](DATASET_QUALITY_AUDIT.md)，不把历史错误类型转给 Phase 5。

**因此没有对 Phase 2–5 执行逐图配对 AP、逐图或逐组删一影响、AP Bootstrap 区间、等召回的 FP 或等精度的召回比较。** 不能从单臂插值曲线、类级 AP、固定点计数或相关的多个 Epoch 反推这些结果。以下均为历史汇总的重新计算或数学界限。本轮新增推理、训练和 TEST 访问均为零。

## 2. 模型选择和训练轨迹

使用 MASTER Standard。每臂从 40 个计划点按 Box AP50–95 与 Mask AP50–95 之和取 Best，同分取晚。Last 为 E200，后期为 E175 起每五轮共六点等权。Phase 2–4 保留原有 E200 主口径，统一 Best 用于描述模型选择。YOLO26 采用 one-to-many。表内为 Mask AP50–95 增量，单位 pp。六类只移除 Tip curl 的类别权重，不移除图像。

| 完整方法相对 | 架构 / 种子 | Best | Last | 后期均值 | 后期正向点数 | Last 六类 |
|---|---|---:|---:|---:|---:|---:|
| J0 | 11 / 42 | +2.51 | +2.54 | +2.48 | 6/6 | +2.85 |
| J0 | 11 / 142 | +0.53 | −1.91 | −0.08 | 2/6 | −0.31 |
| J0 | 26 / 42 | +0.54 | +0.54 | −0.33 | 4/6 | −0.20 |
| J1 / C0 | 11 / 42 | +0.82 | +1.50 | +0.53 | 5/6 | +0.93 |
| J1 / C0 | 11 / 142 | +3.48 | +1.56 | +1.99 | 6/6 | +0.43 |
| J1 | 26 / 42 | +0.10 | +1.31 | −0.41 | 3/6 | −0.03 |
| A-only / C1 | 11 / 42 | +4.92 | +4.13 | +3.99 | 6/6 | +2.39 |
| A-only / C1 | 11 / 142 | +3.44 | +1.85 | +2.25 | 5/6 | −0.18 |

同一 VAL 反复选择会使 Best 带有选择效应。YOLO26 完整方法和 J0 的 Best 都是 E200，J1 的 Best 是 E195。完整方法相对 J0 在 E180 低 2.86 pp，六点有四点为正也会出现负均值。这些点共享训练历程和 VAL，不能充当独立重复。YOLO11 Seed142 的 C2−C0 后期六类为 −0.18 pp，C2−C1 在 E200 六类同样为负。支持“两个种子的七类 E200 有增量”时应附上这些限制。

Seed42 的 YOLO26 J0 相对 YOLO11 J0，Best 提高 3.49 pp、后期提高 3.88 pp。两个架构完整方法间的 Best 差为 +1.52 pp。后者同时包含架构、原生头与损失、初始化及辅助监督交互差异。PCSS 的增量应在同架构与 J1 对照。E100 独立协议不并入本表。

![完整方法在后期六点相对 J0 和 J1 的增量](../../results/pcss_phase6/evaluation/late_steps.png)

[完整端点](../../results/pcss_phase6/evaluation/endpoints.csv) · [15 组比较](../../results/pcss_phase6/evaluation/contrasts.csv) · [逐点增量](../../results/pcss_phase6/evaluation/late_trajectory.csv) · [矢量图](../../results/pcss_phase6/evaluation/late_steps.pdf)

## 3. YOLO26 E200 类别敏感性与错误

下表比较同一 Seed42 下 J0 与完整方法 λ24。AP 为 Mask AP50–95，固定点计数按同类 Mask IoU ≥ 0.50、置信度 0.25。Standard 的入口置信度为 0.001，再按 ≥0.25 过滤计算固定点。14 臂的 1,120 组同角色同轮 Standard 和独立 Fixed 回执中，固定点计数与分层召回逐项一致。原生曲线的 P/R 与此固定点分开。

| 类别 | GT | 类 AP 差 pp | 对宏均值贡献 pp | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Burn | 81 | −5.51 | −0.787 | 23→21 | 26→29 | 58→60 |
| Crack | 24 | +5.20 | +0.743 | 9→8 | 19→6 | 15→16 |
| Dent | 37 | +1.73 | +0.247 | 30→30 | 4→3 | 7→7 |
| Material missing | 32 | −2.96 | −0.422 | 18→14 | 6→2 | 14→18 |
| Tears | 10 | +0.003 | +0.0004 | 9→8 | 1→0 | 1→2 |
| Tip curl | 3 | +4.97 | +0.710 | 2→2 | 0→0 | 1→1 |
| corrosion | 109 | +0.34 | +0.048 | 34→35 | 37→30 | 75→74 |
| 全部 | 296 | +0.54 | +0.540 | 125→118 | 93→70 | 171→178 |

宏均值 34.39%→34.93%，六类 30.41%→30.21%，按 GT 支持量加权的类别 AP 为 23.21%→22.20%，后者仅作非标准描述。Tip curl 仅 3 例、2 个视觉组，且没有 PCSS 直接辅助监督。其贡献超过净增益。逐一移除类别时，移除 Crack 也会使差值变成 −0.24 pp，移除 Burn 得 +1.55 pp。增量由多类正负变化相抵，无法归因于一个类别。[全部单类敏感性](../../results/pcss_phase6/evaluation/class_sensitivity.csv)

- 固定点 Precision 57.34%→62.77%，Recall 42.23%→39.86%。若只用每个 FP 和 FN 的线性代价，增量成本为 7×漏检代价 − 23×误报代价。两类单次成本比临界值为 23/7 ≈ 3.29。此为 VAL 上的代数关系，实际风险取决于类别、严重度、连续帧与人工流程，不据此设部署阈值。
- Crack 的 FP 减少 13 个，同时 TP 减少 1 个。Tip curl 的三个固定点计数均未变化。两类 AP 提高无法证明固定点多检出实例。相对 J0，七类 AP50 差 +1.15 pp，其他九个 IoU 的 AP 均值差 +0.47 pp。相对各自 Best 的 J1，两项为 +1.83、−0.09 pp，后者用 (10×AP50–95 − AP50)/9 得到。不能从它判断边界是否改善。
- 固定点 Box TP 从 131 降到 123，Mask TP 从 125 降到 118。二者独立匹配，差 5 个不等价于 5 个边界错误。现有[原生混淆矩阵](../../results/pcss_phase5/seed42_h200_20261210/selected_val/val_box_confusion.csv)仅对应完整方法，使用 Box、conf > 0.001、IoU > 0.45。296 个 GT 中 198 个同类匹配、56 个异类匹配、42 个无匹配。真 Dent 判成 Material missing 有 7 例，逆向 5 例。真 Burn 判成 corrosion 有 9 例，逆向 8 例。未匹配预测 13,081 个，包括低分候选、重复及定位失败等可能，不能当成已证实的背景误报或漏标。[按类计数](../../results/pcss_phase6/evaluation/box_error_counts.csv)

## 4. 类别、尺度和场景能解释多少

分层按 [Exp02.2 延用的实现](../../tools/exp14/a11_full_eval.py)，归一化 YOLO 坐标乘原图宽高各减一，取整后 OpenCV 填充，多边形栅格像素数除以原图面积。以 0.201968%、0.736497%、2.920928% 为近似分界，等于精确边界归入较小档。与 640 连续面积、特征图像素、COCO 尺度分开。分层只比较固定点召回，不计算分层 AP。

![七类增量及完整方法分层 TP 与 GT](../../results/pcss_phase6/evaluation/class_size.png)

[矢量图](../../results/pcss_phase6/evaluation/class_size.pdf) · [逐类四档原始计数](../../results/pcss_phase6/evaluation/size_sensitivity.csv)

完整方法在 tiny、small、medium、large 四档为 35/103、40/76、30/62、13/55。相对 J0 依次多 1、少 5、少 2、少 1 个 TP。tiny corrosion 从 5/36 提至 11/36，其他三档合计从 29/73 降至 24/73。tiny Burn 从 4/31 降至 2/31，同档 Dent 仍为 19/26。该档中 Burn 与 Dent 的 640 连续面积中位数分别为 37.87 和 240.58 px²，跨类对比仍混有尺度差异。Material missing 在 tiny 和 small 合计 0/12。Burn 与 corrosion 共占 134/178 个 FN。优先复核这两类极端尺度及相似类别的实例定义，也需保留本就难辨的真实场景。

**汇总仍能给出不依赖独立性假设的计数界限。** 每个类别×尺度单元中有 n 个 GT，J0 和完整方法各命中 x、y 个，新增命中介于 max(0,y−x) 和 min(n−x,y)，丢失命中互换 x、y。28 格求和得到新增 7–67 个，丢失 14–74 个，两者净差固定为 −7。不能确定具体目标或其置信度变化。[TP 变化界限](../../results/pcss_phase6/evaluation/tp_change_bounds.csv)

按 GT 计数选前 3 或前 5 图及视觉组，末位并列全部纳入。每格若有 m 个 GT 属于该子集、全格有 t 个 TP，则子集 FN 在 max(0,m−t) 到 min(m,n−t) 之间。另对单位容量降序累计，首次足以容纳全部 FN 的单位数给出至少一个漏检的图数或组数下界。跨档相加时采用保守容量界。

- tiny Burn 的前五图有 25 例，至少漏 23 个。最大视觉组有 20 例，至少漏 18 个，组外 11 例仍至少漏 9 个。单个集中场景解释不了全部低召回。
- corrosion 前三图有 43 例，分档后这三图的 FN 在 11–40 个之间，其他图至少漏 34 个。large corrosion 19 例分布于 16 图、15 组，只有 1 个 TP，可知至少 15 图、14 组出现漏检。

[多图与多组计数界限](../../results/pcss_phase6/evaluation/fn_concentration_bounds.csv) · [存在漏检的单位数界限](../../results/pcss_phase6/evaluation/fn_affected_units.csv) · [单组、等组权和全漏组界限](DATASET_DISTRIBUTION_ANALYSIS.md)

## 5. 冻结模型的抽样敏感性预案

按 GT 历史成员表核验，154 张 VAL 图对应 89 个视觉代理组。等概率有放回抽取 N 个单位，某类覆盖 k 个单位时，整轮缺该类的概率为 ((N−k)/N)^N。对类别并集用容斥公式计算。下表为仅依据成员关系推导的**精确缺类概率**，AP 置信区间仍需逐图预测。

| 抽样单位 | Tip curl 缺失 | 七类至少缺一类 | 指定六类至少缺一类 |
|---|---:|---:|---:|
| 89 个组 | 13.228% | 13.407% | 0.201% |
| 154 张图 | 4.833% | 4.837% | 0.003% |

[各类支持与缺失概率](../../results/pcss_phase6/evaluation/sampling_support.csv)

若独立授权补评，主分析按组，另按图复核，每种各 2,000 次，种子 20261213。所有臂共享抽样序列，组被重复抽中时完整复制组内所有预测和 GT。每次重跑原生全局排序及十阈值 AP，再做配对差。缺任一指定类的重复在对应宏均值记 NA，报告缺失数、有效数和有效重复的 2.5% 至 97.5% 分位数。六类与单类各用自己的有效集。另逐组及逐图留一删除并报告差值变化。只刻画给定冻结权重对现有场景组成的敏感性，不校正选模偏差、不能替代独立种子或真实来源外部验证。

## 6. 下一步最小 VAL 需求，未执行

[模型及完整 SHA256 清单](../../results/pcss_phase6/evaluation/replay_plan.csv) 已限定 YOLO26 Seed42，最低需要 J0 E200 和 PCSS λ24 E200 各一次 MASTER Standard one-to-many，共 308 图次。若要单独评价 PCSS 增量，加 J1 E195 一次，共 462 图次。不重选权重、不重训、不重跑所有轮次。YOLO11 的逐图结论需另补相应权重和兼容加载器。

[历史开销证据](../../results/pcss_phase6/evaluation/resource_evidence.json) 显示，三臂各 40 次正式 MASTER Standard 的 begin 至回执时间戳差中位数约 4.0 秒。该值只反映已加载状态下的历史评价窗口，不含冷启动、重建、逐图捕获与传输。原 PCSS 论文 CPU 复评在 P/R 和逐类等字段与正式回执不完全相同，状态 HOLD，同权重 CUDA 复评曾对齐。建议按原 CUDA 软件栈和同级单卡预留 10–20 分钟含校验与传输，实际依带宽和环境恢复而变。两份完整检查点约 101 MB，三份约 151 MB。按每图至多 300 个 160×160 二值掩膜打包估算，预测掩膜每臂约 148 MB 量级，实际受矩形输入和压缩影响。Windows 另预留 2 GiB 以上给私有导出、日志及重抽结果，CPU 重抽预留约 1 小时并以首批实测调整。上述为规划，未切换计费模式。

- [重评脚本](../../scripts/pcss_phase6/evaluation/replay.py) 默认仅打印计划。取得授权后从仓库根用 `python -B -m scripts.pcss_phase6.evaluation.replay` 运行，每臂传入独立的 `--arm-root`、历史 `--frozen-protocol`、未存在的独立汇总 `--output` 与 `--execute`。若从归档恢复，另指定 `--formal-exit`。沿用 Phase 5 只读 VAL 保护、权重身份及整份评价摘要校验。在原生同次前向内捕获图序、GT 序号、置信度、类别、原生 TP 矩阵、两类 IoU 和压位掩膜，核对两项完整 AP 后从二进制 stdout 直传 Windows 独立归档。接收端须用二进制管道和独占新文件，核验 stderr 的 SHA256，禁止文本重定向。
- [配对程序](../../scripts/pcss_phase6/evaluation/paired.py) 需要相同版本的原生指标实现和可读取私有导出的本地 CPU 环境。用 `python -B -m scripts.pcss_phase6.evaluation.paired` 运行，指定 `--gt`、`--j0`、`--pcss`、可选 `--j1` 和独立私有目录 `--out`。复核完整 AP、GT 及图序后再重抽。匹配矩阵支持后续区分分类、定位、重复、掩膜边界和无明显 GT 邻近的候选。等操作点比较需另按每个可达的不同分数截断，重算原生同类匹配，在共同召回处比较 FP，在共同精度处比较召回，保留置信度并列，明确无共同点的情况，不能把插值当成实际计数。
- 本轮验证限于计划、空预测、重复预测、重复组及缺类传播的 [CPU 合成检查](../../scripts/pcss_phase6/evaluation/checks.py)。真实权重捕获和随后重抽未运行，不承诺端到端已通过。

## 7. 本次统计复现

[只读拉取程序](../../scripts/pcss_phase6/evaluation/fetch.py) 以二进制方式通过 SSH 送入远端 Python 的标准输入，依次传 Phase 2、3、4、5 主矩阵和 λ12 的运行根。只读取指定正式臂评价回执，压缩流保存于私有 `evaluation/formal.json.gz`，可直接使用保留的快照。以下命令以仓库根为工作目录，`$arc` 指向历史 exp18 归档，`$private` 指向本轮独立 Windows 归档，`$out` 为尚不存在的新目录，`$run03` 指向 Phase 5 三臂归档根。

```powershell
$g = Join-Path $private 'distribution/val_gt_instance_audit.csv'
$s = Join-Path $private 'evaluation/formal.json.gz'
python -B -m scripts.pcss_phase6.evaluation.audit --snapshot $s --archive $arc --gt $g --out $out
python -B -m scripts.pcss_phase6.evaluation.concentration $g $out
python -B -m scripts.pcss_phase6.evaluation.resource_evidence $run03 $out
python -B -m scripts.pcss_phase6.evaluation.plot $out
python -B -m scripts.pcss_phase6.evaluation.checks -v
```

[分析代码](../../scripts/pcss_phase6/evaluation/) · [公开结果](../../results/pcss_phase6/evaluation/) · [Phase 6A 协议](PHASE6_PROTOCOL.md)。本轮在独立目录再次生成 18 份表、图和核对文件，SHA256 均相同。完整日志与回执保留于私有归档。
