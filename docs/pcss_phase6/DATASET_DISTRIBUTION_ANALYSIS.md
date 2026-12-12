# Phase 6A｜冻结数据分布与场景敏感性

**VAL 的 296 个实例来自 154 张图、89 个视觉组。** 同为历史 tiny，Burn 的 640 面积中位数只有 Dent 的约六分之一。大面积 corrosion 的 19 个实例分属 15 个视觉组，最终候选仅命中 1 个。这两处瓶颈需要分开处理。只用「小缺陷过多」或「某一张异常图」解释整体表现，会遗漏跨场景出现的大目标漏检。

本分析保留全部 TRAIN、VAL 实例。所有分组、分位数和等权统计用于描述分布。没有按模型误差选样，也未重算或替换官方 AP。

## 1. 数量和集中度

图像数按至少有一个该类实例计，视觉组数按至少有一张该类图像计。同一图或组可有多类。组沿用冻结近重复连通分量，单例自成一组。缺少真实发动机、工件或视频 ID，不能把组数直接解释为独立来源数。

| 类别 | TRAIN 实例 / 图 / 组 | VAL 实例 / 图 / 组 | VAL 单图最多 | VAL 前三图占比 | VAL 单组最多 |
|---|---:|---:|---:|---:|---:|
| Burn | 287 / 141 / 139 | 81 / 32 / 25 | 7 | 25.93% | 24 |
| Crack | 95 / 80 / 75 | 24 / 21 / 11 | 2 | 25.00% | 7 |
| Dent | 128 / 120 / 112 | 37 / 34 / 14 | 2 | 16.22% | 5 |
| Material missing | 184 / 154 / 150 | 32 / 29 / 19 | 3 | 18.75% | 7 |
| Tears | 45 / 45 / 43 | 10 / 10 / 6 | 1 | 30.00% | 3 |
| Tip curl | 27 / 27 / 18 | 3 / 3 / 2 | 1 | 100.00% | 2 |
| corrosion | 500 / 195 / 193 | 109 / 34 / 28 | 26 | 39.45% | 26 |
| 全部去重 | 1,266 / 668 / 632 | 296 / 154 / 89 | 26 | 14.53% | 26 |

![各类实例、图像与视觉组覆盖](../../results/pcss_phase6/distribution/coverage.png)

**近重复组占比不同。** TRAIN 有 18 个多图组，覆盖 54/668 图。VAL 有 36 个多图组，覆盖 101/154 图。含多类的图像分别有 80/668 和 7/154。近重复隔离降低了相似画面跨划分的风险，同一组中的构图和标签仍可能相关。Tip curl 的 3 张 VAL 图中 2 张在同组，不能将一次类别 AP 变化外推到广泛场景。

**平均密度接近，集中程度不同。** TRAIN 与 VAL 每图分别有 1.90、1.92 个实例，中位数均为 1。TRAIN 的 48 张、VAL 的 13 张图各有至少 5 个实例，分别覆盖 360/1,266 和 99/296 个目标。若只计同图至少 5 个 corrosion 的情况，则 TRAIN 为 29 图 230/500 个，VAL 为 6 图 58/109 个。VAL 前三图已有 26 + 10 + 7 = 43 个 corrosion。实例级漏检数量可能随少数密集图明显变化。

按每组占该类实例的比例 `p_g`，集中度倒数 `1 / Σ p_g²` 在等规模时等于实际组数。VAL Burn 为 8.60，corrosion 为 11.07，Tip curl 为 1.80。该值描述权重集中度，不估计独立样本量。

![每图实例密度与类内实例集中](../../results/pcss_phase6/distribution/density_concentration.png)

[类别支持度与集中度](../../results/pcss_phase6/distribution/class_support.csv) · [逐密度频数](../../results/pcss_phase6/distribution/density.csv) · [图像与组统计](../../results/pcss_phase6/distribution/population.csv)

## 2. 三种尺度口径

1. **原图连续面积**。冻结 YOLO 顶点乘原宽高，鞋带公式求 Polygon 面积。相对面积除以原图像素数。轴对齐框长宽比取长边除短边，填充率为 Polygon 面积除以框面积。其补数是框内非本实例比例，其中可含其他缺陷，不能直接当作已确认的正常背景。
2. **640 连续面积及短边**。依照 [Phase 1 几何](../../tools/pcss_v04/geometry_audit.py)，按长边 640 等比缩放，使用取整后的内容宽高分别还原两轴比例。面积复用 [Phase 1 探针](../../tools/pcss_phase1/probe.py) 的 `polygon_area_px2_640`，与原图双精度几何独立对照，1,562 个实例最大绝对差 0.01046 px²。短边用目标本身的轴对齐框。旧表的 `roi_short_side_px_640` 来自 1.3 倍扩展、内容裁剪后的 ROI，另行保留。
3. **正式评价分层**。复现 [Exp02.2](../../tools/evaluation/audit_baseline_errors.py) 与 [固定点评价](../../tools/exp14/a11_full_eval.py) 的原图栅格化。归一化坐标取 float32，乘 W−1、H−1，按最近整数取整，恰居中时取偶数后以 OpenCV 填充，计数再除以 WH。TRAIN 全体实例 Q25、Q50、Q75 复算为 0.201968%、0.736497%、2.920928%，完整精度与冻结值一致。边界值归较小档。VAL 全部 296 条的栅格比例、类别和组号与 Exp02.2 逐例一致。tiny、small、medium、large 的 TRAIN 计数为 317、316、316、317，VAL 为 103、76、62、55。

下表为实例级中位数。各列独立计算。640 面积和短边分别使用 px²、px。实际输入分辨率、成像距离和缺陷物理尺寸之间没有标定关系。

| 类别 | 原图面积 TRAIN / VAL | 原图相对面积 TRAIN / VAL | 640 面积 TRAIN / VAL | 640 短边 TRAIN / VAL | 框填充率 TRAIN / VAL |
|---|---:|---:|---:|---:|---:|
| Burn | 10,358 / 4,477 | 3.031% / 1.765% | 8,613 / 4,477 | 106.7 / 57.9 | 50.6% / 55.2% |
| Crack | 908 / 2,042 | 0.178% / 0.388% | 517 / 1,191 | 24.3 / 75.5 | 37.3% / 10.5% |
| Dent | 312 / 256 | 0.167% / 0.134% | 513 / 410 | 24.3 / 21.0 | 65.7% / 60.6% |
| Material missing | 4,661 / 1,182 | 1.189% / 1.026% | 3,545 / 3,152 | 66.9 / 62.3 | 60.6% / 66.2% |
| Tears | 872 / 380 | 0.788% / 0.344% | 2,421 / 1,056 | 64.1 / 42.8 | 49.8% / 49.2% |
| Tip curl | 2,960 / 3,347 | 0.635% / 0.679% | 1,773 / 1,895 | 56.4 / 61.1 | 48.0% / 47.9% |
| corrosion | 1,734 / 1,184 | 0.475% / 0.347% | 1,458 / 1,066.5 | 39.1 / 32.9 | 60.0% / 59.7% |

![各类别按划分比较的面积、框短边与填充率](../../results/pcss_phase6/distribution/scale_shape.png)

[原图及 640 统计量](../../results/pcss_phase6/distribution/geometry_quantiles.csv) · [全量尺度分层](../../results/pcss_phase6/distribution/relative_size.csv) · [几何筛查规则与计数](../../results/pcss_phase6/distribution/geometry_flags.csv)

## 3. Burn 小实例的来源

按 TRAIN Burn 的 640 面积第 10 百分位 447.5392 px²，严格小于阈值的实例在 TRAIN 有 29 个，在 VAL 有 31 个。对应 Q25 分别为 2,514.52、73.80 px²。小面积集合与正式 tiny 在 VAL 逐例相同，在 TRAIN 只重合 28 个。跨报告引用时须保留定义。

| 统计单位 | TRAIN | VAL |
|---|---:|---:|
| 按实例计数 | 29/287，10.10% | 31/81，38.27% |
| 含小实例的图 / 含 Burn 的图 | 13/141 | 11/32 |
| 含小实例的组 / 含 Burn 的组 | 11/139 | 7/25 |
| 含 Burn 图像内的小实例比例，再对图像等权平均 | 4.98% | 20.40% |
| 含 Burn 各组内的小实例比例，再对组等权平均 | 4.23% | 13.66% |
| 每次从统计量中留出一个视觉组，其余实例加权占比范围 | 6.23%–10.39% | 19.30%–40.26% |

VAL 的 31 个小实例中，25 个集中在 5 图，20 个来自同一视觉组。等权统计后差距缩小。即使检查所有单组留一情形，VAL 最低比例仍高于 TRAIN 最高值。这个计算只检验构成敏感性，没有生成新划分或新的性能指标。

**原图规格与内容同时变化。** VAL 的 31 个小 Burn 中有 23 个来自 640×352 原图，等比填充至 640 时无需下采样。该规格内小实例在 TRAIN 有 23/64，在 VAL 有 23/35。将 TRAIN 在各原图规格内的小实例比例按 VAL Burn 的对应实例占比加权，得到 18.95%，介于实际 10.10% 和 38.27% 之间。余下 19.32 pp 是同规格内的分布差异。分解依赖所用权重，原图规格并不标识设备、批次或病灶成因。

[按类小面积分布与留一结果](../../results/pcss_phase6/distribution/lower_tail.csv) · [各分辨率的实例、图、组](../../results/pcss_phase6/distribution/frame_sizes.csv) · [按原图规格直接标准化](../../results/pcss_phase6/distribution/frame_mix.csv)

## 4. 几何形态与特征层

短边除以步长，面积除以步长平方，得到几何跨度和面积相当的网格数。统计严格小于一步长前将短边四舍五入至 10⁻⁶ px，以免十位归一化标签的舍入改变恰好对齐的边界计数。表中依次对应 640 输入下的高分辨率特征（P2 或 Proto.cv2）、P3、P4、P5。几何指标不能确定特征是否响应，也不能说明标注语义是否正确。

| VAL 类别 | 实例 | 短边 < 4 | < 8 | < 16 | < 32 | 原图长宽比中位 | 框内非本实例中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Burn | 81 | 2 | 22 | 28 | 30 | 1.70 | 44.8% |
| Crack | 24 | 0 | 0 | 1 | 2 | 1.54 | 89.5% |
| Dent | 37 | 0 | 0 | 10 | 34 | 1.33 | 39.4% |
| Material missing | 32 | 0 | 0 | 1 | 7 | 1.49 | 33.8% |
| Tears | 10 | 0 | 0 | 1 | 4 | 1.58 | 50.8% |
| Tip curl | 3 | 0 | 0 | 0 | 0 | 1.38 | 52.1% |
| corrosion | 109 | 0 | 1 | 13 | 51 | 1.57 | 40.3% |

- **相同 tiny 档内的尺度仍不匹配。** Burn、Dent、corrosion 的 640 面积中位数为 37.87、240.58、311.92 px²，短边为 7.04、18.51、18.00 px。按 P3 步长 8 计，面积相当于 0.59、3.76、4.87 个网格。31 个 tiny Burn 有 19 个面积小于 64 px²，另外两类合计 62 个 tiny 中没有一个小于该值。跨类召回差异不能视作控制了尺度的比较。
- **Crack 的框很难描述局部宽度。** TRAIN 有 24/95 个框长宽比至少为 5，VAL 为 0/24。框填充率低于 25% 的比例却从 32/95 升至 22/24。960×720 原图的 Crack 在两个划分都全部低于这一填充率，实例份额从 15/95 升至 16/24。建议连同斜向、弯曲、跨越长距离的低填充目标复核。只按轴对齐长宽比筛细长目标，会漏掉这些候选。
- **大面积与弥散外观需分开。** VAL large corrosion 的 640 面积和短边中位数约为 23,659 px² 和 159.1 px。19 个中有 6 个框填充率不足一半。大范围低填充可用于挑选人工复核对象，真正的边界清晰度、是否属同一实例仍需阅图。该类 medium 档的填充率中位数也仅 40.8%。

[各划分、类别、面积档和特征步长明细](../../results/pcss_phase6/distribution/feature_resolution.csv)

## 5. 缺少逐图预测时，哪些误差结论仍可确定

使用 [Phase 5 的尺寸汇总](../../results/pcss_phase5/seed42_h200_20261210/val_sizes_by_span.csv)，限 YOLO26 Seed42 MASTER one-to-many E200 Standard 内的固定统计点，conf ≥ 0.25、同类 Mask IoU ≥ 0.50。下表列 PCSS λ24。每行只在该类该尺度内计算「全漏组」。

| 分层 | TP / GT | 图 / 组 | 全漏组数可行范围 | 各视觉组召回率等权平均的可行范围 |
|---|---:|---:|---:|---:|
| Burn tiny | 2 / 31 | 11 / 7 | 5–6 | 1.43%–28.57% |
| Dent tiny | 19 / 26 | 23 / 11 | 0–5 | 50.00%–86.36% |
| Material missing small | 0 / 9 | 8 / 6 | 6 | 0% |
| corrosion tiny | 11 / 36 | 15 / 13 | 2–12 | 7.05%–64.10% |
| corrosion medium | 2 / 18 | 16 / 13 | 11–12 | 7.69%–15.38% |
| corrosion large | 1 / 19 | 16 / 15 | 14 | 2.22%–6.67% |

**计算原理。** 对某一分层，设 G 个组各有 nᵢ 个 GT，总 TP 为 T，组内未知 TP 为 tᵢ。只要求 0 ≤ tᵢ ≤ nᵢ、tᵢ 取整数且 Σ tᵢ = T。至少 max(0, G−T) 个组全漏。将 T 个命中从容量最大的组开始依次填满，可得到最少命中组数和最多全漏组数。各组等权召回均值为 Σ(tᵢ / nᵢ) / G。每多 1 个命中带来的贡献与组容量成反比，因此从大到小分配得到下界，从小到大得到上界。已通过 [1,385 种小规模整数枚举检查](../../scripts/pcss_phase6/distribution_checks.py)。

**可判定的范围。** 即使 2 个 tiny Burn 命中都落在最大组，该组仍至少漏掉 18/20。反过来，即使 2 个命中都在组外，组外 11 个小 Burn 也至少漏掉 9 个。large corrosion 至少有 14 个组在这一档完全没有命中。这证明固定点漏检跨越多个可核验的视觉组。区间仅由已知总量和组容量约束，无法识别真实命中图像。它们没有概率覆盖含义，也不能替代 AP 重算、模型间逐图配对或随机种子复验。

![固定点实测实例召回及视觉组等权召回的数学界限](../../results/pcss_phase6/distribution/group_bounds.png)

[全部类别与尺度的图像和视觉组界限，含 J0、J1、PCSS](../../results/pcss_phase6/distribution/val_fixed_bounds.csv) · [评价可靠性](EVALUATION_RELIABILITY.md)

## 6. 复现与交付

[输入哈希、核验结果和环境](../../results/pcss_phase6/distribution/verification.json) · [历史 VAL 提取](../../scripts/pcss_phase6/distribution_val_groups.py) · [标注与分组核验](../../scripts/pcss_phase6/identity.py) · [统计](../../scripts/pcss_phase6/distribution.py) · [作图](../../scripts/pcss_phase6/distribution_figures.py)

在新的私有目录运行，保持历史和本次结果只读。以下 PowerShell 变量分别指向历史 evaluation 归档目录、Phase 1 的 probe-01/results、经授权的独立白名单副本、新私有根目录和空白公开输出根目录。使用同一 Python 环境，需有 NumPy、Matplotlib、OpenCV、Pillow 和中文字体。

```powershell
python scripts/pcss_phase6/distribution_val_groups.py --evaluation $evaluation --roi $roi --private "$private/distribution"
python scripts/pcss_phase6/identity.py $inputs "$private/distribution/val_gt_instance_audit.csv" "$private/identity" "$public/quality"
python scripts/pcss_phase6/distribution_checks.py
python scripts/pcss_phase6/distribution.py --roi $roi --geometry "$private/identity/geometry.csv" --private "$private/distribution" --output "$public/distribution"
```

私有归档的 `distribution/` 下保留核验后的原始历史 VAL 表、`instances.csv`、`images.csv`、`groups.csv` 和执行日志。公开 [结果目录](../../results/pcss_phase6/distribution/) 仅含汇总、核验回执及 PNG、矢量 PDF 图。
