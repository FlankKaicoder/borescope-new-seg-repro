# Phase 6A 数据与评价体系复核

**建议保留 V1 作为可追溯结果，先复核评价证据和标注规则，暂不启动 V2 训练。** 本轮检查了 822 张许可图像和 1,562 个 Polygon，没有发现专业 JSON 转为 YOLO 标签时的类别、顺序、坐标或数量偏差。主要风险来自验证场景集中、不同类的形态与尺度分布、局部语义和实例划分，以及模型对这些情形的适应性。现有记录无法给出这几项对 AP 的因果贡献比例。

[分布研究](DATASET_DISTRIBUTION_ANALYSIS.md) · [图像和标注审查](ANNOTATION_REVIEW_REPORT.md) · [辅助监督覆盖](PCSS_COVERAGE_ANALYSIS.md) · [评价可靠性](EVALUATION_RELIABILITY.md) · [版本建议](DATASET_V2_DECISION.md) · [论文逻辑](THESIS_RESEARCH_LOGIC.md)

## 1. 身份核实

| 范围 | TRAIN | VAL |
|---|---:|---:|
| 清单图像 / Polygon | 668 / 1,266 | 154 / 296 |
| 视觉组 / 其中多图组 | 632 / 18 | 89 / 36 |
| 多图组内图像 | 54（8.1%） | 101（65.6%） |
| 类别集合不同的组 / 图 | 4 / 13 | 7 / 24 |
| 仅类别计数签名不同的组 | 4 | 7 |
| 无 GT 图片 | 0 | 0 |

使用 [Phase 1 读取逻辑](../../tools/pcss_phase1/features.py) 中的 TRAIN 身份清单和 [H200 协议](../../configs/exp18/formal_h200/protocol.json) 中的 VAL 独立清单。两份 SHA256 分别以 `289848da`、`50e45615` 开头。严格验证哈希、成员路径、数量、图像 ID 和 SHA256 互斥后，按清单定位原始 PNG/JPG、同名 JSON、v1 标签及实际训练或验证副本。原始根目录没有被枚举。服务器只在内存读取、校验、回传。Windows TRAIN 图像复用本地缓存，逐个与原始文件和正式副本哈希对齐。VAL 图像通过只读流取回。

专业 JSON 由 [Exp01 转换函数](../../tools/dataset/build_dataset_v1.py) 同规则解析，宽高与实际解码相符。按专业顺序逐点去连续重复和重复闭合点，除以原宽高、保留 10 位小数，逐行比对已冻结标签。1 个冗余点按既有规则在内存中跳过，1,562 行全部相同。TRAIN 原始 JSON 的 SHA256 也匹配历史清单。VAL 独立清单未提供原 JSON 历史哈希，能证明当前 JSON 的训练相关内容与冻结标签相符，无法证明历史非标注字段逐字节不变。未回写任何文件。

七类固定为 0 Burn、1 Crack、2 Dent、3 Material missing、4 Tears、5 Tip curl、6 corrosion。保留原始大小写和专业名称。缺少可核验的专业判读手册，特别是边缘形变、材料损失和撕裂之间的判据，不能按外观自行补定义。

[白名单采集](../../scripts/pcss_phase6/collect.py) · [核验程序](../../scripts/pcss_phase6/identity.py) · [输入哈希与核验回执](../../results/pcss_phase6/quality/identity.json)

## 2. 清洗与来源控制

- [Exp00.2](../exp00_2_class_polygon_audit.md) 已完成 schema、几何合法性与尺寸审计。此次聚焦实际训练入口和专业标注的一致性。历史 [24 张无 JSON](../exp00_4_unpaired_image_review.md) 按既定协议排除，未访问、未视作正常样本。
- 历史 [Exp00.3](../exp00_3_duplicate_audit.md) 定义视觉指纹。[Exp00.5](../exp00_5_near_duplicate_conflict_review.md) 记录全库 22 个跨类分组，专业标签全部保留。[Exp01.1](../exp01_1_group_aware_split.md) 以 88 个近重复连通分量和单例作整组分配，[Exp01.2](../exp01_2_dataset_freeze.md) 冻结 v1。本轮未读其他划分的成员数据，也未对全库重做审计。
- 复用原 64 位 pHash 距离 ≤6、dHash 距离 ≤8、32×32 灰度相关 ≥0.98 三项联合判定，在许可集合重建 156 条边和 54 个多图连通组。加上单例，全部 721 组的成员与 TRAIN 身份清单、Exp02.2 独立 VAL 表一致。两集合没有同哈希图片或相交连通组。
- **真实来源独立性仍待核。** 对 668×154 对跨划分图像单看历史灰度条件，有 7 对达到 0.98，涉及 7 张 VAL、4 个 VAL 视觉组。最高 0.9969，其中 6 对还符合 dHash 条件，7 对均未通过 pHash 条件。目视可见构图、机械边缘或成排孔位相似，同时存在角度、缺口和亮度差别。低分辨率相关性受固定机械背景影响。保留为潜在同源线索，不认定物理重复或改变分组。设备界面偶有时间字符，欠缺连续采集链、设备与工件映射，不能据此恢复可靠 ID。

[跨划分聚合统计](../../results/pcss_phase6/quality/context.json) · [独立复算](../../scripts/pcss_phase6/context_audit.py)。私有 `context/cross_context.csv` 保留每张 VAL 的最高相关 TRAIN 及达到上述灰度条件的配对，`neighbors_01.jpg` 起按每个 VAL 组最高者展示。

## 3. 评价器和资产

| 可复用项 | 本轮验证及用途 |
|---|---|
| [Exp02.1 基线](../exp02_1_yolo11n_seg_640_baseline.md)、[Exp02.2](../exp02_2_baseline_size_error_audit.md) | 独立 VAL 的 296 条 GT 行可精确关联原序号、类别、组、原图栅格面积和固定点错误。保留早期验证损失非有限历史，单独用作诊断。 |
| [Exp03](../exp03_low_conf_fast_repro.md) | 该基线在 0.25 时 123 TP、99 FP。0.005 时 4,569 FP、92 FN。其阈值扫描能解释历史置信度权衡，不能移植到新架构。 |
| [Phase 1](../pcss_phase1/PHASE1_RESULTS.md) | 两份 ROI 表逐实例复用。连续面积与栅格面积分开。GT 探针不衡量候选检出，1.3 倍 ROI 短边不等于目标短边。 |
| [Phase 2](../pcss_phase2/PHASE2_RESULTS.md)、[3](../pcss_phase3/PHASE3_RESULTS.md)、[4](../pcss_phase4/PHASE4_RESULTS.md)、[5](../pcss_phase5/PHASE5_RESULTS.md) | 14 臂 2,240 份正式主视图和 22 份附加端点回执逐份比对。可算同协议增量、敏感性、计数和数学界限，无法还原逐图 AP 输入。 |
| 配对与曝光 | 冻结可信候选 521，Seed42 曾入选 497，Seed142 曾入选 495。核对 4 臂共 16,800 步和冻结配对关联。仅 Seed42 有本轮完整逐格与局部 A/N 检查。 |

正式 Standard 为原生验证器，入口 conf=0.001，one-to-many NMS IoU=0.70。固定点另按 0.25、同类 IoU≥0.50 分别汇总 Box 与 Mask。原图填充面积按 TRAIN 四分位数分层，另保留连续面积、640 内容区、类内 P10，详见[分层定义](DATASET_DISTRIBUTION_ANALYSIS.md)。不混用原生 P/R、固定点和 Box 混淆矩阵。Phase 5 主矩阵 480 份，补充 λ12 后为 640 份。此前轮次的状态行保留历史含义。

## 4. 旧基线提供的独立交叉检查

依据 Exp02.2 固定点 GT 表，记录各组的 TP 数与支持数。对每个单位仅从计数中扣除该单位，再计算剩余 GT 的 Recall。图或组等权列为单位内 Recall 的算术平均。完整成员始终保持不变。

| Exp02.2 范围 | 命中 | 实例加权 | 每图等权 | 每组等权 | 逐组留一范围 |
|---|---:|---:|---:|---:|---:|
| 全部 | 123/296 | 41.55% | 49.88% | 47.58% | 39.63%–44.49% |
| tiny Burn | 5/31 | 16.13% | 31.06% | 30.00% | 10.34%–27.27% |
| tiny Dent | 24/26 | 92.31% | 91.30% | 94.70% | 90.48%–95.65% |
| corrosion | 37/109 | 33.94% | 17.44% | 19.09% | 25.30%–36.27% |
| large corrosion | 2/19 | 10.53% | 5.21% | 5.56% | 5.88%–11.76% |
| Tip curl | 2/3 | 66.67% | 66.67% | 50.00% | 0%–100% |

最大 corrosion 图在旧基线命中 16/26，扣除它会把该类 Recall 从 33.94% **降到** 25.30%。相反，tiny Burn 最大组命中 2/20，扣除后从 16.13% 升到 27.27%。密集场景可能向两个方向影响汇总。分组敏感性检查不提供删样依据。

旧基线 tiny Burn 的 26 个 FN 都有同类框但未达到定位条件。[历史代码](../../tools/evaluation/audit_baseline_errors.py) 按同类候选中 Mask IoU 最高者记录它的框重叠。全体 96 个低框桶里 60 个、其中 tiny Burn 26 个里 17 个记录为零。这并非遍历所有候选所得的最大框 IoU。候选也可能指向同帧其他目标，不能直接称为该实例已检出或将全部归因于回归精度。large corrosion 的 17 个 FN 中，10 个无同类候选、7 个框定位不足。跨类差异组命中 17/24，只有 1 次错类，尚无证据把整体瓶颈归结为组内标签分歧。场景和类别组成不同，该结果也不能证明标注无问题。

[留一与等权统计](../../results/pcss_phase6/quality/exp02_recall.csv) · [固定点错误与影像筛查交叉表](../../results/pcss_phase6/quality/exp02_errors.csv)。这组计算只适用于旧基线。YOLO26 同类困难在汇总上仍存在，不能迁移旧逐例身份或错误类型。
