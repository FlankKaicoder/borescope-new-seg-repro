# 七类孔探缺陷分割离线证据包

建议从[中文主报告](REPORT.md)开始。组会讨论可以先看第 1、5、8 节。全量数据索引见[历史台账](HISTORY.md)和[配对附表](PAIRS.md)，方法备选见[候选设计](DESIGN.md)。[外部审查提纲](GPT_REVIEW.md)不含个人身份、原图和逐图记录。

## 范围与版本

本目录登记的是一次离线分析，没有新增训练实验编号、修改旧 registry 或改写冻结协议。历史基线为 fc40b93ef22577e672efc76793cbdf80fb28b1bf，分析独立分支为 codex/borescope-offline-evidence-review。只读取与 TRAIN、VAL 有关的既有证据。按原口径列入 77 条下游训练轨迹，计数依次为 Exp15–16 9、Exp18 3、Pilot 2、Phase 2–4 10、Phase 5 4、Phase 6 8、Phase 7 21、Phase 8 8、Phase 9 12。Pilot 是 Phase 1 读出来源，编号 P1 不代表增加两次 Phase 1 正式训练。工程 Smoke、精度故障中断、上游预训练、重复回放、只读诊断、Phase 3 C5 HOLD 不算独立下游。Exp17 供给修复资产，没有纳入本次下游训练对照。

CSV 采用 UTF-8 BOM，首行为机器字段。空值为未存、无资格或无法估计，禁止以零代替。比例未乘 100 时为 0–1。AP、原生 P/R 使用百分数。差值由未舍入值计算后最多保留 12 位有效数字，阅读版再舍入。置信区间用固定来源组矩阵和配对百分位法，日期种子 20261213。验证只涉及表间算术和缓存一致性，公开包不承载私有素材的真实性证明。

## 数据导航

目录均相对于本包根，数据在 results/evidence_review，源码在 scripts/evidence_review。CSV 名称省略扩展名。

| 资料 | 主键、单位及说明 |
|:--|:--|
| history_matrix、history_endpoints、history_classes | uid、seed、span、label。首表一行一条种子轨迹，未加前缀者为历史原读数。第二表 212 条选定端点或末六点均值，第三表 211 组逐类结果。Pilot A 缺完整末六点的逐类来源。Exp18 三臂 AP50 由历史控制台近似值补录，逐类无法还原处为空。P7、P8 的早期类表主要用于 AP，固定点见配对表和历史原件 |
| history_contrasts、history_class_changes | 每个对照的同种子逐端点差值，含条件比较。original_both 为两臂都以该端点作历史主口径。P234 合并的是同设计不同种子的差，未把 Seed42 在后续附表重复计数 |
| train_distributions、train_medians、train_cuts | 仅 TRAIN。area 是连续 px²，rel 为原始相对面积。box、obb 为轴对齐和最小旋转框面积。foreign 是框内其他实例独占区域比例。fg_fraction、bg_fraction、foreign 互斥，other_any 可含交叠。纹理用灰度绝对 Laplacian，grad_gap 是 Sobel 梯度差。cells、occupied、majority、empty、keep、iou、eff 对应面积和、非零格、多数格、多数格为空、回投召回、回投重合、平方和意义的等效格数。640 回投到原图，80/160 回投到 640。低填充和细长分组使用总体 TRAIN 的 Q25 和 Q75 |
| captures、ap_by_threshold、fixed_checks | 9 个方法 × 两种子 × 40 时点。source 是汇总缓存摘要。原有固定点计数与离线复算按方法、种子、轮次和域对应。逐类 AP 按原 TP 标志和排序积分，切勿用不同的同分排序替代 |
| paired_ap、interaction、group_inputs | 两种子配对差和四角交互，分别有原始差、有效次数、95% 分位区间、删一组范围及反号次数。group_inputs 只保留矩阵文件摘要。Best 表示每条轨迹先前独立选定的点，200 表示共同末轮 |
| aligned_epochs、aligned_windows、time_hits | 共同轮次，不用各自最佳。后者为详细时点的同一真实实例新增、丢失和分数变化。均值窗均按时点等权。start=end 表示单个评价点 |
| rank_breakdown、rank_deltas、rank_summary | IoU 各阈值的原 TP、理想 TP 优先积分、排序损失和 TP 前累计 FP。ALL 是逐类均值，correct 也按类平均，不是全图求和。rank_summary 只保留 AP、AP50、AP75 并和组矩阵交叉核对 |
| geometry_recall、threshold_hits、crack_high_iou、crack_interaction | 前两表 value 为命中率差 pp，按 seed 和真实 GT 配对。cut=0 是 Standard 已保留的全量候选，cut=25 为 .25，level 是 IoU×100。crack_high_iou 是低组减高组的命中率差异，单位 pp。crack_interaction 为其他连续量或 0–1 命中率差，单位随 metric |
| instance_pairs、within_class_slopes | 先按 matched_on 域匹配。loc 和 seg 分别是该同一预测的 Box/Mask IoU，conf 为其分数。extra=预测独占面积/GT 面积，missing=GT 未覆盖面积/GT 面积，area_ratio=1+extra−missing。best 是该 GT 同类候选最高 IoU，best_fixed 限 .25，top 是达到 IoU .5 的最高分，possible 为是否存在。后四项用全部 GT，无对应候选记零，不要求一对一。斜率先对两种子求每 GT 差的均值，类别内去均值后用单变量最小二乘，按 TRAIN 标准差归一，elong、rel、effective_width640 先取自然对数。每次重抽重算类均值，不据此拟合监督规则 |
| equal_budget、error_changes | exact TP 取能达到该 TP 的最少 FP，固定 FP 取不超过该值的最大 TP。跨过 296+270 个候选后不可能再进入表内 FP 上限，表内精确 TP 仅在已扫描前缀内报告。固定点分数按原始取值整组加入并重新匹配。FP 按预测类分组，FN 按真实类分组 |
| tiny_burn_fp、tiny_burn_pairs、joint_switches | 前者每个 FP 在每个地域条件中只计一次，后者按每个 GT 关联计数。has_tiny 是同图，near 是中心落入 1.3 倍框，overlap 是框 IoU≥.1。joint_switches 为同一真实实例在 Box 与 Mask 固定点的状态转换，+1 表示新增，−1 为丢失 |
| boundary_pairs、legacy_bounds | 有原逐例记录时计算两模型在共同 Mask 命中上的 IoU、边界 F1 和全 GT 未命中记零版本。轮廓为八邻域内边界，允许欧氏距离 1 或 2 个 stride-4 格。P5 只有主三臂各自历史 Best 可用于该项，部分 Best 恰等于 Last。早期只有计数时，共同命中在 max(0,T₁+T₀−n) 与 min(T₁,T₀) 之间，不能猜身份 |
| repair_lineage | 七类 TRAIN 总体和各尺寸。ALL 行连通 Exp17 E/F 的版本选择、逐区域确认、Aligned 资格和两种子曝光，n 为获准局部对齐的 Polygon 数，ever 为两种子使用并集。按尺度的中间筛选字段无原级别交叉数据，保持空白 |
| repair_quality、repair_features、quality_links | TRAIN 的 521 个配对，分候选数、实际曾用数、累计曝光数和格子数四种分母。valid_bins42 统计历史实际 16 网格，valid16 等列为当前原图受控采样的有效格比例。change、rim、ring 对应局部像素变化。读出与风险联系均来自 TRAIN，同源减参照，正值有利于同源。不同样本组含重叠，不能简单相加。组区间按接收方代理组重抽 |
| p9_training_exposure、p9_anchor_exposure、p9_roi_exposure、p9_training_resources | 原正式账本的汇总，锚点使用从 0 开始的七类索引，空间标签 1–6 对应 Burn、Crack、Dent、Material missing、Tears、corrosion。时间为秒 |
| gradient_frozen、gradient_stages、aux_angles、virtual_steps、p8_strength、c4_strength | 冻结与正式分开。阶段按实际 U 位置划分。P9 取 U1/63/64/105/106、1040/2001/3140、3665/4001/4200。普通行的比例分母为同域原生范数。space_vs_S1 的比例分母为同域加权 S1 范数，角度由同图加权范数恒等式复原。median_aux_after_clip 按全局系数分摊。update_norm 是同域全部训练作用下的更新，不能分解为某项独立净更新。虚拟位移分母为冻结 J0 的原生更新范数 |

### 固定点错误归类

仅用 NMS 后现有预测，先按历史同类 IoU 一对一匹配。对未命中 GT，按以下优先次序归类，类别互斥。若存在同类高重合且达到分数阈值的候选，记为竞争。否则依次检查阈值下同类高重合、阈值上异类高重合、同类局部重合、没有这些候选。对剩余 FP，依次检查同类高重合重复、异类高重合、同类局部重合、异类局部重合、与所有 GT 均低重合。高重合阈值为 .50，局部为 .10。“背景”含标注之外和重合极低者，不能确证真实背景。误报与漏检的归类不可相加视为独立事件。可见预测中无法分离被 NMS 抑制、特征不足和置信排序引起的全部因果路径。

## 两层复核

**一、仅有脱敏包。** 解压至空目录，在包根运行下列标准库命令。它会验证归档内摘要、表间关系、Markdown 表格与关键数值，无需模型或项目环境。

~~~text
python -B scripts/evidence_review/verify.py
~~~

**二、有原实验授权和本地归档。** 在完整实验仓库的分析分支使用 Python 3.12。依赖 NumPy、pandas、OpenCV、Pillow、Matplotlib。设置环境变量 REVIEW 为与 exp14、exp17、exp18 归档树同级的全新空目录，生成物会含实例身份，仅供私有保存。图形默认使用 Windows 微软雅黑，可设 CJK_FONT 指向本机中文字体。归档根在 common.py 内相对定位。以下为离线脚本顺序，均不加载网络或执行 VAL。脚本应在本轮独立输出位置运行。私有 pickle 只允许读取自己用 extract.py 生成的缓存。

~~~text
history.py
geometry.py
assets.py
repair.py
lineage.py
extract.py
detections.py
paired.py
mechanism.py
strength.py
associations.py
contours.py
figures.py
tables.py
verify.py
~~~

公开包不包含旧仓库、私有逐图预测、配对图、分组重抽矩阵或模型状态。完整层依赖下列资料。

- Exp15 的 exp15_je2_multiseed_val，并从实验仓库历史对象 2f1d3b8d1bc10d635099867fab4a935d6cdb88cb 读取 Exp16 表。Exp18 的 formal-h200-seed42 中的 core 汇总、摘要清单与正式 worker 控制台。Pilot 的 continuation 与 AN 恢复窗口。
- Phase 2、4、5 取 val_best_and_last 与逐轮/逐类表，Phase 4 已包含 Phase 3 原生与 Phase 2 同种子对照。Phase 5 的逐类全表从 run-03/report-attempt-02 恢复。Phase 6 取 e00/evidence01，历史三臂别名不重计。Phase 7 取各 formal01、A04 回放，Phase 8 取 formal 评价、排序和归档包。Phase 9 取 evaluation、training、segments 和最终组矩阵。
- TRAIN/VAL 身份及标注来自 Phase 6A inputs04 和冻结分布表。可信资产只按摘要取自 Exp17、Exp14，曝光来自既有账本，特征为 Phase 7 A03。脚本不改写源资产，不把其他数据分割纳入处理。

## 本轮状态

离线重审完成，候选等待讨论。没有新增模型结果、训练授权或部署验收。最终提交号见独立分支与脱敏包版本说明。私人归档内的新派生缓存不能进入 Git 或外部审查包。
