# PCSS v0.4 Phase 1 机制分析结果

实验 `PCSS-V04-PHASE1-MECHANISM-20261207` 使用 J1-H200、Pilot-A、AN-FP32 的 E200 MASTER。完成同源/打乱/错位特征分析、9 个 A-only 探针和 32 个真实 TRAIN 梯度组合。J1 E50 完整滚动张量已退役，保留原回执哈希及空位。没有更新原生模型参数或 BN 缓冲，TEST 访问为 0。数据、配对、历史运行和论文仓库保持只读。等待 ChatGPT 独立审计。

[冻结协议](PHASE1_PROTOCOL.md) · [复现与归档交接](PHASE1_HANDOFF.md)

## 检查点与实际网络

三臂的特征拓扑一致。分割头 `model.23` 的首路输入为 Neck P3，`proto.cv1 → upsample → cv2 → cv3` 形成原型路径。P2 是独立的浅层读出，进入 stride 8 的 Backbone 块。三个观测位置均为 64 通道。

| 层 | 实测模块 | Stride | 640 输入特征图 | 连接 |
| --- | --- | ---: | ---: | --- |
| Backbone P2 | `model.2`，C3k2 | 4 | 160×160 | `1 → 2 → 3` |
| Neck P3 | `model.16`，C3k2 | 8 | 80×80 | `15 → 16 → 17, 23` |
| Proto.cv2 | `model.23.proto.cv2`，Conv/BN/SiLU | 4 | 160×160 | `proto.upsample → cv2 → cv3` |

[检查点和三臂实测结构](../../results/pcss_phase1/mechanism_20261207/input_audit/verified_inputs.json)

## Q1 · N 提供的空间信息

在 497 个冻结 Polygon 中，496 个在相同有效网格上同时获得三条件的前景和匹配背景读数，覆盖率 99.8%。样本来自 334 张 A、316 个源组。唯一未匹配的 Crack 仍有同源测量。1,204 项资产诊断前后 SHA256 一致。类别匹配数为 Burn 46、Crack 48、Dent 91、Material missing 77、Tears 39、corrosion 195。匹配 ROI 的有效网格数中位数为 1,024。496 个匹配样本均有内侧边界，489 个还保有内部读数；7 个 Crack 的有效内部为空。内部、内侧边界和原始 RMS 统计见 CSV。

下表使用 AN-FP32，每个实例先取前景减背景的相对 RMS，随后取中位数。相对 RMS 用 A/N 的均方激活平方根归一化，最后两列对同实例先相减再取中位数。

| 层 | 同源 | Shuffle | 错位 | 同源−Shuffle | 同源−错位 | 同源 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 0.168 | 0.076 | 0.132 | +0.082 | +0.033 | 0.772 |
| Backbone P2 | 0.269 | 0.162 | 0.187 | +0.087 | +0.065 | 0.808 |
| Neck P3 | 0.248 | 0.178 | 0.207 | +0.054 | +0.030 | 0.844 |
| Proto.cv2 | 0.333 | 0.270 | 0.289 | +0.039 | +0.022 | 0.907 |

**N 提供与同源位置绑定的额外对照，主要降低背景响应。** 在 AN 的 Proto.cv2，同源相对 Shuffle 的前景和背景逐例差中位数为 −0.012 和 −0.090；相对错位为 −0.014 和 −0.051。RGB 背景相对 RMS 中位数在同源、Shuffle、错位时分别为 0.148、0.348、0.234。 打乱大体保留类别、ROI 尺度和编辑区域；同源条件仍给出更高的前景选择性。对 N 读出网格做 25% ROI 单轴移位也削弱这种选择性。三个模型中，P2 对错位最敏感，配对中位差分别为 J1 +0.063、Pilot-A +0.067、AN +0.065。AN 的 Proto.cv2 同源 AUROC 最大，但两个错误 N 条件仍有 0.874/0.892，说明 GT 居中的 ROI、A 自身缺陷和伪正常编辑都可以贡献可分信号。三个模型也都呈现同方向效应，Pilot-A Proto.cv2 同源对比和 AUROC 达 0.471/0.940。

这些结果支持“同源空间参考有额外信息”的机制假设。RGB 自身已有响应，因而这套对照无法区分真实健康表面对应信息与修复编辑留下的局部变化，也无法把同源收益归因于 AN 训练。当前使用 eval BN，训练中 N 采用 A 当前批统计。错位在固定 N 特征图上重新读点，有效性掩码覆盖插值单元。其他 GT 在原锚点和供体网格排除，错位后的 N 采样点只额外约束有效性。CNN 感受野可以包含网格外上下文。匹配按供体 Polygon 一对一，同一 N 图可对应多个供体 Polygon。

[AN 逐类热力图](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_heatmaps_an_by_class.svg) · [类别选择性及原始统计](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_by_class.csv) · [配对差与覆盖](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_paired_deltas.csv)

## Q2 · A-only 表征

每层的 3 个探针均按统一预算完成 400 步。TRAIN 1,266 和 VAL 296 个 Polygon 均有目标网格，三个原生 MASTER 和每臂 270 个 BN 缓冲前后哈希一致。表中为全部 VAL Polygon 的实例均值。

| 冻结特征 | J1 Dice / IoU | Pilot-A Dice / IoU | AN-FP32 Dice / IoU |
| --- | ---: | ---: | ---: |
| Backbone P2 | 58.51 / 43.66% | 56.01 / 41.46% | 58.98 / 44.33% |
| Neck P3 | 63.16 / 50.78% | 65.89 / 53.05% | 62.99 / 50.65% |
| Proto.cv2 | 66.00 / 53.80% | 67.63 / 55.22% | 63.93 / 52.34% |

相对 J1，AN 的 P2、P3 和 Proto.cv2 Dice 分别变化 +0.46、−0.17 和 −2.07 个百分点。图像组配对 95% Bootstrap 区间分别为 [−0.51, +1.35]、[−1.90, +1.69]、[−3.79, −0.39]。去掉 3 个 Tip curl 后，Proto.cv2 实例均值差仍为 −1.89 个百分点；六类等权宏均值差为 −0.19。相对 Pilot-A，AN 的 P2 高 2.96，P3 低 2.90，Proto.cv2 低 3.70 个百分点。

**本批证据支持特定类别、特定层的单图变化。** Crack 的 AN−J1 增量在 P3 和 Proto.cv2 分别为 +11.60、+5.81 个百分点，区间分别为 [5.44, 18.98] 和 [0.56, 11.72]。三个层的总体结果没有给出普遍改善证据。GT ROI 诊断固定了实例位置和尺寸，单一轻量读出只覆盖其预算可提取的几何信息。历史完整实例分割还依赖定位、类别打分、实例系数、NMS 及掩码读出。Crack 在 Pilot-A 的 Proto.cv2 探针更高，但历史 Mask AP50–95 在 Pilot-A 最低，这两种指标的排序确实可以不同。

[探针对比图](../../results/pcss_phase1/mechanism_20261207/probe/probe_comparison.pdf) · [逐类 Dice/IoU](../../results/pcss_phase1/mechanism_20261207/probe/probe_summary.csv) · [配对区间](../../results/pcss_phase1/mechanism_20261207/probe/probe_paired_deltas.csv)

## Q3 · 类别收益差异

| 类别 | 匹配 TRAIN / VAL | AN−J1 Mask AP50–95，pp | AN−A Mask AP50–95，pp | AN−J1 Proto.cv2 探针 Dice，pp |
| --- | ---: | ---: | ---: | ---: |
| Burn | 46 / 81 | +0.09 | −1.74 | −1.56 |
| Crack | 48 / 24 | +5.85 | +10.34 | +5.81 |
| Dent | 91 / 37 | +0.70 | +2.56 | +1.51 |
| Material missing | 77 / 32 | +0.68 | −1.08 | −1.51 |
| Tears | 39 / 10 | +1.95 | +5.77 | −0.17 |
| Tip curl | 0 / 3 | +17.81 | +5.00 | −20.53 |
| corrosion | 195 / 109 | −2.01 | −0.85 | −5.24 |

- **Crack** 的同源 RGB 前景选择性只有 0.056，P2 为 0.333，且 P3 和 Proto.cv2 的 A-only 读出均优于 J1。细长目标的证据更支持层级特异的特征变化。固定第 2060 步 E200 批中，Crack 的 PCSS 梯度在 Proto.cv2 与 YOLO 余弦为 +0.438，仅为单批机制线索。
- **Dent、Tears** 的同源 P2 对比为 0.369、0.468，RGB 也已有 0.240、0.436。Dent 的 P2 探针提高 1.79 pp，Tears 的 P3 探针下降 2.82 pp，Proto.cv2 基本持平。Tears 的 AP 改善可以来自定位、召回或实例读出等环节，本轮无法具体归因。Tears VAL 仅 10 例。
- **Burn** 在 Proto.cv2 有清楚的对照差，同源相对 Shuffle/错位中位差为 +0.067/+0.063，但探针和历史 AP 对比均缺少一致的单图收益。E200 平衡批 Burn 的加权梯度占同域 YOLO 的 0.36，方向略正。当前实测不支持以“配对信号弱”或“梯度不足”作为唯一解释。
- **corrosion** 的同源 RGB 和 P2 选择性低于 Dent、Tears，并且 Proto.cv2 的同源−错位差仅 +0.015。其 Proto.cv2 探针下降 5.24 pp，区间 [−8.61, −2.88]，方向与历史 AP 一致。配对覆盖反而为六类最高。单批 E200 Proto.cv2 的类别 PCSS/YOLO 余弦为 −0.181，提示可以检验局部冲突假设。纹理边界、背景响应和 N 编辑质量各自的贡献尚未分离。

七类历史 MASTER Standard Mask AP50–95 为 J1 28.94%、Pilot-A 29.66%、AN 32.52%。AN−J1 的 +3.58 pp 中，Tip curl 贡献 +2.54 pp（71%）。六类等权均值为 26.76%、25.47%、27.97%，AN−J1 仍有 +1.21 pp，AN−A 有 +2.50 pp。这两组敏感性结果和 Crack 学到了什么的问题应分别理解。原训练是单种子、中途修复；本轮也无法估计跨种子方差或将这些类差异归因于单一形态因素。

[类级联合诊断图](../../results/pcss_phase1/mechanism_20261207/integrated/class_diagnosis.pdf) · [类级数表](../../results/pcss_phase1/mechanism_20261207/integrated/class_diagnosis.csv) · [平衡批类别梯度](../../results/pcss_phase1/mechanism_20261207/gradient/gradient_class_contributions.pdf)

## 梯度强度和任务冲突

四个封存 Batch32 在 8 个有效检查点上完成 32/32。原生 BN 临时缓冲用于训练态前向，原模型状态和 BN 逐位一致。E50/E100 的 AN 用该阶段历史 AMP，E200 使用修复分支局部 FP32，因此 Epoch 与精度变更共同构成历史轨迹。Task 3 有四个固定批次，范围是描述性批间差异。

下表为 AN 的 `24×PCSS` 相对 `YOLO + 8×SupCon`，均为 4 批中位数及范围。Proto.cv2 上 SupCon 没有路径，该行的分母等同 YOLO。

| Epoch | 全参数 L2 比 | Proto.cv2 L2 比 | Proto.cv2 余弦中位数 | Proto.cv2 整域负余弦批次 |
| --- | ---: | ---: | ---: | ---: |
| E50 | 0.59 [0.38, 0.97] | 1.94 [1.52, 2.66] | −0.040 | 4/4 |
| E100 | 0.36 [0.18, 0.45] | 0.74 [0.42, 1.11] | +0.113 | 1/4 |
| E200 | 0.32 [0.26, 0.37] | 0.71 [0.44, 1.39] | −0.093 | 2/4 |

**失衡集中在直接监督的 Proto.cv2。** E50 每批的加权 PCSS 梯度均超过同域 YOLO。E200 仍有批次越过 1，E200 P3 的对应比仅为 0.14–0.21。E200 的浅层 Backbone 整域余弦中位数 −0.099、2/4 批为负，Neck 和 P3 各 1/4。Proto.cv2 共同非零坐标的反向比例中位数为 43.4%、52.2%、47.9%；坐标反向比例和整域余弦反映不同尺度的方向。J1 的 PCSS 项保持 N/A。

三臂所有批次的真实联合梯度均触发 Clip10。AN E50/E100/E200 的裁剪后/前全局范数中位数为 0.094/0.113/0.147。等比例裁剪保留联合梯度方向，局部 24×PCSS 与主任务的相对比例仍在合成之前决定。32 个用例支持对局部强度失衡做一次受控比较；它们无法证明动态权重能提高 VAL AP，或历史损失冲突由单一类造成。

[强度图](../../results/pcss_phase1/mechanism_20261207/gradient/gradient_strength.pdf) · [方向图](../../results/pcss_phase1/mechanism_20261207/gradient/gradient_direction.pdf) · [Clip 图](../../results/pcss_phase1/mechanism_20261207/gradient/gradient_clip.pdf) · [坐标冲突](../../results/pcss_phase1/mechanism_20261207/gradient/gradient_coordinate_conflict.pdf)

## 候选与最小验证矩阵

1. **多尺度唯一优先候选为 Neck P3 + Proto.cv2。** Neck P3 提供原生 stride 8 网格，与 Proto.cv2 的 stride 4 构成两种实际空间尺度，且有更高的绝对 A-only 探针 Dice（AN 62.99% vs P2 58.98%）及最明确的 Crack 读出增益。P2 的位置敏感性最强，也有 Dent 的局部正向结果，但 P2 与 Proto.cv2 同为 stride 4。P3 又是 Proto 的直接上游，尺度收益和重复监督风险要用单臂增量验证。建议在现有配对和 ROI 上加入 P3，保持总 PCSS 权重并冻结一个固定分配，单独与原 AN 对照。
2. **动态权重唯一优先候选为 Proto.cv2 梯度强度上限。** 后续审计可比较 `λ_eff = min(24, ||g_YOLO,Proto|| / max(||g_PCSS,Proto||, ε))`，权重系数停止梯度，空配对沿用原路径。上限 1 是一个待验证的固定参照。E50 所有批次都局部占优，E100/E200 仍有批次越界；固定阶段切换会遗漏后期的高强度批次。全局 Clip10 已普遍生效，无法针对 Proto.cv2 的相对强度。现有证据支持测试是否能抑制失衡，无法证明动态权重是性能提升的必要条件。该机制会增加训练期 VJP 成本，本轮未实现正式动态训练。
3. **原 PCSS-AN 值得保留为待验证对照。** 同源选择性和历史六类 +1.21 pp 给出继续验证的依据。总体 A-only 读出没有一致增益、corrosion 为负，且历史轨迹从 Update3572 改变精度。原 Pilot-AN 保持 HOLD；修复分支仍为冻结参考。当前材料不足以直接定稿为通用创新结论。
4. **待审最小矩阵为四臂、两配对种子。** 每个预先指定种子运行 J1、从首步采用已验收局部 FP32 路径且 λ=24 的单尺度 AN、同精度的 P3+Proto.cv2 固定总权重 AN、同精度的单尺度局部梯度限幅 AN。两项改动分别对同一个可对照 AN 基线。冻结原生七类任务、TRAIN/VAL、E200 MASTER Standard 及六类敏感性口径，另报告 指定类别的 AP 和 Tip curl 样本数，以及数值失败。正式前先由 ChatGPT 审计，并分别确认数值与数据 Gate。这个矩阵暂不包含组合臂、架构迁移或 TEST 访问。
