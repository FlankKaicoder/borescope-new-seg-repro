# 独立审查任务

请基于包内已完成的实验，对“区域表征与局部空间监督”作为硕士论文两项研究内容的证据强度进行独立审查。请先从数据形成自己的判断，再和主报告对照。不要假设现有单位、处理名称或跨阶段口径自动一致。当前只需讨论，不启动实验。

1. 读 [历史台账](HISTORY.md) 和 [原始汇总](../../results/evidence_review/history_matrix.csv)，按同种子原终点复算 J1−J0、C0−J0、C2−C0、C2−C1、Box−U 与 Phase 9 四角交互。能否在同一协议分别主张两项递增？请指出最强支持、最强反例及缺失对照。
2. 读 [配对附表](PAIRS.md)、[边界变化](../../results/evidence_review/boundary_pairs.csv)、[共同时间窗](../../results/evidence_review/aligned_windows.csv)。把阈值命中、检出排序、候选覆盖与轮廓质量分开。特别检查低填充率 Crack 的 22/2 分组、tiny Burn 的 7 组以及 Tip curl 的 3 例如何影响判断。
3. 对照 [修复质量](../../results/evidence_review/repair_quality.csv)、[TRAIN 读出](../../results/evidence_review/repair_features.csv)和[稀疏梯度](../../results/evidence_review/gradient_stages.csv)。说明哪些变化只能称为关联。区分固定 AN 解码器零参照、独立 A 分支训练和无 SupCon 的 A-only。
4. 再读 [报告](REPORT.md) 与[候选方案](DESIGN.md)。对 A、B、C、D 分别指出最小可证伪实验、混杂和停止解释的条件。给出仅使用历史证据和允许补充最少验证时的两套章节建议。保留全部负结果，不能改变原有检查点和主终点，也不要将现有 VAL 视作未见过的确认集。

请输出一张“主张、证据、反例、可接受措辞、尚缺证据”表，随后给出优先级。数据字典与本地标准库复核命令见 [README](README.md)。包内没有原图、逐图记录或权重，不足以独立验证原始标注质量与每条预测真伪。
