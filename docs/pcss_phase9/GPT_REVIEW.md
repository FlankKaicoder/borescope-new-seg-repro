# Phase 9 独立科研审查交接

**状态**　六种方法的两个种子已全部验收。此次请求为结题后的证据审查与论文研究建议。没有待恢复的训练节点。请保留所有负向与不确定结果。

## 可直接交给 GPT 网页端的审查任务

> 请作为独立的实例分割研究审稿人，审查附件中冻结 Dataset V1 的七类航空发动机孔探缺陷研究。请先从原始表重算，再阅读作者的结论。将每个判断分为已有证据支持、仅限特定条件、证据不足、与现有结果不符。给出对应文件、行筛选条件、差值与不确定性。请特别检查比较对象、终点和分母是否一致，区分辅助监督、优化配方和工作点的贡献。无需开展任何新训练或修改论文。
>
> 请先独立回答四个问题。第一，S1 相对 S0 的变化中，哪些能归因于关系和聚合的组合，哪些不能拆分。第二，P0 是否有独立收益，K5、K6、K7 是否能识别修复参照的额外价值。第三，K10、K6、K8、K9 是否支持互补与完整方案超过原生模型这两个不同主张。第四，若研究按区域表征和局部空间监督组织为两部分，哪些结论可以写入硕士论文，哪些只能作为局限或负向发现。
>
> 最后请提供一页组会摘要、逐项证据表、最严重的三个解释风险、可接受的论文贡献表述及不能采用的表述。任何无法从公开材料独立判断的内容，请注明还需哪些私有证据。不要假定已完成独立测试、实际发动机外部验证或 RK3588 端侧实测。

## 审查次序

1. 先读 [冻结协议](PROTOCOL.md)、[矩阵和对照符号](../../configs/pcss_phase9/matrix.json)、[训练与评价设置](../../configs/pcss_phase9/protocol.json)、[标定规则](../../configs/pcss_phase9/calibration.json)。双种子为 42 和 142，每个实验都从同一官方 COCO 权重开始，使用 YOLO11n-seg。
2. 检查 [全量验收](../../results/pcss_phase9/engineering/FINAL_AUDIT.json)、[Windows 恢复](../../results/pcss_phase9/engineering/FINAL_RESTORE.json) 及 [总账](../../results/pcss_phase9/evaluation/TRAINING.json)。完整性要求是 130 个已签收节点，12 条轨迹、96 个训练段、50,400 次有效更新、1,920 次正式评价、3 次历史补证、110 个有效梯度观测。失败、重放和有效记录有重叠，不能整行重复计数。
3. 在 [epochs.csv](../../results/pcss_phase9/evaluation/epochs.csv) 选择 MASTER、STANDARD。按方法和种子在 40 个点中比较未舍入的 Box 与 Mask AP50–95 之和，同分取晚。取同轮 Mask AP50–95，作同种子差后平均，乘 100 得到百分点。在同轮 FIXED 取 TP、FP、FN。另算 EMA 自己的联合 Best、E200 和 E175–200 六点。解压审查包后可运行 `python -B scripts/pcss_phase9/audit_public.py`，只需 Python 标准库。
4. 对照 [各端点](../../results/pcss_phase9/evaluation/endpoints.csv)、[全对照差值](../../results/pcss_phase9/evaluation/paired_changes.csv)、[各项独立标记](../../results/pcss_phase9/evaluation/study_flags.csv)。用 [来源重抽](../../results/pcss_phase9/evaluation/source_groups.csv) 的 seed=mean、domain=mask、metric=AP50_95、span=best、label=macro7 检查七类区间。随后改为 macro6_without_tip 或 last。逐组剔除见 [leave_one_out.csv](../../results/pcss_phase9/evaluation/leave_one_out.csv)。
5. 检查 [类别](../../results/pcss_phase9/evaluation/endpoint_classes.csv)、[工作点](../../results/pcss_phase9/evaluation/working_points.csv)、[逐真值尺度汇总](../../results/pcss_phase9/evaluation/paired_recall.csv)、[案例全体计数](../../results/pcss_phase9/evaluation/case_counts.csv) 和 [展示样本](../../results/pcss_phase9/evaluation/panels.csv)。区分同类命中、候选重叠、置信度和宏平均 AP。
6. 阅读 [旧判据](NUMERICAL_HOLD.md)、[数值修订](NUMERICAL_V2.md)、[探针](../../results/pcss_phase9/engineering/AMP_PROBE_001.json)、[正式逐域误差](../../results/pcss_phase9/evaluation/training/gradient_consistency.csv)、[限制点](../../results/pcss_phase9/evaluation/training/limiting_observations.csv) 与 [有效强度](../../results/pcss_phase9/evaluation/training/formal_strength.csv)。P9-N2 修改的是运行验收。请独立检查先前 G5 的继续使用、观测器非干扰、原 5 个 N1 位置与 105 个 N2 位置的披露是否充分。
7. 最后对照 [中文科研总结](FINAL_REPORT.md) 与 [恢复和数据字典](REPRODUCE.md)，指出文字解释超过证据的地方。

## 重点防止的归因错误

|比较|审查边界|
|---|---|
|K0|三项联合配方变更与两项算法改动分开。历史主结论仍按当时的 E200|
|K1、K2、K3|S0 与 S1 共用区域和投影，S1 同时改变来源过滤、锚点资格、类别聚合。不能单独识别每一项|
|K4|独立 PCSS 同时加入局部监督、解码头和差分参照，缺少无 SupCon 的 A-only 对照|
|K5、K6、K7|K5 和 K6 都有 S1 背景。K7 才直接改变 AN 与 A-only 输入。检查模型梯度强度是否也改变|
|K8、K9、K10|交互量为正可同时伴随两个单项负效应和联合模型劣于原生。K8 不包含普通对比与 PCSS 的组合对照|
|统计|重抽固定检查点和两个已训练种子。89 个来源代理组不等同于 89 台独立发动机。七类有效 1,740 次，去 Tip 1,995 次|
|部署|候选以最高均值为锚，严格小于 0.50 个百分点才纳入。训练参数量、推理结构和实测板端性能分开|

## 材料和权限边界

审查包提供本轮代码、协议、脱敏回执、汇总表与图。正式分支为 `codex/pcss-phase9-yolo11-final-study`。包内 SHA256 清单覆盖从 Git 导出的文件。完整训练状态、原生权重、逐图预测、原始图像、具体服务器身份、现场日志和用户授权原文只在私有归档保留。公开包能够核算公开数值，无法独立替代全部私有恢复和逐图重抽。未访问 TEST 或论文仓库。后续论文表述、实际部署及任何新增实验由用户单独决定。
