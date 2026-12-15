# 归档后的辅助监督专项审计

[审计器](../../scripts/pcss_phase7/paired/arm_audit.py)只读取已封存的训练回执、A03 派生资格与局部格账本、A04 的 VAL 复算表及历史对照。独立输出目录须是当前任务的全新 `auxNN`。读取和验证失败会中止，不生成缺失臂的估计结果。工具没有训练、推理、模型加载或清理入口。

## 使用

在 Phase 7 工作树根目录、A04 同一 NumPy 环境内运行。私有归档按 `P7_ARCH` 定位，默认使用既定 Phase 7 Windows 归档，历史资料读取同级 Phase 6 归档。每次仅运行已完成的任务。下列各行独立，第一行只用内存样例自检。

```powershell
python -B -m scripts.pcss_phase7.paired.arm_audit --self-check
python -B -m scripts.pcss_phase7.paired.arm_audit --task S01 --out results/pcss_phase7/s01/aux01
python -B -m scripts.pcss_phase7.paired.arm_audit --task S02 --out results/pcss_phase7/s02/aux01
python -B -m scripts.pcss_phase7.paired.arm_audit --task S03 --out results/pcss_phase7/s03/aux01
python -B -m scripts.pcss_phase7.paired.arm_audit --task S04 --out results/pcss_phase7/s04/aux01
python -B -m scripts.pcss_phase7.paired.arm_audit --task D01 --out results/pcss_phase7/d01/aux01
python -B -m scripts.pcss_phase7.paired.arm_audit --task D03 --out results/pcss_phase7/d03/aux01
```

每个新任务须有私有 `<任务>/input01` 和 `order01`，以及公开的 `results/pcss_phase7/<小写任务>/formal01/REPLAY.json` 及其附表。核对回执哈希、角色身份、正式预算、原生批次与增强的有序摘要、逐步学习率和双头时钟、EMA、AMP、Clip10、联合损失与每五轮评价、检查点和终点。Windows 读出时，Linux 原始前缀按 POSIX 字符串严格比对，不重写历史配置或哈希。

## 对照与边界

|任务|直接参照|专项核验|
|---|---|---|
|S01、S03|T02 E175、T06 E180 的 MASTER|核对来源检查点和原生权重、无投影头、EMA 从 MASTER 重置、1050 步及 40 次 VAL。单臂通过只标记 `PASS_CONTROL_ONLY`。|
|S02、S04|同种子 S01、S03|读取双方完整回执，核对两臂相同的起点、原生 AdamW 矩、随机数、工厂配置、时钟和首步原生损失。验证投影初始化、双种子统一系数、逐步爬坡，匹配通过才标记 `PASS_MATCHED_F50`。|
|D01|T04 与 T05|核验原 HOLD、独立复审、A03 Q0、E1～60 恒定、E61～79 衰减、E80 起归零。与 T05 比较前 60 轮损失完全相等的步数及双角色状态一致的检查点数，差异需单独复核。|
|D03|T02|读取私有 `d03/cal01/GATE.json`，复核双时钟标定、逐步爬坡、原生 J0 路由、Q2 局部身份和分母。无匹配背景对照时保留正则化、局部编辑痕迹等解释。|

D01、D03 均从 T05 冻结账本、B04 严格计划与 A03 支持重建每一步对应的绑定摘要。D01 保留历史风险提示的 745 次曝光约束，不更改人工裁决。分别计入窗内候选、正权重步骤、正权重空批、有效非空更新、解码器梯度非零步、加权损失非零步以及累计区域数和 N 槽。E080 的候选不计入实际曝光。休眠核查使用运行时记录的解码器、EMA 和优化器逐项不变指纹结论，连同零梯度范数、解码器步数与无 N 一并约束。权重乘区域数仅描述剂量，损失按实际归约计算，两者不可互换。相对 T05 的改变同时包含时序、总量、类别构成及有效更新数。

D03 先按 A03 核验 160 到 80 的映射、几何与差分支持摘要，再按步核对原始供包摘要、N 槽、类别、有效多边形、零格剔除、单格数、格数及同一 N 槽和类别内的格索引不重复。损失先取每个多边形内有效格的均值，再取当前步非空多边形均值。空批不参与局部损失。逐步核对局部分支标量和联合损失、N 前向不改 BN 的记录。禁止将全部格视为独立训练样本。CPU 供包槽来自匹配计划，实际 N 槽由正式账本验真。没有单格 logits，无法重新计算每个 softplus 或复原梯度。

## 输出及读法

- `AUDIT.json` 保存输入链摘要、统一系数或分支核验、表格行数与 SHA256。只有该文件和对应输出表均完整才接受本次专项核查。状态 `PASS_AUX_LEDGER` 仅代表账本通过。模型恢复、归档全成员验证与科研结论各有独立验收流程。
- `resources.csv` 保留每臂训练步耗时、正式回执耗时、当前会话耗时、显存峰值及预测字节数。恢复后的总耗时沿用 worker 口径。各表重复列出的历史对照和 S 对照不重复计入新增预算。此表无法替代租约、Smoke、归档等待与实际计费统计。
- `periods.csv` 报告全程、首五轮、末十轮及预设区间。H200 对照沿用同一分段以便比较。区间有重叠，不可相加。辅助项相对比为区间内加权辅助损失之和除以原生损失之和，另报逐步比值中位数。空批按实际零贡献计入，整段未启用则留空。分项梯度范数比仅在同图 VJP 回执有效时给出，零计数对应空值。联合梯度范数和损失比不能推算分项梯度，A02 起点双时钟标定也不能充当末期实测。
- `val_delta.csv` 按 MASTER 与 EMA 分开报告联合 Best、Last、末六个评价点均值和同轮差。AP 差值用百分点，固定工作点 TP、FP、FN 用数量差。末六平均数可有小数。与原始起点比较时，两个角色均参照实际导入的 MASTER，不把 F50 的局部轮号与 H200 配对。S02、S04 同时列出对照臂相对原始起点的变化。正负差值同样保留。更完整的来源组和工作点证据见 [A04 比较](CONTRAST.md)。
- `exposure.csv` 仅 D01、D03 输出。逐步列出实际权重、有效区域和格数、累计量及六个可配对类别的曝光，不含个体标识、空间坐标或图像路径。D01 窗外候选置零表示不再供包。D03 零格数为该步原始候选数减去有效多边形数。
