# S01 · S-CTRL · Seed42

**Seed42 的匹配对照。** 从 T02 E175 MASTER 联合 Best 继承原生权重和 AdamW 矩。原生时钟 3675 至 4725，EMA 从 MASTER 重置，1050 步不含投影头和辅助损失。[实际时钟和配方](../../results/pcss_phase7/s01/aux01/AUDIT.json)与 [分段统计](../../results/pcss_phase7/s01/aux01/periods.csv)均已核验。1050 步均发生全局裁剪。

相对 T02 的联合 Best 低 0.458 pp，Last 高 0.551 pp，末六点高 0.698 pp。重用原 A0 批次，比较涉及额外更新、学习率、双头时钟与 EMA 初始化。原 T02 和 S01 的末六点处在不同训练阶段。本臂主要用途是控制上述影响，阶段式 SupCon 的独立配对量由 S02 减 S01 得到。

## 完整 VAL 轨迹

V1 VAL 154 图、296 个实例。每五轮独立记录 MASTER 与 EMA 的 STANDARD 和 FIXED。Best 由各角色自身的七类 Box 与 Mask AP50–95 之和最大确定，同分取后。Last 为预算末轮，Tail6 为末六个时点的算术均值。AP 均为百分数，TP 与 FP 使用同一 0.25 固定阈值下的 Mask 计数。

|角色|位置|轮次|Mask AP|AP50|AP75|Box AP|去 Tip|Burn|Crack|Corrosion|TP|FP|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|MASTER|Best|20|35.652|64.948|34.389|41.007|30.527|13.137|18.534|14.424|136|104|
|MASTER|Last|50|35.089|64.154|32.987|39.804|30.421|12.897|18.040|14.726|133|114|
|MASTER|Tail6|25～50|35.499|64.432|35.337|40.062|30.532|12.872|17.502|14.663|133.167|110.5|
|EMA|Best|20|35.646|64.933|34.377|41.072|30.520|13.134|18.534|14.393|136|104|
|EMA|Last|50|35.094|64.149|33.002|39.824|30.426|12.919|18.033|14.732|133|115|
|EMA|Tail6|25～50|35.480|64.430|35.289|40.056|30.510|12.852|17.504|14.662|133.167|110.833|

## 配对比较

各臂各自的联合 Best、末点与末六点分别对齐。下表使用 MASTER，单位为百分点。分组区间基于 89 个代理来源组的 2,000 次重抽，条件为当前 VAL 和已选端点。不能据此推断跨种子稳定性或独立设备泛化。

|对照|Best|Last|末六点|去 Tip|Burn|Corrosion|Best 分组区间|
|---|---:|---:|---:|---:|---:|---:|---|
|T02|-0.458|+0.551|+0.698|+0.016|-0.856|-0.408|[-2.53, +1.83]|

相对 T02，在同为 125 个 TP 时，误报降幅为 -9.09%。限制在 93、70 个误报内，最多可检出的 TP 分别变化 +1 和 -5。

[同轮与各自最佳](../../results/pcss_phase7/s01/contrast01/summary.csv) · [操作点](../../results/pcss_phase7/s01/contrast01/operating.csv) · [配对组](../../results/pcss_phase7/s01/contrast01/paired.csv) · [分类及全阈值](../../results/pcss_phase7/s01/formal01/aps.csv) · [原生指标](../../results/pcss_phase7/s01/formal01/native.csv)

## 执行与验真

有效更新 1,050 次，优化器跳步 0，共 40 次评价。正式监督及续训合计 790.807 秒，步内计时合计 470.538 秒。模型内分配峰值 6.560 GiB。已归档 157 件，压缩后 0.487 GiB。未访问 TEST。

[运行回执](../../results/pcss_phase7/s01/formal01/RESULT.json) · [恢复和保护点](../../results/pcss_phase7/s01/formal01/ARCHIVE.json) · [复算](../../results/pcss_phase7/s01/formal01/REPLAY.json) · [复验资格核查](../../results/pcss_phase7/s01/contrast01/CONTRAST.json)
