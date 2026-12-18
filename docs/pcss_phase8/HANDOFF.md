# Phase 8 执行交接

## PCSS-P8-G9 · Phase 8 最终科研收口

PASS_G9_CLOSED。八臂已完成，27,300 步、1,040 评价、268 状态、520 预测。K1 −0.676、K3 +0.270、K4 +1.355、K5 −1.085 pp。保留 COCO 原生主基线，Box 列为候选。停止当前配方搜索。 [记录](FINAL.md)

## PCSS-P8-00C2 · 五项配对的 TRAIN 冻结表征

PASS_TRAIN_READOUT。新增 38 个独立状态，累计 54 个、293 秒。K3 Last 的 P3 宏 F1 提高 0.894 pp，VAL Mask AP 降低 1.089 pp。 [记录](MATCHED_PROBE.md)

## PCSS-P8-C02 · box SupCon H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E155 为 45.76298%，Last 42.55839%，末六点 43.71454%，去 Tip 40.67348%。与 B02 的 4,200 批共同监督一致，K4 均差 +1.35483 pp，K5 均差 −1.08481 pp。最后一臂保留服务器副本。 [记录](C02.md)

## PCSS-P8-B02 · polygon SupCon H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E145 为 43.17110%，Last 41.44188%，末六点 41.82181%，去 Tip 39.29961%。K3 Best 双种子均差 +0.27003 pp，方向相反，末六点差 −1.29557 pp，未过复验门槛。 [记录](B02.md)

## PCSS-P8-C01 · box SupCon H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E190 为 44.36467%，Last 43.07291%，末六点 43.62375%，去 Tip 41.25045%。与 B01 的 4,200 批共同监督一致，U4200 P3 比率 1.393，联合裁剪 10，无跳步。 [记录](C01.md)

## PCSS-P8-B01 · polygon SupCon H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E145 为 44.78694%，Last 41.97775%，末六点 41.86603%，去 Tip 40.45699%。首次 U1 观测器中止，零更新零评价，从原 E000 恢复一次，11 个观测位置已核验。 [记录](B01.md)

## PCSS-P8-00D-C · 双种子共同梯度标定

PASS_G3_C。112 组合、224 次虚拟 AdamW，冻结共同系数 1.1262153102538146。所有常规格完整，最差中位投影损失 1.83934%，无需减半。 [记录](CALIBRATION.md)

## PCSS-P8-00D-S · COCO J0 三路径等价

PASS_G3_S。双种子 U106、真实 U3991 和 E200 通过 Windows 独立核验。含工程中止累计等价 1,182 步。 [记录](J0_MATCHED.md)

## PCSS-P8-A04 · COCO U32 F50 Seed142

PASS_G8_ARCHIVE。1,050 步与 40 次正式评价通过。MASTER E030 为 44.28739%，Last 43.71176%，末六点 43.65752%，去 Tip 40.60195%。起点 A02 E160，K2 种子方向相反。 [记录](A04.md)

## PCSS-P8-A03 · COCO U32 F50 Seed42

PASS_G8_ARCHIVE。1,050 步与 40 次正式评价通过。MASTER E015 为 43.23621%，Last 43.42163%，末六点 42.85971%，去 Tip 39.93391%。起点 A01 E170，按联合 Fitness 取点。 [记录](A03.md)

## PCSS-P8-K1 · DINO 固定前缀配对与初始化决策

COCO_FROZEN。DINO−COCO 的双种子 Best 均值 −0.67649 pp，方向相反。末六点 −0.40093 pp，去 Tip −0.87382 pp。预先冻结 COCO 为全程 SupCon 两臂共同起点。 [记录](INITIALIZATION.md)

## PCSS-P8-A02 · COCO U32 H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E160 为 43.70741%，Last 42.68584%，末六点 43.00658%，去 Tip 39.26531%。E160 作为 A04 父状态。 [记录](A02.md)

## PCSS-P8-A01 · COCO U32 H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E170 为 43.71058%，Last 42.91140%，末六点 43.27241%，去 Tip 39.10817%。保留 E170 父状态和八个日程状态，初始化未选定。 [记录](A01.md)

## PCSS-P8-00D-H · 双初始化配对及历史 U32 资格

PASS_G3_H。双种子仅变化 126 个前缀键，718 个非前缀键一致。E000、前 105 步、E005 和 U106 恢复通过。214 次工程更新，历史新增推理为零。 [记录](U32_EQUIVALENCE.md)

## PCSS-P8-00D-M · 双种子 TRAIN 供数和逐实例身份重放

PASS_G2_N_M。两条 4,200 批轨迹与历史摘要一致，U3991 正确关闭 Mosaic。共同有效实例为 456,558 和 456,243，空监督批为零，标定名单已冻结。 [记录](REPLAY.md)

## PCSS-P8-00D-F · 历史原生 F50 运行时等价

PASS_G3_F。F01、F03 各 107 次工程更新通过，起点、短段、评价前整状态及 U106 恢复一致。 [记录](F50_EQUIVALENCE.md)

## PCSS-P8-00C · 历史 U32 与微调 TRAIN 冻结读出

PASS_TRAIN_READOUT。16 状态，90 秒，P3 类别读出与 cv2 前景质量方向可分离。仅作机制分析。 [记录](TRAIN_PROBE.md)

## PCSS-P8-00B · 历史评价及来源组工作点

PASS_H4_OFFLINE。240 份历史预测，12 个 MASTER 端点及四个工作点。留出组 FP 预算存在偏移，新增历史推理为零。 [记录](HISTORY.md)

## PCSS-P8-00A-H2 · 历史完整状态 CPU 核验

PASS_H2_CPU。六臂共 126 个状态，四个 F50 父矩与原生模型一致。运行时等价待验。 [记录](HISTORY.md)

## PCSS-P8-00P · PCSS 历史归档复用审计

AUDIT_ONLY。八包验真，Seed42 旧 C 臂缺原生 AdamW 签名。保留条件复用，未开放条件池。 [记录](PCSS_REUSE_AUDIT.md)

## PCSS-P8-00A-G0 · Phase 8 基线与保护验收

PASS_G0_H1。历史内容及训练输入封存通过，六个包逐成员验真。仅重启挂载号变化，未轮转历史文件。 [记录](G0.md)
