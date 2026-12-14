# Phase 6B–6E 工作交接

2026-12-14 · 进行中。独立分支基于第三轮治理验收。见[执行口径](EXECUTION.md)与[历史边界](P00_HISTORY.md)。

P00 连接和输入预检通过。已用历史主机密钥确认同一实例，匿名汇总见[资源记录](../../results/pcss_phase6b/p00_history/preflight.json)。Windows 私有根在长期归档的 `exp18/pcss-phase6-final-20261214`。B03 工作台入口为 `b03/index.html`，回收目录为 `b03/returns`。先盲审再看标注，未审不转为高质量。

B01 已按原生评价摘要复现 J0 E200、J1 E195、J2 λ24 E200，[逐图验收与误差分解](B01_FROZEN_VAL.md)通过。J2 等 125 TP 的 FP 多于 J0，少于 J1。B02 GPU 隔离诊断已验证，B02 与 B04 的 CPU 回放进行中。正式下游 0/8，预训练 0/1。尚未选定架构、预训练或曝光策略，无新数据版本。本轮未访问项目 TEST。

## B03 审核工作台

[说明与恢复步骤](B03_REVIEW.md)。首批 TRAIN 70 图，VAL 72 图。Chrome 验证可保存、导出和导入。仅用真实 returns 输入生成新汇总，未审 1,562 例，当前不变更 V1。P00 归档工具的六项合成测试通过，见[归档操作](P00_HISTORY_ARCHIVE.md)。

## B02 与 B04 SupCon

[五配方和优化器](B02_DIAGNOSTICS.md)及[复现](B02_REPRODUCE.md)通过。固定五轮中，S 使 6,330 次真实增强曝光的过滤从 158 降至 58。训练计划仍为 V1、scale 单因素、原优化器。S 改变辅助曝光人口，需要按种子重冻。[SupCon 诊断](b02/B04_SUPCON.md)未发现更换连续交集的充分证据。PCSS 逐步与全局策略待双种子收口。

## B05 · 2026-12-15

[外部审计](B05_EXTERNAL.md)与[四路探针](B05_PROBE.md)已完成。DINOv2 相对 Nano 的跨组留出 ROI 分类宏 F1 +12.01 pp、局部 IoU +3.58 pp，极小 Burn 未同步获益。支持优先做单一蒸馏路线的工程核验，不把探针结果转写为 AP。CA² 等外部图像不进入正式训练。下游与预训练仍为 0/8、0/1。
