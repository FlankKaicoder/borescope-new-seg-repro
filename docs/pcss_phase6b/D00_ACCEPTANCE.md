# Phase 6D · 三次已完成训练的归档回查

2026-12-15，T04 启动前已结束 124 项监督任务，其中有 12 次非零退出，计入资源成本。参见[清单](../../results/pcss_phase6b/engine/resources03/sessions.csv)、[555 次采样](../../results/pcss_phase6b/engine/resources03/telemetry.csv)。GPU 监督任务总墙钟 3.820 小时，其中三臂正式下游合计 10,252 秒、预训练 420 秒、工程 Smoke 1,355 秒、L1 共 1,724 秒。计时涵盖进程加载、评价与等待，不能作为纯 CUDA 内核时长。Windows 追加 d00-resources-01 日志等 3 件，包 SHA256 为 `a23da1ca8848ed346d3dcc7c0e75ac0c211e9988fa0462f654fc98eeed8ef8ba`，已验真、抽恢复和登记。

T04 于 05:28:48 CST 从 E000 启动，正式下游第 4/8 次。启动实测系统盘 17,580,630,016 B，门槛 14,357,102,592 B。Seed42 与 T02 同一原生初态，同一 B05 和 A0。仅加入 SupCon ×8。前五轮连续性检查通过，未依据短程 AP 进行取舍。

## 阶段核对与最终验收的区别

- [累计私有包清单](../../results/pcss_phase6b/e00/archives_dev01/packages.csv)及[汇总](../../results/pcss_phase6b/e00/archives_dev01/totals.json)覆盖 25 包 4,954 个成员，原始 8,849,588,584 B，压缩 7,070,673,652 B。三个已完成正式臂共 123 份 PT、240 份 NPZ 通过内部 CRC。复原发布前像并与两张索引逐件对照。正式臂 110 份中间权重的移除记录与白名单吻合，另有十个编译缓存见[专项报告](D00_ROTATE.md)。归档包内成员数量和实验独立文件数含义不同。
- 上述为 [archives.py](../../scripts/pcss_phase6b/delivery/archives.py) 的部分模式，状态固定为 PARTIAL_DEVELOPMENT_ONLY。正式回查须核对八臂独立证据摘要、索引发布与轮转回执，正式模式另要求最终资源包。归档包表反映发布时的数量，逐文件表反映服务器留存变更。
- [live.py](../../scripts/pcss_phase6b/delivery/live.py) 只调用远端 audit 模式，按历史 R3 已验真清单检查环境、历史端点与回放，复核本轮正式臂、权重及当前严格供包账本。原始数据、V1 TEST 不在扫描范围。仅在 Phase 6E 取得八臂证据后出具最终回执。
