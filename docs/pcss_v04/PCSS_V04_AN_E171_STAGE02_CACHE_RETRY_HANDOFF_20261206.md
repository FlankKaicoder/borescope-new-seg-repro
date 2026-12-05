# PCSS Pilot-AN E171｜Stage 0.2 冷缓存复验交接

**Stage 0.2 PASS，正式 Pilot-AN HOLD。** `borescope7` 单张 RTX 3080 Ti 上，2 ROI/2 张 N、5 ROI/5 张 N 的独立冷缓存前反向均通过。两档 A 梯度全有限且非零，N 无梯度。AOT 前反向图、Inductor Triton wrapper、实际 cubin、原子发布及临时叶目录清理均有对应证据。

- 成功取证目录 `/root/autodl-tmp/pcss171c_rcgTNyWI`。首次工程失败现场 `/root/autodl-tmp/pcss171c_W4l7BVNl` 保留。该失败由初版 Python 审计误拒 CPython 的 PTX tempfile 目录占位事件造成。修正仅针对本次专用缓存的审计，未修改历史训练源码。
- 原件前后各 49 个 SHA256 核验通过。全程为合成数据，真实 Checkpoint 和 Batch 未加载，Update3571、Update3572、VAL、TEST 和参数更新均为 0。
- 采用用户批准的可信代码及 Python 路径级保护。该范围不提供原生恶意代码的完整内核隔离保证。
- 真实取证尚未授权。保持原冻结配置和原 HOLD，待授权后才核验并恢复 E170，重建一次 Update3571。只有历史可比字段和新状态快照通过验收，才可按授权执行一次 Update3572 前向。

[预检报告](../../results/pcss_v04/an_e171_stage02_cache_retry_20261206/STAGE02_CACHE_RETRY_REPORT.md) · [执行证据 SHA256](../../results/pcss_v04/an_e171_stage02_cache_retry_20261206/SHA256SUMS) · [历史 E171 隔离取证](PCSS_V04_AN_E171_ISOLATED_RECONSTRUCTION_HANDOFF_20261206.md)
