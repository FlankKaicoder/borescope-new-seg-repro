# Pilot-AN E171 隔离重建交接

2026 年 12 月 6 日，北京时间。**E170 完整恢复通过，Update3571 重建未完成，Update3572 前向未执行。原 Pilot-AN 保持 HOLD。**

本轮在 `borescope7` 使用单张 RTX 3080 Ti、原始部署覆盖和原 H200 配置。E170／3570 检查点和原 AN 账本 SHA256 验真。逐域核对通过，包括 MASTER、EMA、AdamW、LambdaLR、GradScaler、RNG、BN 与后端。Update3571 初始 Batch32、匹配、ReplayTrace、N Replay、ROI Target 和原三组学习率均与原记录一致。 [恢复验收](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/E170_RESTORE_RECEIPT.json) · [逐项对照](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/UPDATE3571_COMPARISON.json)

唯一一次 Update3571 调用在确定性 ROIAlign 触发的 Triton 编译处中止。取证包装器的禁删除规则拦截了 `FileCacheManager.put` 清理隔离临时目录。完整训练更新为 0，反向、AdamW、GradScaler、EMA、新 VAL 和 TEST 均未执行。没有新的 Update3571 完整状态可提交，Update3572 没有张量 Hook 观测。服务器隔离目录是 `/root/autodl-tmp/pcss_an_e171_isolated_20261206`，源输入事后 SHA 复核一致。 [实际异常堆栈](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/ISOLATED_EXECUTION_RECEIPT.json) · [阶段二状态](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/UPDATE3572_LAYER_FORENSICS.json)

历史异常仍只确认 A 路原生 YOLO 汇总非有限。首个异常算子、NaN 或 Inf 类型、具体损失分项及 FP16 数值范围尚无新证据。下次隔离取证需先审查编译缓存准备或保留策略，并另外获得执行授权。此次尝试未重跑。 [完整重建报告](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/UPDATE3571_RECONSTRUCTION_REPORT.md) · [数值定位边界](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/UPDATE3572_FIRST_NONFINITE.md)

证据 SHA256 清单摘要为 `9ec6f706b6d864c526a22438f01d3c1a4346eb2d62bd305fef7ef456dcc4a5b2`。 [逐文件 SHA256](../../results/pcss_v04/an_e171_isolated_reconstruction_20261206/SHA256SUMS)
