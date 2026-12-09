# Phase 4 科研审计交接

Phase 3 的已审计基线提交为 `0d49856f7dd30bbe40599dd2ee2ae7cf9ebf2917`。Seed142 正式训练源码为 `b8ce5752e562b0139bff7dcbafb10f025db5ac71`，双种子报告源码为 `daeb0f42f13f9b23a51bf071358ab10e37bfa7c4`。

Seed142 真实独立回放共 4,200 步，实际匹配 495 个 Polygon。四臂按同一回放逐批校验。初始化预验绑定了本种子原生模型、SupCon 投影头和 PCSS Decoder；C1/C2 共享辅助曝光、类别权重及 Polygon 目标。

本轮状态为 COMPLETE，Seed142 共 640 份正式 VAL 回执。报告同时复用 Seed42 的 J0、C0、C1、C2 验收证据。原始逐步日志、完整检查点及 VAL 全回执可从 Windows 逐臂流式归档恢复，总体归档索引保存包级与成员级哈希。C5 继续关闭。

完整归档 `E:\autodlwenjian\exp18\pcss-phase4-seed142-20261208`。

[协议](PHASE4_PROTOCOL.md) · [结果](PHASE4_RESULTS.md) · [机器验收和归档证据](../../results/pcss_phase4/seed142_h200_20261208/FINAL_ACCEPTANCE.json)
