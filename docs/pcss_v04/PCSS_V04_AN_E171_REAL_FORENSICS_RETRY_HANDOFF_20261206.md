# PCSS v0.4 Pilot-AN E171｜第二次隔离取证交接

**Update3571 精确重建通过。Update3572 首次异常定位到原生 Segment Proto 的 `model.23.proto.cv2.conv`，FP16 卷积输出 8 个 `+Inf`。** Pilot-AN 正式 HOLD 保留，等待独立科研审计。

- 基于 `54e0fa06a6d76fca4759b1d9322c8bec4638ed06`，以 `borescope7` 的原 RTX 3080 Ti 环境及历史部署执行。实际取证目录 `/root/autodl-tmp/pcss171r_UmfdMGmW/run`。启动前一次导入失败来自系统 Python 缺少 Ultralytics，两次真实调用数都为 0，旧现场保留在 `/root/autodl-tmp/pcss171r_19vsndRM`。固定运行使用原项目虚拟环境，历史软件和训练源码未改。
- 唯一真实 Update3571 与账本全部 27 个可比较字段精确相等，完整重建态 `46,934,180 B`，SHA256 `425b39568533a28819fe263b7c67ef19b19eefa06605c4a67fca55fd072f8f12`。CPU 回读和各恢复域通过。文件在本地结果目录及服务器 `/root/autodl-tmp/pcss171r_UmfdMGmW/run/deliverables/UPDATE3571_RECONSTRUCTED_STATE.pt`，Git 发布校验清单与诊断证据。
- 条件授权触发了 Batch Index 1 的一次前向。首个非有限算子为 `aten.convolution.default`，卷积输入激活和 FP16 权重均有限。前向在 BN、激活和损失各分项之前停止，历史 YOLO 汇总未重新求值。候选修复为 `Proto.cv2` 局部 FP32，需另批验证。
- 52 项关键原件前后 SHA256 完全一致。Update3572 反向、AdamW/GradScaler/EMA 更新和 VAL/TEST 访问均为 0。本轮未恢复正式训练。Python 路径保护覆盖可信代码执行与专用缓存管理，不提供对恶意原生代码的完整内核隔离。

[Update3571 重建报告](../../results/pcss_v04/an_e171_isolated_reconstruction_retry_20261206/UPDATE3571_RECONSTRUCTION_REPORT.md) · [Update3572 首个异常报告](../../results/pcss_v04/an_e171_isolated_reconstruction_retry_20261206/UPDATE3572_FIRST_NONFINITE.md) · [执行回执](../../results/pcss_v04/an_e171_isolated_reconstruction_retry_20261206/ISOLATED_EXECUTION_RECEIPT.json) · [证据 SHA256](../../results/pcss_v04/an_e171_isolated_reconstruction_retry_20261206/SHA256SUMS) · [完整快照 SHA256](../../results/pcss_v04/an_e171_isolated_reconstruction_retry_20261206/STATE_SHA256SUMS)
