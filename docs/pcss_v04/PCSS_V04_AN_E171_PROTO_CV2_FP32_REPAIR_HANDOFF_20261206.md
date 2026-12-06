# PCSS-AN E171 Proto.cv2 局部 FP32｜交接

**R1/R2 PASS。** 已从基线 `d83f76c` 和验收通过的 Update3571 快照出发，在 `borescope7` 完成唯一修复变量验证。局部 FP32 覆盖已有 `model.23.proto.cv2` 的 Conv、BN、SiLU，A/N 相同，归一化激活后转回输入 dtype。原 Backend、研究参数、模型键、优化器映射和 BN 机制通过验收。

- Update3572 修复后 A 卷积有 8 个超过 FP16 范围的有限元素，最大值 67,097.5390625。激活并回到 FP16 后最大值 20.109375。主/辅 Loss、同图反向、AdamW、GradScaler、EMA、A/N 梯度与 BN 约束均通过，AMP Skip 0。
- R2 按顺序完成 Update3573–3591，累计 20 次更新，E171 / Update3591 完整 checkpoint 通过 CPU 回读。下一接续位置 E172 / Index 0 / Update3592，仍需单独授权并在加载后应用相同 precision wrapper。
- E171 完整状态保存在本地结果目录 `checkpoints/E171.pt` 和 `/root/autodl-tmp/pcss171r_UqIsme4Q/run/deliverables/checkpoints/E171.pt`。SHA256 `cd1e111dac75b2494b31f2fe69b770a998a7b89719ef7c490f0f627dd832d7cd`。
- 53 项源文件前后 SHA256 相同。准备阶段误放前次隔离目录的内容已按旧执行 SHA 恢复，该处部分 staging mtime 变化见报告。正式 Pilot-AN **HOLD** 保留，未进入 E172、未访问 VAL/TEST。

[验证报告](../../results/pcss_v04/an_e171_proto_fp32_repair_20261206/REPAIR_REPORT.md) · [Update3572 证据](../../results/pcss_v04/an_e171_proto_fp32_repair_20261206/UPDATE3572_REPAIR_EVIDENCE.json) · [20 步记录](../../results/pcss_v04/an_e171_proto_fp32_repair_20261206/STEPS.jsonl) · [接续收据](../../results/pcss_v04/an_e171_proto_fp32_repair_20261206/E171_RESUME_RECEIPT.json) · [SHA256](../../results/pcss_v04/an_e171_proto_fp32_repair_20261206/SHA256SUMS)
