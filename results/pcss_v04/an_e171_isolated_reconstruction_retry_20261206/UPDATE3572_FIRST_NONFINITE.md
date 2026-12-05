# PCSS Pilot-AN E171｜Update3572 首个非有限张量

**单次回放复现了非有限值，并定位到历史 YOLO 汇总报错之前的首个异常算子。** E171 Batch Index 1 的唯一一次原 AMP FP16 前向，在原生 A 路的 `model.23.proto.cv2.conv` 停止。`aten.convolution.default` 的输入和权重均有限，FP16 输出首次出现 **8 个正无穷**。历史账本的 `Nonfinite J1 yolo` 汇总值未重新计算，本次按授权在首个异常处停止。 [Update3572 回执](UPDATE3572_LAYER_FORENSICS.json) · [单次调用与 Batch 身份](BEGIN_UPDATE3572.json)

| 张量 | Dtype | Shape | 有限值范围 | NaN | +Inf | −Inf |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 卷积输入 | FP16 | `[32,64,160,160]` | −154 至 166 | 0 | 0 | 0 |
| 卷积权重 | FP16 | `[64,64,3,3]` | −2.927734375 至 2.814453125 | 0 | 0 | 0 |
| 卷积输出 | FP16 | `[32,64,160,160]` | −38,560 至 65,440 | 0 | **8** | 0 |

## 算子与实际顺序

- 此结果为第 **838** 个 ATen 调用、总事件 **1679** 的算子输出。随后日志写入首个非有限事件并停止。模块路径为 `model.23 → proto → cv2 → conv`。上游图像、Backbone 和 Neck 没有先于该算子的可证实非有限事件。观测器记录了 839 个 module hook 事件，首次异常由 ATen 边界先捕获，因此没有异常的 module post-hook。
- 实际调用链为 `forward_train → model(batch) → BaseModel.loss → predict → Segment.forward → Proto.forward → cv2.conv`。`Proto.forward` 在上采样之后进入 `cv2`。异常发生在 `cv2.bn`、激活及 `Proto.cv3` 之前，也在 Seg Mask 运算与 YOLO 各损失分项、TAL 和总归约之前。异常属于 **Segment Proto 生成路径**，尚无 Box、Cls、DFL 或 Seg 损失分项的异常数值证据。
- 失败输出为实际卷积结果，含 52,428,792 个有限值和 8 个 `+Inf`，无 NaN 或 `−Inf`。它不属于未初始化分配或经验证的 SupCon 负无穷掩码哨兵。保护包装保留原 ROIAlign 编译路径的处理，本次在到达 ROIAlign 前即停止。 [原始观测事件（gzip）](TENSOR_HOOK_LOGS/observer_events.jsonl.gz) · [未压缩观测日志 SHA256](OBSERVER_RAW_SHA256.txt) · [观测器小型 CPU 验收](OBSERVER_CPU_CHECK.json)

## FP16 证据与最小修复候选

全部卷积操作数有限，结果 dtype 是 FP16，有限输出的上缘 65,440 接近 FP16 最大有限值 65,504，且同一输出已有 8 个 `+Inf`。这为 **Proto.cv2 卷积输出的 FP16 范围溢出** 提供直接证据。单次观察能定位到卷积算子输出边界，cuDNN 内部具体累积或写回位置不可见。该张量出现在 A 路原生模型内，发生时尚未执行本步 N 路或 PCSS 辅助 ROI/loss。现有证据未证明此前训练中哪一项因素使这次卷积达到该范围。

后续若另行获批，建议只在 `Proto.cv2` 的卷积至 BN/激活保留局部 FP32，归一化后再回到原 AMP 路径，避免在卷积与 BN 之间提前将大幅值转回 FP16。先在封存的 Update3571 状态与同一 Batch 上检验该候选是否让该处及其后续 YOLO 分项有限，再决定是否需要独立训练实验。本轮没有实施修复或进行 FP32 扫描。

唯一一次前向没有反向，也没有更新 AdamW、GradScaler 或 EMA。重建状态文件与快照指纹在临时前向后通过复核。正式 Pilot-AN 继续 HOLD。 [执行回执](ISOLATED_EXECUTION_RECEIPT.json)
