# EXP18 J1 step 2071 固定完整监督数值诊断

2026-11-28，北京时间。**本轮在 FP32 结束后触发显存余量门槛，维持 `FP32_NUMERICAL_HOLD`。** FP32 的 YOLO loss 和梯度与前轮参考一致。设备最低采样空闲为 0.150 GiB，allocator 余量为 0.518 GiB，均低于 1 GiB 门槛。AMP 阶段未启动，现有证据无法判断固定离散分配后剩余的 **8.9770%** 梯度差异是否主要来自连续 TAL 目标。

## 本轮实际结果

- 仅使用封存的 J1 TRAIN step 2071、Batch32，以及同一份 COCO 派生初始化、BN Buffers、RNG 和参数域。FP32 从封存的 416 个正样本锚点和 GT 索引恢复一次连续分数和回归目标，直接在同一次 criterion 调用中取证。
- FP32 的 YOLO loss 为 **492.9314270019531**，与上轮逐值一致。FP32 R4-C v3 逐参数梯度 NPZ 与上轮逐字节一致，SHA-256 为 `31f0bd7162a499fd0d2c93017ae5e87f58a631a224b24a6cea7bc4258d284ed9`。输入、参数域、BN 和 RNG 摘要核对通过。没有参数更新。
- FP32 分类损失入口的 target scores 摘要与封存摘要一致，另记录了原始和按 stride 缩放的回归框、前景 DFL 距离、锚点网格与 loss 权重归一化分母的摘要。显存门槛在监督 NPZ 写出之前触发，实际保留的是这些目标的摘要和完整 FP32 梯度。
- 同版 Ultralytics 的 CPU 用例通过。它验证 AMP 路径中形如 `target_scores.to(prediction.dtype)` 的目标舍入可在 BCE 入口被共享 FP32 target scores 替代，同时保留原预测、autocast 和原始 loss 算子，并验证不同预测 dtype 实际使用同一份 FP32 框和 DFL 距离。这项测试只证明接口处理，真实 AMP 目标一致性未实测。

## 与封存结果的对照

上轮的固定离散 TAL 梯度用 R4-C v3 的 NumPy 流程复算一致。它保留各精度自己的连续目标。下面的历史值只用于定位本轮待检验的残差。

| 条件 | FP32 YOLO loss | AMP YOLO loss |
|---|---:|---:|
| 上轮固定离散 TAL | 492.931427 | 493.134735 |
| 本轮固定完整监督 | 492.931427 | 未执行 |

| 参数域 | 上轮固定离散 TAL 相对 L2 | 上轮固定离散 TAL 余弦 | 本轮固定完整监督 |
|---|---:|---:|---|
| 全参数 | 8.9770% | 0.996273 | 缺 AMP 配对 |
| Backbone 0–10 | 9.0027% | 0.996296 | 缺 AMP 配对 |
| Neck 11–16 | 9.8761% | 0.995378 | 缺 AMP 配对 |
| Neck16 | 10.7506% | 0.994369 | 缺 AMP 配对 |

已确认离散 TAL 分配影响这批梯度，先前从 13.3848% 降至 8.9770%。本轮没有得到共享完整监督下的 AMP loss 或梯度，无法把 8.9770% 归给连续目标，也无法量化完整监督固定后的数值残差。相对 L2 ≤ 5% 与余弦 ≥ 0.99 仍为原判据。

## 显存与调用账本

同一张 RTX 3080 Ti 12 GiB。FP32 的 allocator 峰值 reserved 在 YOLO VJP 阶段达到 **11.115 GiB**，当轮峰值 allocated 为 **8.404 GiB**。设备采样和 allocator 余量两项均低于 1 GiB。没有 CUDA OOM 异常，退出码 1 来自保护门槛。VJP 阶段的 reserved 峰值已定位，现有观测不足以归因到某个算子或分配事件。

| 调用 | 实际 | 预算 |
|---|---:|---:|
| CUDA 初始化、封存包载入、COCO 加载、模型构造、stride 探测前向 | 各 1 | 各 1 |
| A 全网前向 | 1（FP32） | 2 |
| YOLO criterion | 1（FP32） | 2 |
| FP32 在封存锚点上恢复 TAL 连续目标 | 1 | 1 |
| AMP 重放完整监督 | 0 | 1 |
| YOLO 组件 VJP | 1（FP32） | 2 |
| N 前缀、联合 backward、optimizer update、VAL、TEST | 各 0 | 各 0 |

服务器仅运行一次，20:20:24–20:20:34，9.55 秒。退出后 GPU 计算进程为 0。λ 标定、正式训练和 Smoke 均未执行。未启动后续诊断，等待审查。

## 复核入口

- [FP32 实测](fp32_fixed_targets.json)、[HOLD 回执](hold.json)、[独立审计](FIXED_TARGETS_AUDIT.json)、[调用账本](attempts.jsonl)、[退出回执](PROCESS_EXIT.json)。
- [CPU 定向回归](CPU_FIXED_TARGETS_REGRESSION.log)、[执行绑定](fp32_fixed_targets_approval.json)、[文件 SHA-256 清单](SHA256SUMS)、[前轮固定离散结果](../3080ti_fixed_tal_2071_20261128/README.md)。
- 服务器原始结果位于 `/root/autodl-tmp/exp18_gpu_engineering_v2/fixed_targets_01`。执行源码为 `3135dcb60950ddc4c1ada61ea38015dcbddec3b2`。
