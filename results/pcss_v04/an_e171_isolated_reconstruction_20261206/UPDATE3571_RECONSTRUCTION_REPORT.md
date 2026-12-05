# PCSS Pilot-AN Update3571 隔离重建报告

**HOLD。E170／Update3570 全状态恢复通过。唯一一次 Update3571 重建尝试在前向中止，完整更新数为 0。Update3572 未执行。** 原始 Pilot-AN HOLD 保留。 [隔离执行回执](ISOLATED_EXECUTION_RECEIPT.json)

## 封存条件与恢复

- `borescope7` 只有一张可见 NVIDIA GeForce RTX 3080 Ti。运行前可用显存 **12,219,580,416 B**，高于历史 AN 的已记录峰值保留显存 **7,514,095,616 B**。隔离数据盘可用 **12,734,230,528 B**。软件检查通过，Python 3.12.3、Torch 2.8.0+cu128、torchvision 0.23.0+cu128、Ultralytics 8.4.117 和 CUDA 12.8 与原固定规格一致。 [执行环境记录](BEGIN_UPDATE3571.json)
- 实验的历史训练组件来自封存部署包。Pilot 主代码为 `8b90519ff7f0fc7281bc71ffb21eab8c614fd97d`，续训与 E55 恢复覆盖分别为 `77799bb518e3cce4b9cebd4101dc033aea49ad3c` 和 `98aee1140773e097ce2a1dd4181f08c4c89fa671`，原生 EXP18 checkout 为 `41e09feb84f53938ef4a15503167272c7c44e05f`。封存配置仍为原 Batch32、FP16、Lambda 24、H200 学习率。仅在独立工作目录执行。 [部署与输入绑定](ISOLATED_INPUT_BINDINGS.json)
- 原 Checkpoint、AN 账本、Update3571 记录指纹逐一匹配用户给定值。隔离副本恢复的 MASTER、EMA、AdamW、LambdaLR、GradScaler、BN、RNG 和后端逐域哈希均与 E170 一致。每个模型角色 270 个 BN 缓冲，AdamW 298 个参数状态。E170 EMA／Decoder 计数为 **3570／3319**，GradScaler 的 scale 为 **2.0**、growth tracker 为 **1570**。 [E170 恢复验收](E170_RESTORE_RECEIPT.json)
- Update3571 输入来自原 E171 Batch Index 0，文件 SHA256、原始与经过适配的 ReplayTrace 各自复核一致。原生张量、Matching、N Replay、ROI Target 全部匹配原 AN 记录。恢复 RNG 在进入单步前保持一致。 [输入与历史逐项比较](UPDATE3571_COMPARISON.json)

## Update3571 对照

| 指标 | 原始记录完整精度 | 隔离尝试记录 | 差值 |
|---|---|---|---|
| YOLO Loss | `234.71041870117188` | 未产生可比记录 | 未计算 |
| SupCon Loss | `3.074704647064209` | 未产生可比记录 | 未计算 |
| PCSS CE | `0.2666074335575104` | 未产生可比记录 | 未计算 |
| PCSS Dice | `0.18385916948318481` | 未产生可比记录 | 未计算 |
| PCSS Loss | `0.4504666030406952` | 未产生可比记录 | 未计算 |
| Total Loss | `270.1192321777344` | 未产生可比记录 | 未计算 |
| 裁剪前联合梯度 L2 | `191.8444366455078` | 未产生可比记录 | 未计算 |
| 裁剪后联合梯度 L2 | `10.0` | 未产生可比记录 | 未计算 |
| EMA updates | `3571` | 未产生可比记录 | 未计算 |
| Decoder updates | `3320` | 未产生可比记录 | 未计算 |
| AMP Skip | `0` | 未产生可比记录 | 未计算 |
| Learning Rate | `[0.0015850000000000003, 0.0015850000000000003, 0.0015850000000000003]` | `[0.0015850000000000003, 0.0015850000000000003, 0.0015850000000000003]` | 三组差值为 0 |

已核对的是输入和实际进入 E171 时的学习率。旧步骤账本没有 Update3571 更新后的完整历史张量。本轮亦未完成训练更新和新状态保存，因此没有 `UPDATE3571_RECONSTRUCTED_STATE.pt`。尝试期间 A 的训练前向已经进入，临时 BN 缓冲未封存。AdamW、GradScaler、EMA 及反向调用均为 0。

## 中止证据

调用链到达原 `train_step → forward_train → _apply_decoder → torchvision.ops.roi_align → torch.compile / Inductor → Triton FileCacheManager.put → os.removedirs`。取证包装器将禁删除规则应用到了隔离编译缓存，因此在 Triton 清理临时目录时抛出 `PermissionError`。该例外发生在原代码的 `finite_loss` 和反传之前。服务器原件在失败后再次校验，封存输入保持原样。 [完整异常栈](ISOLATED_EXECUTION_RECEIPT.json)

本次最小流程修正应先解决隔离缓存契约。可审查与原软件、代码和 GPU 架构相符的已验真编译缓存，或经审批设计保留编译临时目录的隔离方式。任何重放都需单独授权。本轮已用完一次尝试，Update3572 的前置门槛未满足。原始数值异常的结论见 [Update3572 位置与限制](UPDATE3572_FIRST_NONFINITE.md)。
