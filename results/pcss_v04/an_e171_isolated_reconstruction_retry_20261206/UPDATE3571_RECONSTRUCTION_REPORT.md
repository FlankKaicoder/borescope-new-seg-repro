# PCSS Pilot-AN E171｜Update3571 隔离重建报告

**PASS_EXACT_RECORDED_FIELDS。** 从原 E170 / Update3570 恢复后，调用一次历史 `train_step`，执行完整 Update3571。全部可比字段与原始账本逐项、全精度相同，完整状态经 CPU 回读和指纹核验。历史 Update3571 更新后的原始完整张量快照缺失；结论限于与原账本及恢复身份的精确一致。 [完整对照和状态验收](UPDATE3571_COMPARISON.json)

## 输入与恢复

- E170 SHA256 `b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7`。核验 MASTER/EMA 参数、Decoder、AdamW、LambdaLR、GradScaler、RNG、BN 与 Backend。MASTER 和 EMA 各 270 个 BN 缓冲。原 AMP FP16、Batch32、Lambda 24 和 H200 冻结配置通过绑定检查。 [E170 完整恢复回执](E170_RESTORE_RECEIPT.json) · [历史源码与输入绑定](ISOLATED_INPUT_BINDINGS.json)
- 在原始 E171 Batch Index 0 上，对照源 Packet、原始和适配后的 ReplayTrace、Matching、N Replay、ROI Target 及全部三个 LR。两例原曝光与账本一致。 [Update3571 调用密封记录](BEGIN_UPDATE3571.json)

## 全精度比较

| 字段 | 历史值 | 重建值 |
| --- | ---: | ---: |
| YOLO Loss | 234.71041870117188 | 234.71041870117188 |
| SupCon Loss | 3.074704647064209 | 3.074704647064209 |
| PCSS CE | 0.2666074335575104 | 0.2666074335575104 |
| PCSS Dice | 0.18385916948318481 | 0.18385916948318481 |
| PCSS Loss | 0.4504666030406952 | 0.4504666030406952 |
| Total Loss | 270.1192321777344 | 270.1192321777344 |
| 裁剪前联合梯度 L2 | 191.8444366455078 | 191.8444366455078 |
| 裁剪后联合梯度 L2 | 10 | 10 |
| EMA updates | 3571 | 3571 |
| Decoder updates | 3320 | 3320 |
| AMP Skip | 0 | 0 |
| 各组 LR | 0.0015850000000000003 | 0.0015850000000000003 |

30 个账本字段中，27 个可比的科研与身份字段严格相等。原方案指定的 3 个运行时字段单列。重建当步墙钟耗时 40.5129 秒，历史记录 0.3313 秒，自独立冷缓存运行的耗时仍包含编译。分配显存峰值 5,830,410,240 B，保留显存峰值 6,306,136,064 B，均不进入科学一致性 Gate。 [原始重建账本行](UPDATE3571_EXECUTED_ROW.json) · [全部字段对照](UPDATE3571_COMPARISON.json)

## 完整状态交付

- `UPDATE3571_RECONSTRUCTED_STATE.pt`，`46,934,180 B`，SHA256 `425b39568533a28819fe263b7c67ef19b19eefa06605c4a67fca55fd072f8f12`。服务器原样产物位于 `/root/autodl-tmp/pcss171r_UmfdMGmW/run/deliverables/UPDATE3571_RECONSTRUCTED_STATE.pt`，同目录本地副本已重新核验字节数及 SHA256。二进制不写入 Git，Git 记录其独立校验清单。 [快照 SHA256](STATE_SHA256SUMS)
- 按参数核验 AdamW slots 与时钟，294 个主任务参数为 3571，4 个 Decoder 参数为 3320。90 个 A 路 BN 计数各增 1，N 路 BN 不变。GradScaler scale 为 2.0，growth tracker 为 1571。检查 scheduler 与 RNG 提交态，游标恰好推进到 Index 1。10 项完整状态 Gate 全部通过。
