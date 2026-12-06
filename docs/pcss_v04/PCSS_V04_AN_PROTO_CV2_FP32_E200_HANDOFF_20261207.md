# PCSS-AN Proto.cv2 局部 FP32 修复续训交接

**PASS_E200。** 独立修复分支在 borescope7 的 RTX 3080 Ti 上由 E171/3591 验真接续，从 E172/3592 连续完成到 E200/4200。新增 609 次有效更新，AMP Skip 为 0。E175、E180、E185、E190、E195、E200 各完成 MASTER Standard、MASTER Fixed、EMA Standard、EMA Fixed，共 24 个正式 VAL Pass。TEST 访问为 0，原 Pilot-AN 继续 HOLD。

训练于北京时间 2026-12-06 23:17:59 开始，23:58:35 完成，总历时 40 分 36 秒。训练显存峰值为 allocated 6.103 GiB、reserved 6.525 GiB。交接验收于 2026-12-07 整理。

## 恢复身份与工程接续

- 审计基线为 `2918b834c9c15371d07384f3e8961f1a08f30ec0`，运行分支为 `codex/pcss-an-e171-proto-cv2-fp32-repair`。E171/3591 输入 SHA256 为 `cd1e111dac75b2494b31f2fe69b770a998a7b89719ef7c490f0f627dd832d7cd`。
- 使用审核过的历史模型、Decoder 和参数映射，恢复 MASTER、EMA、AdamW、Scheduler、GradScaler、RNG、BN 与 Backend。E172 首步三组 LR 均为 `0.0015355000000000002`，符合原 H200 调度。每步按原 ReplayTrace 和匹配记录核验 Batch、Matching、N Replay 与 ROI Target。
- E172 的 21 步全部通过，完整 E172/3612 Checkpoint 已保存并通过 CPU 回读。运行器写入 epoch 账本后，JSON 将 AdamW 计数表的整数键序列化为字符串，导致缓存退役前的字典比较中止。保留了初次中止回执。修正回执键类型后，重新验真 E172/3612 完整状态，再从 E173/3613 接续，重复更新为 0。
- 续训沿用 A/N 两路 Proto.cv2 Conv→BN→SiLU 局部 FP32，随后转回 FP16。A 的梯度完整，活跃辅助步的 N 无梯度且 BN 缓冲逐位一致，使用当前 A 的 FP32 biased BN 统计量。Seed42、Lambda24、SupCon 8、Batch32/尾批28、ROIAlign 16×16、1.3 倍外扩、AdamW、Clip10 与原 H200 调度保持冻结。
- GradScaler 在 Update4000 按历史设置从 2 增至 4，AMP Skip 为 0。E200 的 scaler 为 4、growth tracker 为 200，EMA updates 为 4200，Decoder updates 为 3901，Scheduler last_epoch 为 199。
- A 路 Conv 的 609 次观测中，3 个有限元素超过 FP16 有限范围，最大值为 65,821.8671875。N 路 561 次观测无元素超过该范围。所有步的 BN、SiLU、转回 FP16 的输出、YOLO 各分项、梯度、参数与 AdamW 状态通过有限性检查。

## E200 的正式 VAL 指标

| Pass | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| MASTER Standard | 0.618953 | 0.358302 | 0.600946 | 0.325233 |
| MASTER Fixed | 0.530969 | 0.309219 | 0.513347 | 0.292234 |
| EMA Standard | 0.623808 | 0.361781 | 0.604006 | 0.327295 |
| EMA Fixed | 0.531961 | 0.310094 | 0.514086 | 0.292046 |

冻结的原生 VAL 评价器使用 FP32，Standard/Fixed 置信阈值分别为 0.001 / 0.25，NMS IoU 为 0.70，样本为 154 张图像和 296 个实例。每个回执均绑定 Checkpoint、角色状态、Evaluator 和 VAL 文件清单 SHA256。MASTER 与 EMA 在修复续训窗口内均以 E195 为 Best，选择规则沿用 Standard 的 Box AP50–95 + Mask AP50–95。结果属于 Seed42 的中途修复轨迹。

## 文件与完整性

- 服务器独立训练目录为 `/root/autodl-tmp/pcss171r_HlU8u4YX/run/pilot_an`。本地对应目录为 `E:\github_repositories\borescope-pcss-v04-e171-publish-20261206\results\pcss_v04\an_proto_cv2_fp32_e200_20261206\run\pilot_an`。
- E200 Last 的 SHA256 为 `14fb0b5ca2b11d91c7c3c5426df4f04a8f6b71cd42a7f2c9841a77e03d7eff9e`。E195 Best 的 SHA256 为 `c2bac1f815c13f04515ac0b61541b7aa69ed734be542b52f8f444a2b848d936d`。两者均包含 MASTER、EMA 和完整训练状态。
- 本地验收重新计算了 E172 以及六个正式边界的共 7 份 Checkpoint 文件 SHA256，计 328,537,468 字节。服务器上的完整 CPU 回读结果同时绑定 MASTER、EMA、AdamW、Scheduler、GradScaler、RNG 和 Backend。两次进程启动前后 85 项原始文件的 SHA256 均一致。
- Git 交付包含精度补丁、执行与恢复源码、609 步账本、29 个 Epoch 回执、24 个 VAL 回执以及 SHA256。二进制 Checkpoint 同时保存在上述本地和服务器目录，Git 提交了对应回执与完整哈希清单。

[指标报告](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/RESULTS.md) · [完整指标 JSON](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/METRICS.json) · [本地验收](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/ARTIFACT_ACCEPTANCE.json) · [E171 恢复回执](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/run/pilot_an/RESTORE.json) · [E172 工程接续回执](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/run/pilot_an/RESTORE_E172.json) · [Checkpoint SHA256](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/CHECKPOINT_SHA256SUMS) · [证据 SHA256](../../results/pcss_v04/an_proto_cv2_fp32_e200_20261206/SHA256SUMS)

修复分支在 E200 停止，等待 ChatGPT 独立科研审计。
