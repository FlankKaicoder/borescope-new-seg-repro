# PCSS v0.4 H200 续训交接

**Pilot-A E200 PASS · Pilot-AN E171 数值 HOLD · 等待科研审计**

2026-11-30 按授权启动串行续训。两臂分别从自己的精确 E50 状态恢复。Pilot-A 完成 E200 验收后，Pilot-AN 才启动。新实验以 `77799bb518e3cce4b9cebd4101dc033aea49ad3c` 部署，E55 的 VAL 供批故障由 `98aee1140773e097ce2a1dd4181f08c4c89fa671` 处理。两次部署均取已提交的分支归档。冻结配置、原始实验和原始 E50 保留，TEST 访问为 0。 [完整结果](../../results/pcss_v04/continuation_h200_seed42_20261130/REPORT.md)

## 终点与恢复边界

| arm | 完整 epoch / update | 续训更新 | 正式 VAL | 状态 |
|---|---|---:|---:|---|
| Pilot-A | E200 / 4200 | 3,150 | 120 | PASS |
| Pilot-AN | E170 / 3570 | 2,520 已进完整 checkpoint，另有 3571 已更新并落盘 | 96 | E171 / 3572 在 YOLO 前向有限性检查触发 HOLD |

两份 E50 的隔离 Smoke 核对全部模型与恢复域及实际 J1 Update1051 的 LR。正式首步从 E51、1051 进入，三组 LR 0.007525。E55 的 AN 首个 VAL 供批过程遭遇路径过长，8 个预取项在发送前失败。E55 恢复从 1155 完整 checkpoint 开始，原始 BEGIN、重试回执与四个成功评价共存，从 1156 进入下一轮，训练更新重放次数为 0。 [恢复与停止证据](../../results/pcss_v04/continuation_h200_seed42_20261130/evidence/pilot_an/HOLD_E171_RECEIPT.json)

AN Update3572 的前向在原生 YOLO 项检查时报非有限。该步没有进入反传、GradScaler、AdamW 和 EMA，不能归因为 AMP Skip。3571 的张量状态随中止进程退出，完整恢复文件止于 3570。数值问题触发后未重新排队，GPU 已空闲。

## 文件位置和 SHA256

- 服务端续训根目录 `/root/autodl-tmp/pcss_v04_continue_h200_seed42_20261130`。两臂保存完整 `steps.jsonl`、`epochs.jsonl`、正式 VAL 回执和 54 个计划边界二进制。A 的 Last 为 E200。AN 的最后完整 checkpoint 为 E170。
- 原始 E50 根目录 `/root/autodl-tmp/pcss_v04_pilot_seed42_20261130`。原始文件与用户给定的 SHA256 匹配。
- 完整监督日志、IPC 恢复后的 AN 日志、部署归档、两份只读证据包在 `/root/autodl-tmp/pcssc_h200_control_20261130`。原始 J1 核验归档在 `/root/autodl-tmp/pcss_v04_h200_j1_archive_20261130_1/j1`。

| 文件 | SHA256 |
|---|---|
| A 原始 E50 | `9688e1a2b8af4eb5e14a9c0bd2621c736b7fe87fc0eb12ca8446a3f0704029a3` |
| AN 原始 E50 | `0a31bc9430237d6379e5eca78286d1ff51c1a53ab75c211a37939ed94c813d6b` |
| A E100 | `56d4fce4615dfde2cd7aa09aa565317fbfc74b76a912c6d56f90d5f641b5ebde` |
| A E200 Last | `717defc9714a2947a9cd83978128bef2ad00060270e6fc476da09a1ea653a533` |
| A MASTER Best E195 | `2decd4c81de35e7bd0a9e0d0794dfc3c307274d0a3099c3cd8d7cf58705a7629` |
| A EMA Best E190 | `fcf41178048f7752d410dc5be356618875fed581e32e4290680967879072eadb` |
| AN E55 IPC 恢复 | `f5c3e5708f08a27496d91f11c7768b657f6393a97ede2d3b073a7269437bebbc` |
| AN E100 | `b7a4be3adeb29e81a61325f88c294c09bf671d5d3ed4498a01c3ba3a80e5dac5` |
| AN E170 MASTER/EMA 窗内 Best 与最后完整恢复文件 | `b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7` |
| A 完整验收 | `6616ab877d1b700470653367d3a1fe21c24b573bd98d987a2f5c4c8e834a5c98` |
| AN 数值 HOLD 核验 | `99470bad4c9401953e4562758f881cb9257225726fb0b81e965011e7e7310efb` |
| A 只读证据包 | `3e2aa7857e106fba4cf4b0e87843421e55d7a04d15991f88d958019c68f042bb` |
| AN 只读证据包 | `b4c44c839450ce0c329887edb726c2237727be24822ee104bb00cc10c9ac996c` |
| 89 条终态文件指纹清单 | `422b8d30ae4e59d701e5f5f8069391e551f91d08ef0d0e2a54fd7e7aae209303` |

[Checkpoint、Journal、部署和日志 SHA256](../../results/pcss_v04/continuation_h200_seed42_20261130/evidence/terminal_sources.sha256) · [本地交付文件 SHA256](../../results/pcss_v04/continuation_h200_seed42_20261130/SHA256SUMS)

## 审计复现

从服务端的 A 与 AN 证据包提取结果元数据到同一个干净目录。该操作只需要评价回执、状态回执和日志。下列入口从现有结构化记录和 J1 控制台 AP50 归档生成表图。

```text
python -B -m tools.pcss_v04.continuation_compare --held-an \
  --j1 <verified-j1-archive> \
  --pilot results/pcss_v04/pilot_seed42_20261130 \
  --continuation <extracted-two-arm-receipts> \
  --output <fresh-analysis-directory>
```

三臂 3,570 个完整位置的 TRAIN 身份一致。两 PCSS 臂含 3571 在内的 2,521 个续训更新回执一致覆盖原生输入、几何、匹配、N 回放、ROI 标签和类曝光。54 份续训检查点及 216 份正式 VAL 的绑定已核验。E200 的 J1 与 A 有实测，AN 四口径标为 HOLD。 [统一 VAL 汇总](../../results/pcss_v04/continuation_h200_seed42_20261130/e55_e200_validation_summary.csv) · [E200 三臂状态](../../results/pcss_v04/continuation_h200_seed42_20261130/e200_three_arm_status.csv)

停止在现有验收边界，等待用户和 ChatGPT 审计。
