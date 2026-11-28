# EXP18 三臂训练容量与 VAL 汇总

2026-11-28（Asia/Shanghai）。**原生 V2 接线和容量核算通过，正式训练待用户授权。** 保留历史 `FP32_NUMERICAL_HOLD`。本轮执行正式 Claim、训练、真实 VAL、TEST 和 CUDA 均为 0。

## 容量结论

在实际服务器的项目路径 `/root/autodl-tmp/exp18_gpu_engineering_v2`，XFS project 3857 有效总配额 **50.00 GiB**，23:12 实测可用 **41.83 GiB（44,918,054,912 B）**。三臂计划需 **22.10 GiB（23,731,372,032 B）**，含 8 GiB 预留，项目盘还有 **19.73 GiB** 差额。现有项目盘可以容纳三臂，无需扩容或独立存储。

| 项目 | 三臂预算 |
|---|---:|
| 9 份永久恢复点、最多 6 份滚动状态、1 份发布空间 | 1.000 GiB |
| 两轮缓存/臂及当前在建的一轮，共 7 × 1,638 MiB | 11.197 GiB |
| MASTER/EMA Best、Last 和 1 份发布空间 | 0.406 GiB |
| Journal（含重放）和 120 份五轮诊断 | 0.469 GiB |
| 480 份 VAL 汇总（按每份 64 KiB 计） | 30 MiB |
| 日志、报告和临时文件 | 1.000 GiB |
| **工作量上限估算** | **14.102 GiB** |
| **工作量加 8 GiB 预留** | **22.102 GiB** |

容量以实际 CUDA 冷恢复完整状态最大值 46,662,707 B 和既有归档计量为依据。完整状态预算按 64 MiB/份，权重按 32 MiB/份。两轮缓存以 R5 原始 A 的最高轮用量 958,136,320 B、冻结 H200 的 N 规模和批次序列化开销估算。480 份汇总以 CPU 合成回执验收大小作校核，单份小于 64 KiB，实际正式 VAL 输出尚未生成。[冷恢复容量实测与元数据](../../results/exp18_gpu/3080ti_cold_restore_20261128/README.md) · [CPU 验收日志](../../results/exp18_cpu/formal_v2_summary_20261128/CPU_ACCEPTANCE.log)

## 输出与入口

- 原定每 5 Epoch 的 MASTER/EMA × STANDARD/FIXED 全部执行，每臂 160 pass，三臂共 480 pass。每个 pass 只写一个 JSON 汇总，其中包含 Box/Mask mAP50–95、P/R、七类 AP、固定阈值 Box/Mask TP/FP/FN、按冻结面积分档统计的 Mask Recall，以及 Checkpoint SHA、评价器 SHA、Epoch、角色与评价配置。
- 固定统计在本次 pass 的预测上按置信度 0.25、IoU 0.50 重算一对一匹配。STANDARD 的 AP 仍使用原阈值 0.001，FIXED 仍使用 0.25。框、掩膜和匹配临时数据留在内存，随 pass 结束释放。
- 原生 V2 接通两轮 TRAIN 缓存、汇总评价和 Last 导出。每臂保存 E0/E100/E200 完整状态、Best/Last、训练日志、五轮诊断和 `DONE.json`。两滚动槽在训练中轮换，完成并验收后按原协议退役。三臂按 J1 → A1-True → A1-Shuffled 执行，正式训练配置文件的 SHA 已复核。两条 A1 的 λ 同为 `10.198122024536133`。
- 以下命令只输出计划。正式子命令为 `train --approval <文件> --approval-sha256 <SHA256>`，继续使用独立的正式训练授权。

```bash
python -B -S -m tools.exp18.formal_v2 describe
```
