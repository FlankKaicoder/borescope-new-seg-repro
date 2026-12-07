# PCSS Phase 1 科研审计交接

审计对象为 `PCSS-V04-PHASE1-MECHANISM-20261207`，交付分支为 `codex/pcss-phase1-mechanism`。基线为已验收的 `f8120a6be404ba37edafb6cfa82628b6c15003da`。执行源码归档提交为 `03ccdbc2ed86bf43665b4eef183a86f604a54667`。Git SHA256 清单的路径相对于仓库根目录。当前交接状态为等待 ChatGPT 独立科研 Gate。Phase 2 尚未启动。

[本轮协议](PHASE1_PROTOCOL.md) · [本轮结果与候选](PHASE1_RESULTS.md) · [历史 AN E200 修复交接](../pcss_v04/PCSS_V04_AN_PROTO_CV2_FP32_E200_HANDOFF_20261207.md)

## 证据索引

| 项目 | 文件 |
| --- | --- |
| 路径、角色、状态与实际网络连接 | [冻结输入核验](../../results/pcss_phase1/mechanism_20261207/input_audit/verified_inputs.json) · [配置](../../configs/pcss_phase1/phase1.json) |
| Task 1 同源、Shuffle、错位、RGB | [类别汇总](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_by_class.csv) · [配对差](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_paired_deltas.csv) · [运行回执](../../results/pcss_phase1/mechanism_20261207/spatial/spatial_receipt.json) |
| Task 2 冻结 A-only 探针 | [评价汇总](../../results/pcss_phase1/mechanism_20261207/probe/probe_summary.csv) · [配对区间](../../results/pcss_phase1/mechanism_20261207/probe/probe_paired_deltas.csv) · [探针对比图](../../results/pcss_phase1/mechanism_20261207/probe/probe_comparison.pdf) |
| Task 3 真实 TRAIN 分层梯度 | [梯度证据目录](../../results/pcss_phase1/mechanism_20261207/gradient/) |
| 三项联合类级判读 | [类别诊断](../../results/pcss_phase1/mechanism_20261207/integrated/class_diagnosis.pdf) · [机读表](../../results/pcss_phase1/mechanism_20261207/integrated/class_diagnosis.csv) |
| 文件完整性 | [Git 交付 SHA256 清单](../../results/pcss_phase1/mechanism_20261207/SHA256SUMS) |

Windows 完整归档目录为 `E:\autodlwenjian\exp18\pcss-phase1-mechanism-20261207`。含各任务运行产物及日志、私有 ROI 映射及探针逐例文件、代表性 GT/预测面板、探针权重、执行基线和新增归档的 AN-FP32 E200 完整检查点。Windows 归档的根目录 `SHA256SUMS` 绑定全部归档成员。服务器隔离执行目录为 `/root/autodl-tmp/pcss_phase1_20261207`。Git 提交脱敏统计、派生图和可复现代码，原图、原始身份对照及模型张量留在内部归档。

## 复现与审计边界

AutoDL 运行时实测为单 RTX 3080 Ti 12 GiB、Torch 2.8.0+cu128、TorchVision 0.23.0+cu128、Ultralytics 8.4.117。将本分支的 `tools`、`configs`、`results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv` 和 AN 修复的 `src` 部署到新目录的 `source`，再将 [执行器](../../tools/pcss_phase1/run_autodl.sh) 置于新目录根层。按顺序用不同任务名调用，执行器为每项创建独立输出。

```bash
bash run_autodl.sh verify 01
bash run_autodl.sh probe 01
bash run_autodl.sh gradient 01
bash run_autodl.sh spatial 01
```

检查点文件名、目录和完整哈希以配置/回执为准。实验身份中唯一缺失的 J1-H200 E50 完整张量由原始 Update1050 commit 及 VAL 回执证明曾存在，现有轮转归档保留回执。另一条 EXP15 E50 文件的 SHA256 不匹配。此空位原样保留。

审计请分别追问以下决策。GT ROI 读出能否解释完整 AP 的关键变化，6 类的证据是否足以支持一个小矩阵，以及原 Pilot-AN 的数值 HOLD 和修复轨迹能否在新训练中从头验证。阶段放行由 ChatGPT 独立审计决定。
