# J1-H200 与 PCSS E5–E50 对照审计交接

2026-11-30，北京时间。工作树 `E:/github_repositories/borescope-pcss-v04-preparation`，分支 `codex/pcss-v04-preparation`，审计基线 `7097a03906440da889ee0abe3a66448f69292593`。

三臂各 40 份已有 VAL，共 120 份。Pilot-A 在 E50 四个模式的 Box/Mask AP50 与 AP50–95 均低于同轮 J1。Pilot-AN 的 Standard AP50–95 高于 J1，AP50 在四个模式均低于 J1，Fixed AP50–95 有升有降。Pilot-A 在 E45 曾领先，E45→E50 的 AP 和固定阈值目标覆盖均回落，何种机制导致回落仍待验证。

[科研报告](../../results/pcss_v04/j1_h200_pilot_audit_20261130/REPORT.md) · [统一 CSV](../../results/pcss_v04/j1_h200_pilot_audit_20261130/tables/normalized_metrics.csv) · [SHA-256 清单](../../results/pcss_v04/j1_h200_pilot_audit_20261130/file_manifest.csv)

## 来源与复核限制

| 来源 | 封存与审计方式 |
|---|---|
| J1 正式运行 | `borescope7:/root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42/j1`，40 个原始 JSON 和有效 Journal 身份保留 |
| J1 AP50 | 同一正式运行的两个 J1 worker 控制台日志。40 套总体和七类 AP50 保留三位有效数字，原行和 SHA 随回执提供 |
| Pilot 两臂 | Git 中已经验收的 `results/pcss_v04/pilot_seed42_20261130`，服务器上的 80 份评价文件和 20 份计划 Checkpoint 重新核对 SHA |
| J1 历史 Checkpoint | E5/E10 对恢复保留副本做字节哈希。E15–E50 的退役滚动体以已验证的 Journal 绑定 SHA 核对 |
| 输入与配置 | 各 1,050 步训练张量、增强、冻结匹配及学习率对账通过。同一个冻结 VAL 文件 SHA，三组已记录评价器 SHA 和配置差异见报告 |

J1 原始 Checkpoint 退役不影响其历史摘要和角色状态 Journal 的绑定。源码修订跨度和 AP50 的显示精度应与结论同时引用。统一 CSV 比例列用 0–1，差值表的比例差用百分点，TP/FP/FN 差用计数。相对变化的参考值为 0 时保留空白。

## 离线复算

从工作树根目录运行。第一条使用 Git 中的原始回执及已核验的 AP50 日志节选，可复算全部 CSV 和四张 PNG。现有输出目录保持独立。

```powershell
$audit = "results/pcss_v04/j1_h200_pilot_audit_20261130"
$python = "$env:USERPROFILE/.cache/borescope-exp18-analysis-venv/Scripts/python.exe"
& $python -B -m tools.pcss_v04.early_compare --j1 "$audit/j1" --pilot results/pcss_v04/pilot_seed42_20261130 --output "$env:TEMP/pcss-j1-tables-review"
& $python -B -m tools.pcss_v04.j1_h200_receipts --copied-provenance "$audit/j1/provenance.json" --pilot results/pcss_v04/pilot_seed42_20261130 --formal-protocol configs/exp18/formal_h200/protocol.json
```

如需从完整控制台日志复核 AP50，用只读方式复制来源清单中的两个日志。对 Git 内 `j1/` 做独立副本并把其中既有 `console_ap50.json` 排除在副本之外，再以 `python -B -m tools.pcss_v04.j1_console_ap50 --logs <日志目录> --j1 <独立 J1 副本>` 重建。需复核远端 Journal 时，`tools.pcss_v04.j1_h200_receipts --root` 仅接受 J1 正式运行路径。

本轮只读审计完成。无训练、参数更新、新 VAL、TEST、Lambda 调整或 E50→E200 续训，等待 ChatGPT 审计。
