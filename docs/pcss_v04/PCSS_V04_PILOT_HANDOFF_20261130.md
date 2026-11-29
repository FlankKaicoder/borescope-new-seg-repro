# PCSS v0.4 50 Epoch Pilot 交接

2026-11-30，北京时间。实验编号 `PCSS-V04-PILOT-SEED42-20261130`。科研基线 Git `8b2380f55c072849f3d70b874c0b40942462947f`，部署 Git `8b90519ff7f0fc7281bc71ffb21eab8c614fd97d`。[锁定协议](PCSS_V04_PILOT_PROTOCOL_20261130.md)

两臂已完成并通过验收。Pilot-AN 于 03:27:41 结束，两臂总完成回执于 03:27:50 封存。共 2,100 次更新、80 次正式 VAL、102 份完整检查点，AMP Skip 和 TEST 均为 0。服务器已无训练 GPU 进程。

[结果报告](../../results/pcss_v04/pilot_seed42_20261130/RESULTS.md) · [完成回执](../../results/pcss_v04/pilot_seed42_20261130/PILOT_COMPLETE.json) · [SHA-256 清单](../../results/pcss_v04/pilot_seed42_20261130/file_manifest.csv)

## 运行位置与身份

| 项目 | 记录 |
|---|---|
| Git 运行分支 | `codex/pcss-v04-preparation` |
| 服务器 | `borescope7`，实际 GPU RTX 3080 Ti 12 GiB |
| 运行目录 | `/root/autodl-tmp/pcss_v04_pilot_seed42_20261130` |
| 监督器及部署 | `/root/autodl-tmp/pcss_v04_pilot_control_20261130`，监督 PID 9492 |
| 进程启动 | 2026-11-30T01:21:10+08:00 |
| 部署 tar SHA-256 | `a8a00d85e4e2db97e2fe1e64e490de58f33ad3416f67e0b49c92726d93d3c92c` |
| 历史只读依赖 | `/root/autodl-tmp/borescope-exp18-formal-41e09fe`，Git `41e09feb84f53938ef4a15503167272c7c44e05f` |

启动前核验 GitHub 科研基线、部署包、源码及固定权重 SHA。实测 GPU 空闲 11,912 MiB。冻结 VAL 身份为 154 张和 296 个 GT。实际执行入口的 Fresh COCO、原生 J1 和投影指纹与历史锁定值一致。Decoder 初值 SHA 为 `c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb`。[模型、环境及 E0 核验](../../results/pcss_v04/pilot_seed42_20261130/preflight.log) · [E1 冻结 TRAIN 数据核验](../../results/pcss_v04/pilot_seed42_20261130/train_packets_probe.json)

CPU 核验的包源码和部署源码经逐行比较仅有 Windows CRLF 差异。正式工作树用 Git blob 的 LF 字节部署。TRAIN 每轮复现原生 21 批和冻结选择，完整收据与 worker 日志保留在独立目录。Pilot-A 验收通过后，Pilot-AN 的 `START.json` 记录前一臂验收 SHA，并在每次更新前核对对应的 TRAIN、配对、回放和 ROI 指纹。

## 串行放行

Pilot-A 于 01:21:10 开始，02:23:37 结束。1,050 次更新、51 份检查点和 40 个正式 VAL Pass 在 02:23:55 验收通过，AMP Skip 为 0。Pilot-AN 于 02:24:01 开始，绑定 Pilot-A 验收 SHA `67e297bb42c6eb08ee5512a1a0ba4eb7d209b4cd7c0103ec9c0d97335794e49c`。两个 E0 的 MASTER、EMA 与 Decoder 状态 SHA 逐一相同；两臂均独立构建 Fresh COCO 模型、优化器和 EMA。

原生 VAL 摘要将精度记为 `FP32`、`quantize=null`，没有保留 `half` 字段。旧验收读取该字段时停止序列。验收修复提交 `27d8e4398aa84f3faaea3d0cc70797c7c2626d2f` 从单独代码目录加载，读已有回执重新验收。两臂使用同一部署训练代码及评价器；修复重跑 TRAIN 及 VAL 均为 0。原停止回执按原字节归档于 `HOLD_REPORT_b1f94d9071f8.json`，修复记录见 `PCSS_REPORT_REPAIR.json`。

Pilot-AN 的 51 份检查点与 40 份正式 VAL 均通过 SHA 和状态配对核验，验收 SHA 为 `686b9b413248965c39b38d16f3ea29f8208e58f57fb54dcf04f3c80d7290936e`。两臂 1,050 步的 TRAIN/配对/ROI/回放/曝光对账全部一致。Pilot-AN 的 975 个 N 前向批通过 BN 缓冲逐位检查。结果表从归档数据离线重算，六份机读与 Markdown 比较产物逐字节一致。

E50 MASTER Standard 的 Mask AP50–95 为 9.54% → 14.20%，Box AP50–95 为 10.72% → 17.03%。两臂各自 Best 的 Mask AP50–95 则以 Pilot-A 略高。结论与 Tip curl 小样本影响见结果报告。

## 复核

服务器全量数据包括逻辑更新账本、轮账本、每轮完整检查点及角色 SHA、正式 VAL 全部摘要和源日志。既有模型和 EXP18/R5 实验保持独立。可从部署目录用下列只读入口复核已完成的两臂。

服务器 `pilot_e50_evidence.tar.gz` 含 604 份证据，SHA-256 为 `bb02e6ec631ece5dbc2feaa4039e28e13c7530ebecf600b935a862160fc25b31`。证据中不含图像或模型张量。Git 保留所有数值、日志和检查点收据；102 份检查点的二进制留在两臂 `checkpoints/` 下，SHA 列于清单。清单自身由归档 Git 提交标识。

```bash
run=/root/autodl-tmp/pcss_v04_pilot_seed42_20261130
control=/root/autodl-tmp/pcss_v04_pilot_control_20261130
historical=/root/autodl-tmp/borescope-exp18-formal-41e09fe
runtime=/root/autodl-tmp/borescope-new-seg-repro
cd "$control/report_repair"
export PYTHONPATH="$control/report_repair:$control/code:$historical" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
"$runtime/.venv/bin/python" -B -m tools.pcss_v04.pilot_report accept --root "$run" --arm pilot_a
"$runtime/.venv/bin/python" -B -m tools.pcss_v04.pilot_report accept --root "$run" --arm pilot_an
"$runtime/.venv/bin/python" -B -m tools.pcss_v04.pilot_report compare --root "$run" --output "$control/comparison_review"
```

停止条件包括 OOM、非有限、AMP Skip、数据身份与检查点不一致。执行完成后等待下一步决策。200 Epoch 正式训练和 TEST 访问不在本轮授权内。
