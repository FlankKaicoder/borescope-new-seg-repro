# Pilot-AN Update3571 完整状态快照只读搜索交接

**在已检查范围内，未找到可验真的 Update3571 更新后完整快照。** 本轮 SSH `borescope7` 使用现有主机密钥校验成功连接。重新计算了服务端 E170 检查点、AN 步账本和 HOLD 文件的 SHA256，均与已封存记录一致。最近可验真的完整检查点仍为 **E170 / Update3570**。本轮未重建 Update3571，原 Pilot-AN HOLD 保留。 [服务器清单](../../results/pcss_v04/an_update3571_snapshot_search_20261203/REMOTE_INVENTORY.json) · [账本和候选证据](../../results/pcss_v04/an_update3571_snapshot_search_20261203/JOURNAL_AND_CANDIDATES.json)

## 搜索范围

| 范围 | 搜索和结果 |
|---|---|
| 正式训练与检查点 | 检查 `/root/autodl-tmp/pcss_v04_continue_h200_seed42_20261130/pilot_an`。当前有 24 个正式 AN 检查点，E055 至 E170 每 5 轮一份。AN 的 E171 检查点、回执及列举的 Update3571 逐步命名均未出现。 |
| 恢复与 worker 临时目录 | 检查同臂的 `r`、`runtime`、IPC 与 `epoch_cache`，续训控制目录 `/root/autodl-tmp/pcssc_h200_control_20261130`，以及 `/tmp` 的隔离 Smoke 和核验目录。AN 的两份临时张量文件是同一 E50 输入的副本。E171 缓存只找到预生成批包。 |
| 服务器扩展范围 | 在 `/root/autodl-tmp`、`/tmp`、`/var/tmp` 与 `/var/lib/systemd/coredump` 遍历文件名与文件元数据，共 63,319 个普通文件，181 个名称或类型命中，7 份相关归档成员表，无遍历错误。按 3571/3572/E171、暂存与备份路径、状态或转储扩展名及故障邻近修改时间筛选。归档只检查成员表，未解包。 |
| 备份及转储 | `/mnt` 和 `/var/backups` 枚举为空。`/backup`、`/backups`、`/root/backup`、`/root/backups`、`/var/crash`、`/run/systemd/coredump` 未找到，`/var/lib/systemd/coredump` 空。当前内核转储入口为 Apport。未发现原续训进程仍在运行。 |
| 本地 | 独立检查已知工作区、PCSS 临时目录和私有派生物目录，涉及 20 个指定根、2,034 个文件名和 7 份归档成员表。AN HOLD、A E200 与原 E50 三份证据包的 SHA256 已核对，未发现目标状态。 |

范围限制包括未挂载或外部备份、已删除文件及无法从命名、路径和时间筛选出的任意文件。目录遍历跳过原始数据、VAL/TEST、数据集目录和符号链接。范围外位置无法据此判断。 [搜索规则](../../tools/pcss_v04/continuation_3571_snapshot_inventory.py) · [远端逐项命中](../../results/pcss_v04/an_update3571_snapshot_search_20261203/REMOTE_INVENTORY.json)

## 最接近目标的文件

下列 SHA256 在本轮直接读取字节重算。两份批包使用表下的共同目录。

| 文件 | SHA256 | 判定 |
|---|---|---|
| `/root/autodl-tmp/pcss_v04_continue_h200_seed42_20261130/pilot_an/checkpoints/E170.pt` | `b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7` | AN 的完整 **3570** 状态 |
| AN `pilot_an/steps.jsonl` | `8ba9d9dc22a1bbcce544f9856fba90b5328b9b81d2eacf0837a83e3fbde18d72` | 末行确认 **3571** 已完成，含标量和指纹 |
| AN `pilot_an/HOLD_E171_RECEIPT.json` | `99470bad4c9401953e4562758f881cb9257225726fb0b81e965011e7e7310efb` | 终态审计回执 |
| AN E171 `batch_000.packet` | `4026573269f4f30c50cbd43b2051351ba792e7608836fa46463b785ad1929093` | 3571 的原始回放输入 |
| AN E171 `batch_001.packet` | `f41e84de086afc70896c3f573c28b48c5c4c22706bca19337856dcad026cb867` | 3572 的原始回放输入 |
| A `pilot_a/checkpoints/E171.receipt.json` | `5e56df1dd6963a6289783cca27ab45a5b69b971e6744b64f8fcb4e5f983d0264` | **Pilot-A / Update3591** 的回执 |
| `/tmp/pcssc_smoke01/pilot_an/E050.pt` 与 `/tmp/pcssc_smoke_h200_20261130/pilot_an/E050.pt` | `0a31bc9430237d6379e5eca78286d1ff51c1a53ab75c211a37939ed94c813d6b` | 两份 AN 原始 E50 的按字节副本 |
| `/root/autodl-tmp/pcssc_h200_control_20261130/pilot_an_hold_e171_evidence.tar.gz` | `b4c44c839450ce0c329887edb726c2237727be24822ee104bb00cc10c9ac996c` | 708 个普通成员，均为回执、元数据或日志 |

AN E171 批包目录为 `/root/autodl-tmp/pcss_v04_continue_h200_seed42_20261130/pilot_an/epoch_cache/000120_b81775f50de14939abe5b7356e888e49/`。两批包的字节均与目录 manifest 一致，保存的是更新前输入。其余 E171/3571 近似命中包括 A 的缓存 manifest 指针以及早期独立审计脚本。 [补充路径与 SHA256](../../results/pcss_v04/an_update3571_snapshot_search_20261203/JOURNAL_AND_CANDIDATES.json) · [E171 输入包来源](../../tools/pcss_v04/pilot_packets.py#L106)

## 完整状态验收

| 条件 | 封存记录证据 | 3571 后快照验收 |
|---|---|---|
| MASTER | E170 有 MASTER 张量指纹，3571 已通过更新后的参数有限性保护 | 缺少 3571 后张量及其指纹 |
| PCSS Decoder | 账本计数 `3320`，3571 有 2 个有效配对 ROI | 缺少 Decoder 张量 |
| AdamW | 账本证明一次更新通过，LR 三组均为 0.001585 | 缺少本步之后的参数组状态、计数、动量和平方动量 |
| Scheduler | H200 的 E171 位置和实际 LR 有原账本支持 | 缺少与 3571 后快照绑定的 Scheduler 状态 |
| GradScaler | E170 已封存 scale 2.0、tracker 1570。3571 的 AMP Skip 为 0 | 缺少 3571 后序列化状态，规则推导不能作验真依据 |
| EMA 参数及 updates | `ema_updates=3571` 与 `decoder_updates=3320` 已进入末行账本 | 缺少 EMA 参数及与该步绑定的状态 |
| RNG | E170 格式包含 CPU/CUDA、NumPy 和 Python RNG | 缺少 3571 后 RNG 状态 |
| BN Running Statistics | 账本记录 3571 的 N 路校验 `n_bn_unchanged=true` | 缺少 3571 后 A 路 BN 缓冲快照及其指纹 |
| DataLoader / ReplayTrace | 封存 E171 批包可核对 Index 0/1，下一位置是 Index 1 / Update3572 | 批包和 Journal 有证据，缺少与 3571 张量状态的联合封存 |
| 全局 Update 和账本 | 连续账本从 1051 到 3571，末行规范 JSON SHA256 为 `60cee03b5172eb5487ebe349dc23fff15d63d2bfdca9dde9e1ed0151b0b5b010` | 全局位置有证据，快照与该账本的绑定缺失 |

北京时间 2026-11-30，E170 检查点文件修改时间 **21:11:30.999**，3571 末行所在账本 **21:12:44.486**，数值 HOLD 记录时间 **21:12:45.188**。源码每个成功步追加并同步日志，在 21 批轮末才保存完整检查点。Update3572 的异常处理写出 HOLD 堆栈。未来即使发现 EMA 计数为 3571 的进程转储，也须验证采集于 **3571 更新后、3572 A 路前向前**。失败的 A 路前向有机会改变临时 BN 状态，时钟值和文件时间无法单独确认边界。 [保存时机](../../tools/pcss_v04/continuation_e55_recover.py#L169) · [检查点约束](../../tools/pcss_v04/pilot_run.py#L200)

本轮有 0 个可验真的 Update3571 后快照。检查点反序列化、前向、反向、优化器和 EMA 更新、新 VAL、TEST 访问次数均为 0。正式训练目录、账本、原始 checkpoint 和 SSH 配置均保留。停止，等待用户及 ChatGPT 审计和单独授权。 [交付 SHA256](../../results/pcss_v04/an_update3571_snapshot_search_20261203/SHA256SUMS)
