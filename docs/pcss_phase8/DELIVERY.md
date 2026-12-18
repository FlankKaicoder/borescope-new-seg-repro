# Phase 8 B V1.2 · 交付与恢复清单

2026-12-18 收口。**G9 通过，八个正式任务全部完成，正式资格剩余零。** [科研报告](FINAL.md) · [封存账](../../results/pcss_phase8/audit/G9.json) · [资源记录](../../results/pcss_phase8/audit/resources.csv) · [归档索引](../../results/pcss_phase8/audit/archives.csv) · [交互页](../../results/pcss_phase8/report/index.html) · [图表摘要](../../results/pcss_phase8/report/MANIFEST.json)

## 数量与预算

| 项目 | 实际计入 | 硬上限 |
|---|---:|---:|
| 正式任务 | 6 个 H200 和 2 个 F50 | 8 |
| 正式有效更新 | 27,300 | 27,300 |
| 正式评价 | 1,040 | 1,040 |
| 正式逐图预测 | 520 | 520 |
| 完整训练状态 | 268 | 268 |
| GPU 监督墙钟 | 42,689 秒 | 86,400 秒 |
| 原生等价真实更新 | 1,182 | 1,500 |
| 全部工程真实更新，含等价 | 2,046 | 4,500 |
| 工程评价 | 32 | 128 |
| CPU 供数重放 | 8,400 | 8,400 常规，追加未使用 |
| 梯度组合、虚拟 AdamW、正式稀疏位置 | 112、224、44 | 112、336、44 |
| TRAIN 冻结表征 | 54 状态，293 秒 | 60 状态，3,600 秒 |
| 正式恢复预扣更新、评价 | 105、4 | 1,680、64 |
| 新预训练、历史 VAL 新前向、条件池任务 | 0、0、0 | 0、0、0 |

正式任务及其恢复用去 38,304 秒，全局未使用 43,711 秒，未转作新实验。监督进程的运行区间无交叠。41 个作业全部关闭，39 个成功，两次中止均已解决。没有活动认领或待补评价。CPU 工程脚本、传输和离线复算另占自然时间，未将其计入 GPU 监督时间。

## 证据与异常

- [基线与保护](G0.md)、[历史归档与复算](HISTORY.md)、[初始化唯一决策](INITIALIZATION.md)、[三路径等价](J0_MATCHED.md)、[Mosaic 供数](REPLAY.md)、[共同梯度标定](CALIBRATION.md)及[冻结读出](MATCHED_PROBE.md)分别提供前序资格。
- [A01](A01.md)、[A02](A02.md)、[A03](A03.md)、[A04](A04.md)、[B01](B01.md)、[C01](C01.md)、[B02](B02.md)、[C02](C02.md)各有独立脚本、配置、准入、Smoke 和正式归档摘要、更新日志核验、评价复算及 AP 明细。未将旧实验换编号重复计入。
- Seed42 的首次原生晚段验证在 U3991 后触发 CUDA 初始化顺序保护，计入 106 步。修正构造次序后通过。B01 的首次 U1 因诊断钩子命名不符退出，在同一认领的 E000 恢复一次，恢复前无真实更新或评价。[恢复说明](RECOVERY.md)记录原始发布与执行版本及未完成观测。临时 SSH 断连只重连，未另领任务。
- Windows 逐成员验证八个正式包和八个 Smoke 包，正式压缩包合计 12,549,666,888 字节。每个 PT 核对字节、完整状态、角色、计数和绑定，预测按存档顺序和评价规则复算。各臂实际执行过连续与恢复 U106，正式首 105 步和 E005 与 Smoke 一致。未对所有检查点额外做训练续跑。
- 资源统计含 1,004 个入口与心跳样本。匿名内存最高 11.192 GiB。A03 工程短段一次可用内存为 3.698 GiB，未持续低于 4 GiB，无 OOM。样本中最低空闲显存 3,880 MiB。正式各臂核算的最低显存余量 3.791 GiB。系统盘、数据盘、共享内存采样最小可用量分别为 9.632、1.415、13.223 GiB。采样极值无法反映两次采样之间的每个瞬间。
- Windows 私有树与 Phase 8 文件在首次验收时合计 29.913 GiB，E 盘剩余 175.616 GiB。传输和解包之前按同时驻留量检查 60 GiB 上限与 80 GiB 保留线。此数为验收快照，未连续计量 Windows 瞬态峰值。
- [R5](R5.md)累计轮转 11 个项目预编译头及 3 个历史 Smoke 副本。分别见 [R03 E000](../../results/pcss_phase8/C01/R5.json)、[R03 E005](../../results/pcss_phase8/B02/R5.json)、[R04 E000](../../results/pcss_phase8/C02/R5.json)。未轮转其他历史权重。前七臂按任务清单轮转已验真的 Phase 8 PT 和 NPZ 副本，保留父权重和必要恢复点。C02 没有后继训练容量需求，保留服务器副本。38 个本次创建的共享内存输入已独立验真并释放。终检共享内存占用为零，显存空闲 11,912 MiB，无 GPU 计算进程。未关停或变更实例。
- 未访问 TEST 或论文仓库，未做板端部署，未购买额外资源。当前接口没有提供账户额度读取或重置卡兑换能力，未使用卡片。

## Windows 独立复核

在 Phase 8 专属工作树根目录使用既有 Windows 私有目录及本地 Python 3.12。下列命令只使用已封存的 G9 和 Windows 数据。无需连接服务器，也不会产生训练、评价或模型推理。源文件与已生成证据需保持原始字节。

```powershell
$env:P8_ARCH = 'E:/autodlwenjian/exp18/pcss-phase8-20261218'
$env:P7_ARCH = 'E:/autodlwenjian/exp18/pcss-phase7-20261215'
$env:P6_ARCH = 'E:/autodlwenjian/exp18/pcss-phase6-final-20261214'
$env:PYTHONPATH = "$env:P8_ARCH/runtime"
$env:PYTHONIOENCODING = 'utf-8'
$env:CUDA_VISIBLE_DEVICES = ''
$python = "$HOME/AppData/Roaming/uv/python/cpython-3.12.16-windows-x86_64-none/python.exe"
& $python -B -u -m scripts.pcss_phase8.final_audit
```

确认末行 PASS_G9。Windows 独立离线复核已通过。使用 G9 封存时的原始磁盘快照，同时打印复核时的当前占用量。Git 仅含可公开的汇总和复核程序。下列相对路径均从 Windows 私有根目录起算。

| 位置 | 内容 |
|---|---|
| `MASTER_INDEX.json` | 八个正式任务的联合 Best、完整 PT 与 MASTER 角色 SHA256，索引 SHA256 为 `54de558286a45960acd63b20284d46a3c81324e6fbe723a2bc91415a44af4bbc` |
| `packages/<job>/` | 压缩包、TRANSFER、MANIFEST、VERIFIED 和逐成员 restored。角色目录为原生 j0、辅助 j1 |
| `ledger/` | 认领、结果、关闭、遥测归档及读出私有明细。B01 另有恢复补包 |
| `replay/` | TRAIN 逐批及实例身份、曝光和共同资格核查 |
| `evaluation/`、`formal/` | 历史与新增离线统计、来源组、五折和逐 GT 记录 |
| `rotation/`、`legacy_smoke/`、`cache/` | 索引与轮转记录、历史 Smoke 及缓存验真压缩副本 |

C02 E155 与 C01 E190 的正式状态分别位于 `packages/C02_formal_01/restored/j1/checkpoints/E155.pt` 和 `packages/C01_formal_01/restored/j1/checkpoints/E190.pt`。这些是完整研究状态。候选指定 MASTER，训练投影头不属于原生推理路径。未制作部署模型。

## 终止边界

专属分支 `codex/pcss-phase8-dino-polygon-box-supcon`，从 P7 收官提交 `1a8d105a07c99873a2e08752eea1dfaf361b286f` 分出。验收程序与图表在 `ae3b67666e584ad2caf2e5fb5cb03df2c4a509e1`。按本次批准范围到此收口。未启用 P/Q、扩种子、重新标定或任何新增训练。所有后续科研扩展都需要独立授权。
