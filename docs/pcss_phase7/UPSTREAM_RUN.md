# Phase 7 预训练协调器

[Windows 入口](../../scripts/pcss_phase7/upstream/runner.py) 调用现有 GPU 监督、资源记账及[上游归档验真](UPSTREAM_AUDIT.md)。需与已部署源一致的工作树、分析环境、SSH 配置及 `P7_ARCH`、`P6_ARCH`。训练源固定为 `src_kd02` 或 `src_d0202`，归档源为 `src_store03`。用 [runner](../../scripts/pcss_phase7/runner.py) 的源包 SHA、D02 提交身份、资源总账和监督器。B03P 绑定 `b03_diag_01` 的 [560 教师决策](B03_DIAG.md)，D02AP、D02NP 绑定[同一 Q1 人口](D02_PROTOCOL.md)。

## 入口和计费

以下各命令独立执行。`$Task` 取 `B03P`、`D02AP` 或 `D02NP`。先核对当前空闲资源、已批准候选顺序及既有运行状态。`gates` 串行完成 L1、Smoke，也可只指定 `l1` 或 `smoke`。只有 `formal` 会认领一个完整 P2000。单图 A 读出默认同时使用已验真的两个 D02 上游。单臂受阻时可用 `--only D02AP` 或 `--only D02NP`，记录无法做配对比较的原因。

```powershell
python -B -m scripts.pcss_phase7.upstream.runner $Task gates
python -B -m scripts.pcss_phase7.upstream.runner $Task formal
python -B -m scripts.pcss_phase7.upstream.runner D02 probe
```

- 默认门号 01。若工程修复需要新的 L1 和 Smoke，显式传 `--number 2`，后续该臂的 `formal` 也传这个门号。正式作业和归档始终为 `formal01`，门号无法打开额外正式名额。`D02 probe --number 2` 只改变读出编号，仍使用上游正式归档 01。
- 每次独立核验源码、账户连续性、服务器空闲、两盘与 Windows 容量、前序回执及其 SHA。监督时限为 L1 600 秒、Smoke 900 秒、单图读出 900 秒、B03P 4,000 秒、D02AP 6,400 秒、D02NP 9,000 秒。它们是故障上限。每次按本次上限加 30 秒核查剩余监督预算，实际消耗以统一账本的单调时钟为准。
- 命令下发前排他写入私有 `logs/upstream_dispatch`。重入只附着到作业名、完整命令、源码、预算、种子、时限与时钟均匹配的 BEGIN。出现不明 SSH 结果、已有意图但缺 BEGIN、历史同臂正式执行、时间或容量不足时不再下发。失败日志仍计费，调查既有任务并按原协议处理。该入口不启动续训、不清理资产、不重置 CLAIM。已由原协议续训成功的会话用[采集入口](UPSTREAM_AUDIT.md)绑定最终作业及 DONE。

## 回执与科研记录

监督作业结束后会调用 `record_job`，成功任务继续进行完整采集。核对末行 `SEALED`、作业名、完成 SHA 与相对路径。L1 和 Smoke 取 `l1_NN.json`、`smoke_NN.json`，正式及单图 A 取 `formal01/AUDIT.json` 和 `d02/probeNN/AUDIT.json`。单图 A 的 `upstream_updates` 追溯原有上游，不重复计费。既有失败与中断的监督时间同样保留。

每个阶段采集成功并发布资源批次后，分别调用[离线记录器](../../scripts/pcss_phase7/upstream/record.py)。下列命令只读现有本地回执和归档。按顺序执行，避免与其他研究记录同时写入。

```powershell
python -B -m scripts.pcss_phase7.upstream.record $Task l1
python -B -m scripts.pcss_phase7.upstream.record $Task smoke
python -B -m scripts.pcss_phase7.upstream.record $Task formal
python -B -m scripts.pcss_phase7.upstream.record D02 probe
```

门检和单图读出的默认编号为 01，其他场次加 `--number 2` 等对应编号。正式入口固定读取 `formal01`，从已发布清单推导实际门号。单图读出从回执确定是单臂还是双臂。资源、场次、来源包、归档和结果表核验通过后，写入对应 Markdown、注册表及项目状态、决策日志、实验索引、交接页。相同回执重入只补齐缺失记录，冲突时保留原件并停止。核对末行 `RECORDED` 和相对路径。该命令不连接服务器，不执行 Git，不修改资源总账。

失败原因、恢复依据、异常造成的可比性限制和最终下游结论要另记研究条目，不改动已发布记录。单图 A 的摘要保留临界和不可估计标志，完整八层与负向结果见配对表。不得以 Smoke 或上游损失淘汰正式候选。

`python -B -m scripts.pcss_phase7.upstream.record selfcheck` 在临时目录用合成回执检验十个里程碑的 Markdown、注册表、四项日志、幂等重入、缺失补录和冲突拒绝。它不替代真实归档验收。

本机无网络合成检查入口为 `python -B -m scripts.pcss_phase7.upstream.runner selfcheck`。覆盖错误门号、预算和空间边界、历史重复认领、SSH 回执丢失、附着身份、失败计账和两臂读出错配。自测结论只涵盖协调器，真实 GPU、数值和存储结果由各任务回执确定。
