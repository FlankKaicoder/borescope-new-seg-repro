# Phase 7 上游 P2000 的 Windows 采集与验收

## 范围

[采集入口](../../scripts/pcss_phase7/upstream/collect.py) 仅接收已闭合、退出码为零的监督作业。`B03P` 对应 DINO P3 蒸馏，`D02AP` 对应 A-only，`D02NP` 对应 A−sg(N)。`D02 probe` 在已完成预训练的前缀上复核单图 A 表征。只读已指定的 TRAIN 回执、授权清单及权重容器，不加载原始图像，不启动训练，不发放删除许可，不更新实验注册表。Windows 上不执行权重反序列化。

## 调用约定

在独立 Phase 7 代码树中使用分析环境。沿用已配置的 SSH 别名和 `P7_ARCH`。D02 正式归档及单图诊断还需要同级 `P6_ARCH`。以下 PowerShell 变量分别取对应作业的原始标识和完成日志中的 64 位小写 SHA256。每条命令只处理一个已闭合任务。

```powershell
python -B -m scripts.pcss_phase7.upstream $Task l1 $L1Job $L1Sha --trial smoke01 --l1 1
python -B -m scripts.pcss_phase7.upstream $Task smoke $SmokeJob $SmokeSha --trial smoke01 --l1 1
python -B -m scripts.pcss_phase7.upstream $Task formal $FinalJob $DoneSha --trial smoke01 --l1 1 --number 01 --source src_store03
python -B -m scripts.pcss_phase7.upstream D02 probe $ProbeJob $ProbeSha --number 01
```

- `$Task` 逐个取 `B03P`、`D02AP`、`D02NP`。L1 的 SHA 对应 `L1.json`。Smoke、正式及读出的 SHA 都对应该阶段最终的 `DONE.json`。B03P 打印的第二个 SHA 属于导出的前缀，不能代替第一个 SHA。续训成功后传最终的作业名，阶段仍为 `formal`。
- `--trial` 为获准 Smoke 目录名。`--l1` 为 L1 的整数编号。D02 两者须匹配。B03P 可分别指定，当前诊断绑定 [首次教师决策](../../results/pcss_phase7/b03/diag01/DECISION.json)。`--number` 为正式归档编号，两位数，默认 `01`。`--source` 指已发布的归档模块版本，默认 `src_store03`，与监督任务自身的训练源码 SHA 分开校验。
- `D02 probe` 从作业命令中的 `--a`、`--n` 和 `--out` 恢复真实上游任务、正式 SHA 与诊断批号。只读已经完成验收的上游输入。传入一个任务只生成它与初态的配对。两者同时存在时，两个上游应使用相同归档编号，再增加 D02NP 相对 D02AP 的对照。诊断批号独立于归档编号。
- 依次验收 L1、Smoke、正式和相应诊断。输出 `VERIFIED` 后核查相对路径和公开回执 SHA。相同代码与输入可重复执行，已有成员、索引、汇总与复验结果须逐字节一致。遇到回执冲突、验真失败或缺失，保留现状并停止该任务的发布。不要改号重复训练。

## 证据链

1. 每次先核对监督预算、种子、模块、参数和阶段，使用 [account](../../scripts/pcss_phase7/account.py) 的闭合日志采集与时钟校验。校验起止摘要、返回码及本任务最后的成功行。B03P 的 L1 没有内嵌 lease，依赖已闭合命令、日志中的 L1 文件 SHA、训练源码包和策略摘要共同绑定。其余阶段额外检验结果中的 lease。
2. L1 与 Smoke 按 [pre.roster](../../scripts/pcss_phase7/storage/pre.py) 取精确成员。D02 Smoke 的 U0000、U0002、U0003 完整状态走独立数据卷。检查另一路径无同名副本、链接、设备、字节数、传输前后 SHA 与起始回执。其余文件走系统卷。逐个校验 PT 的 ZIP CRC、张量目录、元数据及允许导出层。Smoke 须复现扰动随机状态后的 U2→U3，导出文件只能做恢复校验。独立封存这些阶段及监督日志，避免误把日志记成正式训练。
3. 正式阶段只调用 [storage.client](../../scripts/pcss_phase7/storage/client.py) 的 `archive` 分支，使用原有逐成员传输、压缩包验真、两表发布、恢复和重读机制。正式 U0 至 U2000 每 100 步共 21 个完整状态。计入 Smoke 和前缀后，B03P 共 24 个 PT，D02 各 26 个 PT。服务器预训练保护始终保持 `release_allowed=false`。Windows 恢复非 PT 成员到各自的 `inputNN`，再核对 CLAIM、训练策略、起点、监督人口与末端转移证明。只有全部通过才生成公开正式回执。
4. [本地核验](../../scripts/pcss_phase7/upstream/review.py) 对 B03P 重建所有会话已提交的步序，剔除中断边界后未提交的尾部，核对 2,000 步、图像与教师指纹、初始状态、P3 恢复和 348 项原生转移。D02 复用 [独立审计](../../scripts/pcss_phase7/d02/audit.py) 对 Q1 清单重新筛选、核算每步曝光、CE 与 Dice、两路实际 N 数量、500 项原生转移和受保护头部。正式各出 20 个 100 步窗口。训练损失用于诊断，不能代替完整下游验证。
5. D02 冻结读出复用 [A01](A01_PROTOCOL.md) 的单图 A、8 层、1,016 拟合及 248 留出 ROI、126 个留出组。复算逐层 PCA64 状态、CKA、关键类及分组配对差值。保留临界和不可估计标志，缺失值不填零。指标仅反映 TRAIN 内部表征，不能直接解释成独立验证集 AP、部署收益或第二次独立上游训练。

## 公共输出与计费

根目录为 [Phase 7 结果](../../results/pcss_phase7)。归档包名相对私有 Phase 7 归档根，转移文件名相对任务根。私有日志、数据身份、分组逐项读出、绝对路径和模型均不发布。

| 阶段 | 公开输出 | 本阶段正式更新 |
|---|---|---:|
| L1 | `{b03p,d02ap,d02np}/l1_NN.json` | 0 |
| Smoke | `{b03p,d02ap,d02np}/smoke_NN.json` | 0 |
| P2000 | `{b03p,d02ap,d02np}/formalNN/AUDIT.json`、`windows.csv` | 每臂 2,000 |
| 单图 A | `d02/probeNN/AUDIT.json` 及 `upstream.csv`、`windows.csv`、`states.csv`、`probes.csv`、`subsets.csv`、`paired.csv` | 0 |

每份报告的 `lease` 只说明当前作业墙钟。发生中断时最终闭合作业仅覆盖最后一段。所有作业含失败与恢复的累计资源，以原有 `account.collect` 的连续总账为准，不累计各报告的 `total_ns`。单图 A 的 `upstream_updates` 和复列的窗口指向既有上游，不能二次计入。采集器不写资源总账。

## 本机自测

```powershell
python -B -m scripts.pcss_phase7.upstream.check -v
```

[合成自测](../../scripts/pcss_phase7/upstream/check.py) 在临时目录运行 7 组检查，覆盖命令和名单拒错、闭合日志到 L1 双索引重复发布、B03P 的 Smoke 与正式续训、未提交尾部、D02 的双盘与会话链、状态损坏、单图 A 任务及目录绑定。单图 A 测试替换了数值读出和传输，只验证授权、输入关联及防止重复计数。自测通过只说明采集逻辑达到这些检查要求，真实训练、数值读出和远端归档结论以各自验收回执为准。

## 2026-12-16 正式容量勘误

两份已归档 Smoke 报告将短流程门槛列入正式容量说明。原始机器回执与正式准入一直按正式状态数量计算。下列数值以读取原回执后调用正式准入函数的结果为准，保留两份历史报告及其 SHA256。

[B03P 原报告](B03P_SMOKE01.md) · [原始容量回执](../../results/pcss_phase7/b03p/smoke_01.json)

恢复状态 19,364,709 字节。正式启动时需重新核对系统盘 9.456 GiB、数据盘 1.000 GiB 的可用量。恢复证明为 `24e8694ea0e7f8d31ff78487223b89d69db9c4fd7d78fe0d75a2fd6dc58f861f`。

[D02AP 原报告](D02AP_SMOKE01.md) · [原始容量回执](../../results/pcss_phase7/d02ap/smoke_01.json)

恢复状态 32,379,272 字节。正式启动时需重新核对系统盘 10.250 GiB、数据盘 1.730 GiB 的可用量。恢复证明为 `ec5779135cfcbbb8867886885365d5aaf8cd43f2197e340e42775762fede96a1`。
