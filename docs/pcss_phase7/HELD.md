# B04 Small 在 U3072 中断后的冷归档

[执行协议](EXECUTION.md)要求中断后使用原策略、同一认领及有效恢复边界。[第一次恢复](B04_RECOVERY01.md)之后，Seed42 的 B04 在 E147 第六批 U3072 原生前向遇到非有限值。HOLD 中的 `Nonfinite J1 yolo` 沿用通用检查的错误字符串。实际臂由 CLAIM、POLICY、START 和账本共同确定为 J0。该步没有调用 AdamW。最近完整检查点为 E145 U3045，随后 E146 有 21 条记录、E147 有 5 条记录。日志有效前缀合计 3,071 步。若恢复，必须从 E145 重放并核实后 26 步，不能把已经经历失败前向的内存状态视为恢复点。

[冷归档器](../../scripts/pcss_phase7/storage/held.py)只接受这个固定中断。状态保持 HOLD，原认领继续占用。前两段监督耗时、首次恢复重放和后续独立诊断按原监督账本核算。冷归档不产生 DONE、正式结果、复验资格、删除许可或端点排名。若改变某一步的数值策略，原策略和单一包的签收条件将不再成立。

## 固定成员和证据范围

| 成员 | 数量 | 核查方式 |
|---|---:|---|
| E000 至 E145 全状态及侧车 | 60 | 每五轮一份，逐项核对轮次、步数、角色摘要、字节数、SHA256 和侧车。服务器仅用 CPU 在真实归属目录读取 E000、E005、E115、E140、E145 全状态，复核优化器、EMA、调度、随机状态及恢复字段 |
| VAL | 261 | 29 个时点，每时点两角色各有 STANDARD 和 FIXED 的开始、结束记录及一个共同边界标记 |
| 预测容器及侧车 | 116 | 两角色共 58 个 NPZ，核对 V1 VAL、评价、检查点、154 个图像条目、296 个实例、内嵌回执、成员名称和 CRC。不重做推理或中途 AP 比较 |
| 认领、策略、起点、步及轮日志 | 5 | 固定文件摘要和语义身份，核实 s01 原始 2,418 步及 115 轮前缀、全部 3,071 步、146 轮和 A0 前缀身份 |
| 会话与供数 | 18 | 两份 ATTEMPT、两份 MOUNTS、s02 HOLD 及 POOL、两会话共四份 SPEC、四份 CPU.log 和 s02 的两份 WORKER、两份 STREAM |

共 460 份远端文件。s01 缺少 HOLD 和 POOL 的事实保持原状。s02 的 E146、E147、E148 各预取 21 批，分别交付 21、6、0 批。判定有效更新以步账本和 HOLD 中的优化器调用为准。只核对固定闭合目录的成员名，不进入临时 IPC、scratch、runtime 或 VAL 运行时目录。不读取原始数据或 TEST。原始监督起止和先前的独立中断快照沿用各自已发布的归档。

## 执行和复核

Windows 从项目根使用已配置的 Phase 7 归档环境。服务端阅读包须独立发布并核实 SHA256，使用既有 P6 运行模块、Phase 7 的 `storage/{held,scope,member}.py`、`replication/slots.py` 及其冻结决策文件。使用独立阅读包的版本及摘要，不改训练包。先运行内存自检，第二项附加读取先前中断快照中四份固定的账本文件。

```powershell
python -B -m scripts.pcss_phase7.storage.check_held
python -B -m scripts.pcss_phase7.storage.check_held --journals
python -B -m scripts.pcss_phase7.storage.held archive --source $readerTag --source-sha $readerSha
python -B -m scripts.pcss_phase7.storage.held verify --receipt $coldReceiptSha
```

其中 `$coldReceiptSha` 为 archive 返回的 `receipt`。verify 独立重验本地文件、归档、索引和 E145，不连接服务器。服务器 freeze 和 stream 独占 B04 目录的归档锁，只读固定成员，前后复查挂载、路径、文件身份与时间。训练器不共用该目录锁，执行期间不可同时重启或轮转 B04。其他实验可独立运行，Windows 索引事务串行执行。

远端按 [P6 逐成员压缩帧](../../scripts/pcss_phase6b/rotation/transfer.py)传输。Windows 先核对物理文件头、SHA256 及长度，再排他写入。断流后检查已落地成员，从首个缺失文件继续。若已有冲突文件、未知成员或未完成的索引事务，保留现场，停止发布。容量检查覆盖尚未收取的原始字节、完整包估计及 1 GiB 余量。

私有目录 `B04/cold01` 包括原始成员、`REMOTE_INVENTORY.json` 和 `REMOTE_SHA256SUMS`，共 462 件。前者保存真实物理来源、路径、设备、inode、链接数、时间、分配字节及 SHA256。Windows 沿用 [local_archive.seal](../../scripts/pcss_phase7/local_archive.py) 的 `b04-cold01` 包与 LOCAL_ONLY 双表事务，保留未压缩副本。完整验证 TAR、压缩流、逐成员摘要及恢复抽验，再从归档额外恢复 E145 到内存并核对固定 SHA256 和序列化结构。Windows 不反序列化模型。私有物理清单只供后续单独核实依赖、占用和保护范围，不能直接据此删除任何文件。

[本地自检](../../scripts/pcss_phase7/storage/check_held.py)使用合成成员、会话、内存压缩帧、PT 和 NPZ 容器覆盖正确路径及拒绝场景。另对四份已封存文件验证摘要和真实步轮前缀。只有实际归档命令返回 `VERIFIED_COLD_HOLD`，并经相应回执复核后，才能声明这份冷归档完成。

## 2026-12-16 实际验收

[冷归档回执](../../results/pcss_phase7/b04/cold_01.json)。核对 460 个远端文件，共 5,636,506,768 字节，加成员清单与散列清单后索引 462 件。压缩包 5,162,903,321 字节，SHA256 为 `42c19d292c2a2cfeec540b0b5eb235e981bc736d54ba33ea8aef913f63aeffd8`。已完成 5 个状态的 CPU 抽验、逐件副本核对、整包回读、索引及 E145 解包恢复。另起进程再次验真通过，E145 摘要与中断前一致。仍保留原服务器资产，无删除授权由此产生。后续按[数值补充协议](B04_REPAIR.md)分别标识两段实现。
