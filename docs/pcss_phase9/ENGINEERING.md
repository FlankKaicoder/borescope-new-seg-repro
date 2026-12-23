# Phase 9 工程验收

## Windows 离线证据

在独立分支使用 Python 3.12，设置 P9_ARCH 为私有根，PYTHONPATH 依次指向已封存的 Phase 8 torch_cpu 和 runtime。禁用字节码写入。所有调用从仓库根执行。

```powershell
python -B -m scripts.pcss_phase9.policy
python -B -m scripts.pcss_phase9.history
python -B -m scripts.pcss_phase9.checks
python -B -m unittest discover -v -s tests/pcss_phase9
```

历史 J0 归档各 2848 个成员，使用独立 SHA256 清单逐文件检查，恢复 E000/E005 和三个补证检查点。检查两种子 E000 与 E005 的模型、EMA、优化器、调度器、AMP、随机状态与后端摘要。三个补证只允许 42 的 160、200 轮及 142 的 200 轮 MASTER Standard。当前 [检查点回执](../../results/pcss_phase9/NUMERIC.json) 未消耗评价资格。

[全程时钟](../../results/pcss_phase9/PROTOCOL.json) 包含字段名的字典摘要。检查点回执另行复核预注册的有序五列值数组，哈希 568e8d1f…94dc。历史与新配方权重组衰减乘积分别为 0.98955747、0.99904624，仅表示每步都有梯度时的理论 AdamW 衰减因子。

第一批离线测试包括独立 SupCon 公式、四种活跃状态、未活跃梯度拒绝、时钟和恢复、空间不足和设备身份变化。合成 AdamW 每次运行六步，按调用前预留方式登记到私有账本。工程代码仅在服务器签发同版本准入后启动真实任务。

## 执行队列

[生效队列](../../results/pcss_phase9/QUEUE_V3.json) 包含 130 个节点和 96 个独立正式分段。名义更新 52,314 次，评价 1,923 次，另计实际离线工程调用。初稿 QUEUE.json 的 physical 和 all_val 为未汇总的零占位，已废止。QUEUE_V1 已修复名义预算，QUEUE_V2 进一步把原生退化验证置于权重冻结之前。QUEUE_V3 校验与 V2 的节点、顺序、依赖及科研次数完全一致，两端另行绑定 OPS-2。历史价格和累计时长不参与准入。任务、回执、计费、故障与传输记录保存在私有归档中。未闭合任务不重复认领。

[第二批离线测试](../../results/pcss_phase9/OFFLINE_01.json) 包含梯度域 L2 重构、一次共同减半后的 S1 条件参考、精确并列顺序、冷恢复、路径约束、队列预算及分段保护。13 项均通过。结果仅覆盖本次所列 CPU 合成和离线检查，服务器全链路及权重决策仍待独立验收。

## 归档与准入回归

[Windows 历史恢复](../../results/pcss_phase9/RECOVERY_01.json) 实际读取 P8 两个 C02 包 657 个成员、P7 五个独立压缩状态，解码 48 份完整训练状态。P8 的 125 个候选加 P7 的 5 个候选，可以由私有的 ledger/legacy 清单定位。该回执只证明 Windows 恢复能力。没有删除任何历史文件。B1 优先，仍有系统盘缺口时重跑恢复核验和设备绑定，B2 先于 B3。每次清理均重读实际可用量。保留意图、结果和恢复指针。

跨平台回归修复了 Windows 生成的远端路径分隔符。传输使用单次临时文件、整文件校验和无覆盖发布。标定只读 TRAIN 轨迹，按实际的 6 或 11 倍虚拟调用验收，组合和虚拟调用的硬上限独立生效。四项关闭辅助的真实路径比较是进入标定的前置条件。

## 中断恢复

[离线回归](../../results/pcss_phase9/OFFLINE_02.json) 检查两种子完整 TRAIN 输入清单、分段中断记账、白名单、归档读回和反例。故障段先封存原始清单、日志与回执。修复记录必须绑定故障摘要、原因、修改、回归证据和修复提交。正式任务只在训练数学指纹相同且可证明已闭合前缀时重入。按最近一次完整五轮状态复位，损失后缀最多 105 步，已发生的评价配额保留，重复部分从独立额度扣除。已观测位置按逐步数值一致性复用原记录。观察缺口、破损账本、重复故障、身份不明和无法确定恢复边界均停止相关操作，等待核查。不得自动重跑已计费的历史补证或标定。

八个分段闭合时比对 4,200 步输入、头时钟、初值、配对和曝光。Windows 复核全部 130 个任务签收、12 个臂索引、492 个状态、1,920 个正式评价以及三份补证后，才可签发分析许可。数字为协议要求，当前没有正式结果。

## 恢复后的独立核验

[首次认领](../../results/pcss_phase9/RESUME_01.json) 绑定正式恢复指令、双端许可、首项任务和当时的预算账本。[历史短段](../../results/pcss_phase9/engineering/LEGACY.json) 记录两个种子分别从 E000 开始的连续 105 步。Windows 逐项检查训练输入、未舍入数值字段、AdamW、AMP、EMA、E000 及 E005 完整状态。短段运行时长分别为 223 秒、207 秒，包括进程初始化、数据准备及封存。结果只说明指定短段的等价性。

本地二次复核只消费通过接收验真的节点。一次读取一个恢复目录，校验每个成员，并用公有摘要和私有索引重新关联。三个局部测试覆盖历史补证端点、数值漂移和非法节点集合，不触发模型前向、更新或评价。

```powershell
python -B -m unittest discover -v -s tests/pcss_phase9 -p test_engineering_evidence.py
python -B -m scripts.pcss_phase9.engineering_evidence legacy_42 legacy_142 --publish LEGACY
python -B -m scripts.pcss_phase9.sampling
```

[来源组抽样复核](../../results/pcss_phase9/engineering/SAMPLING.json) 从已冻结 VAL 元数据重建 Phase 8 计数矩阵，未打开预测或选择检查点。共 154 张、296 个实例、89 个来源代理组，计数矩阵为 2,090 × 89。首行原样本、其后 2,000 行组重抽、末 89 行逐组剔除。七类与去 Tip 分别应有 1,740 与 1,995 个有效重抽，逐组剔除均 89 个有效。后续比较使用原始排序置换和同一计数矩阵。

## 原生 Smoke 和冷恢复

[双种子原生验收](../../results/pcss_phase9/engineering/J0_RECOVERY.json) 在每个种子连续跑满 106 步。冷恢复进程只加载已验真的 E005，重新执行 U106，核对该步日志和模型、EMA、优化器、调度器、AMP、随机状态与后端摘要。正式段必须在 E005 四项评价之后再次核验。框架日志先显示历史构造器的配置，实际更新使用完成参数组覆盖后的预热序列。以真实参数组、学习率记录、逐步数值状态为凭。

[离线表格测试](../../results/pcss_phase9/engineering/ENDPOINT_FIXTURES_01.json) 使用合成观测和历史清单验证表格逻辑。真实汇总入口 `scripts.pcss_phase9.tabulate` 需要 Windows 端 `UNBLIND.json`，并逐一检查 130 个验收回执和 12 个完整训练索引。结果判读前还需检查原生 AP 排序、固定工作点及来源组统计。上述测试没有使用新的正式实验结果。

## 资源

TRAIN 临时包在独占的共享内存目录中跨进程物化。独立租约、每轮至多 2 GiB，另计 2 GiB IPC 与余量，合计计入 cgroup。系统盘只存放源码、当段状态、评价、日志及必要恢复材料。分段准入按当时可用量扣除既有占用后再计算新增字节。第一段预估新增 1.205 GiB，后续一段约 1.151 GiB，按实测文件峰值上调。历史清理必须另外核验实际缺口。

[平台计费规则](https://www.autodl.com/docs/price/)及[关机说明](https://www.autodl.com/docs/save_money/)仅用于确认按量实例计时、停机方式和额外存储费用边界。如无可核实账单，费用保持未知。执行期一律保持开机。最终关机需逐项确认 [OPS-2 的九项条件](OPERATIONS_V2.md)，未能证明任一项即保持开机。

## 分段故障和结项统计的独立入口

分段签收后，在 Windows 用 `python -B -m scripts.pcss_phase9.replay_evidence formal_J0_142_025` 核对两次认领、修复记录、重放数值、检查点和物理计数。故障证据保存在 Windows 私有目录的 ledger/incidents 与原 segments 目录，恢复过程见[运维记录](OPERATIONS_V2.md)。

全矩阵闭合并签发分析许可后，用 `python -B -m scripts.pcss_phase9.training_tables` 从既有记录生成标定、投影、实际梯度强度、曝光与资源表。联合梯度记录已含系数，未激活状态不填零。辅助头仅给出绝对范数和裁剪影响。实际训练稀疏点按固定步号列出。监督时长含工作进程起止及评价，更新函数计时不包含供数，两者不相加。归档传输为归档总时间的子集。失败尝试和重放在物理总账中分别保留。

## P0 与 SP 辅助监督关闭等价检查

编号 PCSS-P9-DISABLED。Seed42 和 Seed142 分别检查独立 Decoder 与双头同时挂载时关闭全部辅助监督的路径。两臂均使用本臂实际输入管线，参照为同种子原生优化配方 Smoke。四次各执行 105 步。共同数值字段逐步匹配，U105 的原生参数和 EMA 相同，所有辅助头未激活。Windows 二次验真包含四次认领、144 个文件，共 283,721,565 字节。详见[独立回执](../../results/pcss_phase9/engineering/DISABLED_01.json)。这项检查只确认关闭辅助监督时能够复现原生训练。

## G5 权重决定和缓存交换复核

编号 PCSS-P9-G5。每个种子固定取 E000、E005、E050、E100、E150、E175、E195 后一轮的 21 批，共 294 个资格记录。每个状态的共同有效交集为 16 至 21 批，冻结后共选出 103 个组合。14 个状态的联合梯度均完成参数域重构核验。两个任务族均受常规批阈值限制。联合缩放为 1，首轮 618 次虚拟更新通过全部投影准入，无减半。训练固定使用 SupCon 权重 8.461185825001134 和空间监督权重 46.65712946367829。该决定只依据 TRAIN，无附加升起。

用 `python -B -m scripts.pcss_phase9.calibration_evidence` 在 Windows 复核 14 个父状态、资格与抽样、分量、投影判据和缓存交换链。保留 103 份五分量梯度及 103 份 J0 位移，总计 4,975,508,730 字节。84 次有界交换中最大一包 147,368,428 字节。Windows 二次复算未触发模型前向、VJP 或优化器更新。见[归档](../../results/pcss_phase9/engineering/G5.json)和[决定与限制性观测](../../results/pcss_phase9/engineering/G5_DECISION.json)。
