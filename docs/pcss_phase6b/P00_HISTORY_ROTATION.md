# P00 · 已完成正式臂的增量归档与按件轮转

2026-12-15 · `SYNTHETIC_PASS` · 仅隔离验证

本记录只覆盖本地临时夹具。未连接服务器，未读取真实实验权重，未发布实际索引，未执行真实轮转。历史实测和本轮模拟分开记账。轮转程序没有训练入口。

## 适用范围

- 每次明确指定 T01 至 T08 中的一个任务及 j0、j1、pcss 中的一个正式臂。路径由代码固定。只读同任务的 CLAIM 和该臂中已封存的 POLICY、START、DONE、双账本、检查点、VAL 回执及预测包。不进入运行日志、临时目录、原始数据、划分清单或 TEST。存在早期中断时保留历次会话，最后一份完整账本必须是同身份恢复后唯一、连续、可核实的已确认行。
- [范围和保护](../../scripts/pcss_phase6b/rotation/scope.py) 对应 [正式工作进程](../../scripts/pcss_phase6b/engine/worker.py)。核对 4,200 次 AdamW 更新、200 个轮末、160 份四视图 VAL、80 对 STANDARD 预测文件及外部回执。核对逐步时钟、输入摘要、N 槽、各类曝光、活跃步和合计字节。复算原先两个角色的 STANDARD 选择，依据 box mAP 与 mask mAP 之和，同分选较后轮。只确认历史选择，未新设评价口径。
- 当前格式共 607 个成员。控制和账本 5 件，检查点及配套回执 82 件，VAL 360 件，预测及其回执 160 件。永久保留全部非 PT、E000、MASTER 与 EMA 各自的 Best 和 Last、最后两个可恢复状态 E195 与 E200，以及任何额外保留项。Best 重叠时按路径去重。即使没有额外保护，最多只涉及 36 至 38 个中间 PT，实际数量由真实端点决定。
- [服务端](../../scripts/pcss_phase6b/rotation/server.py) 使用原 Phase 5 的 `read_checkpoint` 在 CPU 上以 `weights_only=True` 读取上述固定保护状态和第一个非固定保护样本，核对归属、全状态、角色、准则、时钟与恢复字段。CPU 读取没有执行下一步更新，不能取代同源 Smoke 的 U106 连续与恢复试验。训练端代码、环境、配置、配方、供包及上游资产另行保护。本工具不将其中任何一项列为候选。
- [Windows 验证](../../scripts/pcss_phase6b/rotation/transfer.py) 逐一检查 TAR 原始头、成员顺序、路径、模式、时间、字节、SHA256、补齐和 gzip 尾部。41 个 PT 与 80 个 NPZ 均恢复到独立临时文件，复核字节摘要及 ZIP 全部成员 CRC。对每份 PT 检查归档结构、字节序、版本、连续的存储编号及序列化字段。只读 pickle 操作码，不运行反序列化。共享存储的数量不能解释为独立张量数量。NPZ 的逐图再评价另由原验证程序处理。
- [索引](../../scripts/pcss_phase6b/rotation/indexing.py) 使用 [P00](P00_HISTORY_ARCHIVE.md) 双表事务。首次发布每个成员为 RESIDENT。删除后按前三轮既有口径保持 `index.csv` 中的发布快照，在 `files.csv` 中仅把两轮证实缺失且有明确删除回执的本包精确行从 RESIDENT 改为 DELETED。查现存状态应使用成员表和保留回执，禁止直接把包表的初始计数当作当前数量。

## 操作顺序

从 Windows 工作树根使用 [命令入口](../../scripts/pcss_phase6b/rotation/windows.py)。按原受信任连接配置设置 `P6_ALIAS`、`P6_HOST_KEY_ALIAS` 和 `P6_REMOTE`。使用独立的新发布目录，包含 `rotation/{scope,transfer,server}.py`、`p00/archive.py` 和原 `scripts/pcss_storage_r3/remote_exact_unlink.py`，复用历史 Phase 5 解释器与源码。不覆盖已运行代码。下文 `$R` 为既有 Windows 总归档根，`$code` 为该次新代码目录名，示例编号须对应实际已完成臂。所有命令出错即停。

```powershell
$cli = @('-B','-m','scripts.pcss_phase6b.rotation.windows','--index-root',$R,
         '--task','T01','--arm','j0','--tag','t01-j0-formal-01','--source',$code)
$archive = & $py @cli archive | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Archive stopped' }
& $py @cli verify --receipt-sha256 $archive.receipt_sha256
if ($LASTEXITCODE -ne 0) { throw 'Archive readback stopped' }
```

批次保存在本轮私有目录的 `_packages/<tag>/`。归档与只读验真均不改总索引。单成员压缩成独立 gzip 帧顺序组成一个 TAR.GZ，不在服务器生成全量临时包。分帧流超时、断链或不完整时最多发起五次传输，每次从上次已确认帧继续。新进程重复同一 `archive` 命令也会依据已保存的逐帧摘要续传。遇到未记账尾部、清单漂移或冲突时停止，保留现场，使用新编号。单成员上限 512 MiB。Windows 需预留未传原始字节与至少 1 GiB 余量，并另计索引前像与恢复检查的空间。

下列步骤只在具备真实清理授权且已核实当前及后续任务依赖时使用。未确认的检查点通过重复 `--keep <轮号>` 单独保留。任何无法限定的依赖均暂停该臂。示例额外保留第 100 轮，仅用于说明接口。

```powershell
# 先按 scripts/pcss_phase6b/rotation/ADMISSION.md 恢复、深验并关闭外部依赖。
$evidence = @('--recovered-dir',$inputs,'--reduction-dir',$public,'--summary-dir',$private)
$permit = & $py @cli permit @evidence --receipt-sha256 $archive.receipt_sha256 --dependencies-closed --keep 100 | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Index or permit stopped' }
$permit
```

`permit` 先全面复验、拒绝与既有服务器路径冲突的条目、发布双表、复读回执，再生成不可覆盖的授权清单。要把返回的 `receipt_sha256` 和 `permit_sha256` 保存在独立记录。检查 `REMOTE_INVENTORY.json`、`VERIFIED.json`、`INDEX_UPDATE.json` 和 `PERMIT.json`，核对角色、额外保留、候选路径及字节。任何一项不符均不继续。

```powershell
& $py @cli apply --permit-sha256 $permit.permit_sha256
if ($LASTEXITCODE -ne 0) { throw 'Rotation stopped' }
& $py @cli confirm --permit-sha256 $permit.permit_sha256
if ($LASTEXITCODE -ne 0) { throw 'Independent readback stopped' }
```

- `apply` 重新完整验真、持有共享索引锁、臂锁及工作进程锁，检查 GPU 空闲与 R3 进程占用。服务端从自身 DONE 独立确认两角色 Best / Last。按单项意向、Windows 活跃确认、实际设备和 inode、单链接、SHA256、进程和内存映射、父目录身份、单文件 unlink、目录同步、缺失复查及结果回执的顺序推进。任何异常停止。单臂独立证据位于该任务的 `rotation-<arm>/<permit摘要>/`。并发空闲检查与文件系统操作仍有时间间隔，不能抵御恶意并发修改。
- `confirm` 发起独立只读回查，核验已删名单、保留集合、端点 CPU 读取和未删成员身份，再确认归档并转换成员表状态。汇报删除逻辑字节与磁盘实测前后变化时分别列示，两者可能受文件系统分配或外部活动影响。
- 连接中断后使用原授权摘要重试同一阶段。只接受从头连续、确有逐件回执且独立复查缺失的记录。若文件消失但没有回执，不能推定已删，暂停并保留现场。索引转换前有独立前像、PREPARED、COMMITTED。若中断，复用原 `confirm`，只允许完全匹配的前像或终态。发现无关变更拒绝覆盖。

## 隔离测试记录

`P00_FIXTURE_PARENT` 指向私有测试父目录，执行 `python -B -m unittest -v scripts.pcss_phase6b.p00.check_archive scripts.pcss_phase6b.rotation.checks`。6 项原归档测试及 4 项轮转测试通过。临时目录中构造 200 轮完整格式，模拟 607 件、41 个合成 ZIP 格式 PT 及 80 个合成 NPZ。故意在传输中断开，在模拟删除 3 项后断开，在状态表提交前制造失败，均从已确认边界恢复。夹具 MASTER 同分后选 E075，EMA 选 E180，另保留 E100，连同 E000、E195 和 E200 共保留 6 份，模拟移出 35 份，保留其余 572 件。双日志重复、冲突终态、篡改保护、硬链接和压缩包尾部损坏均会阻断。

测试以本地模拟函数代替 CPU 真实模型抽验、Linux 进程与 GPU 检查、远程实际删除及网络传输。正式臂首次运行需先确认真实只读归档与恢复回执。严禁凭此文档中的模拟数值授权任何实际删除。
