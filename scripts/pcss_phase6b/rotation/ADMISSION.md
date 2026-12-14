# 正式臂的 Windows 轮转准入

只有准备恢复、完整深验、后续依赖核对三项都通过，才使用 Windows CLI 的 permit。请使用与 [离线归约](../analysis/README.md) 相同的 Python 3.12 与 NumPy 2.x 环境。在项目根目录执行，以下示例沿用已验真批次对应的独立摘要和路径变量。

~~~powershell
$common = @('--index-root', $indexRoot, '--tag', $tag, '--source', $source, '--task', $task, '--arm', $arm)
$batch = Join-Path $indexRoot "exp18/pcss-phase6-final-20261214/_packages/$tag"
$inputs = Join-Path $work "$task-input"
$public = Join-Path $publicRoot $task
$private = Join-Path $work "$task-paired"
python -B -m scripts.pcss_phase6b.analysis.prepare --archive $batch --receipt-sha $receiptSHA --task $task --arm $arm --out $inputs
if ($LASTEXITCODE -ne 0) { throw "恢复失败" }
python -B -m scripts.pcss_phase6b.analysis.reduce --arm-root $inputs --gt $gt --out $public --private $private --deep
if ($LASTEXITCODE -ne 0) { throw "深验失败" }
~~~

$receiptSHA 是 archive 输出的 receipt_sha256，对应 VERIFIED.json 的文件摘要。$gt 是锁定的 Phase 6A VAL 实例表。三个输出目录与批次目录应互相独立，恢复和归约各自使用全新目录。Windows 需预留 525 个分析成员的原始字节数、32.8 MiB 文件系统余量、归约输出空间，以及复验最大单个二进制成员、两份索引的快照和替换所需空间。

请先核对任务计划、恢复状态、评价与导出需求，以及所有其他需要留驻的轮次。对额外保护轮次逐个加 --keep，未确认的依赖应保持等待。确认后才执行以下命令。$keeps 为额外保护参数数组，例如 @('--keep','100')，无额外保护时填 @()。

~~~powershell
python -B -m scripts.pcss_phase6b.rotation.windows @common permit --receipt-sha256 $receiptSHA --recovered-dir $inputs --reduction-dir $public --summary-dir $private --dependencies-closed @keeps
if ($LASTEXITCODE -ne 0) { throw "准入或发布失败，保持现状" }
~~~

Windows 持有索引锁时，[admission.py](admission.py) 在授权函数执行前完成以下检查。

1. 对照 VERIFIED.json 与 REMOTE_INVENTORY.json 的任务、臂、归档摘要和恢复回执，逐件复核 525 个分析输入的长度及 SHA256。仅按清单读取，不反序列化模型。
2. 将公开 verification.json 与私有 summary.json 的载荷摘要及验证字段配对。要求为同一 DONE、种子、臂、原生批次、预测总字节、冻结 VAL 和 GT，4,200 次更新、160 个作业、80 个逐图档案，且策略核验、独立摘要绑定及全部逐像素核验均通过。公开 receipts.csv 的 160 行依次与归档的检查点、角色状态、评价和 STANDARD 预测比对。对齐两角色在 STANDARD 和 FIXED 的 Best、Last、末六点。
3. 检查显式依赖声明和原有保护语义。E000、E195、E200、两角色 Best/Last、额外 --keep 及所有非权重文件保持保护。检查结果证明多份回执一致，不能自行证明外部依赖已关闭。

准入检查本身不新增持久状态。检查失败不会调用授权函数。成功后沿用既有归档全量复验、双表事务和许可结构。仅 permit 经过本地新增准入，不应直接调用底层 indexing.authorize。签发许可没有远端删除副作用。apply 和 confirm 仍须分别执行，均使用已登记的 permit_sha256。

若恢复或归约中断，在新目录重做失败步骤，保留原目录。若索引事务中断，在同一批次以原摘要、原证据和原保护项重试 permit。已签发许可时更改保护项会被拒绝。已有轮转仅按原流程继续核查。不要覆盖先前回执，也不要把人工编辑后的摘要当作原始证据。

## 合成自检

~~~powershell
$env:P00_FIXTURE_PARENT = $env:TEMP
python -B -m scripts.pcss_phase6b.rotation.check_admission -v
~~~

自检在独立临时目录使用合成 200 轮样例、空白索引和人工构造的指标回执。覆盖真实本地封包、恢复、准入和许可重试，拒绝错误任务、错误摘要、非深验、篡改成员、缺失依赖声明及变更保护项。自检不执行模型、SSH、远端删除或真实索引更新。合成结果只证明准入流程和字段兼容，正式臂仍需实际深验。
