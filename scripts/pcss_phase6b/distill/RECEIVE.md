# B05 完整预训练的 Windows 接收和复核

本工具只接收将来可能获准的、从第 0 步连续完成的唯一正式运行。当前工程验收使用已封存的 Nano 三步记录和临时合成件。没有新增正式预训练，也没有正式预训练结果。是否开展预训练应按 [研究协议](../../../docs/pcss_phase6b/DISTILL_PROTOCOL.md) 单独决定。

## 使用前提

- 在项目根目录用安装 NumPy 2.x 的 Python 3.12 执行。线上接收复用项目 remote 的 SSH 别名、主机验证和远端根目录设置。工具不改服务设置，不发起推理、训练、断点续跑或清理。
- 仅在进程已关闭，监督日志退出码为 0，且已单独登记终端 FORMAL_COMPLETE 后的 64 位 SHA256 后执行。$formalSHA 指向原始 summary.json 的文件摘要。$job 是本次唯一监督目录去掉 log_ 后的名字。$indexRoot 是 Windows 总归档根。$tag 是 b05 下独立接收目录名。$public 是已存在父目录下尚不存在的脱敏目录，必须位于归档盘根目录树之外。
- 默认使用本轮 distill_smoke_01 的已锁定 Nano 通过摘要。若最终决定改用 Small，需先获得同架构工程通过证据，额外传入 --smoke-tag 和 --gate-sha。该目录须含通过的 summary.json 和 trace.jsonl。不能套用 Nano 的门控。
- 空间预检按待传文件、P00 再封包和 256 MiB 余量核算。应另按实际索引大小和并行任务留足空间。正式运行的固定远端路径末段为 b05_distill_formal_01。仓库中只允许新建的公开 verification.json。

~~~powershell
$tag = 'distill_formal_01'
$public = Join-Path $publicParent 'formal_receive_01'
$common = @('--index-root', $indexRoot, '--pin', $formalSHA, '--job', $job, '--tag', $tag)
python -B -m scripts.pcss_phase6b.distill.receive @common --public $public
if ($LASTEXITCODE -ne 0) { throw "接收或验真未完成，保留所有文件" }
~~~

接收共 51 件原始成员，包括协议、门控、逐步记录、正式摘要、最终前缀、21 对全状态与元数据，以及监督进程的 start、end、exit 和 job.log。私有输出在本轮归档目录 b05/$tag，另存 INVENTORY.json、SHA256SUMS 和 RECEIVED.json，共 54 件。独立资源监控进程的日志由总调度另行核验。P00 计划按 b05/$tag 一次纳入这 54 件，单独使用新包编号。接收自身不更新索引。

~~~powershell
python -B -m scripts.pcss_phase6b.p00.archive --index-root $indexRoot --tag $newPackageTag plan --source "b05/$tag"
~~~

先检查 P00 的成员、数量、排除项及计划摘要，再按既有 stage、verify、publish 流程封存。后续仅使用验真回执中的 transfer_sha256 和本次 prefix_final.pt 做条件性的迁移，保留全状态与恢复证据。

## 验真边界

1. 用独立摘要和监督进程末行绑定正式摘要，固定 51 个白名单路径。接收前后各核实一次远端长度与 SHA256。拒绝软链、硬链、额外 TAR 成员或错误顺序，逐件校验本地落盘内容。
2. 逐字段匹配同架构通过协议，复核 4 个源码文件的 LF 摘要。仅打开 Phase 6A 已锁定 TRAIN 身份表的 train.json，读取尺寸及身份字段。重算全部 668 张的有效格数、采样表、2,000 个批次摘要和有效位置计数。核验学习率、正梯度、有界损失、前 3 步逐字段复现、每 20 步监督日志和 0 至 2,000 每百步回执。学习率允许 Windows 与 Linux 数学库的浮点尾差。
3. 核对进程起止时间、退出码、每次数据轮转的资源快照、检查点及终端资源、显存峰值时钟以及系统盘 8 GiB 保留线。仅覆盖训练脚本自身采样时点，采样之间的瞬时波动依赖独立监控。
4. 对 22 个模型文件执行 ZIP 成员、CRC 和固定 Torch 2.8 格式检查。inspect_state.py 用 pickletools 逐指令解析受限元数据，仅读取连续的数值张量，不调用 pickle.load、Torch 或反序列化代码中的函数。重算 21 份状态内容摘要，检查采样序列、BN 计数、AdamW 双状态及其更新时钟、随机状态结构、下一步学习率。核实末步前缀与独立迁移文件逐张量摘要一致，范围限于 model.0 至 model.6。Windows 未重新运行模型，七类模型 P4 恢复一致性来自已绑定的服务端证明。

如传输失败且原有目录中存在完整的 INVENTORY.json，可在相同 pin、job 和 tag 下重试接收，已落盘成员不得覆盖。残缺的本地目录、冲突文件或结构变化应保留并另设新 tag。--offline 仅复核已完成的本地接收，须传入同一组参数，另选全新的 $public 目录。正式进程中断、曾从断点续跑、末步已保存但交付不全或缺少通过摘要时，本工具均拒绝发布。应先封存所有片段并独立复核恢复链，不得借接收失败另启预训练。

## 工程自检

~~~powershell
python -B -m scripts.pcss_phase6b.distill.check_receive --index-root $indexRoot
~~~

该命令不连接服务器。真实的历史 Nano 工程状态和工程前缀用于核对 ZIP、结构和摘要。正式接收模拟使用隔离临时目录，模拟传输、51 件成员、2,000 行日志和 21 组状态，采用小型内存张量替代正式权重。检查摘要、时钟、资源、状态和额外成员异常的拒绝行为。合成自检不能替代正式运行的逐件核查。
