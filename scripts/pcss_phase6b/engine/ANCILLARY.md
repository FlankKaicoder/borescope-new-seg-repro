# 正式臂辅助日志接收

该工具用于已完成且从未续跑的单个 H200 正式臂。应先按 [归档和恢复流程](../analysis/README.md) 生成该臂的 RECOVERY.json。它独立补收监督日志与供包证据，不替代正式包复验、逐轮深验、依赖核对或轮转授权。

## Windows 命令

在项目根目录使用 Python 3.12，复用既有 remote 的 SSH 配置与项目根目录。$job 为本次监督目录去掉 log_ 后的名称。$doneSHA 是正式进程输出 COMPLETE formal 后的 DONE.json 文件摘要。$archiveTag 指向已经验真的正式臂包，$inputs 为 analysis.prepare 的输出目录。$indexRoot 是 Windows 总归档根。示例的 T01、j0、c01、ancillary01 应与本次任务对应。

~~~powershell
python -B -m scripts.pcss_phase6b.engine.ancillary --index-root $indexRoot --task T01 --arm j0 --pin $doneSHA --recovered-dir $inputs --batch-tag $archiveTag --job $job --name c01 --tag ancillary01
if ($LASTEXITCODE -ne 0) { throw "辅助日志未完成核验，保留原始现场" }
~~~

--task 只接受 T01 至 T08，--arm 为 j0、j1 或 pcss，--name 为 c、d、e 加两位数字，--tag 为 ancillary 加两位数字。接收目录为本轮 Windows 私有归档下的 c01/ancillary01，必须尚不存在。仅用指定的远端固定文件名。没有目录扫描、通配收集、模型提取、训练包复制、scratch 读取、索引发布或删除操作。

## 接收范围与校验

| 远端范围 | 文件 | 数量 |
|---|---|---:|
| 当前任务 | CLAIM.json | 1 |
| 当前臂 run/s01 | ATTEMPT.json、FINISHED.json、in/POOL.json | 3 |
| 当前臂 run/s01/in/p0 至 p4 | 每个进程 CPU.log、SPEC.json、STREAM.json、WORKER.json | 20 |
| 指定监督作业 | job.log、start、end、exit、pid | 5 |

- 以 DONE 摘要、正式归档回执和 REMOTE_INVENTORY.json 绑定恢复身份。复验已恢复的 START、POLICY、DONE、steps、epochs 五份日志。重核 4,200 次更新、原生批次、重放轨迹和实际监督额度，核对正式臂身份、种子和同策略工程验收摘要。
- 按已验真的任务摘要固定 CLAIM，核对正式额度序号、历史额度顺序、空间准入、会话时序和进程退出状态。远端只检查当前正式 DONE 的摘要、辅助日志白名单以及几个固定的中断标记。传输前后分别核对来源，成员必须为普通单链接文件，严格核验 TAR 顺序、文件长度与 SHA256。
- 五个 CPU 进程各负责 40 轮。WORKER 和 STREAM 的历史项使用从 0 开始的轮次，格式为 [epoch,21,21]。POOL 按从 1 开始的轮次依次登记，reader 按 0 至 4 循环。逐项交叉核对供包与消费、预取上限、流和预取实现摘要、重放清单及 PCSS 计划。正式臂禁止混入Smoke 才有的两次单包恢复检查。
- 逐一核实 SPEC、WORKER、STREAM、POOL、FINISHED 的摘要关联。每个 WORKER 必须有七项全零守卫计数。每个 CPU.log 需要唯一一行 TRAIN_SCOPE_EVENTS，计数与 WORKER 一致且 rejections 为 0。不得有拒绝记录或回溯。核对监督作业的唯一 ADMITTED、200 条 CREDIT 和末行 COMPLETE，按轮比对时钟、耗时和空间保留线。
- 验收通过后独立写入 29 个原始成员和 INVENTORY.json、SHA256SUMS、RECEIVED.json，合计 32 件。全部只在 Windows 私有目录保存，可使用 P00 的全新批次单独归档。

~~~powershell
python -B -m scripts.pcss_phase6b.p00.archive --index-root $indexRoot --tag $newPackageTag plan --source c01/ancillary01
~~~

核对计划的 32 件成员及排除项，再沿用 P00 的 stage、verify、publish。辅助日志不包含模型、逐图预测、CPU 进程临时目录或独立外部资源监控进程。后两者不属于本脚本的收集范围。

## 异常处理与工程验收

仅支持第一个 s01 连续完成的五进程运行。若出现 s02、HOLD、不可恢复关闭标记、摘要冲突、日志格式不符、非零退出、守卫命中或供包缺口，保留各会话证据，不拼接补行，不发布通过结论。若本地写入中断，原目录保留，核实后另选新的 --tag。

本地核查使用历史 Smoke 的 POLICY 与 POOL 元数据重建五份流回执，五个 SHA256 全部匹配。独立临时夹具模拟传输和 200 轮连续运行，供包 4,200 次、原始成员 29 件、本地合计 32 件。守卫拒绝、WORKER 错误、监督非零退出、STREAM 错误及轮次冲突均被拒绝。没有访问真实远端。正式日志内容和监督输出格式仍须通过实际接收验证。
