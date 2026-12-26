# Phase 9 复核、恢复与复现说明

[科研总结](FINAL_REPORT.md) · [独立审查入口](GPT_REVIEW.md) · [单臂和故障索引](HANDOFF.md)

本轮已结束。以下命令只核对现有材料，不启动队列、训练或评价。历史交接中“待恢复”“待执行”等条目只描述当时状态，不能用于重新签发许可。

## 1. 使用脱敏交付物独立计算

在完整仓库根目录，或将审查包解压后从含有 scripts、configs 和 results 的目录运行。第一条命令只需要 Python 标准库，已在 Python 3.12.16 验证。

```powershell
python -B scripts/pcss_phase9/audit_public.py
```

程序检查 34 份 CSV 与各自清单、12 条轨迹的验收哈希、9 条关机条件。再从 2,240 行评价数据独立选择检查点，核对 84 个角色与终点组合、22 组比较、候选集合、原生导出和案例轮次。输出的 MASTER Best 均值按 J0、S0、S1、P0、A0、SP 次序约为 41.4086、40.3041、39.7323、38.9991、41.5407、41.1233。此核算使用已有逐轮结果，不能从脱敏文件还原实例图像及原始排序。

使用完整实验仓库和 CPU 分析环境，还可以运行以下命令核对正文中 14 张由程序生成的表。案例解释表中的 IoU 可在 panels.csv 逐行检查。

```powershell
python -B -m scripts.pcss_phase9.report_tables
```

若出现版本或哈希错误，应先定位对应提交、归档索引与换行编码。不要用重新计算的清单覆盖原件。原始 CSV 使用 UTF-8 BOM 和 LF。Phase 9 的 .gitattributes 保持字节不变。

## 2. 代码和依据

- 仓库为 FlankKaicoder/borescope-new-seg-repro，分支为 `codex/pcss-phase9-yolo11-final-study`，起点为 `65d08e8f080d4b72ca303f4162fdf942f56d2f8a`。已提交的分析和离线验证代码版本为 `149a9d8490d0b45873e732f1a4842ba5c7fa53a8`。具体训练程序按认领时的提交定位，不用最后报告的提交替代。
- [科研协议](PROTOCOL.md)、[矩阵](../../configs/pcss_phase9/matrix.json)、[训练及评价](../../configs/pcss_phase9/protocol.json)、[标定](../../configs/pcss_phase9/calibration.json) 固定科学约束。协议摘要为 `f737c57240caf902cd58de675ef83aae0af95fb8ff87e5f1ff1c67b5d443a6a8`。
- [运维修订](OPERATIONS_V2.md)、[工程授权](../../configs/pcss_phase9/engineering_v3.json)、[数值规则](../../configs/pcss_phase9/numerical_v2.json) 分别管实例寿命、工程调用与 P9-N2 验收。早期 budget.json 用于回放原身份。后续工程与时间权限以修订版本为准。QUEUE_V3 的科研工作量保持不变。
- [认领和源码版本](../../results/pcss_phase9/evaluation/training/accounting.csv) 中的 source 是各次实际部署提交。最终服务器源码为 `83710b568e7ab41a7b59eece1d9feb67fd396bc7`。训练使用 RTX 3080 Ti 12 GiB，驱动 595.71.05，Python 3.12.3，Torch 2.8.0+cu128，torchvision 0.23.0+cu128，Ultralytics 8.4.117。见[现场核查](OPERATIONS_V2.md)。分析环境使用 Windows、Python 3.12.16、Torch 2.8.0+cpu、NumPy 2.3.2。绘图使用 Matplotlib 和微软雅黑。
- [数据与历史身份](../../results/pcss_phase9/HISTORY.json)、[初始化核对](../../results/pcss_phase9/NUMERIC.json)、[G5](../../results/pcss_phase9/engineering/G5_DECISION.json)、[采样](../../results/pcss_phase9/engineering/SAMPLING.json) 和 [最终验收](../../results/pcss_phase9/engineering/FINAL_AUDIT.json) 连接不同阶段。Windows 解封账本 SHA256 为 `e6da7a3739dd5b54233d28f004f3e6eb4a7fa92f43d42e09dc21852ec0552c9b`。

## 3. 公开表如何连接

下表各路径相对于 [results/pcss_phase9/evaluation](../../results/pcss_phase9/evaluation)。表内 AP、P、R、召回通常为 0 至 1 的原值，含 pp 的字段为百分点，含 pct 的字段为百分数。工作点的 TP、FP、FN 是计数。空单元可能代表分母为零、未连接、参考方向不可估或该分支失活。读取时保留缺失值。

|问题|入口|核对方式|
|---|---|---|
|哪一轮被选中|epochs.csv、classes.csv|按方法、种子、角色、模式、轮次定位。1,920 行新评价，320 行历史记录。MASTER 和 EMA 各自在 Standard 中取未舍入 Box 与 Mask AP50–95 之和最大者，同分取晚|
|汇总是否正确|endpoints.csv、means.csv|取同一轮的 Fixed 计数。Last 取 200，Tail6 取 175 至 200 间隔 5 的六个点。先按每个种子处理，再计算双种子平均|
|主对照如何计算|paired_changes.csv、tiers.csv、study_flags.csv|用 matrix.json 中的有符号对照，先同种子差再平均。K10 同时等于 K6−K4 和 K8−K2|
|类别和训练阶段|endpoint_classes.csv、stages.csv|前者为 MASTER Best 与 Last。后者按时间窗汇总每条轨迹，sd_pp 是窗口内总体标准差|
|逐图复算到哪一层|captures.csv、working_points.csv|28 个 MASTER 端点对应 24 份独立 Standard 预测。历史仅 3 份获准的 Standard 补证，历史实例级工作点用 Standard 后过滤，并与已有 Fixed 总量核对。新方法同时读回 Fixed 逐图输出|
|尺度和实例|scale_recall.csv、paired_recall.csv、case_counts.csv、panels.csv|每个 GT 只计一次。gained 和 lost 为同一真值在配对两侧的命中变化。面板置信度与 IoU 取自 Standard 候选|
|重抽与剔除|source_groups.csv、leave_one_out.csv|使用相同来源组计数矩阵，种子均值行标记为 mean。group_index 是冻结来源摘要排序的序号。macro7 与 macro6_without_tip 的有效次数不同|
|标定与训练强度|training/ 下的 16 份表|资格、限制点、梯度、虚拟位移、正式分域分位数、绝对范数、实际曝光和资源。诊断位置用方法、种子、u 去重，域会重叠|
|导出身份|native.csv|按方法、种子、角色和终点查 file、checkpoint、val_receipt、native_sha256、tensor_sha256 与 topology|

## 4. Windows 私有恢复

归档根目录为 `E:\autodlwenjian\exp18\pcss-phase9-yolo11-20261223`。保留旁侧的历史 Phase 3、4、6A、8 私有材料及冻结 TRAIN/VAL 清单。只有公开仓库无法恢复原始权重和逐图数据。迁移时将整套材料复制到新位置并验证，不直接更改已封存的源文件。不要在原始数据目录生成派生文件。

以下为本机 PowerShell 入口。后四条命令仅读取已完成的实验及回执并核对不可变记录。final_archive 遍历大文件，会花费几分钟到十几分钟。运行这些命令无需启动服务器。

```powershell
$env:P9_ARCH = 'E:\autodlwenjian\exp18\pcss-phase9-yolo11-20261223'
$p8 = 'E:\autodlwenjian\exp18\pcss-phase8-20261218'
$env:PYTHONPATH = "$p8\torch_cpu;$p8\runtime"
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$python = Join-Path $HOME 'AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe'
& $python -B -m scripts.pcss_phase9.final_archive
& $python -B -m scripts.pcss_phase9.final_audit
& $python -B -m scripts.pcss_phase9.power_evidence
& $python -B -m scripts.pcss_phase9.report_tables
```

### 单个检查点

1. 从 arms 目录取方法和种子对应的 JSON。segments 按 25 轮分段，记录 node、id、close、manifest、windows_index。states 按轮次给出完整状态文件 SHA256，E000 归属首段。
2. 由 id 定位 segments 下的同名目录。先核对 CLOSE.json、MANIFEST.json、VERIFIED.json 与 accepted 下对应节点。只有签收索引有效。失败尝试保留 FAILURE.json 与 REPAIR.json，不可替代有效结果。
3. 原生训练状态在该段 restored/run/checkpoints 内。例如 SP Seed42 的 E185 属于 formal_SP_42_200，文件名 E185.pt。同轮评价位于 restored/run/val，文件名如 185_MASTER_STANDARD.json 和同名 npz。通过 [CompletedStudy.file](../../scripts/pcss_phase9/study_index.py) 检查相对路径与 SHA 后再加载，只在新工作区解包。训练恢复还需要 EMA、两头状态、优化器组与时钟、调度、AMP、RNG、供数记录、协议、源身份和已完成评价索引。
4. 若只是提取推理权重，优先使用 native/INDEX.json 的 48 行映射与 44 份已验真文件。例为 native/SP_42_MASTER_E185.pt。native/init/yolo11n-seg.pt 为最初 COCO 资产。导出格式为 P9-YOLO11n-seg-native-1，包含模型配置、类别与原生 state_dict。使用 [decode 和 strict_load](../../scripts/pcss_phase9/native_exports.py) 载入对应七类原生结构，不能假定这是直接交给任意版本 YOLO 接口的成品模型。

### 证据索引

|Windows 相对路径|用途|
|---|---|
|ledger/UNBLIND.json、accepted、arms|全矩阵签收、有效规模、段索引、数值版本与恢复边界|
|review/RESTORED_INDEX.json、segments|142 次尝试的成员恢复索引和真实文件，含 12 次原始失败|
|history、gradients、packets|历史验真、103 组无损梯度与 103 组参考位移、需留存的训练输入|
|diagnostics、fault_inputs、volatile|AMP 探针、原始故障批、剩余共享内存材料。volatile/VERIFIED.json 对应 40 包|
|server_evidence、logs、ledger|多次源码部署、两端派发与签收、回执、日志、轮转和拒绝证据。恢复具体的历史副本按 ledger/rotation/archived 的票据回指原 Windows 归档|
|analysis/groups、cases、figures|重抽数组及签名、12 个私有案例面板和离线 index.html、四幅矢量 PDF|
|review/FINAL_REVIEW.json、FINAL_COMMAND.json、PROBE_1 至 PROBE_3|九项依据、一次正常关机和三次复查。power_evidence 仅做离线核验|

## 5. 算法复现的代码路径

从 [状态与初值](../../scripts/pcss_phase9/state.py)、[方法](../../scripts/pcss_phase9/methods.py)、[标定](../../scripts/pcss_phase9/calibration.py)、[训练](../../scripts/pcss_phase9/training.py)、[数值验收](../../scripts/pcss_phase9/dual_vjp.py)、[原生评价](../../scripts/pcss_phase9/evaluate.py) 追踪当次版本。正式训练的原始提交由 accounting.csv 中的 source 和对应 CLAIM.json 决定。按当次版本查阅源文件时，可使用 Git 的 show 命令，无需切换当前工作树。

效果分析按 [全矩阵索引](../../scripts/pcss_phase9/study_index.py)、[逐轮制表](../../scripts/pcss_phase9/tabulate.py)、[逐图复算](../../scripts/pcss_phase9/endpoint_replay.py)、[训练诊断](../../scripts/pcss_phase9/training_tables.py)、[研究汇总](../../scripts/pcss_phase9/research_tables.py)、[图表](../../scripts/pcss_phase9/figures.py) 追踪。历史补证已用完，复核只能读回原始预测和排序证据。公开材料可核对汇总、对照和签收，逐图重抽与完整恢复需要上述私有材料。
