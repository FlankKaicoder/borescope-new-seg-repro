# Phase 6 离线归约与模型比较

只读取完整正式臂的 Windows 私有归档、既有 B01 预测和锁定的 Phase 6A VAL 实例表。环境为 Python 3.12、NumPy 2.x。所有模块均可在仓库根目录通过 `python -B -m` 运行，不安装 Torch 或 Ultralytics，不启动模型推理或训练。所有输出目录必须新建。

## 1　从已验真归档恢复分析成员

如果已持有完备的私有臂目录，可从下一节开始。若输入为 [rotation](../rotation/) 生成的正式批次，`$batch` 指向包含 ARM.tar.gz、REMOTE_INVENTORY.json、REMOTE_SHA256SUMS、VERIFIED.json 的目录。`$receiptSHA` 使用已登记的 VERIFIED.json 摘要，`$work` 置于该批次之外的私有归档区。`$public` 为仅保存脱敏结果的独立根。

```powershell
$gt = Join-Path $phase6A 'distribution/val_gt_instance_audit.csv'
$root = Join-Path $work 'T01-input'
python -B -m scripts.pcss_phase6b.analysis.prepare --archive $batch --receipt-sha $receiptSHA --task T01 --arm j0 --out $root
```

按已冻结目录、角色和轮次复核授权成员范围，再比对 TAR 头、大小、摘要、对齐填充及压缩包结尾。流式核对包内全部字节。只恢复 5 个运行文档、360 个原生评价文件和 160 个预测文件。没有提取或反序列化权重。525 个分析成员落盘回读通过后发布 RECOVERY.json，归约器自动读取其 DONE 摘要。准备动作不涉及删除或索引变动。

## 2　正式臂归约

```powershell
$A = Join-Path $work 'T01-paired'
python -B -m scripts.pcss_phase6b.analysis.reduce --arm-root $root --gt $gt --out "$public/T01" --private $A --deep
```

新臂输入需要 START.json、DONE.json、steps.jsonl、epochs.jsonl、val 和 predictions。若有 POLICY.json，同步核对其与配置、审批和 4,200 行训练身份的绑定。直接使用提取件且没有 RECOVERY.json 时，可用 `--done-sha` 加载独立封存的 DONE.json 摘要。未给外部摘要时，`verification.json` 明示 `pinned=false`，只能说明内部文件相互一致。

- 核对全部批次序号、批量、EMA 和辅助更新时钟、有效更新、曝光与 N 槽位、检查点摘要、双角色身份、评价器和冻结 VAL。按 [原生四项评价](../../../tools/pcss_v04/pilot_val.py) 复原每五轮的 MASTER/EMA × STANDARD/FIXED，40 轮界共 160 个作业。STANDARD 由 80 份 NPZ 回读逐图哈希、GT 顺序、Mask 和 Box 的 7×10 AP 数组及固定阈值重匹配。FIXED 直接核对原生回执，未重新运行推理。
- 默认对各角色 Best 及 Last 完整重建逐图掩膜、框 IoU、TP 矩阵，并核对与原生摘要一致。`--deep` 将逐格验真扩展到所有 80 份 NPZ。AP 使用 [Ultralytics 8.4.117 的排序及 101 点积分口径](https://github.com/ultralytics/ultralytics/blob/v8.4.117/ultralytics/utils/metrics.py#L692-L791)，在 NumPy 单独计算。重构不一致会停止，不替换原生成绩。原生排序与同分工作点枚举分别执行。
- Best 在每个角色自身的 STANDARD 记录内选 Box 与 Mask AP50–95 之和最大者，同分取更晚轮。Last 固定 E200。TAIL6 对 E175、180、185、190、195、200 六次算术平均。另记 Mask AP 的峰值与达到该峰值的最晚轮，避免与联合选模混用。No Tip 仅将 Tip curl 从类别宏均值中去掉，仍使用原先选定的同一模型及七类预测。
- 原生 Precision、Recall 为原生评估器的操作点，不能直接替代 0.25 固定点计数。所有 AP、Precision 和 Recall 以 0 到 1 的原始量纲保存。类别详细结果见 classes.csv，完整轨迹见 trajectory.csv，分段见 spans.csv。MASTER 与 EMA 保持分开。未单独读取真实检查点，模型恢复证据由归档及服务器验收提供。
- 依据 [B01](../b01/compare.py) 将同一分数的全部预测一次加入，按图重新匹配，保留两个原生去重步骤。逐点记录 0.25、0.001、最近 118/119/125 TP 和最大 70/78/93 FP。接近目标 TP 时按绝对距离、较少 FP、较高阈值决胜。FP 预算内先最大化 TP，再以更少 FP、较高阈值决胜。需要时另含零预测工作点。必须检查 `exact_target` 和实际 TP，未精确命中不能声称等召回。0.001 是已有 STANDARD 预测的最低可用门槛。没有使用原始 NMS 前候选。
- points.csv 和 strata.csv 只含组数、计数、阈值以及标签分层。**私有目录中的 summary.json 保存按冻结顺序排列的逐实例命中向量，不可提交公开仓库。** 对工程验证的独立验真可加 `--smoke`，此时输入另需 RESUME.json，仅发布验证和回执，不生成比较载荷，不能用于精度筛选。

## 3　横向摘要与配对差异

```powershell
python -B -m scripts.pcss_phase6b.analysis.overview --gt $gt --b01 $B01 --summary "T01=$A" --out "$public/overview01"
python -B -m scripts.pcss_phase6b.analysis.compare --gt $gt --b01 $B01 --summary "T01=$A" --pair baseline:ref_j0:T01 --out "$public/base01"
```

`--summary` 的值是“脱敏别名=归约器的私有输出目录”，可重复传入。overview.csv 保存 MASTER Best、Last、末六点、No Tip、关键类别与工作点的原始精度。overview.html 为离线汇总，含比例条和固定点关键类覆盖。FP@125 缺少精确 125 TP 时留空，另列最近工作点的实际 TP / FP。TP@93 表示 FP 不超过 93 的最高 TP，需同时查看实际 FP。摘要不切换到更优的 EMA。

`--b01` 可选，输入包含历史三份 NPZ 与 run01 的私有 B01 目录。按需加入 ref_j0、ref_j1、ref_pcss 三个历史参考。历史四项 40 时点使用 [Phase 5 公开逐轮汇总](../../../results/pcss_phase5/seed42_h200_20261210/val_overall_by_epoch.csv)，逐图工作点只覆盖 B01 已有的 MASTER Best。历史表没有额外的逐图 Last 或 EMA 数据，不伪造补齐。比较时只取两边实际共有的逐图终点。

```powershell
python -B -m scripts.pcss_phase6b.analysis.compare --gt $gt --out "$public/paired01" `
  --summary "j0a=$A0" --summary "j1a=$A1" --summary "j2a=$A2" `
  --summary "j0b=$B0" --summary "j1b=$B1" --summary "j2b=$B2" `
  --pair supcon:j0a:j1a --pair pcss:j1a:j2a --pair full:j0a:j2a `
  --pair supcon:j0b:j1b --pair pcss:j1b:j2b --pair full:j0b:j2b
```

每个配对必须同种子，方向为候选减对照。baseline 比较两个 J0，supcon 比较 J0 和 J1，pcss 比较 J1 和 J2，full 比较 J0 和 J2。J2 目录中的内部臂名为 pcss。非基础对比要求同配方及同类初始化。两个新臂还要求原生批次与增强摘要、初始权重和优化器组一致，pcss 对照继续核对 SupCon 投影和权重。历史参考只标为历史汇总，无法通过这些新臂校验的结果不得直接解释成单因素因果收益。

paired_spans.csv、paired_operating.csv、paired_groups.csv 单列配对差异。GT 按冻结图像身份与原始序号对齐，区分新增与丢失命中、组净改善与退步、实例等权与视觉组等权召回变化。seed_ 开头的三个文件在同一问题、配方和初始化类型内分别汇总种子数、均值、最小最大值和正向数量。不同路线的同种子重复对比使用独立输出目录。正向仅代表差值大于零，FP 增加不可视作改善。种子仅两次且 VAL 已重复使用，结果均为描述性比较，不能作为独立泛化验证。

## 4　离线验收

```powershell
python -B -m scripts.pcss_phase6b.analysis.acceptance --gt $gt --b01 $B01
```

2026-12-15 在 Windows 以 NumPy 2.5.5 独立复核 B01 三臂。历史 480 条评价、420 个 AP 数值、21 个既有工作点、36 行分段差异、24 行工作点差异和 288 行分组差异已核。三臂 Mask、Box 的 AP 数组与封存值最大绝对差均为 0。精确 125 TP 时 FP 依次为 73、98、91。预算 93 FP 时 TP 依次为 125、123、126。J0 至 J2 固定点新增 16、丢失 23，净改善 7 组、退步 17 组。合成检查覆盖同分、空预测和拒绝混种子，重复历史汇总仅用于测试两种子汇总逻辑，不形成第二个实验结果。

另用 rotation 的 607 成员合成包验证独立摘要拒绝与 525 个分析成员恢复。用合成预测、真实冻结组表和替代评价器摘要检查五轮双角色回执、逐图归约及 105 步工程验真通路。没有通过该测试宣称新正式臂已完成。


## Windows 逐图深验加速

运行 reduce 时可加 `--workers 4 --deep`。各进程独立核对一个角色的一份 STANDARD 档案，父进程按原顺序复核返回身份。继续按图检查所有成员、GT、AP 矩阵、几何、原生匹配及阈值计数。掩膜用 NumPy 2 的 bitwise_count 对已打包的二进制值统计交集和面积，按 |A| + |B| − |A∩B| 求并集。像素数不能被 8 整除时先验证补齐位再按单实例打包。原始服务器代码和评价精度保持不变。

2026-12-15 使用 T01 Smoke E005 双角色在 Windows 对比。154 × 2 张图的 592 个 GT 曝光，177,600 对预测和 GT 的交集、并集计数逐项完全相同。两进程深验耗时 3.51 秒，verification.json 与 receipts.csv 均和原算法的结果逐字节一致。

## 原生同分排序的可复现读回

T01 E010 的 Windows NumPy 2.5.5 与服务器 NumPy 2.3.2 对置信度相等的部分检测给出了不同的 quicksort 次序。正式复核在 Windows 恢复后、归约前运行下列入口。变量分别指已恢复的该臂、独立保留的 DONE 摘要、全新私有目录和训练环境的 Python。通过项目已核准 SSH 传输匿名分数向量，不传图像、类别或真值。

```powershell
python -B -m scripts.pcss_phase6b.analysis.native_order --root $root --done-sha $done --out $orders --python $serverPython
python -B -m scripts.pcss_phase6b.analysis.reduce --arm-root $root --gt $gt --out $public --private $private --done-sha $done --orders $orders --workers 4 --deep
```

仅服务器 CPU 对各向量执行原生 `np.argsort(-scores)`。不把 AP 或匹配结果输入排序程序。每一排列必须覆盖全部下标恰好一次并与本地分数降序逐值相同。保留空数组引起的 dtype 提升。回执锁定每个原始文件、分数、置换、算法、两端版本与 DONE，按原有容差 1e−12 核验两个域、所有类及各 IoU 阈值。工作点仍然按整组同分一起处理。

## 训练头与实际召回

T03 起，归约时同时读取 POLICY、START 和绑定的目标函数，区分原生双头与 Dense-only。仅 T01、T02 的两个既有 DONE 摘要可按已验身份补记原生双头。辅助对照拒绝混合训练头。跨种子汇总键包含两边的训练头。另须由独立三臂复核核对策略和正式日志，不能只凭配方和初始化名称判定公平。

工作点保留全部可达最近点。仅双方都精确达到目标 TP 时，nearest 行的 eligible_for_pool 才为真，才进入 seed_operating 和 seed_groups。各项使用该行实际的 n_seeds 和 seeds，两边都无法达到目标的行不汇总。固定点与 FP 预算仍按自身定义汇总。不得将相同轮次的 Best 和 Last 当作两次独立重复。
