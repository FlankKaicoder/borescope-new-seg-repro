# A04　复核与新臂接口

[历史解释](A04_HISTORY.md) · [代码](../../scripts/pcss_phase7/a04/) · [逐臂与角色身份](../../results/pcss_phase7/a04/replay01/identities.csv) · [原生四项评价](../../results/pcss_phase7/a04/replay01/native.csv)

## 仅读公开表的复核

在工作树根目录使用 Python 3.12 和 NumPy 2.5.5。下列入口核对三级摘要、输入身份、作业数、工作点、边界几何、历史排序程序摘要和端点重建，既不推理也不读取私有资产。

```powershell
python -B -m scripts.pcss_phase7.a04.verify
```

在私有环境另传 `--private $a04 --gt $gt`，其中 `$a04` 是本轮独立私有目录下的 a04，`$gt` 是 Phase 6A 的 `distribution/val_gt_instance_audit.csv`。复验按逐项 SHA256 读取 replay01 的 28 份逐图压缩统计与 paired01 的 28 份重抽统计，再逐值复建 2,646 行区间表和 1,632 行配对表。未保存原图或可视化。两个子目录分别为 2,251,034 和 20,020,042 字节。该复验只检查本分析产生的资料，包级归档与总索引由存储流程负责。

## 从既有 Windows 归档复算

`$phase6` 仅指已验真的 Phase 6B–6E 归档目录。SOP 中 `$private` 和 `$public` 都是新建目标的父目录，禁止复用旧输出。只有完整的正式任务及角色绑定通过后才会写入公开结果。日常复核优先运行上一节。

```powershell
python -B -m scripts.pcss_phase7.a04.run --history $phase6 --gt $gt --private "$private/replay01" --out "$public/replay01" --workers 3
python -B -m scripts.pcss_phase7.a04.check --gt $gt --replay "$public/replay01" --samples "$private/replay01"
python -B -m scripts.pcss_phase7.a04.bootstrap --history --gt $gt --replay "$public/replay01" --samples "$private/replay01" --private "$private/paired01" --out "$public/paired01" --workers 3
python -B -m scripts.pcss_phase7.a04.report --history --replay "$public/replay01" --bootstrap "$public/paired01" --out "$public/audit01"
python -B -m scripts.pcss_phase7.a04.verify --gt $gt --private $private --public $public
```

- 使用 Phase 6 的 B01、analysis 和 engine/evaluation 既有匹配、指标与状态绑定。历史三份 P5 NPZ 的本地顺序可重现全部原生 7×10 AP 数值。P6 使用已有 order01 中的原生置信度排序，防止不同 NumPy 实现对同分预测处理不一致。首次执行 check 时校验器误把表名当作含扩展名的文件名，读表前即终止。按实际封存格式修正后，全部 28 份样本通过 6 组显式重复展开、缺失类别与几何检查。
- 全轨迹 8,694 行标准 AP，合计 483 个状态角色组合 × 2 域 × 9 个统计标签。28 个独立端点各统计 4 个工作点和 12 组分层。重复时点只留一份输入，同一状态允许同时拥有 Best 和 Last 身份。阶段对照按预先指定时点，不依据短程 AP 改动正式任务。
- 重抽排序以原生索引为基准。按代理组重复数展开全部预测，包括较低分的尾部。先在每类和每个 IoU 阈值上依原规则求原生 101 点插值积分，再计算固定类别集合的平均。缺失 GT 的类别保留缺值。反转同分段只检查原样本敏感性。区间列及差值列采用百分点，各臂 AP、边界 F1 和 IoU 采用 0 到 1。
- `changes.csv` 中 `groups_won/lost` 指从该组零命中变为有命中或相反，`groups_tp_up/down` 指该组命中总数增加或减少。每张图均有代理组归属，FP 组统计按预测类别计，FP 没有原生 GT 尺寸，尺寸子组对应项留空。若某臂未恰好达到 125 TP，其最近点可查但不列等召回配对。
- `contours.csv` 的 matched 统计以固定工作点本臂 TP 为分母，zero_miss 以该子集 GT 为分母并把漏检置零。跨臂共同命中只在 `changes.csv` 中的 fixed 行比较。以区域内边界对另一侧边界的最小欧氏距离是否达到容差分别求覆盖率，再求调和平均。未命中记零不计 FP，故务必同时看工作点。

## Phase 7 新臂

保留完整的 DONE、epochs.jsonl、val 和 predictions。训练环境 NumPy 2.3.2 在完整下游臂结束后从同一批输出记录原生排序。命令只使用 NumPy 和标准库，输出位于训练目录外的独立新目录。

```bash
python -B scripts/pcss_phase7/a04/native_order.py --root "$arm" --done-sha "$done" --out "$orders"
```

若分段轮转预测，须在所在分段仍保留时以 `--epoch 5 --out "$segments/E005"` 替换上式的 `--done-sha` 和输出参数，后续轮界依次使用对应 E###。完整任务结束后在首条命令追加 `--segments "$segments"`。汇总校验每个文件与完成账本绑定。分段排序本身没有删除授权。收取 orders.json 与 orders.npz，连同原臂材料一起归档验真。

每个 Windows 新臂使用独立的输出根。以下以一个历史对照和一条候选为例，`$id` 必须与原生 execution_id 相同。历史对照可为 T02、T06 或 P5J0 等。比较两个新臂时成对替换输入路径，统一使用完整任务号。

```powershell
python -B -m scripts.pcss_phase7.a04.run --task $id --arm $arm --done-sha $done --orders $orders --gt $gt --private "$private/replay01" --out "$public/replay01"
python -B -m scripts.pcss_phase7.a04.check --gt $gt --replay "$public/replay01" --samples "$private/replay01"
python -B -m scripts.pcss_phase7.a04.bootstrap --pair $reference $id --gt $gt --replay "$historicalPublic/replay01" --samples "$historicalPrivate/replay01" --replay "$public/replay01" --samples "$private/replay01" --out "$public/paired01" --private "$private/paired01" --workers 3
python -B -m scripts.pcss_phase7.a04.report --pair $reference $id --replay "$historicalPublic/replay01" --replay "$public/replay01" --bootstrap "$public/paired01" --out "$public/audit01"
```

该接口复用完整 50 或 200 轮正式日程的每五轮回执，检查有效更新数、执行身份、种子、组表摘要、角色、预测、原始排序与联合 Best。正式训练、Smoke、断点恢复、模型状态完整性与预算须由各自准入流程另行验收。P5 只有部分时点保留可供逐图重抽的证据，其他角色和时点使用 [P5 存量摘要](../../results/pcss_phase7/a04/audit01/phase5_summary.csv)。
