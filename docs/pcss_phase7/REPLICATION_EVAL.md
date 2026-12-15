# Phase 7 条件复验的 VAL 评价

## 对照身份

| 槽位 | 预先指定的参照 | 可解释的差值 |
|---|---|---|
| R01 · Seed142 · J0 H200 | T06 | 官方 U32 整套训练配方在第二个种子下相对该种子 A0 的差值。与 B02 对 T02 的差值并列看方向、幅度及类间差异。 |
| R02 · Seed42 · J0 H200 | T02、B02 | R02 减 T02 衡量自定义训练器内所移植优化策略的效果。R02 减 B02 衡量移植后与官方训练流程仍有多大差距。保留两行，不选取较好的一行。 |
| R03、R04、F01 至 F04 | 以实际冻结配置为准 | R 槽限定 H200，F 槽限定 F50。未冻结身份不能评价。 |

R02 即使接近 B02，也不能据此断言其余实现差异没有作用。两个种子的同种子配对增量分别报告。89 个代理来源组、2,000 次配对重抽的区间只反映当前 VAL 的组间波动，不能代表跨种子或设备泛化。F50 与 H200 端点异程时保留描述性结果，禁止把它当作相同更新数的净增益。阶段式辅助方法的净增益须看对应的完整 F50 配对臂。

## 入口和证据链

1. 复验槽由 `replication.slots.SLOTS` 提供。按任务取 `PINS[task]`，后续批次新增身份不会改变首批的哈希。正式训练政策应含 `assignment`、`task`、`arm`、`config.seed`、`replication_sha256`，且完整政策的语义哈希须等于 DONE 中的 `policy_sha256`。服务器端的 CLAIM、归档及恢复检查仍由存储流程负责。
2. 保留 `a04.native_order` 原命令。Windows 的 `storage.close.project` 仅对正式冻结的条件槽将子进程模块名替换为 `scripts.pcss_phase7.replication.eval`，其余参数保持 `--task --arm --done-sha --orders --gt --private --out --workers 1`。按现有发布事务使用 `input01`、`order01` 与同一个随机标识的 `analysis_*`、`stage_*` 目录。拒绝历史模式及任意改路径调用。原 A04 逐轮验证、NPZ 及原生排序复算保持一致。
3. 条件槽的 `REPLAY.json` 在首次排他创建时新增 `replication`，包含当批配置、槽位语义和适配器文件三个 SHA256。复用已发布目录或中断续作时，可在 `storage.close.replay_pair` 对条件槽使用 `verify_replay(task, done, public)` 代替 `verify(public)`。返回相同结构的回执。私有样本检查照旧。
4. 正式对照与报告在单线程协调器中使用下述作用域。激活后 `a04.contrast` 在 `CONTRAST.json` 的 `pins` 同样增加这三个 SHA256，并保留核心预算和历史 A04 的所有原始哈希。退出或异常时恢复任务映射。若比较与报告在不同进程中执行，两处均应分别激活。

```python
from scripts.pcss_phase7 import report, runner
from scripts.pcss_phase7.replication.eval import activate
from scripts.pcss_phase7.replication.slots import SLOTS

with activate(SLOTS[task]):
    runner.compare(task, done_sha, runner.local(task), private_root)

with activate(SLOTS[task]):
    report.write(task, conclusion)
```

激活只影响当前进程的评价映射。A04 根据冻结的 `control` 顺序选择对照，比较程序按原定义生成完整轨迹、同轮、Last、末六点、两种角色的联合 Best、类别、操作点和配对组结果。不得用一次显式覆盖参考臂的比较替代冻结比较。评价程序的 `replication_authorized=false` 表示结果本身不能授权追加训练。若后续槽位包含辅助监督，账本与配对曝光仍需对应任务的独立审计。

## 无副作用检查

在仓库根目录、既有 CPU 分析环境执行以下命令。

```powershell
python -B -m scripts.pcss_phase7.replication.eval selfcheck
```

自检模拟传参、正式政策和首次回执创建，检查错槽、错种子、配置哈希、更新数、路径、DONE、上下文恢复及 F50 映射。尚未发布的映射仅在自检进程中模拟。公开历史轨迹验证读取 T02、T06、B01、B02 已脱敏表，复算 B01 和 B02 的 MASTER Best 及相对 T02 的增量，逐项核对原回执。自检不推理、不访问私有样本、不创建评价目录。真实条件槽只有在对应正式臂归档、复算和对照回执均闭合后才可报告结果。
