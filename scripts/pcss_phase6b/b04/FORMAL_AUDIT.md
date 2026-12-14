# A0 正式 PCSS 曝光核验

2026-12-15 · 已执行 Windows TRAIN 元数据自检。未读取本轮正式训练日志，未生成正式验收结果。

[formal_audit.py](formal_audit.py) 面向已还原的 A0 正式 PCSS 臂（J2）。本工具将逐步选择追溯到来源、尺度、风险及监督预算，再将能独立还原的摘要与正式日志逐项比较。三臂公平性、初始化与评价采用各自的完整入口，见 [原生双头](../analysis/fairness.py) 和 [Dense-only](../dense/FAIRNESS.md)。曝光核验不单独证明训练收益、评价结果、L1 通过或全量像素一致。

## 两种训练头的合成检查

仅用代码和内存夹具检查两种 J2 的兼容性，可单独运行以下命令。该检查无需任何实验文件。

```powershell
python -B -m scripts.pcss_phase6b.b04.check_formal_audit -v
```

[合成检查](check_formal_audit.py) 在两个种子和两种训练头上各构造 4,200 步，涵盖有监督和空监督批次。代码按相同曝光输入产生相同的九字段摘要和不同的训练协议摘要。它通过内存替身调用原版 [strict_receipts.check](../replay_s/strict_receipts.py)，模拟清单、日志、分片和回执读写。错选训练头、时钟变化、损失字段缺失、匹配漂移以及独立回放在静态缺口步发生漂移均应被拒绝。已通过上述合成检查，未验证真实正式归档、签名信任根或部署环境。

## 先验自检

在仓库根目录的 Windows 分析环境运行以下命令。变量 `$X` 指向 Windows 归档的 `exp18` 目录。自检只读取已封存的 TRAIN 历史记录、几何及风险表、B03 基准快照和本轮[A0 计划](../../../docs/pcss_phase6b/B04_A0_NATIVE.md)。不解码图像，不读模型、VAL 或 TEST，不使用 GPU，不写结果。

```powershell
python -B -m scripts.pcss_phase6b.b04.formal_audit --exp18 $X
```

自检完成须输出 `SELF_CHECK_ONLY formal_journals=0 writes=0`。包含内存负例，逐一改变步号、原生批、轨迹、类别、N 数及三项摘要，核对拒绝不匹配记录。多解的行映射必须保持未知。两个种子各 4,200 步的可核验范围如下，表中计数只来自 TRAIN 元数据。

| 可预先得到的证据 | 42 步数 | 42 有监督步 / ROI / N | 142 步数 | 142 有监督步 / ROI / N |
|---|---:|---:|---:|---:|
| 计划、原生输入和类别预算 | 4,200 | 3,901 / 22,437 / 20,470 | 4,200 | 3,930 / 22,618 / 20,681 |
| 严格匹配摘要 | 4,200 | 3,901 / 22,437 / 20,470 | 4,161 | 3,891 / 22,342 / 20,440 |
| N 重放记录摘要 | 3,937 | 3,638 / 20,716 / 18,868 | 3,946 | 3,676 / 20,980 / 19,147 |
| 整批 ROI 目标字节摘要 | 3,874 | 3,575 / 19,958 / 18,417 | 3,888 | 3,618 / 20,328 / 18,780 |
| 三项均可比 | 3,874 | 3,575 / 19,958 / 18,417 | 3,888 | 3,618 / 20,328 / 18,780 |

- **匹配身份。** [TruePlan](adapter.py) 的摘要含计划行、候选完整字段、有序 A 行、N 行与图像槽。Seed42 的旧回放保留了完整的可池化 A 行，按选中图像槽过滤、重新编号即可复算。Seed142 使用本种子的 A 序号、增强轨迹、掩码摘要和 P3 数，复用 42 留存的候选静态字段。历史跨组支持只依据同批同类异组证据或可排除的源标注推导，随后核对本种子独立封存的候选身份。此字段不参与选取其他来源的 N 图像。
- **稀疏 N 行。** Seed142 的历史 `donor_n_row` 直接取自 [prepare_exposure](../../../tools/exp18/replay.py) 的同源 N 行映射。保留的原槽内可用历史 A/N 行差推导。槽发生变化时，仅对前方增减槽的可池化行数有唯一证据时调整偏移。新增槽需要首条原生序号为零和确定的前序槽宽。保守检查后仍有 39 步无法还原，涉及 276 个 ROI、241 个 N 图像位置。不会遍历可能解或通过日志反推。
- **N 字节证据。** 当且仅当选中的源图像槽集合与历史一致，才能复用历史 `N_replay` 摘要。槽集合按升序压紧，逐项绑定源与 N 身份、变换轨迹、重放后张量和掩码摘要。相同 N 数不足以判断来源相同。N 槽改变时可拒绝完全沿用旧摘要的记录，仍需独立回放证明新摘要。
- **ROI 字节证据。** 有序选择不变时核对历史批目标。单 ROI 可核对该项字节。改变的多 ROI 不能从各项 SHA256 拼出新批次字节的 SHA256。两个种子分别有 326、312 步属于此类。
- **证据边界。** [供包端](../replay_s/produce.py) 在 CPU 按冻结配方重新绑定目标并检查 N，接收端另核对每项 ROI 目标和张量运输摘要。正式日志记录批次汇总与三项摘要，没有逐图、逐实例明细。补齐缺口需另行映射完整独立 strict 回放的三项逐步摘要。已有逐轮 `produce.verify` 只保存 N、目标与预算，缺少匹配摘要。未获完整独立证据前，本工具将缺口保留。

## 正式日志入口

仅在相应 H200 正式 PCSS 臂封存、Windows 逐成员验真和 [analysis.prepare](../analysis/prepare.py) 还原完成后使用。下例为接口说明，未执行。每个 `--arm` 后依次填写种子、含 `REMOTE_INVENTORY.json` 与 `VERIFIED.json` 的归档目录、含 `RECOVERY.json` 的独立还原目录、外部已核实的归档 `VERIFIED.json` 文件 SHA256。

```powershell
python -B -m scripts.pcss_phase6b.b04.formal_audit --exp18 $X --head native --arm 42 $archive42 $recovered42 $receipt42 --arm 142 $archive142 $recovered142 $receipt142 --out results/pcss_phase6b/b04/a0_formal_native_01
```

如最终入选 Dense-only，使用对应的归档、恢复目录和外部凭证，并显式选择 `--head dense`。

```powershell
python -B -m scripts.pcss_phase6b.b04.formal_audit --exp18 $X --head dense --arm 42 $denseArchive42 $denseRecovered42 $denseReceipt42 --arm 142 $denseArchive142 $denseRecovered142 $denseReceipt142 --out results/pcss_phase6b/b04/a0_formal_dense_01
```

默认 `native` 只接受原生双头，检查两个分支的权重、损失分量与时钟。显式 `dense` 使用 [Dense 协议](../dense/fairness.py)，核对独立架构、目标、E000、已移除分支、单头损失和 TAL 时钟。程序在独立 Python 进程内临时切换公共时钟检查，退出时恢复。两条路线均验证相同的 A0 原生输入、严格计划、监督预算与配对摘要。任一路线的检查失败均直接停止。

单种子可省略另一组 `--arm`。即使只对照 Seed142，也需要原先的 Seed42 TRAIN 元数据。双种子汇总要求训练头与协议一致、任务编号互异。仅接受已封存的 A0 严格计划，按每个种子独立绑定原生与计划清单。若 B03 有新回执则停止，需核对新的准入状态。每次另用尚不存在的 `a0_formal_` 前缀结果目录。

1. 工具在读取正式日志前生成全部可核验的预期摘要，检查整个计划、未审快照和已冻结的来源风险约束。全程预期序列摘要已由独立 TRAIN 自检固定。
2. 外部回执摘要绑定归档清单，清单按路径、长度与 SHA256 绑定还原的 `POLICY.json`、`START.json`、`DONE.json` 和 `steps.jsonl`。该步骤不重新打开归档中的检查点或预测。重用 [rotation.scope](../rotation/scope.py) 的完整时钟及所选训练头的协议和逐步监督检查。
3. 每步比较原生输入、轨迹、六类次数及 N 数。所有可独立还原的匹配、N 重放与 ROI 字节摘要必须逐步相等。额外拒绝旧闭合匹配摘要和换槽后重复的旧 N 摘要。每次只在完整核对后写入新目录，最后写 `AUDIT.json`。缺少该文件的目录不具备验收效力。
4. 自检的字节摘要只对 Git 中已知换行约定的公开文本做 LF 或 CRLF 规范化。所有私有输入及还原文件均基于原始字节验真。

## 补齐独立 CPU 回放证据

两种 J2 均使用同一 strict 供包端，正式步日志均由 [Phase 5 runtime](../../../tools/pcss_phase5/runtime.py) 写入。对已封存、已另行验真的 CPU 分片，可使用同一个 [strict_receipts check](../replay_s/strict_receipts.py) 入口，按轮次依次提供每个 `--shard` 与文件 SHA256，并传入与上文对应的 `--recovered` 和 `--receipt-sha`。该工具逐字节绑定自身源码，Windows 代码与捕获时的服务器版本须相同，包括换行。它核对九个字段，无法单独区分模型头，也不重新核对 Windows 母包清单。

同种子复核时，要求独立回放状态为 `PASS_FORMAL_STEP_IDENTITIES`、步数 `checked=4200`，并按下表逐项对应。完整九字段中 ROI 目标排在 N 重放之前，顺序与历史三摘要不同。

| 独立回放 | 本工具 `AUDIT.json` 的同种子 `logs` 项 |
|---|---|
| `seed`、`manifest`、`plan` | `seed`、`native_sha256`、`plan_sha256` |
| `done`、`receipt` | `done_sha256`、`receipt_sha256` |
| `rows_sha256` | `rows_sha256`，顺序见顶层 `rows_keys` |

本工具不自动读取独立回放回执，始终保留原静态覆盖范围。完整日志身份结论需单列独立回放证据。

## 读取结果

| 文件 | 使用范围 |
|---|---|
| `AUDIT.json` | 仅有 `BUDGET_MATCH_PARTIAL_STATIC_PROVENANCE` 状态。记录归档、计划、日志与脚本摘要和独立可比范围。三摘要的日志顺序为匹配、N 重放、ROI 目标 |
| `budgets.csv` | 逐种子 ROI、N 图像、活跃步、峰值、风险及曝光缺口 |
| `class_scale.csv` | 类别与源尺度分层，含候选次数、实例、来源组、前景与背景像素、低曝光计数和组集中度 |
| `group_concentration.csv` | 按类和尺度报告跨种子实例及来源组的交集与并集、合计曝光、最大组与前五组占比、去掉最大组后的剩余数及有效组数 |
| `source_changes.csv` | 相对历史日程的 ROI、图像和逐步来源组变动，以及风险项同图邻接次数 |

`historical` 为原闭合日程参照。`strict` 为已与逐步日志预算对齐的完整计划。其来源与尺度来自计划。另列 `strict_matching_subset`、`strict_three_digest_subset`，分别限于静态可独立匹配的步骤，以及三项摘要均可核对的步骤。子集的候选分母仍取完整 200 轮，因此利用率表示子集在全部机会中的占比。不得用各子集之间的尺度差异推断模型表现。

有效组数按各组 ROI 份额平方和的倒数计算。来源组是代理分组，重复曝光、跨种子重现或同图多个实例均不增加独立病例数。三臂选择、性能评价和部署结论应使用各自独立报告。
