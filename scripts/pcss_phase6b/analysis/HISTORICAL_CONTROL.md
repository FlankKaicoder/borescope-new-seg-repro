# A0 / COCO 的 Seed42 历史 J0 复用审查

## 结论

**有条件支持复用，范围为同一研究协议下的训练与 VAL 指标比较。** 按[执行约束](../../../docs/pcss_phase6b/EXECUTION.md)，若正式取舍后冻结为 V1 全量、YOLO26n-seg 原生双头、A0、COCO、原 H200 优化与评价协议，可保留 Phase 5 run-03 的 Seed42 J0，另完成该种子的 J1、J2 及 Seed142 三个新臂。对两种子分别作 J1 减 J0、J2 减 J1、J2 减 J0，再报告增量和波动。若 T01、T02 已占两次，下游总计七次新启动即可覆盖这一路线，余量无需填满。

这项判断不代替 T02 的实际取舍，也没有把 R3 登记成新的 T 编号。若选择 B05、S、Core、Small、P2、改变原生头或优化器，历史 J0 失去同配置资格。T02 若胜出且身份一致，应使用实际 B05 正式 J0。全新三臂统一走 [fairness](FAIRNESS.md)。

## 能复用的证据

1. [A0 逐步复核](../../../docs/pcss_phase6b/REPLAY_A0_H200.md)已将历史 J0 逐步对齐新 A0 Seed42 原生清单。4,200 个位置的六张量与增强轨迹摘要完全一致。训练人口为 668 张、1,266 个标注实例。每轮 21 批、末批 28 张。初始权重、原生 AdamW 分组、时钟、精度保护与无辅助路径均有记录。J0 不使用 SupCon、N 或 PCSS，B04 的重排只定义新 J2 接受的监督。
2. R3 有独立正式准入与 Smoke 成功记录。[历史前缀复核](../../../results/pcss_phase6b/b02/replay_s/historical_prefix.json)确认 J0 前 105 步可比字段及 E005 的 MASTER、EMA 状态与独立正式初始化一致。历史正式臂完成 4,200 次更新，AMP 跳步为零。不同入口和供数进程的耗时、队列、运行目录及训练框架外层脚本不能视作完全相同。
3. R3 的 41 份检查点回执和 160 项 one-to-many VAL 回执覆盖 E005 到 E200 的 40 个评价时点、MASTER 与 EMA、Standard 与 Fixed。各角色按联合 Fitness 独立选 Best，均为 E200，与各自 Last 重合。新引擎曾恢复 E200，四项评价的完整指标摘要逐项重现。其余轮次依赖验真后的历史回执。参见[历史复算表](../../../results/pcss_phase6b/b02/replay_a0/r3_j0_spans.csv)。
4. [原生严格计划](../../../docs/pcss_phase6b/B04_A0_NATIVE.md)对 A0 两种子均有独立绑定。当前工具限于这两份已核验的严格计划和当时的 B03 审核快照。训练准入仍须核对实际人工回执。出现新增禁用项或计划调整时，先按 B04 重新审计，不能回退旧计划以通过工具。

## 缺口与报告边界

| 证据 | 允许的用途 | 限制 |
|---|---|---|
| 历史 160 项 VAL 回执 | 分角色与模式比较 Best、Last、Tail6、达峰位置及对应协议下的汇总结果 | 不能从汇总值还原逐图命中、掩膜或置信度序列 |
| [B01](../../../docs/pcss_phase6b/B01_FROZEN_VAL.md) 已有 J0 MASTER Best 的逐图预测 | 经 `analysis.compare` 验真后比较共同的 MASTER Best 固定点、可达等 TP、相同 FP 预算与分组差异 | 原参考只提供 `MASTER_BEST`。此次 E200 同时为 Last，只计一次。新臂的 Last 如需单列，须同角色同轮次重新绑定，当前入口不会自动补齐 |
| B06 E200 新引擎复评凭据 | 核对 MASTER 和 EMA 的角色状态、Standard 与 Fixed 的评价摘要，确认两份 Standard 逐图归档曾完成深验 | 当前历史参考未接入 EMA 逐图数据。若要报告 EMA 等召回误报等，需要独立复核对应预测并接入分析工具。禁止沿用 MASTER 结果 |
| 恢复与资源 | 保留 R3 既有 Smoke、E005 状态、E200 恢复证据，按代际分别披露耗时、显存和供数差异 | R3 缺少新供包器的 U106 同步恢复回执，也没有新格式全 40 时点双角色预测归档。若要求六臂均有完全相同的恢复与归档证据，应另训 A0 COCO J0 |

以上只支持同一 VAL 上的描述性比较。Seed42 的基线曾用于方法选择，应单列 Seed142 的方向与幅度。若历史 J0 与新两臂的协议或核心输入不能核齐，应停止复用。T01、T02 已经启动且无其他新启动时，改做六个全新核心臂仍在八次规划内。不得用历史 J1、J2 的旧匹配或其他配方填补缺口。

## 可选验真入口

[historical_control.py](historical_control.py) 在 Windows 读取已有 R3 证据和实际新臂的 `analysis.prepare` 恢复目录。每个新臂传入独立登记的 VERIFIED.json 文件 SHA256。原生与严格计划路径由 `$exp18` 下的固定归档身份确定。输出使用归档根之外尚不存在的目录。

```powershell
python -B -m scripts.pcss_phase6b.analysis.historical_control `
  --exp18 $exp18 --arms $j1_42 $pcss_42 --receipt-sha $pin_j1_42 $pin_pcss_42 `
  --out $out42
```

Seed142 齐备后，复核全部五份新臂和历史 J0。

```powershell
python -B -m scripts.pcss_phase6b.analysis.historical_control `
  --exp18 $exp18 --arms $j1_42 $pcss_42 --receipt-sha $pin_j1_42 $pin_pcss_42 `
  --seed142 $j0_142 $j1_142 $pcss_142 --seed142-sha $pin_j0_142 $pin_j1_142 $pin_pcss_142 `
  --out $outBoth
```

- 历史来源复用 `verify_a0.control`。一次流式读回限定的 405 份成员，无模型反序列化或落盘。另查 Smoke、回放与退出回执，结果与已发布的 [A0 验真凭据](../../../results/pcss_phase6b/b02/replay_a0/PASS.json)比对。
- 两个新臂分别执行 `fairness.collect`。逐项核对恢复凭据、POLICY、START、DONE、源码与环境、逐步时钟及原生输入、160 项 VAL 与预测绑定。用历史 J0 的共享原生状态及 B06 的 COCO 张量探针核对初始化，原生增强身份另由 A0 清单确认。J1 与 J2 的投影和 SupCon 权重一致。逐步对照 J2 的严格选择、ROI、N 槽、类预算与目标摘要。
- Seed42 的 3,874 批可从现有账本独立检查整批 ROI 目标摘要。另 326 个重排多 ROI 批次只能核查逐目标计划及预算，实际像素一致性仍依赖训练侧的重放检查。新臂逐图 AP 深验和等预算比较按[离线归约](README.md)单独完成。保留历史参考原有标签。
- 双种子入口还调用 `fairness.trio` 检验 Seed142 全新三臂，核对共同训练、评价和严格选择规则、逐臂优化器及任务独立性。跨种子输入和原生初值各自绑定，不复用 Seed42 结果。
- 成功才写 `HISTORICAL_CONTROL.json`，状态为 `PASS_A0_HISTORICAL_CONTROL`。历史 J0 单列为 `PHASE5_RUN03_FORMAL`，新臂使用实际任务编号。单种子复核时 `seed142` 为空。该状态仅说明已提供证据通过本项核验，并非新六臂验收、训练许可或性能判决。

开发自检使用已发布的历史验真结果、R3 运行控制元数据、真实 A0 原生及计划清单和内存合成的新臂字段。混用种子、错误配方、迁移初始化、输入或预算差异等 21 个反例均被拒绝。没有生成正式候选结果。
