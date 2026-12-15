# A02 分域梯度和一次性 AdamW 更新读数

本工具只读取 [A02 已冻结的 TRAIN 诊断](A02_PROTOCOL.md)。两次运行各用全新输出目录。参数分别为 `--kind history` 或 `--kind calibration`、同一模式两份真实 A02 回执，以及 `--out`。示例中两个变量指向完整输入回执路径。

```powershell
python -B -m scripts.pcss_phase7.stages.summary --kind history --inputs $history42 $history142 --out results/pcss_phase7/a02/history01
python -B -m scripts.pcss_phase7.stages.summary --kind calibration --inputs $cal42 $cal142 --out results/pcss_phase7/a02/calibration01
```

先复用 `reduce.reduce` 与 `reduce.read` 核验回执、代码、计划、探针、时钟与两个种子。封存前再验一次，写后逐表回读，仅输出聚合指标和来源摘要。任一真实种子缺失均不发布。`SUMMARY.json` 的 PASS 表示汇总验真成功。D01 是否暂缓以独立的 `gate_status` 和质量准入为准。

## 读表

|表|单位和分母|
|---|---|
|probes.csv|每个实际 TRAIN 探针按骨干、P3、Proto26.cv2 分三行。保留真实学习率、原生时钟、梯度范数、方向、全模型裁剪、带矩更新与投影。|
|domain_summary.csv|同一训练状态、时钟、探针组、参数域的中位数。各指标均有独立有效数。压力批次、常规批次和 Seed142 复核分别汇总。|
|same_batch.csv|同一步、同一 A、同一增强、同一参数域的 B 减 A。对 PCSS 额外要求相同 N、匹配和目标。两侧任一值为空则差值为空。|
|same_batch_summary.csv|逐批配对差的中位数和有效数。按两侧具体来源和时点分层。|
|u2060_classes.csv|仅历史 PCSS 六类齐全的 U2060。每类保留整批有效 ROI 作为分母。分量含原类别权重，梯度比另乘 24。各类范数不能直接相加。|
|calibration.csv|仅 S 标定。两种子、两个时钟和两个直接相连参数域共八格。按原协议合并指定批次，仅使用正且有限的比值。推算新系数下梯度比，不重新计算 AdamW。|

## 公式与边界

- `supcon_ratio` 与 `pcss_ratio` 分别为 $8\lVert g_s\rVert/\lVert g_A\rVert$ 和 $24\lVert g_p\rVert/\lVert g_A\rVert$。范数分母不大于 $10^{-12}$、图断开或方向无定义时，相应单元留空。梯度余弦描述当前批次局部方向，负值本身不足以证明对最终分割质量有害。
- 更新比较在同一冻结状态克隆 AdamW。J1 比较原生更新和附加 SupCon 的联合更新。PCSS 的参考步已经包含 SupCon。J0 的原生步和联合步重合，作为一致性检查。全模型 Clip10 发生在各自更新之前。即使 SupCon 到 Proto26.cv2 直接梯度断开，也可能因全局裁剪改变该域实际更新。
- $D=-\langle g_A,\Delta\theta\rangle$ 是该参数域对原生一阶下降的贡献。`descent_change` 为 $D_1-D_0$。仅在 $D_0>10^{-12}$ 时才算 `descent_loss` 即 $(D_0-D_1)/D_0$。正值表示预计下降贡献减少。负投影、零或极小分母、由正转负分别计数。`loss_ge_quarter` 表示相对损失至少 25% 的格数，分母为 `descent_loss_n`。多域并非独立观测，D01 仍用预注册的双域、三批联合规则。
- P6 减 P5 比较相同 TRAIN 输入下两条已训练轨迹。历史 E175 减 E050、T05 E050 减 E005、T04 新挂解码器 E040 减 E005 均使用固定共有批次。S 末端减起点固定父模型和输入，原生损失时钟及模拟学习率同时变化。只可将原始梯度变化与相应损失权重联系起来，实际更新还受学习率、AdamW 历史矩和裁剪影响。
- 全部观测均为冻结模型的 TRAIN 局部探针，未改变真实训练状态，不能换算 AP、替代完整下游验证或识别单一因果机制。
