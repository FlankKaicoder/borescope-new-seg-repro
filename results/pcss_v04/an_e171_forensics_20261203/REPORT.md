# Pilot-AN E171 数值取证

**已确认的首个非有限读数是 Update3572 的 A 路原生 YOLO 汇总标量 `forward["yolo"]`。首次产生 NaN、+Inf 或 −Inf 的网络层或损失算子无法定位。** 原日志只保存了有限性检查的异常。封存的最后完整状态是 E170 / Update3570，Update3571 更新后的张量快照未进入原运行的检查点清单。本轮远端 SSH 在密钥交换前关闭，未取得 E170 和 E171 批次二进制。因此，本轮完成了档案取证，隔离恢复、前向重放和 Hook 测量均未执行。 [机器证据](FORENSIC_EVIDENCE.json) · [访问记录](ACCESS_RECEIPT.json)

## 异常调用链

| 执行顺序 | 已核对的源码与现场记录 |
|---|---|
| 1. 读 E171 批次索引 1 | 恢复 worker 调用 `_adapt`，进入 `train_step`。原生张量、匹配、ROI 标签、N 回放、ReplayTrace 和类别曝光先与已验收的 Pilot-A 同步比对。日志到达后面的损失检查，表明这些前置身份检查已通过。 |
| 2. A 路原生前向 | 在 CUDA autocast FP16 下，`forward_train` 调用 `model(batch)` 得到 YOLO 损失及分项，再对原生损失求和。A 的 Backbone、Neck、Detect/Segment、Proto 及原生损失均在该调用的路径上。 |
| 3. 组合分支 | 该 YOLO 标量已形成，随后运行 N 到 Proto.cv2、PCSS 解码和 CE/Dice，并构造总损失。当前步 N/PCSS 输出没有进入已形成的 YOLO 标量。 |
| 4. 首次报告非有限 | `pilot_run.py:301` 调用 `finite_loss(forward)`。该函数按 YOLO、SupCon、主损失、原生分项、PCSS 分项检查。第一项抛出 `ValueError: Nonfinite J1 yolo`。原日志没有记录标量的 dtype、非有限类型或值，后续项未接受该检查。 |
| 5. 终止 | 异常返回 `continuation_e55_recover.py:176`，由第 225 行的入口记录 HOLD。抛出点位于 `pilot_run.py:306` 的反传及后续 GradScaler、AdamW、EMA 更新之前。 |

完整异常堆栈按原文保存在证据的 `failure_detection.raw_traceback`。该次 N 的 BN 缓冲位级一致性保护已通过返回路径。它只证明 N 前后缓冲字节相同，A 的 BN 激活、N 特征和缓冲数值范围仍缺少观测。A 的训练前向可修改失败进程的临时 BN 状态。 [原始 HOLD](../continuation_h200_seed42_20261130/evidence/RECOVERY_HOLD.json) · [续训调用](../../../tools/pcss_v04/continuation_e55_recover.py#L169) · [A/N 前向顺序](../../../tools/pcss_v04/train_model.py#L163) · [位级比较实现](../../../tools/pcss_v04/core.py#L37) · [有限性检查](../../../tools/pcss_v04/integration_cuda.py#L221)

## Update3571 状态一致性

E170/3570 的完整检查点 SHA256 为 `b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7`。原终态核验已读取该二进制并对照 MASTER、EMA 指纹。本轮交叉核对了它的检查点回执、原训练轮账本、HOLD 回执及终态 SHA256 清单。清单中 AN 最后的检查点为 E170。训练代码在每个 21 批的轮末保存完整状态，Update3571 之后只有单步日志。

| 状态域 | E170 封存边界 | Update3571 现有证据 |
|---|---|---|
| MASTER 与 EMA | 完整检查点包含两角色张量 SHA | 已提交单步通过两角色参数有限性检查。没有该步张量与状态 SHA，无法逐位核对。 |
| AdamW | 完整检查点记录组参数及动量 | 执行日志出现在 Scaler 调用 AdamW、且一次优化器步 Hook 验证成功之后。动量、参数、逐参数时钟没有另存。 |
| GradScaler | scale 2.0，growth tracker 1570，interval 2000 | 账本 AMP Skip 为 0。按固定 scaler 规则推导 scale 2.0、tracker 1571。该推导缺少更新后的序列化对照。 |
| EMA 计数 | EMA 3570，Decoder 3319 | 账本为 EMA 3571，Decoder 3320。 |
| BN | MASTER/EMA 完整缓冲由 E170 检查点持有 | Update3571 的 N 前向保护记录为 true。没有 A 更新后的 running mean/variance、计数逐层快照或数值范围。 |
| 输入、回放、位置 | E170 完成后切换至冻结 E171 轮 | 已核对 Update3571 在 2521 行 AN 续训步账本的最后位置，Batch Index 0，三组 LR 均为 0.001585。它与两臂对照及封存 E171 资料一致。 |

Update3571 的原记录为 YOLO **234.710419**、SupCon **3.074705**、PCSS CE **0.266607**、Dice **0.183859**、PCSS 损失 **0.450467**、总损失 **270.119232**。裁剪前联合梯度范数 **191.844437**，裁剪后 **10.000000**。AN 续训的 2521 个已提交更新中有 126 个裁剪前范数更高。最近 22 个成功步的 YOLO 损失范围为 **171.78–237.63**，中位数 **217.40**。这些数值描述已记录的前序状态，无法反推出 AdamW 实际张量更新。 [E170 回执](../continuation_h200_seed42_20261130/evidence/pilot_an/checkpoints/E170.receipt.json) · [3571 原始记录摘录及来源 SHA](FORENSIC_EVIDENCE.json) · [轮末保存逻辑](../../../tools/pcss_v04/continuation_e55_recover.py#L169)

## 失败输入与对照

Update3572 为 E171 第二批，Batch32、640×640、CUDA FP16 autocast，三组 LR 为 0.001585。封存回放证据记录 55 个原始目标、53 个增强后目标，5 个同源配对 ROI，其中 Dent 2、Material missing 3，并预备 5 张 N。A 的原生输入形状和 `uint8` 要求在失效前已通过，归一化给出 `[0, 1]` 的理论范围。本轮没有原始张量可重新测量输入极值、增强后目标的范围、BN 激活或参数。六张量身份及有序数据来源的 SHA 已在三路记录中对照。封存 E171 批次二进制的 SHA 来自原 manifest，本轮读取的是 manifest。 [批次回放和对照记录](FORENSIC_EVIDENCE.json) · [输入校验源码](../../../tools/pcss_v04/pilot_run.py#L263)

| Update3572 的原记录 | J1-H200 | Pilot-A | Pilot-AN |
|---|---:|---:|---|
| 原生 YOLO 损失 | 176.377808 | 179.017899 | 非有限，类型未留存 |
| SupCon | 1.645095 | 1.692825 | 无标量记录 |
| 辅助损失 | 不适用 | 0.205327 | 无标量记录 |
| 总损失 | 189.538559 | 197.488342 | 无标量记录 |
| 优化器更新 | 已执行 | 已执行 | 有限性检查触发停止 |

三路共享的原生输入、几何回放、配对参考和 LR 一致。A 与 AN 的配对/ROI 前置检查也通过。J1 和 A 在各自模型状态下完成同批，削弱了“该批原生数据在任意状态下都会失败”的解释。对照仍无法区分 AN 权重及 BN 轨迹、批次与状态的交互、具体原生计算路径和 FP16 数值行为。 [J1 归档来源](../continuation_h200_seed42_20261130/evidence/j1_provenance.json) · [结构化对照值](FORENSIC_EVIDENCE.json)

## 根因证据等级

| 等级 | 结论 |
|---|---|
| 直接记录 | 原生 YOLO 的 A 路汇总标量非有限，发生在反传和 GradScaler 参与前。Update3572 无 AdamW 或 EMA 更新。 |
| 源码与对照支持 | 同步 A/N 路径中，当前步 N/PCSS 输出晚于 A 路 YOLO 标量。历史 PCSS 更新可改变 A 当前状态。相同批在 J1/A 有有限损失，支持优先检查 AN 状态与批次的交互。 |
| 待证假设 | A 路 FP16 激活、Proto/Mask 或检测张量、TAL/box 解码、YOLO 分项或归约可能是首次异常处。现有资料无法给这些候选排序，也无法区分 NaN、+Inf 和 −Inf。 |

## 最小修复建议与实验边界

1. **先补取证能力。** 保留现有 HOLD，下一次独立诊断在隔离目录保存故障前完整状态与批次包，记录观测序号、层名、A/N 路由、dtype、shape、有限最小/最大值及 NaN、正负 Inf 数量。持久状态仅来自获授权的诊断运行。
2. **严格复现需要合格的起始状态。** 若获得可验真的 Update3571 更新后快照，可以在原 AMP 配置下只重放 Update3572 前向。若该快照确实缺失，从 E170 重建它需要另行授权的独立诊断，在隔离副本只重放 Update3571 的一次原有完整更新，核对可与历史比较的标量和指纹，再做 Update3572 的一次前向。新生成的快照可以验证重放过程，原运行没有同位置张量 SHA 可用于独立比对。
3. **按最早异常边界继续定位。** 保留 A 的原生 TRAIN 前向与 BN 行为，观察 BN 输入/输出和实际 batch statistics，按执行顺序检查 Backbone、Neck、Proto、Segment 的 `boxes`、`scores`、`mask_coefficient`、`proto`。在 criterion 内分别观测 box/seg/cls/DFL/semantic 分项、TAL 的分配结果、mask 的矩阵乘和面积归一化、损失归约前后。普通模块 Hook 只能定位最早观测到的边界。若输入有限且输出异常，再下钻到该边界的函数式算子。 [固定版本损失](https://github.com/ultralytics/ultralytics/blob/v8.4.117/ultralytics/utils/loss.py) · [固定版本检测和分割头](https://github.com/ultralytics/ultralytics/blob/v8.4.117/ultralytics/nn/modules/head.py) · [固定版本 TAL](https://github.com/ultralytics/ultralytics/blob/v8.4.117/ultralytics/utils/tal.py)

目前能建议的修复限于故障前封存和分项诊断。若后续确实定位到单个 FP16 算子的非有限生成条件，再审查该算子的最小数值修复，独立验证并保留原试验。当前 HOLD 保留，等待审计。 [交接](../../../docs/pcss_v04/PCSS_V04_AN_E171_FORENSICS_HANDOFF_20261203.md)
