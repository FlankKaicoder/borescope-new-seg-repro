# Update3572 首个非有限值取证状态

**未执行 Update3572。** 唯一一次隔离 Update3571 在编译缓存操作处中止，完整更新和状态封存未完成。条件前向、模块 Hook、反向、AdamW、GradScaler、EMA、VAL、TEST 均为 0。 [阶段状态](UPDATE3572_LAYER_FORENSICS.json) · [执行边界与调用栈](ISOLATED_EXECUTION_RECEIPT.json)

| 科研问题 | 可得结论 |
|---|---|
| 第一个产生非有限值的算子 | 未测得 |
| 第一个 Hook 捕获的非有限张量 | 未测得 |
| dtype、shape、NaN、正负 Inf 及有限范围 | 未测得 |
| 对应 Box、Cls、DFL、Seg、TAL 或 Mask 算子 | 无法归因 |
| 是否存在 FP16 数值范围问题 | 没有新的张量证据，无法判断 |
| 原始历史现场 | 只确认 A 路 YOLO 汇总被报告为 `Nonfinite J1 yolo`。历史非有限类型和产生位置未记录 |
| 能否明确确定原始根因 | 不能。此次 ROIAlign 编译缓存权限错误发生在隔离 Update3571，和历史 Update3572 的数值形态是两条独立证据 |
| 最小修复及独立实验 | 当前仅能修正隔离取证的缓存准备或保留方式。再次尝试取证需单独授权。科研参数保持原状，数值修复应在定位后另立验证 |

原 Pilot-AN 仍为 HOLD。失败批次、原始 Checkpoint 和正式账本保持原状。 [原始档案取证](../an_e171_forensics_20261203/REPORT.md)
