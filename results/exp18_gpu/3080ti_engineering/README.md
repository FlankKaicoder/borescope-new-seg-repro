# EXP18 3080 Ti 工程审查证据

本轮代码交付供独立审查。G0-R 仍 HOLD。真实 GPU、模型、TRAIN 回放、权重张量加载、VAL、TEST 与正式训练均未执行。

| 文件 | 说明 |
|---|---|
| [G0-R 回执](G0_R_REVIEW_RECEIPT.json) | R5 实测训练水位、保留的旧 G0 与当前待办 |
| [七批元数据](seven_case_metadata_receipt.json) | 服务器封存 JSON/GZIP 与本地封存索引 7/7 相符。三份历史批次原路径状态 |
| [CPU Gate 测试](CPU_GATE_TESTS_FINAL.txt) | 预算、批准、真实路径拦截及显存判据 |
| [CPU 回归](CPU_REGRESSION.txt) | 原模型数学、AMP/存储权限、V2 轮换及恢复 |
| [工程交接](../../../docs/exp18/EXP18_3080TI_ENGINEERING_HANDOFF.md) | 尚待核验的原生阶段和执行边界 |

真实内存、输入恢复、Linux 文件探针、共同 λ 和正式容量在下一阶段核验。
