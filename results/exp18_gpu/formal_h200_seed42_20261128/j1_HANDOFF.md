# EXP18 J1 E200 交接

已验收 200 Epoch、4,200 次有效更新、160 个 VAL pass。AMP Skip 为 0，TEST 为 0。
独立 E0 使用冻结 COCO 初始化，AdamW 与 EMA 的 E0 计数为 0。正式 λ=None。

| E200 评价 | Box mAP50–95 | Mask mAP50–95 | Box Recall | Mask Recall |
|---|---:|---:|---:|---:|
| MASTER_STANDARD | 0.350897 | 0.289424 | 0.543539 | 0.505665 |
| MASTER_FIXED | 0.322449 | 0.269373 | 0.553119 | 0.514723 |
| EMA_STANDARD | 0.350045 | 0.289800 | 0.548851 | 0.505529 |
| EMA_FIXED | 0.320925 | 0.269744 | 0.553910 | 0.508112 |

Best Epoch 为 MASTER E195、EMA E195。E0/E100/E200 和两份 Last 已验签。
90 层 MASTER BN 各累计 4,200 次更新。最终五轮的 Loss 和梯度统计已随证据保存。
20 秒显存采样共 665 条，采样设备显存峰值 7114 MiB。
结果目录 /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42/j1。

[验收回执](j1_E200.json)

固定 0.25 阈值下，MASTER 的 Box TP/FP/FN 为 130/102/166，Mask 为 122/110/174。J1 的 40 份五轮诊断、完整 Journal 和全部 160 份 VAL 汇总继续保存在服务器运行目录。第 211–240 步的恢复重放已单独封存，正式有效更新按 4,200 个逻辑步计。显存采样约从 E20 开始，665 条记录中设备使用最高 7,114 MiB，最低空闲 4,800 MiB。
