# EXP18 A1-True E200 交接

已验收 200 Epoch、4,200 次有效更新、160 个 VAL pass。AMP Skip 为 0，TEST 为 0。
独立 E0 使用冻结 COCO 初始化，AdamW 与 EMA 的 E0 计数为 0。正式 λ=10.198122024536133。

| E200 评价 | Box mAP50–95 | Mask mAP50–95 | Box Recall | Mask Recall |
|---|---:|---:|---:|---:|
| MASTER_STANDARD | 0.330627 | 0.292766 | 0.515185 | 0.504868 |
| MASTER_FIXED | 0.300323 | 0.264934 | 0.521899 | 0.519033 |
| EMA_STANDARD | 0.329892 | 0.291962 | 0.516662 | 0.509068 |
| EMA_FIXED | 0.299540 | 0.261283 | 0.517040 | 0.510313 |

Best Epoch 为 MASTER E200、EMA E200。E0/E100/E200 和两份 Last 已验签。
90 层 MASTER BN 各累计 4,200 次更新。最终五轮的 Loss 和梯度统计已随证据保存。
20 秒显存采样共 923 条，采样设备显存峰值 9670 MiB。
结果目录 /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42/a1_true。

[验收回执](a1_true_E200.json)

与 J1 的输入身份及学习率对账均为 4,200/4,200。状态头在 3,901 步得到辅助监督。MASTER 固定阈值下 Box TP/FP/FN 为 120/90/176，Mask 为 117/93/179。
