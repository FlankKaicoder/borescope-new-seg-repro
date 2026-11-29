# EXP18 A1-Shuffled E200 交接

已验收 200 Epoch、4,200 次有效更新、160 个 VAL pass。AMP Skip 为 0，TEST 为 0。
独立 E0 使用冻结 COCO 初始化，AdamW 与 EMA 的 E0 计数为 0。正式 λ=10.198122024536133。

| E200 评价 | Box mAP50–95 | Mask mAP50–95 | Box Recall | Mask Recall |
|---|---:|---:|---:|---:|
| MASTER_STANDARD | 0.345507 | 0.292182 | 0.548691 | 0.509092 |
| MASTER_FIXED | 0.307611 | 0.264161 | 0.549457 | 0.510543 |
| EMA_STANDARD | 0.342075 | 0.290648 | 0.546776 | 0.501175 |
| EMA_FIXED | 0.309782 | 0.265301 | 0.555409 | 0.516495 |

Best Epoch 为 MASTER E200、EMA E200。E0/E100/E200 和两份 Last 已验签。
90 层 MASTER BN 各累计 4,200 次更新。最终五轮的 Loss 和梯度统计已随证据保存。
20 秒显存采样共 920 条，采样设备显存峰值 9674 MiB。
结果目录 /root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42/a1_shuffled。

[验收回执](a1_shuffled_E200.json)

与 A1-True、J1 的输入身份及学习率对账均为 4,200/4,200。状态头在 3,901 步得到辅助监督。MASTER 固定阈值下 Box TP/FP/FN 为 120/65/176，Mask 为 111/74/185。
