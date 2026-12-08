# Phase 3 科研审计交接

Phase 2 审计基线为 `d39f6e12d4f3f262efba9440134d6415adbe9d28`。J0 训练来自独立部署提交 `044420a9dd105979f1fd98976e68c97af0cbc5cc`。对照报告源码提交为 `9df5af4225553992071a1e8d5f7e0c5d452e677b`。

J0 正式阶段为 COMPLETE，保留 41 份完整检查点。已提交 4,200 次有效更新、160 份正式 VAL。J0 从 Fresh COCO 运行原生 YOLO11n-seg，TRAIN 回放、原生 AdamW 组、Proto.cv2 局部 FP32 和评价身份已按 C2 核验。

C5 HOLD。所有候选准备及其精确覆盖、Valid 和几何差异仍可复核。当前没有 C5 模型更新、验证指标或 C2 对 Shuffled 的训练效果估计。

完整 Windows 归档位于 `E:\autodlwenjian\exp18\pcss-phase3-pair-ablation-20261208`。J0 Smoke 与正式臂、C5 只读数据审计和结果包逐成员验真，并登记总索引。服务器保留本次实验及历史资产。TEST 访问数为 0。当前等待独立科研审计。

[冻结协议](PHASE3_PROTOCOL.md) · [结果](PHASE3_RESULTS.md) · [C5 审计](PHASE3_SHUFFLED_AUDIT.md) · [交付 SHA256](../../results/pcss_phase3/seed42_h200_20261208/SHA256SUMS)
