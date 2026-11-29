# PCSS v0.4 训练管线集成交接

2026-11-30（北京时间）。独立工作树 `E:/github_repositories/borescope-pcss-v04-preparation`，分支 `codex/pcss-v04-preparation`，本轮起点 `af3f3c5afd0e847a0b4a278c28ea7fa790205bea`。训练入口仍为 HOLD，等待 ChatGPT 审计和用户授权。

真实 Batch32 的集成验证已通过。45/45 个真实配对 ROI 有前景，Fresh/E5/E50 共 9 个用例的 N 前后 270 个 BN 缓冲逐位一致。空配对实际执行一次 J1 更新，Decoder 及其 AdamW 状态逐位相同。峰值 allocated/reserved 为 5,749.51/6,410 MiB。两次启动故障和工程修复均有日志。训练、Pilot、VAL 和 TEST 调用均为 0。

历史梯度参考要求同时 λ≥89.2672 和 λ≤35.4436，公共区间为空。56.2490 是供审计的折中测点，E5/E50 中位数仍越界，Proto.cv2 的局部比值最高为 90.68%。正式训练 λ 保持 `null`。

[集成报告](../../results/pcss_v04/integration_20261130/INTEGRATION_REPORT.md) · [Lambda 标定](../../results/pcss_v04/integration_20261130/calibration/LAMBDA_REPORT.md) · [修改文件与 SHA-256](../../results/pcss_v04/integration_20261130/file_manifest.csv)

SHA-256 清单分别记录工作树字节与 Git blob 字节，便于处理 Windows 换行差异。清单自身由 Git commit 标识。

## 接线

- `adapt_prepared` 接收现有 TRAIN `PreparedBatch`，保留原始 A Batch 和 J1 区域。按冻结 EXP18 共同曝光集合选择同源 N，复用 A 的 ReplayTrace。直接从增强后的原生 GT BBox 外扩 1.3 倍并裁到 640 画布，所有标注 Polygon 经几何回放后取 16×16 ROI 格中心。共同 Valid 或画布无效的格为 Ignore。共同有效区内，当前目标优先于其他 GT，其他 GT 单独覆盖为 Ignore，其余监督为 Background。
- `attach_pcss` 在建立优化器前挂 18,695 参数 Decoder。`forward_train` 支持原生 J1、A-only、A/N 和同图测量两臂四种调用。模型的 YOLO、layer 16 SupCon、原生配置及优化器其余参数沿用 J1。N 复用 A 当前的 FP32 biased BN 统计，无梯度停到 layer 23 的 `proto.cv2`，仅在有可监督配对时执行。
- `integration_cuda` 只有显式指定的固定批次测量和隔离空批 AdamW 验证。它没有 Epoch 循环、Scheduler 推进、EMA 更新、验证器或正式 checkpoint 写入。此入口的 AdamW 状态仅用于当次检查。

## 运行输入与复核

AutoDL `borescope7` 的新目录是 `/root/autodl-tmp/pcss_v04_integration_20261130`。本轮 PCSS 源码在其 `code/tools/pcss_v04` 中，其余依赖读取历史源码 `/root/autodl-tmp/borescope-exp18-formal-41e09fe`（Git `41e09feb84f53938ef4a15503167272c7c44e05f`）。源模型 `weights/yolo11n-seg.pt` 为 TRAIN 冷启动用固定 COCO 字节。E5/E50 读取 EXP15 seed42 J1 MASTER、BN 和 SupCon 投影，用于测量新的 PCSS 梯度。`train_geometry.json` 绑定原生 TRAIN、封存批、A/N 回放、ROI 和目标张量的 SHA。

以下为服务器复核命令。新的输出路径须为空，避免覆盖实测回执。

```bash
root=/root/autodl-tmp/pcss_v04_integration_20261130
historical=/root/autodl-tmp/borescope-exp18-formal-41e09fe
runtime=/root/autodl-tmp/borescope-new-seg-repro
prep=/root/autodl-tmp/exp18_gpu_engineering_v2/prep01
cd "$root/code"
export PYTHONPATH="$root/code:$historical" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export YOLO_CONFIG_DIR="$root/cache/ultralytics" XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp" TORCH_HOME="$root/cache/torch" MPLCONFIGDIR="$root/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor_no_donation" TRITON_CACHE_DIR="$root/cache/triton"
export CUDA_CACHE_PATH="$root/cache/cuda"
CUDA_VISIBLE_DEVICES= "$runtime/.venv/bin/python" -B -m tools.pcss_v04.train_packets \
  --output "$root/train_geometry_review.json"
CUDA_VISIBLE_DEVICES= "$runtime/.venv/bin/python" -B -m tools.pcss_v04.train_geometry_check \
  --train-geometry "$root/train_geometry_review.json" --output "$root/geometry_checks_review.json"
CUDA_VISIBLE_DEVICES=0 "$runtime/.venv/bin/python" -B -u -m tools.pcss_v04.integration_cuda \
  --packet "$prep/step_2064.pt" --packet "$prep/step_0932.pt" --packet "$prep/step_0355.pt" \
  --empty-packet "$prep/step_2071.pt" --coco "$runtime/weights/yolo11n-seg.pt" \
  --weights "$root/weights.json" --output "$root/gpu_review"
```

已记录的梯度可直接在工作树离线复算，不需要调用 CUDA。

```powershell
& 'C:/Users/kkkk/.cache/borescope-exp18-analysis-venv/Scripts/python.exe' -B -m tools.pcss_v04.train_calibration --input results/pcss_v04/integration_20261130/lambda_raw.json --output results/pcss_v04/integration_20261130/calibration_review
```

## 留待审计

- 16×16 与 1.3 倍为本次获准的集成规格。审计现有共同曝光选择是否也作为 Pilot 的 PCSS 人群。若改为所有同源可用配对，样本量、类别曝光、归约分布和空配对频率都会改变。
- 核对 Lambda 候选是否适用新方法。标定使用三个固定 TRAIN 批和两个 J1 历史状态加 Fresh，门槛仅借用 EXP18 的梯度尺度参考。正式 Lambda 仍为 `null`。
- 独立核查存留的 CUDA 与几何证据。是否启动 Pilot-A 或 Pilot-AN 由用户在 ChatGPT 审计后授权。
