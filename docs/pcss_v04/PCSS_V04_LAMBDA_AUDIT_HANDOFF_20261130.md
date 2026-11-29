# PCSS v0.4 Lambda 专项审计交接

2026-11-30，北京时间。工作树 `E:/github_repositories/borescope-pcss-v04-preparation`，分支 `codex/pcss-v04-preparation`，本轮基线 `1db59d8b0390176100a99b7d55d26b0cf9bf6458`。Pilot-A 与 Pilot-AN 等待 ChatGPT 审计和用户决策。

现行混合目标优先审计 **λ=24**。按本轮建议的 Backbone/Neck 10%、Proto.cv2 50% 扰动幅度，当前实测共同上界为 31.0139。若同样约束两个 Burn ROI 独立归一化后的局部梯度，上界收紧至 19.9968，**λ=16** 为更保守的共同候选。λ=56.249 的完整批 Proto.cv2 参数比值与转角达 90.68% 和 46.00°。三个权重状态、四批、42 个 VJP 的训练 Epoch、优化器更新、VAL 和 TEST 均为 0。正式 λ 保持 `null`。

[主报告](../../results/pcss_v04/lambda_audit_20261130/LAMBDA_AUDIT.md) · [候选与方向分析](../../results/pcss_v04/lambda_audit_20261130/analysis/LAMBDA_AUDIT.md) · [文件 SHA-256](../../results/pcss_v04/lambda_audit_20261130/file_manifest.csv)

## 输入与梯度口径

- 从 11 个既有封存 TRAIN 批次按原始步序升序选取第一个同时满足原生 Batch32、历史 J1/R5 精确身份、冻结共同匹配中至少一例 Burn 的批次。选中 2060，保留 12 个配对，六类各两例。两个 Burn ROI 在既有 16×16 网格有 62、65 个前景格。复用原先的 2064、932、355，与新增 2060 在 Fresh COCO、J1 MASTER E5、E50 交叉。
- 每个用例从同一 A 图分别求 `J = YOLO + 8 × SupCon`、A-only、A/N 的 VJP。两臂使用相同 Decoder 初值与 ROI，A/N 的 N 特征继续应用现有停止梯度。E5/E50 只读取既有 MASTER、BN 与投影；CUDA FP16 路径和 `scale=1` 沿用集成。计算组内 L2、主辅余弦以及两辅助梯度的直接余弦。Proto.cv2 参数域和 A 激活域分开计量。
- Burn 两个实例在同图分离，保留冻结权重，按两个实例平均。用于诊断原混合辅助梯度贡献时乘以 `2/12`， J1 始终覆盖完整 32 张 A。其他类别的监督只参与本轮混合辅助项。
- 联合梯度对任意 λ 的比例和方向由实测内积离线重构，无需应用参数更新。测量范围是固定 TRAIN 计算图，证据不覆盖收敛、VAL/TEST 指标或 Pilot 效果。

## 复核入口

服务器为 `borescope7`。新产物位于 `/root/autodl-tmp/pcss_v04_lambda_audit_20261130`，既有 PCSS 集成模块从其独立只读目录引用，历史组件从 Git `41e09feb84f53938ef4a15503167272c7c44e05f` 的工作树引用。

```bash
audit=/root/autodl-tmp/pcss_v04_lambda_audit_20261130
integration=/root/autodl-tmp/pcss_v04_integration_20261130
historical=/root/autodl-tmp/borescope-exp18-formal-41e09fe
runtime=/root/autodl-tmp/borescope-new-seg-repro
cd "$audit/code"
export PYTHONPATH="$audit/code:$integration/code:$historical" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export YOLO_CONFIG_DIR="$audit/cache/ultralytics" XDG_CACHE_HOME="$audit/cache" TMPDIR="$audit/tmp"
export TORCH_HOME="$audit/cache/torch" MPLCONFIGDIR="$audit/cache/matplotlib" CUDA_CACHE_PATH="$audit/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$audit/cache/inductor" TRITON_CACHE_DIR="$audit/cache/triton"
CUDA_VISIBLE_DEVICES=0 "$runtime/.venv/bin/python" -B -u -m tools.pcss_v04.lambda_audit_cuda \
  --coco "$runtime/weights/yolo11n-seg.pt" --weights "$integration/weights.json" --output "$audit/gpu_review"
CUDA_VISIBLE_DEVICES= "$runtime/.venv/bin/python" -B -m tools.pcss_v04.lambda_activation_support \
  --raw "$audit/gpu_01/lambda_audit_raw.json" --output "$audit/activation_support_review.json"
```

可直接用 Git 内的原始数值离线重算候选。输出使用独立目录。

```powershell
& 'C:/Users/kkkk/.cache/borescope-exp18-analysis-venv/Scripts/python.exe' -B -m tools.pcss_v04.lambda_audit_analysis --input results/pcss_v04/lambda_audit_20261130/lambda_audit_raw.json --output results/pcss_v04/lambda_audit_20261130/analysis_review
```

原始稠密逐张量 VJP 位于服务器 `$audit/gpu_01/gradients/`。文件名、字节数和 SHA-256 列在各用例回执。Git 保存所有域的原始范数与余弦和全部逐张量 FP64 内积，可复核组合比例与方向。SHA-256 清单分别记录工作树和 Git blob 字节，清单自身由 Git 提交标识。
