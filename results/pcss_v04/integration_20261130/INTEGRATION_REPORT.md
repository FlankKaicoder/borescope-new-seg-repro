# PCSS v0.4 真实 TRAIN Batch32 集成报告

实验编号 `PCSS-V04-TRAIN-INTEGRATION-20261130`。2026-11-30，北京时间。范围为固定 TRAIN 批次的集成和梯度尺度标定。

## TRAIN 输入与标签

从既有 TRAIN 封存批按三种正配对负载预选步骤 2064、932、355，三批都保有原生 Batch32，历史 J1/R5 张量比对为 `EXACT_J1_R5_PASS`。步骤 2071 是真实 Batch32，其冻结共同曝光选择为空。N 只在历史共同曝光集合内使用真实同源配对，按 A 图去重。A 原生六个训练张量直接使用历史封存字节，N 复用与 A 同一 `ReplayTrace` 的封存增强结果。共同 Valid 是两个原始 Valid 的交集，按同一 trace 传播到增强画布。

| TRAIN 步骤 | A | 去重 N | 配对 ROI | 有效 ROI | 前景存活 |
|---:|---:|---:|---:|---:|---:|
| 2064 | 32 | 9 | 12 | 12 | 12 |
| 932 | 32 | 13 | 15 | 15 | 15 |
| 355 | 32 | 16 | 18 | 18 | 18 |
| 2071 | 32 | 0 | 0 | 0 | 0 |

从增强后的原生 GT BBox 按中心扩展 1.3 倍并裁在 640 画布，坐标以图像像素传入 ROIAlign，`spatial_scale=0.25`、`aligned=True`、`sampling_ratio=2`，输出 16×16。标签取相同输出格的中心，Polygon 由原始坐标经原生 Resize、LetterBox、透视矩阵和 Flip 投影。全部冻结 GT 都参与 Ignore，包括增强筛掉的其他 GT。优先级依次为画布外 / 共同 Valid 无效 → Ignore，剩余格在目标内 → 目标类，在其他 GT 内 → Ignore，其余 → Background。

| Decoder 索引 | 标签 | 三个固定批的配对 ROI |
|---:|---|---:|
| 0 | Background | 7,409 个背景格 |
| 1 | Burn | 0 |
| 2 | Crack | 6 |
| 3 | Dent | 7 |
| 4 | Material missing | 8 |
| 5 | Tears | 5 |
| 6 | Corrosion | 19 |

Tip curl 继续进入 J1 训练和其他 GT 的 Ignore 规则，从 PCSS 目标集合排除。真实批合计 11,520 个格，其中 4,006 前景、7,409 背景、105 Ignore。Ignore 由 48 个画布内无效配准格和 57 个只落在其他 GT 内的格组成。6 个 ROI 发生 640 画布边缘裁剪。真实批没有采到目标与其他 GT 的同格交集。针对性合成核验覆盖六类、有效目标与其他 GT 重叠优先、增强丢弃 GT、无效配准和画布外 Ignore。实际 torchvision ROIAlign 的线性坐标坡度与标签中心的对齐误差为 0 个特征像素。Burn 的证据限于该合成核验。[TRAIN 几何回执](train_geometry.json) · [独立标签核验](geometry_checks.json)

步骤 2071 在历史共同选择中没有配对，在选择前另有 28 个支持完整的同源候选。该批验证现行曝光定义下的空批行为。若 Pilot 改用所有同源候选，配对数量、归约分布和冻结类别权重的适用范围都需要重新审计。

## 原生 J1 与 PCSS 接线

主损失调用原生 YOLO11n-seg 训练损失，以及 Neck16 的原生 J1 区域投影和 SupCon，计算 `L_J = L_YOLO + 8 × L_SupCon`。保持 7 类 YOLO、Batch32、640 输入、原生增广、AdamW 三组及参数归属。挂载 Decoder 前后对比优化器的 J1 参数名、分组顺序及配置完全相同。A/N 共享实际模型参数。A 原生训练前向，N 用当前 A 的 FP32 均值和 biased variance（`correction=0`）执行到 `Proto.cv2`，无梯度且不写入 BN。两臂在同一 A 图分别计算 `ROIAlign(F_A)` 和 `ROIAlign(F_A) − stop_gradient(ROIAlign(F_N))`，ROI 几何相同，差值在 FP32 计算。共享同一个初始化为 seed42 的 18,695 参数 Decoder；有限个 VJP 期间不更新它。

CE 逐实例只在有效格求均值。Dice 只计算当前目标类，Ignore 同时从分子和分母排除。使用此前固定的六个全局权重，`CE + Dice` 每个实例乘一次权重，按有效配对实例数求均值。当前目标无前景但有有效背景时只保留 CE，全 Ignore 实例不进入有效分母。全批无有效实例时两臂不调用 Decoder 或 N。[J1 配置和分组回执](native_contract.json) · [冻结类别权重](../class_weights_20261129/weights.json)

## CUDA、梯度与空配对

在 RTX 3080 Ti 12 GiB、驱动 595.71.05、Torch 2.8.0+cu128、Ultralytics 8.4.117 上通过。三份真实 TRAIN Batch32 分别在 Fresh COCO、EXP15 J1 MASTER E5、E50 上运行，共 9 次 A/N 前向与 27 次组件 VJP。使用 CUDA FP16 autocast 和原生起始 GradScaler scale 1.0。每图原生 TAL 均在 CUDA 内完成。所有 YOLO、SupCon、CE、Dice 和所测梯度有限。A 的 `Proto.cv2` 为 32×64×160×160，N 同空间尺寸、每批为 9、13 或 16 张。每张图的 A 让 90 个 BN 计数各加一次。N 消费 50 份当前 A 的 FP32 biased 统计，N 前后 270 个 BN 缓冲逐位一致，反传也未改写。N 特征无计算图，主动打开输入 `requires_grad` 的探针仍无梯度。

| 未加权辅助梯度 L2，9 个用例范围 | A-only | A/N |
|---|---:|---:|
| A Proto.cv2 激活 | 0.002296–0.003467 | 0.002300–0.003450 |
| Proto.cv2 权重组 | 0.03841–0.11707 | 0.03957–0.11493 |
| Neck 11–16 | 0.01447–0.14907 | 0.01551–0.15081 |
| Neck16 | 0.01435–0.12765 | 0.01538–0.13034 |
| Backbone 0–10 | 0.01796–0.26942 | 0.01763–0.28950 |

独立损失核验命中三个实例，分别含有效前景、仅有效背景、全 Ignore。CE、Dice 与手算一致，所有 Ignore 格的梯度严格为零。真实空配对步骤 2071 的 A-only 和 A/N 辅助损失均为零，Decoder 调用数为 0、N 没有运行、Decoder 四个参数的 `.grad` 均为 `None`。先以真实 PCSS VJP 仅对 Decoder 建立一份非空 AdamW 状态，再以该空配对批对 J1 执行一次原生 AMP、全局裁剪和 AdamW 更新。J1 首层参数与 AdamW 步计数均推进，Decoder 四个参数、步计数、一阶及二阶动量逐位相同，前后 SHA-256 一致。两次优化器调用属于这项隔离验证。标定期间参数更新为零。[CUDA 实测回执](integration.json) · [逐用例梯度与损失](lambda_raw.json)

## 显存和耗时

以下为同步阶段墙钟耗时，包含当阶段的调度开销。GPU 行的 allocated/reserved 为 PyTorch 当前用例峰值。首次前向和首次使用相应形状的 VJP 含确定性 ROIAlign 编译及首次算子开销。表格展示本次固定工作负载，无法估算 Pilot 稳态吞吐。

| 权重 / TRAIN 步骤 | 联合前向 ms | J1 VJP ms | A-only VJP ms | A/N VJP ms | 峰值 allocated MiB | 峰值 reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| Fresh / 2064 | 26,697.53 | 3,083.64 | 475.68 | 59.90 | 5,664.96 | 6,400 |
| Fresh / 932 | 657.03 | 92.35 | 485.46 | 61.17 | 5,749.51 | 6,400 |
| Fresh / 355 | 651.39 | 92.97 | 478.34 | 61.80 | 5,674.85 | 6,410 |
| E5 / 2064 | 157.90 | 90.71 | 60.05 | 59.71 | 5,664.65 | 6,410 |
| E5 / 932 | 160.66 | 94.83 | 62.10 | 61.02 | 5,746.18 | 6,410 |
| E5 / 355 | 158.42 | 99.36 | 61.56 | 58.26 | 5,669.79 | 6,410 |
| E50 / 2064 | 158.32 | 100.53 | 60.40 | 58.53 | 5,667.45 | 6,410 |
| E50 / 932 | 160.76 | 100.25 | 61.54 | 58.52 | 5,748.24 | 6,410 |
| E50 / 355 | 420.23 | 100.12 | 61.86 | 61.84 | 5,674.19 | 6,410 |

空配对 A 前向、J1 反向、优化器分别用时 91.38、2,371.48、33.37 ms，峰值 allocated 4,683.15 MiB。整次通过运行在 Python 导入后用时 59.66 秒。标定阶段最低采样设备空闲 5,117.5 MiB，启动前设备空闲 11,912 MiB。进程退出后设备恢复至空闲 11,912 MiB。[通过日志](gpu_03.log)

启动探针记录了两个已修复的问题。第一轮回执把原生 YOLO 的按名损失字典误当作 Tensor。第二轮中，torchvision 的确定性 CUDA ROIAlign 编译反向启用了保存缓冲捐赠，与同一 A 图的多次 VJP 冲突。正式测量在标定作用域内关闭了这项缓冲捐赠，保留 J1 的确定性和相同 ROIAlign 参数。两次诊断均在优化器验证前退出。[首次日志](gpu_01.log) · [第二次日志](gpu_02.log)

## 共同 Lambda 与边界

以 `q = ||∇ L_PCSS||₂ / ||∇(L_YOLO + 8 L_SupCon)||₂` 标定，使用同一 A 图、同一批的有效 ROI 和同一个 Decoder 初值。梯度为裁剪前、显式还原的 FP32 分量，内积与范数用 FP64 归约。把 EXP18 的 1%–3% 历史 Backbone 中位数区间和 10% Backbone/Neck 逐例上限作为审计参考。E5 A/N 的中位数要求 λ≥89.2672，E50 A-only 的中位数要求 λ≤35.4436，两臂没有同时满足参考区间的共用 λ。

供审计的折中测点 **λ=56.2490** 为上述两条冲突边界的几何平均，使绑定边界的乘数偏离相同。它满足实测 Backbone / Neck 逐例上限，最高 8.28% / 6.08%。E5 两臂 Backbone 中位数为 0.713% / 0.630%，E50 为 4.761% / 4.614%，仍有明确越界。Proto.cv2 单独诊断时最高可达 A-only 90.19% / A/N 90.68% 的对应主梯度。Proto.cv2 不属于历史 Backbone/Neck 参考区间。这些读数是权重缩放复算，正式 λ 保持 `null`。[Lambda 报告](calibration/LAMBDA_REPORT.md) · [逐用例梯度比值](calibration/lambda_gradient_ratios.csv)

本轮通过的是固定 TRAIN Batch32 的集成验证。三个批次、单种子权重状态和观测到的五类配对无法估计完整曝光、分类别效果、多种子稳定性或正式吞吐。训练 Epoch、Pilot-A、Pilot-AN、VAL 和 TEST 均为 0。下阶段为 HOLD，等待 ChatGPT 审计和用户授权。[交接](../../../docs/pcss_v04/PCSS_V04_INTEGRATION_HANDOFF_20261130.md) · [文件 SHA-256](file_manifest.csv)
