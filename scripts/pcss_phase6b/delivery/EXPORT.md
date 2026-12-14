# Phase 6E 固定 MASTER Best 的 CPU ONNX 验真

## 适用范围

先用三臂公平性和主指标的正式审查结果锁定获胜方案、交付种子、任务号和臂，再导出这个候选。脚本只校验一个指定的 Phase 6 正式任务与其角色，不做跨臂选择，也不自动选择分数最高的种子。它不接收外部图片、任意权重、额外推理视图或可调阈值。历史 Phase 5 角色不能填作 Phase 6 正式槽位。

对照目标为同一权重经过相同的 one-to-many 选择和融合后，在 PyTorch CPU 与 ONNX Runtime CPU 上的输出一致性。这里的 FP32 静态图、外部 NMS 和原型掩膜比较用于交付前核验。训练阶段按批验证的 AP、整条图像处理链的性能、INT8、板端延时与内存需要各自的证据。

## 运行

在原 Phase 5 工具链上叠加本轮源码和 B06 使用的隔离 ONNX 工具库。使用真实绝对路径设置 `PYTHONPATH`，脚本会把当前目录切到新输出的私有临时目录。固定 Ultralytics 8.4.117、ONNX 1.18.0、ONNX Runtime 1.22.1。禁用网络、自动安装和可见 CUDA 设备。没有安装或下载分支。

下列变量由已复核的交付决定提供。任务号范围 T01 至 T08，臂为 j0、j1 或 pcss。两个小写 SHA256 分别属于原始 `DONE.json` 文件和其中 `endpoint.best.MASTER.checkpoint.sha256` 指向的完整 `.pt` 文件。不得传入模型状态摘要或语义 JSON 摘要。每次使用新的输出名。

```bash
CUDA_VISIBLE_DEVICES='' python -B -m scripts.pcss_phase6b.delivery.export \
  --task "$TASK" --arm "$ARM" --done-sha "$DONE_SHA" \
  --checkpoint-sha "$MASTER_BEST_FILE_SHA" \
  --out "/root/p6final_20261214/export_${RUN_ID}"
```

- 原位读取 `/root/p6final_20261214/<任务>/formal/<臂>`，核对 CLAIM、POLICY、START、DONE、日志摘要、200 个轮次时钟和 40 × 4 个已提交 VAL 绑定及指标摘要。按 STANDARD Box AP50–95 加 Mask AP50–95 为两个角色分别复算 Best，精确同分取后。只允许导出 MASTER Best。复核其独立回执、原始所有者、完整状态、角色状态、模型策略与类别顺序。其余轮次仅需已提交的元数据。完成验真后复核一次原始绑定与文件。
- 复用 Phase 5 的 `runtime.read_checkpoint`、`export.native_role`、图检查和后处理。J0、J1、PCSS 分别剔除 0、4、8 个辅助状态张量。正常 Nano 采用原双头拓扑核验。若原策略明确为 Dense-only，额外需要对应的本轮 dense、engine、replay_s 和 b06 源码，按其独立策略检查。
- 采用 B06 的先选 one-to-many、再融合、最后 `torch.onnx.export(dynamo=False)` 路线。静态 FP32，opset 17，单图 RGB 输入 `1×3×640×640`。图输出依次为 `1×43×8400` 和 `1×32×160×160`。核查无 one-to-one、语义训练分支、投影或 PCSS 解码层，禁止内联 NMS、ROIAlign、量化与外置权重。
- 复用 `approved_val(profile())` 和 `PilotIO.val_reads()`。仅接受冻结 VAL 副本、已知配置 SHA 和 `val_files.json` 摘要 `50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467`。仅逐项打开当次图像，内存验 SHA 后解码，核对宽高及 154 个唯一身份。禁止标签文件、TEST、原始数据和目录扫描。拒绝别名路径，缺件即停止。
- 每张图采用 Ultralytics 居中等比 LetterBox 至 640 正方形，允许放大，RGB NCHW FP32 除以 255。两端接收同一数组。这里使用部署尺寸与单图预处理，不要求复刻训练验证器的批量几何或重新计算 AP。

## 预设判据

用 Phase 5 固定随机种子 42 的单个 RGB 输入和全部 154 张 VAL 图，逐图比较两个原始张量与同一套外部后处理。以下工程界限固定在源码 `LIMITS` 中，不用于调整训练或 VAL 阈值。

| 项目 | 接受条件 |
| --- | --- |
| 原始输出 | FP32、维度相同、全部有限，逐元素绝对差不超过 0.001 加 0.001 倍 PyTorch 绝对值 |
| NMS | conf 0.25，IoU 0.70，分类型、多标签、最多 300 个候选，逐图数量、类别次序和各类非空计数完全一致 |
| 框和置信度 | 原 NMS 顺序逐项对应，640 输入坐标最大误差 ≤0.1 像素，置信度最大差 ≤0.001 |
| 前景 | 同一 `process_mask`，不放大，160×160 二值掩膜。并集非空的每一对 IoU ≥0.99，VAL 总体至少一对有效前景 |

双方都为空的掩膜单列计数，不贡献 IoU。单方为空会产生零 IoU。类别次序或数量不同即判该图失败，不通过重排预测掩盖差异。此时仍记录两端各类数量，汇总框和掩膜误差仅覆盖能按序对应的图。有效前景计入每实例平均、最差值、微平均、异或像素数和不完全相同的掩膜数。全部达到界限仍可能存在少量像素差异，报告保留原值。

## 交付与失败处理

`REPORT.json` 记录检查点及图身份、依赖版本、判据、随机对照、154 图汇总和 `PARITY.json` 的 SHA256。后者逐图记录匿名身份、输入摘要、张量差异与后处理计数。完整图为 `model.onnx`。不输出源图、标注、预测明细坐标或掩膜。正式交付按原索引流程归档三件并复核摘要，使用脱敏汇总入库。

退出 0 要求 `REPORT.json` 明示 PASS，且图和逐图记录的 SHA256 均已验真。数值或后处理不达标返回 2 并写入 HOLD。权限、身份、依赖、结构或运行时异常直接停止。缺少完整 PASS 回执的图禁止作为已验收交付件。保留失败目录，修复后使用新编号复核同一锁定候选，不凭导出结果更换种子或臂。


## 正式前置校验

在独立版本 export_src02 增加 frozen_val 目录规范路径检查，显式为历史加载器重建的模块设置 segment 任务属性。仅使用历史 R3 依赖，不改写历史环境。脚本 SHA256 为 `6ad0752ce0c5e191408a51ae7ef876ade94f1e1a8a98e5d326d0ba3d0d232c76`，源码包为 `953f21345ce6b99b12df590d6d4545cd25f5536aa92db592ed48f14c98f35a9e`。

以 T02 已知端点回归检查 selected，160 个正式 VAL 回执和 MASTER E175 文件摘要核对通过。服务器依赖探测为 Ultralytics 8.4.117、PyTorch 2.8.0+cu128、ONNX 1.18.0、ORT 1.22.1、NumPy 2.3.2。此次只检查读取和绑定，不运行模型，不决定最终导出对象。实际选择使用八臂证据的 costs.csv 中 done_sha256 和 weights.csv 同臂 MASTER、BEST 的 checkpoint 文件摘要。
