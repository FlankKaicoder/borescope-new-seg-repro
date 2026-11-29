# PCSS v0.4 最小 CUDA Smoke

实验编号 `PCSS-V04-MIN-CUDA-SMOKE-20261129`。**首次运行通过。** 两种候选 ROI 尺寸均完成真实 CUDA AMP 检查。本结果仅覆盖下面列出的合成输入和工程断言，留待 ChatGPT 审计后再决定下一阶段。

## 实际运行

- 使用 `borescope7` 上的单张 RTX 3080 Ti，`nvidia-smi` 报告 12,288 MiB。运行环境为 PyTorch `2.8.0+cu128`、torchvision `0.23.0+cu128`、Ultralytics `8.4.117`、CUDA `12.8`。退出后空闲 `11,912 MiB`，GPU 利用率为 0%，未见活跃计算进程。
- 从固定环境安装的 YOLO11n-seg YAML 按 `n` 尺度原生解析，随机初始化。输入为固定种子 `4029` 生成的两组 640×640 合成 A/N 张量，使用六个合成 ROI 和标注测试夹具。没有读取真实图像、预训练权重或 Checkpoint。六类实例权重来自冻结的 22,437 次 TRAIN 配对曝光。
- 执行一次 A 原生完整 train-mode 前向、一次 N 无梯度前缀前向，复用同一 A/N 图对 16 和 28 候选各执行一次 PCSS 反向。每个尺寸另执行一遍 A-only Decoder 前向。冷启动 A 全网络前向经过检测分割头，Smoke 反向仅计算 PCSS 目标。真实训练轮次、优化器更新、VAL、TEST 和历史验证重跑均为 0。
- CUDA AMP 卷积与 Decoder 输出为 FP16，ROI 几何采样、A 统计量、N 的 BN 归一化及 CE/Dice 计算为 FP32。运行回执记录调用顺序及输入指纹，调用记录保存隔离目录中的实际命令和返回码。[调用记录](run_01_invocation.json) · [运行日志](run_01_log.txt) · [结构化回执](smoke_receipt.json)

## 验收内容与证据

| 检查 | 实际证据 |
|---|---|
| 真实 Proto 路径 | A、N 的 Proto.cv2 输出均为 `2×64×160×160`。前向钩子验证共享参数存储。A 依次经过 P3、Proto.cv1、upsample、cv2、cv3、Segment。N 只经过前四项，执行时梯度关闭。 |
| A 更新、N 复用统计且不更新 | A 前向将 90 个 BN 的 `num_batches_tracked` 各加 1，并更新 running mean/variance。N 复用其中路径上 50 组当前 A 的 detached FP32 统计。对 Proto.cv2，独立从 A BN 输入计算 `correction=0` 的方差和均值，统计量与捕获值逐元素一致。将它们代入独立 N 归一化，输出与实际路径完全一致。N 前后全部 270 个 BN buffers 按存储字节逐位一致。 |
| PCSS 与 A-only 控制 | 两个 Decoder 均有 **18,695** 个参数且初始值完全一致。独立检查 Decoder 输入分别等于 `ROIAlign(F_A − F_N.detach())` 和 `ROIAlign(F_A)`。两种尺寸的 logits 分别为 `6×7×16×16` 与 `6×7×28×28`，输出为背景加六类缺陷。 |
| CE、Dice 和类别权重 | `ignore_index=-100`。单独扰动 ignore 位置 logits 后，CE 与 Dice 均逐值不变，相关梯度为 0。Dice 的独立参考只用当前目标类和有效像素。两有效实例的权重和为 2.3624513，代码按计数 2 除、权重只乘一次，与显式参考一致。 |
| 空目标与空配对 | 仅有背景的有效 ROI 仍产生有限 CE `2.1546967`，Dice 为 0。全 ignore、零 ROI 和零有效配对均产生零损失与零梯度。 |
| 梯度到达 A | 两种尺寸的 Proto.cv2 特征、共享 Proto.cv2 参数、Neck、Backbone 与 Decoder 梯度均有限且非零。N 特征没有 autograd 路径，N 输入 grad 为 `None`。 |

## 显存、耗时及梯度

本进程峰值由 PyTorch CUDA allocator 报告，allocated **323,068,416 B（308.10 MiB）**，reserved **400,556,032 B（382.00 MiB）**。总耗时 **6.263 s**，不含 Python 导入。模型解析并复制到 CUDA 约 **87.83 ms**，一次完整 A 前向约 **3,004.17 ms**，一次 N 前缀前向约 **45.46 ms**。计时同步 CUDA 并包含断言相关开销。16 路径先执行，冷启动、缓存与复用 A 图影响数值。不能用该时序比较候选尺寸的性能，也不能以此估算短程实验的整批峰值。

| 候选 ROI | PCSS / A-only 损失 | PCSS ROIAlign + Decoder | PCSS 反向 | A Proto.cv2 特征梯度 L2 | 共享 Proto.cv2 参数梯度 L2 | 共享 Neck 梯度 L2 | 共享 Backbone 梯度 L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 3.006161 / 3.050207 | 17.56 ms | 1,651.06 ms | 0.00349920 | 0.18480825 | 0.23284779 | 2.71987061 |
| 28×28 | 3.013871 / 3.057866 | 6.05 ms | 452.12 ms | 0.00328403 | 0.19145628 | 0.22692767 | 2.92609815 |

上表的 Decoder 宽度、种子、合成 batch、ROI、`aligned=True` 和 `sampling_ratio=2` 及总损失 `CE+Dice` 都是本次工程检查使用的夹具。AMP 检查使用 autocast 和直接反向，未构造 optimizer 或 GradScaler。ROI 尺寸与 Lambda 仍属未冻结的候选设计；模型梯度和合成损失只用于验收接线与数值有限性。

## 本轮文件指纹

| 远端 Smoke 输入 | SHA-256 |
|---|---|
| `tools/pcss_v04/core.py` | `310a1811c85ba55f02098fdb3a6c6f285966792631a926233eb27335e85c1f0e` |
| `tools/pcss_v04/smoke_cuda.py` | `6150f0a9afa566a51f3706b66473310225ec0fb991cad1151f12d3a01370bfe0` |
| `results/pcss_v04/class_weights_20261129/weights.json` | `81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe` |
