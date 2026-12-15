# PCSS-P6-E01 · 候选导出与独立恢复

2026-12-15 14:22:29 至 14:23:10 CST。使用[已冻结候选](E00_SELECTION.md)和[预定验收标准](../../scripts/pcss_phase6b/delivery/EXPORT.md)，T02 Seed42 J0 MASTER E175，原生 one-to-many。先校验 160 份正式回执、联合选模与状态摘要。移除训练依赖后，融合模型与导出静态图进行 CPU FP32 对照。随机输入与冻结 VAL 154 张均通过，未读取标签和 TEST。Windows 端按匿名逐图记录重新计算汇总。

| 交付检查 | 结果 |
|---|---|
| 输入 | 居中等比填充，640×640，RGB，NCHW，FP32 除以 255，Batch 1 |
| 输出 | opset 17，1×43×8400 与 1×32×160×160，输出张量约 4.50 MiB |
| 原始两张量 | 最大绝对误差 0.000824 和 0.0000101 以内，超过约定误差的有限值 0 个 |
| 共享后处理 | conf 0.25，多标签，分类 NMS，IoU 0.70，最多 300，按原始次序逐项比较 |
| 类别与框 | 顺序和数量全部一致，最大坐标差 0.0001221 px 以内，最大置信度差 0.00000203 以内 |
| 掩膜 | 160×160 下 271 对有效前景，逐对最小 IoU 1，异或像素 0，两端同时为空 0 对 |
| 文件 | model.onnx，11,030,287 B，SHA256 `bebedc41c2cea9d28404010c4434cf1d420bde271405c9a33004e3838b26ae0c` |

[数值与图结构](../../results/pcss_phase6b/e00/export01.json)中的 REPORT 摘要为 `76a079561de03712223e9e07565bfdde816cb74e2eacbc055cdd13c7a461c8b3`。Windows 私有位置为本轮目录 `e00/export_final01`。e00-export-01 包含图、逐图回执和汇总三件，已逐成员核对并抽恢复图，压缩包 SHA256 为 `c728f9e84341952a0f3dabb9be8b9e344a26b757757fe9c04da7b069408f994c`。未向公共仓库提交模型或图像。

该结果检验同一静态输入和共同 PyTorch 后处理下的数值可移植性。271 是独立交付流程的预测对数，预处理固定单图方形，不能据此复算正式 VAL 匹配或声称 ONNX AP 不变。图中不含 NMS 和完整掩膜后处理。板端仍需验证 Resize、ConvTranspose、Softmax、MatMul 的支持、输出带宽、量化误差及端到端指标。没有运行 RKNN、TensorRT 或实机。

## Windows 恢复

[恢复程序](../../scripts/pcss_phase6b/delivery/restore.py)从 c02-formal-01 与 d06-formal-01 的已验真成员各恢复 J0 的 MASTER Best 和 Last，保存于本轮私有 `selected_01`。按压缩帧、成员头、长度、文件 SHA256、PT 内部目录及 CRC 逐件复核，全程不执行反序列化代码。共四件，见[恢复回执](../../results/pcss_phase6b/e00/restored01.json)。文件为项目完整状态，含 EMA 和训练恢复数据，提取 MASTER 请用本项目加载器。两份原归档与服务器留存端点保持原样。

```powershell
python -B -m scripts.pcss_phase6b.delivery.restore --index-root $archiveRoot --target "$round/selected_02"
```

复核时使用全新输出目录。Git 对本轮代码、决策与结果固定原始换行字节，避免不同平台更改取证摘要。远端源码传输沿用 LF 规范化，因此部署程序以已记录的源码包摘要及远端文件摘要验真。
