# P8-00P · PCSS 历史对照复用审计

本轮仅审计。P01、P02 没有前向、重放、Smoke 或正式更新。Q 组同样关闭。

## 核查结果

Windows 私有归档的八个 evidence.tar.gz 已逐包计算 SHA256，与各期 FINAL_ACCEPTANCE、远端成员清单、VERIFIED 核对。各包 41 个 PT 路径齐全。独立读取 START、DONE 和 E200 回执并校验其成员哈希。E000、E200 权重文件名及 SHA 与清单相符。每臂 4,200 步、160 次评价、无 AMP 跳步。没有反序列化这 328 个 PT。Phase 2 仅有 REMOTE_SHA256SUMS，Phase 3、4 另有独立 inventory。详见[汇总](../../results/pcss_phase8/g0/PCSS.json)及[核查程序](../../scripts/pcss_phase8/pcss_audit.py)。

| 种子 | J0 | C0、C1、C2 | 匹配多边形 | C1、C2 各自曝光 | 原生 AdamW 签名 |
|---|---|---|---:|---:|---|
| 42 | Phase 3 | Phase 2 | 497 | 22,437 | 仅 J0 的 START 提供 |
| 142 | Phase 4 | Phase 4 | 495 | 22,618 | 四臂一致 |

每个种子的 Fresh COCO、七类原生初始摘要、评价器均一致。C0/C1/C2 的投影一致，C1/C2 的解码器一致，J0 没有投影。Seed42 的匹配数由 [Phase 3 审计](../pcss_phase3/PHASE3_SHUFFLED_AUDIT.md)提供，Seed142 对照 Phase 4 FINAL_ACCEPTANCE。两种子的实际 ROI 曝光由 C1/C2 的封存类别计数分别求和。Phase 2 未记录的签名保留 null。单凭模型初始摘要不能核证全部 BN、原生优化器映射和随后每步输入。

## 将来获批后的复用边界

依据 [Phase 2](../pcss_phase2/PHASE2_PROTOCOL.md)、[Phase 4](../pcss_phase4/PHASE4_PROTOCOL.md)、[旧运行时](../../tools/pcss_phase2/runtime.py)和[初始化](../../tools/pcss_phase4/initialize.py)，每个种子应复用 YOLO11 七类头、对应 H200 原始增强与回放、供体匹配、A/N 目标哈希、类别权重和曝光。逐步复核原生输入、几何、颜色、选择及参考图身份。不得套用本轮 U32 Mosaic。需要核对原生参数名称、分组与时钟，尤其要从历史包另验 Seed42 C 臂缺失的签名。

P 臂须去掉 SupCon 投影与优化器状态，保留同种子 C2 解码器初始化，A 和 N 使用 Proto.cv2 局部 FP32，N 沿用当步 A 的 BN 统计、保持缓冲且停止梯度。核对 1.3 倍 ROI、16×16 ROIAlign、有符号 A−N、CE+Dice、系数 24、空配对冻结和 Tip 仅参加原生任务。所有条件须经后续单独授权及等价验收。

主端点固定 E200 MASTER Standard。当前可报告 C2−C0 的条件增量和 C2−C1 的条件差异。P 缺席，无法估计 P−J0 或 C2−C0−P+J0。即使将来补齐 P，仍缺无 SupCon 的 A-only，不能独立归因 N 参照。
