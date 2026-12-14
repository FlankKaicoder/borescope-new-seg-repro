# Phase 6D / 6E 三臂公平性验真

本工具在 Windows 本地复核全新 YOLO26n-seg H200 三臂。J0 为原生模型，J1 追加 SupCon，J2 对应代码中的 `pcss`，追加严格 B04 监督。仅接受完整正式轮次，由 `analysis.prepare` 逐臂校验归档后恢复到独立目录。归档中每臂恢复 525 个分析成员，检查点只读取元数据。历史 J0、Smoke、短程中断、非严格匹配或其他架构不能在此入口补位。

## 运行

在仓库根目录使用现有 Windows 分析环境。每组依次提供 J0、J1、PCSS 三个恢复目录，原生 H200 清单目录及对应 B04 严格计划目录。后两者各自含 `SEALED.json` 与 200 份逐轮压缩账本。示例变量需指向实际路径或外部记录的 SHA256。

```powershell
python -B -m scripts.pcss_phase6b.analysis.fairness `
  --trio $j0_42 $j1_42 $pcss_42 $native_42 $plan_42 `
  --receipt-sha $verified_j0_42 $verified_j1_42 $verified_pcss_42 `
  --out $new_out_42
```

单种子先检通过后，双种子复核会重新读取两组原证据。

```powershell
python -B -m scripts.pcss_phase6b.analysis.fairness `
  --trio $j0_42 $j1_42 $pcss_42 $native_42 $plan_42 `
  --trio $j0_142 $j1_142 $pcss_142 $native_142 $plan_142 `
  --receipt-sha $verified_j0_42 $verified_j1_42 $verified_pcss_42 `
  --receipt-sha $verified_j0_142 $verified_j1_142 $verified_pcss_142 `
  --out $new_out_both
```

`--receipt-sha` 指向原归档 `VERIFIED.json` 的文件 SHA256 值，与 `prepare` 传入值相同。建议独立保存后逐组重传。全部省略时依赖已验真的本地 `RECOVERY.json`，输出明确标记 `receipt_hashes_resupplied=false`。本程序信任准备阶段的归档验真结果，不重新解包。每次使用输入目录之外尚不存在的新目录。全部检查通过才写入 `FAIRNESS.json`。单组三臂通过的结论仅适用于该种子。

## 验真范围

- 复用 `reduce.inputs`，从恢复凭据回查 DONE、START、POLICY、训练与轮次日志摘要、阶段和任务号。每臂保留实施源码摘要。同组对比运行环境、历史训练实现、关键初始化、回放、B04 与评价模块，允许打包或调度代码单独维护。
- 同种子检查同一 COCO 来源、E0 原生状态、模型构建后的 CPU 随机数状态、原生 AdamW 分组签名、MASTER 与 EMA 初值。若使用 B05，三臂须安装完全相同的迁移前缀。J1 与 PCSS 投影初值一致，只有 PCSS 带解码器。权重固定为 SupCon 8、PCSS 24。
- 每臂逐步对照原生张量和增强轨迹摘要，检查 200 轮共 4200 次更新、每轮 20 批 32 张及末批 28 张、三组学习率、原生双头系数、AMP、EMA 与解码器时钟。J0 和 J1 无 N 输入或配对身份。PCSS 逐步核对候选成员、所选目标摘要、六类曝光、ROI 数、N 槽、分支调用和 N 分支 BN 保护。
- 每五轮核查四份 VAL 回执及对应检查点角色，固定 one-to-many、同一评价器及 VAL 身份。每臂核对 160 项评价和 80 份预测归档的摘要与绑定关系，按原规则复核 Best 和末轮。逐图读回与 AP 重算另由 `analysis.reduce` 完成，完整重建掩码和 TP 时加 `--deep`。
- 两组必须分别为 42 和 142，且所有任务号独立。种子实际改变 E0 及输入序列，各自按对应账本核对。比较去除种子字段后的原生配置、初始化路线及前缀、逐臂优化器结构、严格选择规则及评价配置。不可混用 A0 与 S、COCO 与 B05。允许两种子的曝光总数随各自计划变化。

PCSS 账本保留了单个目标摘要和原选择的整批摘要。原选择不变或单 ROI 时直接核对训练日志整批目标摘要。重排后的多 ROI 批次仅能从现存账本独立核对单目标计划与曝光预算，整批摘要无法从单目标摘要推导。输出分别记录两类批次数。配对和 N 回放摘要核对其存在性与路由，实际重放依赖训练侧的逐批验真。此工具不读取原始图像或模型权重，不运行模型，不给出性能结论。
