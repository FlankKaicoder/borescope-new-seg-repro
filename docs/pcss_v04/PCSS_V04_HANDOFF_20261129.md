# PCSS v0.4 候选准备交接

2026-11-29（北京时间）。`PCSS_V04_PREPARATION_COMPLETE_AWAITING_AUDIT`。497 例几何统计已完成，最小 CUDA Smoke 已通过。**建议优先审计 16×16，保留 28×28 对照。短程实验仍待 ChatGPT 审计和用户授权。**

工作树 `E:/github_repositories/borescope-pcss-v04-preparation`，分支 `codex/pcss-v04-preparation`，基线 `77dda61f4cc0fba3cf237e28043532ad4315d3e6`。原 EXP18 工作树及其未提交的结果分析和 Stage 0 交付保持原样。PCSS 实现全部放在 `tools/pcss_v04/`，两项准备工作分别登记为 `PCSS-V04-GEOMETRY-497-20261129` 和 `PCSS-V04-MIN-CUDA-SMOKE-20261129`。

## 497 例几何与分辨率建议

从冻结的共同配对账本选取全部 `aux_exposures > 0` 的 Polygon，覆盖六类、334 个来源、316 个来源组。用已有 ALIGNED TRAIN 身份、全部同图 GT 和两侧 Valid 栅格比较。1.3 倍 GT BBox 按原中心扩展并裁在原图内，以经 640 letterbox 后的宽高除以 4 得到 Proto.cv2 实际几何跨度。全体 ROI 目标面积占比 min / P10 / median 为 3.75% / 22.36% / 36.64%，Proto 宽、高的边际中位数为 16.18、15.33 格。

| 诊断 | 16×16 | 28×28 |
|---|---:|---:|
| 原图分类标签中心采样，经共同 Valid 和其他 GT 屏蔽后存活 | 497/497 | 497/497 |
| 上述可用前景格数 min / P10 / median | 8 / 59 / 98 | 30 / 179.8 / 305 |
| stride 4 对齐 ROIAlign 占用率达到 0.5 后存活 | 496/497 | 496/497 |

两档额外采样均未救回同一个源特征占用偏稀的细裂纹。16×16 使用 256 个输出格，28×28 使用 784 个，后者约为前者的 3.06 倍。以 16×16 先做审计有相同的目标存活率和更小的输出网格。28×28 可作为边缘采样灵敏度对照。该取舍来自未施加训练随机几何的测量，尚不能代表实际增强后每次曝光的标签存活、模型质量或吞吐。0.5 只用于审计 stride 4 占用率，没有作为训练阈值。

45/497 个框发生边缘截断，83/497 个框纳入其他已标注 GT，其中 10 个目标与其他 GT 有标注交集。9/497 个 ROI 共同 Valid 不完整。所有目标在原图像素上共同 Valid 完整，但 1 例的目标涉及部分无效的 stride 4 格。异常图、六类面积分位数、前景计数、bbox 几何和冻结配对身份的来源详见几何交付。带身份的完整逐例表在本地忽略目录 `private_assets/pcss_v04/geometry_497_20261129/`，Git 交付为去身份数值 CSV 和栅格示意图。[几何报告](../../results/pcss_v04/geometry_497_20261129/GEOMETRY_REPORT.md) · [逐实例 CSV](../../results/pcss_v04/geometry_497_20261129/geometry_instances.csv) · [六类统计](../../results/pcss_v04/geometry_497_20261129/geometry_by_class.csv) · [异常图](../../results/pcss_v04/geometry_497_20261129/geometry_exceptions.png)

## CUDA Smoke

在 `borescope7` 的 RTX 3080 Ti 12 GiB 上完成一次实际 CUDA Smoke。复用已安装的 Ultralytics 8.4.117 与 Torch 2.8.0+cu128，按实际 YOLO11n-seg 构造随机初始化模型。合成 fixture 含两张 640×640 A、两张 N 和 6 个不同类别的 ROI。A 走原生完整训练前向，N 共享 Backbone、Neck、Proto 的参数存储，依当前 A 的 FP32 有偏方差和均值做归一化，在 `no_grad()` 下停在 `Proto.cv2`。实际 A/N 特征尺寸均为 `2×64×160×160`，dtype 为 FP16。A 让 90 个 BN 的计数各增加一次，N 前后全部 270 个 BN 缓冲逐位相同。`Proto.cv2` N 的归一化数值与独立 FP32 biased A 统计对照一致。

PCSS Decoder 输入 `F_A − stop_gradient(F_N)`，A-only 对照用同一架构和相同初始参数值，两者各 18,695 个参数，输出 Background 加六类。CE 按 `ignore_index=-100` 计算，Dice 只计算该实例目标类，并以同一 Ignore mask 控制分子和分母。空前景若仍有有效背景则只贡献 CE。空配对、零 ROI 和全 Ignore 损失均为有限零。两档分别做一次 PCSS 反向，确认 A 的 `Proto.cv2` 激活和共享参数各域均有非零有限梯度，N 无计算图且输入无梯度。

| ROI | A Proto.cv2 激活梯度 L2 | Proto.cv2 权重梯度 L2 | Neck 梯度 L2 | Backbone 梯度 L2 |
|---|---:|---:|---:|---:|
| 16×16 | 0.003499 | 0.184808 | 0.232848 | 2.719871 |
| 28×28 | 0.003284 | 0.191456 | 0.226928 | 2.926098 |

实测峰值显存 308.10 MiB allocated / 382.00 MiB reserved，整体运行 6.263 秒，不含 Python 导入。A、N 前向分别 3,004.17 ms、45.46 ms。两档依次复用同一 A 图，首档含冷启动和算子初始化成本。这些时延及显存属于当前两图 fixture，不能据此外推 Pilot 批量或 16/28 的稳态速度差。[Smoke 报告](../../results/pcss_v04/smoke_cuda_20261129/SMOKE_REPORT.md) · [实测回执](../../results/pcss_v04/smoke_cuda_20261129/smoke_receipt.json) · [运行指纹](../../results/pcss_v04/smoke_cuda_20261129/run_01_invocation.json)

## 全局类别权重与归约

单臂实际参与辅助配对曝光数为 22,437，各类 Burn、Crack、Dent、Material missing、Tears、corrosion 的计数依次为 1,701、2,968、5,373、4,747、2,160、5,488。两个正式辅助臂的逐 Epoch TRAIN 汇总和配对账本逐类一致。计算 `w_c = (1/√p_c) / Σ√p_i`，权重依次为 1.517572、1.148867、0.853873、0.908431、1.346712、0.844879，期望为 1。Smoke 实测有效实例数 2、权重和 2.36245 的 fixture，独立参考确认按实例数平均且单次加权。[曝光口径和权重](../../results/pcss_v04/class_weights_20261129/WEIGHTS.md) · [精确权重](../../results/pcss_v04/class_weights_20261129/weights.json)

## 留给下一次审计的决定

- 结合细裂纹和其他 GT 异常图审计像素语义、共同 Valid 传播和下采样规则。若 PCSS 标签工程或配对合格条件改变曝光分布，另行审计权重口径。
- 16×16 是本轮建议，ROI 尺寸、Lambda、损失系数与训练预算仍待决定。Smoke 中的 Decoder 宽度、CE + Dice、采样率、批大小及合成样本仅为验证 fixture。
- 本轮两次 GPU 反向均为 Smoke，优化器更新、正式训练、VAL、TEST、历史 AMP/FP32/Checkpoint 复验均为 0。几何读取既有标签、身份和 Valid，未生成、配准或重审图像。

[修改文件清单与 SHA-256](../../results/pcss_v04/file_manifest_20261129.csv)
