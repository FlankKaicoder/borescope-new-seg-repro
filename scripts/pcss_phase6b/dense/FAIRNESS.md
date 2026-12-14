# Dense-only 正式归档的离线公平性复核

本工具仅作 Windows 离线复核。使用独立 Python 进程，从仓库根目录运行。无需 PyTorch 或 GPU。不得指向图像、原始数据或封存集。没有已核的正式归档时，只运行下面的合成自检。

~~~powershell
& $py -B -m scripts.pcss_phase6b.dense.check_fairness -v
~~~

合成用例检查两套 4,200 步时钟、三臂、两种子、原生与历史对照、初始化和结构变动拒绝、异常退出后恢复原检查函数。全程使用内存对象，历史读入为模拟，未验证实际归档或真实精度，不产生实验回执。

## 正式证据

每个 Phase 6 臂须先经 rotation.windows 封存，再由 analysis.prepare 独立恢复到新的分析目录。下方各臂变量指向包含 RECOVERY.json 的目录。各 pin 是独立登记的 VERIFIED.json 文件 SHA256，按臂顺序提供。保留原始封存件与恢复凭证的可信链。此处复用原收件流程，未重新解包训练状态或反序列化权重。

准备同种子、同配方的 TRAIN ledger 根目录，三臂时另需 PCSS plan 根目录。至少提供 Dense Seed42 J0 单独保存的 L1.json 和其外部 SHA256。其他实测 L1 证据可按臂分别重复传入 --l1。未供应的臂在结果中的 l1_sha256 为空，不算已验收 L1。输出必须使用输入之外的独立新目录。

仅比较同配方 Seed42 J0 时使用下列入口。原生臂必须走原生双头 H200 检查。

~~~powershell
& $py -B -m scripts.pcss_phase6b.dense.fairness `
  --pair $dense42 $ledger42 --receipt-sha $pin42 `
  --native-j0 $native42 --native-sha $nativePin `
  --l1 $denseL1 $l1Pin --out $newPair
~~~

三臂和两种子复核使用以下入口。若仅有 Seed42，省略 Seed142 对应的两行。每个种子的臂顺序固定为 J0、J1、PCSS。

~~~powershell
& $py -B -m scripts.pcss_phase6b.dense.fairness `
  --trio $dense42 $j1_42 $pcss42 $ledger42 $plan42 `
  --receipt-sha $pin42 $pinJ1_42 $pinPcss42 `
  --trio $dense142 $j1_142 $pcss142 $ledger142 $plan142 `
  --receipt-sha $pin142 $pinJ1_142 $pinPcss142 `
  --native-j0 $native42 --native-sha $nativePin `
  --l1 $denseL1 $l1Pin --out $newTrio
~~~

仅当 Seed42 采用 A0 和原始 COCO 初始化时，可以把整组 --native-j0 与 --native-sha 替换为 --r3-exp18 $exp18。此路复用 historical_control.history 与 verify_a0.control，按固定摘要复查 Phase 5 Run-03 归档、控制文件和 Phase 6 既有交叉凭证。R3 没有 Phase 6 同规格的逐轮预测包，不能代替任何 Dense 臂。S 配方或 B05 初始化均须使用匹配的 Phase 6 原生对照。

## 判定和边界

- 固定 yolo26n-seg-dense、P6_DENSE_V8SEG_V1、end2end 关闭、one_to_many 推理视图。复核 policy、bindings、代码摘要以及对应 checkout 的 dense/adapter.py、dense/worker.py、b06/export.py。Windows 源码按 LF 核对。使用与产生证据时相同的版本，缺项或不匹配均拒绝。
- 原生和 Dense 共用同种子参考初始化、COCO 或已核前缀、初始化后 RNG、输入顺序与增强轨迹、优化和评价协议。J0 的 844 个状态张量保留 682 个，三个 one2one 分支共删去 162 个，按键名重建排序摘要。AdamW 优化张量从 442 减至 352，Phase 6 对照另核减去的 33 个 weight、24 个 bn、33 个 bias。核对 L1 的 MASTER 与 EMA 共同状态和输出相等、恢复成功、无更新、8,400 个 TAL 锚点及首轮 U1、U13、U21 和 PCSS 首活跃步（若适用）。旧版 L1 仅证明所记录的抽样，整程依据正式日志和 ledger 复核。
- 原生检查沿用双头增益时钟，Phase 6 原生对照另核双头损失分项和权重。Dense 固定增益 1、TAL 两个 top-k 均为 10、五个损失分项。沿用 analysis.fairness 的训练、评价和配对检查，仅在独立进程内的局部作用域替换 Dense 协议及时钟，退出即恢复。每臂复核 200 轮、4,200 步、40 个验证时点和 160 项验证。检查逐轮预测包绑定和哈希，逐图深验及指标重算仍由原离线分析完成。
- 同一种子的三臂共享原生主干与头、归一后的 AdamW 分组和输入轨迹，J1 与 PCSS 另共享投影。沿用原 PCSS 计划、曝光、审查记录及目标摘要检查。沿用原报告的 changed_multi_roi_batches 口径，变更后的多 ROI 拼接字节不能仅凭单个目标摘要复原。跨种子要求协议、初始化来源、优化器、评价和筛选规则一致，实际初始状态与轨迹须不同。同一任务或收件凭证不得重复计入。
- 通过后只写脱敏 FAIRNESS.json。PASS_DENSE_J0_CONTRAST_ONLY 仅表示 Seed42 单对照通过。PASS_DENSE_H200_FAIRNESS 的覆盖以 seeds 和 formal_arms 为准，单组三臂不能代表跨种子复现。结果不作正式准入、清理许可、性能结论、ONNX 等价或设备实测速率的依据。训练头结构与损失时钟同时改变，配对差异只能归因于整个 Dense 方案。
