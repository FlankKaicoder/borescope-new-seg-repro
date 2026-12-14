# Dense-only J2 单批峰值验证

独立入口 `scripts.pcss_phase6b.dense.peak` 仅用于获准的 Nano Dense-only 工程核验。原 [B04 峰值入口](../b04/peak.py)固定检查两个 TAL 分支，Dense 只保留 10/10 一次分配。新入口复用原始峰值定位、严格供包、独占锁和 TRAIN 读写限制，采用 [Dense 适配器](adapter.py) 和正式 PCSS 配置。

在相应隔离源码版本中部署 B04 原入口及其依赖、Dense 适配器和既有 B05 加载器。按选定配方和种子使用完整 H200 的 TRAIN ledger 与严格计划。沿用既有环境，`PYTHONHASHSEED` 与 ledger 种子一致。以下仅示意参数，输出须为本轮根下全新 `dense_peak_<编号>` 目录。

~~~bash
python -B -m scripts.pcss_phase6b.dense.peak \
  --root "$ledger" --manifest "$ledger_sha" --plan "$plan" --plan-sha "$plan_sha" \
  --step "$roi_step" --expect-rois "$peak_roi" --out "$base/dense_peak_roi_01" \
  --prefix "$base/b05_distill_formal_01/prefix_final.pt" --prefix-sha "$prefix_sha"
~~~

- B05 使用已核的正式 Nano 前缀。仅 COCO 初始化时同时省略两个前缀选项。
- 最大 N 槽若出现在另一步，独立运行第二次，改用 `--step "$n_step" --expect-slots "$peak_n"` 和新目录。若同一步同时达到两项最大值，单次同时指定两个期望值。每次严格核对全程最大值、实际 ROI、N 槽和批次身份。只供给目标轮的 21 个有序批次，仅对指定步前反向一次。
- E000 固定 SupCon 8、PCSS 24，分配与两份 AdamW 矩等量的显存，核对 8,400 个锚点、N 无梯度与 BN 不变、解码器梯度和 Clip10。清空梯度，恢复模型缓冲与 RNG，对照完整快照。无参数更新、EMA 更新、验证或检查点写入。
- 通过后私有目录写入 `PEAK.json` 并打印 SHA256。核对 `PASS_L1_PEAK_ONLY`、`architecture=yolo26n-seg-dense` 和 `objective=P6_DENSE_V8SEG_V1`。本项仅测 E000 的指定批次，未执行优化器更新，无法保证全程显存上界，不能代替 Smoke 或用于性能排名。

本地仅完成无外部数据的合成检查，覆盖峰值绑定、供包顺序、两种子、两配方、可选前缀、单头时钟及拒绝错误配置。没有实测 GPU 峰值。
