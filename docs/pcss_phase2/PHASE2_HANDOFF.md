# PCSS Phase 2 科研审计交接

执行状态为五臂完成、等待 ChatGPT 独立科研审计。Phase 1 Gate PASS 的审计对象为 `58d503a725cf0b18876b0268f60091bfad704877`，当前训练源码为 `7b4fc16e429d4754ea09aaa50c25045aa5b6ddbd`，结果汇总源码为 `137d7e676acd3c71e22b412a8180b85f2d3e6f4f`。GPU 为实测单 RTX 3080 Ti 12 GiB。完整 205 份正式检查点和 800 份 VAL 回执均通过文件与绑定核验。

[冻结协议](PHASE2_PROTOCOL.md) · [实测结果](PHASE2_RESULTS.md) · [机器验收和归档指纹](../../results/pcss_phase2/seed42_h200_20261207/FINAL_ACCEPTANCE.json)

## 归档与复核

- AutoDL 训练目录为 `/root/p2h200_seed42_20261207_r2`，独立汇总目录为 `/root/p2report_seed42_20261207_r2`。训练日历的结束时间为 2026-12-08 13:35:32（北京时间）。
- Windows 归档根为 `E:\autodlwenjian\exp18\pcss-phase2-five-arm-20261207`。在 `execution-r2\formal-c0` 到 `formal-c4` 下，每臂 `evidence.tar.gz` 包含 E000 和各 5 Epoch 检查点、MASTER/EMA、AdamW、Scheduler、GradScaler、RNG、Backend、四口径 VAL、训练日志和冻结 TRAIN 回放回执。每臂 41 份完整检查点、2,848 个已核验成员。五臂、两轮 Smoke 和报告可按根目录 SHA256 文件复核。
- Git 附 2,029 个机读回执成员的 `formal_receipts.tar.gz` 及成员 SHA256；另提供五臂 E200 MASTER Standard 原始回执、完整对照 CSV、PDF 和 PNG。训练二进制、原生逐步日志与回放身份存内部归档。 [输出及 SHA256](../../results/pcss_phase2/seed42_h200_20261207/SHA256SUMS)
- 部署 E200 Last 或已定义的角色 Best 可在归档中根据 `val_best_and_last.csv` 取对应完整检查点并核验 SHA。本轮输出保持训练状态归档格式，为后续部署导出保留原生参数与 EMA。 [Best / Last 索引](../../results/pcss_phase2/seed42_h200_20261207/comparison/val_best_and_last.csv)

## 工程轨迹

初次隔离 Smoke 的 C0 完成，C1 进入第一步前因 Decoder 指纹的 CPU-only 接口中止。修复调用原生 CPU tensor tree，旧目录和失败回执保留于 `smoke-r1`。R2 五臂 Smoke 各 21 步通过后独立 Fresh 初始化正式臂。此工程修订没有进入任何已启动的正式臂。执行阶段间歇性 SSH 断连，远端训练和结果汇总正常提交，归档端对每个最终包逐成员验真。

[真实 E1 Smoke](../../results/pcss_phase2/seed42_h200_20261207/engineering/REAL_E1_SMOKE_SUMMARY.json) · [新环境执行配置](../../results/pcss_phase2/seed42_h200_20261207/evidence/selected/CONFIG.json) · [最终退出回执](../../results/pcss_phase2/seed42_h200_20261207/evidence/selected/FORMAL_EXIT.json)

## 审计时对照的决策

主指标和后期七类均值的 C2 读数最高；C4 的六类敏感性读数最高；当前 C3 在主指标和六类敏感性均低于 C2。请采用冻结主指标、六类敏感性、Burn/corrosion 和训练开销综合作科研判断。所有比较限 Seed42 和冻结 VAL。原 Pilot-AN 的历史 HOLD 继续保留，Phase 1 和 AN-FP32 修复轨迹保持冻结。第二种子、Shuffled、组合臂、YOLO26 迁移和 TEST 均未启动。
