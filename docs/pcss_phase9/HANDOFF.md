# Phase 9 执行交接

## PCSS-P9-FINAL · YOLO11n-seg 六臂双种子科研结题

COMPLETE_VAL_ONLY。12/12 条轨迹、96/96 段、130/130 个节点已验收。50,400 次有效更新、1,920 次正式评价、3 次历史补证和 110 个有效观测完整。K0 约 +9.725 个百分点。K3、K4、K7、K9 均值为负，K5、K6、K8 为条件正增量，K10 为正。A0 的双种子 Best 均值最高。仅限冻结 VAL。完整材料和恢复回执已在 Windows 验真，服务器已按授权发出最终关机命令，平台停费未核实。无待恢复训练。下一步为独立科研审查。 [中文科研总结](../../docs/pcss_phase9/FINAL_REPORT.md)

[独立审查](../../docs/pcss_phase9/GPT_REVIEW.md) · [复现与恢复](../../docs/pcss_phase9/REPRODUCE.md) · [交付清单](../../results/pcss_phase9/DELIVERY.json)

## P9-FINAL-OPS · 双端归档验真与专用实例最终关机审查

ARCHIVE_PASS_SSH_REFUSED。142 次尝试全部独立读回，492 份状态、1,920 份逐图输出及补证、故障和恢复材料验真通过。按 P9-OPS-2 与 P9-ENG-3 核对九项条件后，于北京时间 12 月 26 日 17:36:56 发出一次正常关机命令。远端断开，三次复查均拒绝连接，平台实例页和停止计费时间未独立核实。 [九项复核与实际状态](../../results/pcss_phase9/engineering/FINAL_POWER.json)

## PCSS-P9-SP-142 · 定制 SupCon 与 PCSS-AN Seed142 完整训练验收

PASS_H200_ARCHIVED。SP_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 12/12。详见 Phase 9 目录 ARM_SP_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/SP_142_H200.json)

## P9-STORAGE-SP142 · 最后分段的系统盘准入复核

PASS_CAPACITY_RESTORED。轮转 130 个已验真历史副本后，原白名单已用尽。末次历史申请在形成清单前被拒绝，未发生删除。重新测得尚缺 638,019 字节，在核验完整 Windows 诊断副本后，仅移除 115,198,612 字节的 probe_001 私有编译缓存。未触及训练状态、源码或其他项目。三卷预计缺口归零。 [回执](../../results/pcss_phase9/engineering/DIAGNOSTIC_CACHE.json)

## P9-RESUME-A0142 · Windows 重启后接管 A0 Seed142 末段

PASS_ORIGINAL_OWNER。Windows 在 A0 末段训练中重启。服务器后台监督器独立完成 525 步与 20 次评价。核实唯一认领及原始闭合清单后恢复传输，逐成员核验通过。未重复更新、评价或签发恢复许可。 [回执](../../results/pcss_phase9/engineering/RESTART_A0_142.json)

## PCSS-P9-A0-142 · 定制 SupCon 与 A-only Seed142 完整训练验收

PASS_H200_ARCHIVED。A0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 11/12。详见 Phase 9 目录 ARM_A0_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/A0_142_H200.json)

## PCSS-P9-P0-142 · 独立 PCSS Seed142 完整训练验收

PASS_H200_ARCHIVED。P0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 10/12。详见 Phase 9 目录 ARM_P0_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/P0_142_H200.json)

## P9-NET-SP42 · 从 SP Seed42 末段原任务恢复归档

PASS_ORIGINAL_OWNER。Windows 六次重试后仍无法解析 SSH 域名，协调器退出，服务器监督器独立闭合。恢复时双端均为 105 个签收，唯一待验收任务已完成。按同一认领、闭合及成员清单哈希补签，零重训、零重评。后续读取与可重入传输延长网络退避，启动命令不重发。复核前 9 条正式轨迹共 72 段。 [回执](../../results/pcss_phase9/engineering/NETWORK_SP42.json)

## PCSS-P9-SP-42 · 定制 SupCon 与 PCSS-AN Seed42 完整训练验收

PASS_H200_ARCHIVED。SP_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 9/12。详见 Phase 9 目录 ARM_SP_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/SP_42_H200.json)

## PCSS-P9-A0-42 · 定制 SupCon 与 A-only Seed42 完整训练验收

PASS_H200_ARCHIVED。A0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 8/12。详见 Phase 9 目录 ARM_A0_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/A0_42_H200.json)

## PCSS-P9-P0-42 · 独立 PCSS Seed42 完整训练验收

PASS_H200_ARCHIVED。P0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 7/12。详见 Phase 9 目录 ARM_P0_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/P0_42_H200.json)

## PCSS-P9-S1-142 · 定制区域 SupCon Seed142 完整训练验收

PASS_H200_ARCHIVED。S1_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 6/12。详见 Phase 9 目录 ARM_S1_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/S1_142_H200.json)

## PCSS-P9-S0-142 · 普通区域 SupCon Seed142 完整训练验收

PASS_H200_ARCHIVED。S0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 5/12。详见 Phase 9 目录 ARM_S0_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/S0_142_H200.json)

## PCSS-P9-S1-42 · 定制区域 SupCon Seed42 完整训练验收

PASS_H200_ARCHIVED。S1_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 4/12。详见 Phase 9 目录 ARM_S1_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/S1_42_H200.json)

## PCSS-P9-S0-42 · 普通区域 SupCon Seed42 完整训练验收

PASS_H200_ARCHIVED。S0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 3/12。详见 Phase 9 目录 ARM_S0_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/S0_42_H200.json)

## P9-M42 · 九项辅助 Smoke 及冷恢复全部签收

PASS_N2_SMOKE_COLD。独立复核 18 个节点及 502 行故障前缀，原九个故障点数值精确重现。新增 45 个 Smoke 观测点的实际联合反向与独立 VJP 完全一致。九个 U106 冷恢复完整状态均匹配。修正复核入口的无效导入后重跑审计，无新增训练。原十处阻塞均已恢复，保留原始失败。52/130 签收，余 78 个正式分段。 [回执](../../results/pcss_phase9/engineering/N2_SMOKE.json)

## P9-M41 · 断流残留读取进程与空间轮转复核

PASS_ROTATION_REVIEW。一项轮转在生成清单前因旧 SSH 的 tar 仍持有句柄而拒绝，零删除。已核验旧导出的独立归档、进程出生标识、只读成员、停滞偏移与阻塞状态，仅结束该 tar。后续分组带传输超时。累计复核 A 类预编译头 7、B1 成员 440、B2 成员 31，另记共享内存预取文件。P0 Seed42 冷恢复签收，累计 42/130。 [回执](../../results/pcss_phase9/engineering/ROTATION_M41.json)

## P9-M38 · P0 Seed42 断流后复核与接续传输

PASS_ARCHIVE_RECONNECT。SSH 在服务端闭合后传输中断，保留故障原始日志与 CLOSE。归档改为分组重连，复用前重新核验每个已收成员，并限制传输错误输出。P0 Seed42 原 Smoke 已签收，未增加训练或评价调用。49 项回归通过。 [回执](../../results/pcss_phase9/OFFLINE_M38.json)

## P9-M37 · S1 Seed142 第二段恢复和观测补采

PASS_E050_ARCHIVED。U946 至 U1039 的 94 步与原日志数值逐步一致，U1040 精确重现旧误差且独立加权 VJP 完全匹配。原 16 次评价和 E030 至 E045 检查点逐项同哈希，完成余下 11 步与 4 次评价。完整第二段归档签收。累计 34/130，18/96，2/12。后续资源准入遇到真实内存缺口时优先对有已验真副本的已关闭文件作只读页缓存回收提示，原文件不变。47 项回归通过。 [回执](../../results/pcss_phase9/engineering/N2_U1040.json)

## P9-M35 · 恢复时隔离归档复制与 TRAIN 读取

PASS_PREFIX_REHEARSAL。一次资源认领前拒绝及一次归档复制被训练读取策略拒绝，均为零更新零评价。保留原故障与日志。监督器在训练子进程退出后按白名单复制并检验，Windows 演练复现 420 行前缀、94 行待重放日志和 76 个归档成员，拒绝额外路径。45 项回归通过。仅对实际系统盘缺口开放六个已关闭 Smoke 的可重建 GNU 预编译头，各有逐件验真副本，保留原输入、日志及模型。 [回执](../../results/pcss_phase9/OFFLINE_M35.json)

## P9-M34 · AMP 计算路径与联合梯度验收修订

PASS_N2_QUALIFICATION。六组隔离 GPU 诊断完成，未调用 AdamW 或评价器。A 与 D、A 与 F 全部一致，复现旧域误差。G5 五分量 U1 损失与梯度哈希一致。45 项离线测试通过。P9-N2 以独立联合梯度严格验收并持续记录旧误差。原失败不改签，保留有效轨迹，按闭合边界重新认领。详见 docs/pcss_phase9/NUMERICAL_V2.md。 [回执](../../results/pcss_phase9/OFFLINE_M34.json)

## PCSS-P9-ISOLATION · 故障输入、分域误差与末端求和复核

HOLD_UNCHANGED。10 次故障的 TRAIN 输入指纹一致。S1 种子 142 在 U1040 的原生重构误差平方中 Backbone 占 99.6483%。种子 142 的 U1 缓存上，三种空间方法的 P3 末端求和精度差异小于 0.00000325%。尚无法确定联合反向偏差根因。全队列已签收 33 / 130 个节点，无独立可执行项。U1040 未获重放许可。详见[数值门禁报告](NUMERICAL_HOLD.md)。 [回执](../../results/pcss_phase9/engineering/FAILURE_ISOLATION.json)

## PCSS-P9-S1-142-U1040 · 正式梯度重构失败与全队列双端复核

HOLD_FORMAL_GRADIENT_L2。S1 种子 142 于 U1040 观测后、更新前停止。E025 已签收，E045 有完整状态，U1039 为最后一次更新。正式 9,439 次、诊断 6 次已记账。全队列已签收 33 个，直接 HOLD 10 个，下游 87 个，独立可执行 0 个。服务器保持开机。[集中审查材料](NUMERICAL_HOLD.md)列出分域判据、观测缺口及恢复预算。 [回执](../../results/pcss_phase9/engineering/HOLD_U1040.json)

## PCSS-P9-PREFLIGHT-050 · S1 种子 142 第二段认领前内存拒绝复核

REJECTED_BEFORE_CLAIM_RECOVERED。监督器在认领前拒绝首个请求，未产生计算。Windows 补充同口径复测，独立回归 21 项通过，按实际缺口处理 13 份 A 类缓存后恢复 E025 边界任务。 [回执](../../results/pcss_phase9/engineering/REJECTED_formal_S1_142_050_1798074054822218500.json)

## PCSS-P9-SMOKE-AUDIT · 十项辅助 Smoke 与 G5 首步限值独立复算

HOLD_9_PASS_1。S1 种子 142 通过 Smoke 和冷恢复。九项在更新前触发 L2 保护，工程账本 1,483 / 2,500。种子 142 首步 37 项限值与归档梯度独立复算一致。详见实验目录内 NUMERICAL_HOLD.md。未重试或改变权重。 [回执](../../results/pcss_phase9/engineering/SMOKE_L2.json)

## PCSS-P9-HOLD-SP-142 · SP Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，p3 误差 5.42254 超过 3.64605。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_SP_142.json)

## PCSS-P9-HOLD-A0-142 · A0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，p3 误差 5.36899 超过 3.64536。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_A0_142.json)

## PCSS-P9-HOLD-P0-142 · P0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，neck 误差 6.07137 超过 5.92330，p3 误差 5.41176 超过 3.27072。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_P0_142.json)

## PCSS-P9-HOLD-SP-42 · SP Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 42.9250 超过 14.5480，native 误差 43.1105 超过 17.9837。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_SP_42.json)

## PCSS-P9-HOLD-A0-42 · A0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 35.7883 超过 8.28013，native 误差 36.3284 超过 11.2606，other 误差 5.25723 超过 5.13244。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_A0_42.json)

## PCSS-P9-HOLD-P0-42 · P0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 37.7244 超过 8.67810，native 误差 38.0035 超过 11.2494。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_P0_42.json)

## PCSS-P9-AUX-S1-142 · S1 Seed142 Smoke 与冷恢复核验

PASS_WINDOWS_RECHECK。连续 Smoke 106 步，通过预定分域重构检查。从 E005 冷恢复的 U106 完整数值状态相同。工程更新共 107 次，Windows 二次验真 56 个成员。 [回执](../../results/pcss_phase9/engineering/AUX_S1_142.json)

## PCSS-P9-HOLD-S0-142 · S0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U106 更新前停止，backbone 误差 8.60033 超过 4.35680，native 误差 8.60672 超过 6.20668。已发生 105 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_S0_142.json)

## PCSS-P9-HOLD-S1-42 · S1 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U105 更新前停止，backbone 误差 5.97308 超过 5.20152。已发生 104 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_S1_42.json)

## PCSS-P9-HOLD-S0-42 · S0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U105 更新前停止，backbone 误差 5.63207 超过 4.02478，native 误差 5.65187 超过 5.59907。已发生 104 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../../results/pcss_phase9/engineering/HOLD_smoke_S0_42.json)

## PCSS-P9-G5 · 两种子共享的 TRAIN 辅助监督标定

PASS_TRAIN_ONLY_G5。两种子共 14 个状态、103 个组合、618 次虚拟 AdamW。首轮通过，联合系数为 1。SupCon 与空间监督固定权重分别为 8.461185825001134 和 46.65712946367829。206 份缓存和 84 次交换已独立核对。 [回执](../../results/pcss_phase9/engineering/G5_DECISION.json)

## PCSS-P9-OPS2-F04 · 标定归档接收端长路径修复

PASS_RECEIVER_RESUME。保留服务器已闭合的标定认领。Windows 改用同卷短暂存名，先前 464 个成员摘要保持一致，600 个成员独立恢复验真。无新增梯度、虚拟更新或正式调用。 [回执](../../results/pcss_phase9/engineering/G5_RECEIVE.json)

## PCSS-P9-DISABLED · 两个种子的 P0 与 SP 辅助关闭等价检查

PASS_WINDOWS_RECHECK。四次各 105 步合计 420 次工程更新。原生输入、共同数值字段和 U105 原生完整参数及 EMA 与各自 J0 Smoke 一致。辅助梯度均未激活，144 个归档成员通过二次复核。 [回执](../../results/pcss_phase9/engineering/DISABLED_01.json)

## PCSS-P9-J0-142 · 优化原生 Seed142 完整训练验收

PASS_H200_ARCHIVED。J0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 2/12。详见 Phase 9 目录 ARM_J0_142.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/J0_142_H200.json)

## PCSS-P9-OPS2-F03 · J0 Seed142 的 E005 通信故障及 E025 恢复核验

PASS_REPLAY_AUDIT。独立复核故障与恢复两份归档。前 105 步及 E000、E005 状态数值一致，E005 评价后 U106 与 Smoke、冷恢复一致。首段正式 525 次更新和 20 次评价，另计 105 次重放与 1 次恢复评价。操作细节见 OPERATIONS_V2.md。 [回执](../../results/pcss_phase9/engineering/REPLAY_formal_J0_142_025.json)

## PCSS-P9-J0-42 · 优化原生 Seed42 完整训练验收

PASS_H200_ARCHIVED。J0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 1/12。详见 Phase 9 目录 ARM_J0_42.md。科研比较遵守全矩阵验收条件。 [回执](../../results/pcss_phase9/engineering/J0_42_H200.json)

## PCSS-P9-OPS2-F02 · 首次 B1 轮转的进程占用检查中断与恢复

RECONCILED_NO_REPLAY。读取瞬时进程描述符发生权限异常。两份轮转已完成，第三份确认仍存在。保留中断意图，重新核查三次进程占用并按实际缺口重新准入，两张工单合计 6 份已验真 B1 副本。E026 已承接，零训练或评价重放。 [回执](../../results/pcss_phase9/engineering/ROTATION_FIRST.json)

## PCSS-P9-J0-42-E025 · 首个正式分段与评价隔离验收

PASS_WINDOWS_RECHECK。原生 Seed42 E001–E025 已闭合。525 步、20 次正式评价、6 个完整检查点，184 个成员独立恢复校验通过。E005 四次评价后 U106 与 Smoke、冷恢复一致。 [回执](../../results/pcss_phase9/engineering/J0_42_025.json)

## PCSS-P9-HISTORY-VAL · 三个限定 MASTER Standard 历史端点补证

PASS_WINDOWS_RECHECK。限定历史补证全部签收，逐图与原生排序证据已独立校验。三次额度已用完，禁止重复。正式 J0 Seed42 首段已派工，等待 E005 四次评价后 U106 验收。 [回执](../../results/pcss_phase9/engineering/LEGACY_VAL.json)

## PCSS-P9-J0-SMOKE · 双种子 YOLO11-Opt 原生 Smoke 与 U106 冷恢复

PASS_WINDOWS_RECHECK。两次 106 步 Smoke 和两次 E005 冷恢复各续一步均通过。共 214 次工程更新，未使用正式更新和评价。两种子正式 E005 评价后的 U106 仍需分别复核。 [回执](../../results/pcss_phase9/engineering/J0_RECOVERY.json)

## PCSS-P9-BRIDGE · 双种子历史 J0 短段等价验收

PASS_WINDOWS_RECHECK。两种子各完成 105 步历史配方等价验证。Windows 逐成员及完整状态复核通过，归档共 72 个成员。两个节点消耗 210 次工程调用，无正式更新、无评价。 [回执](../../results/pcss_phase9/engineering/LEGACY.json)

## PCSS-P9-OPS2-RESUME · 目标模式正式恢复与首次派工

AUTHORIZED_FIRST_CLAIM。用户已正式恢复 Goal Mode。两端恢复许可与首次认领一致。首次派工为 legacy_42，认领前累计 CPU 合成更新 30 次。日常重连复用既有许可，先检查双端在途任务。实验期间保持开机。 [回执](../../results/pcss_phase9/RESUME_01.json)

## PCSS-P9-OPS2-RECOVERY · 重启恢复、CPU 准入与任务清点

READY_FOR_USER_GOAL_RESUME。运维版本 OPS-2 生效，服务器保持开机。双端部署及 CPU 验收通过，累计 CPU 合成调用 30 次，正式训练 0/12，评价 0，队列 V3 认领 0/130。等待用户恢复目标模式后从 legacy_42 继续。 [回执](../../results/pcss_phase9/RESTART_01.json)

### 分段验收进展

按每臂最新的 H200 回执确认累计进度，进行中的节点以 Windows 签收目录与服务器进程为准。首臂 [J0 Seed42](ARM_J0_42.md) 已验真。服务器在 Windows 独立恢复和当时任务缺口核算后首次使用 B2。见[轮转明细](../../results/pcss_phase9/engineering/ROTATION_J0_42.json)。容量满足后停止历史清理。保留 `ledger/rotation` 和 `ledger/dispatch` 原件。等待自动衔接时避免另外建立 SSH 会话影响 /proc 占用核查。

### 执行记录与重连入口

用户已于北京时间 2026 年 12 月 24 日正式恢复目标模式。双端已有 GOAL_RESUMED.json。首次认领时间为 00 时 28 分 11 秒。服务器全程保持开机。遵守[最新服务器规则和最终九项核验](OPERATIONS_V2.md)。历史节点中的旧队列、计费、截止和中途停机要求均不得重新启用。

1. 由 Codex 从 Phase 9 独立工作树持续执行。先读项目状态、决策、历史方法、协议、[工程说明](ENGINEERING.md)及本页。使用 Windows Python 3.12 和原私有目录 `P9_ARCH`，复用此前离线环境。保留独立分支，禁止覆盖其他工作树。禁止访问 TEST 和论文仓库。
2. 当前已部署且通过 CPU 验收的源提交为 `e4e136d01d65b7a3fc901158049fbb72fb0f2196`。已签收的门禁为 `e4e136d01d65_1`，SHA256 为 `3b68ac51ea70376c855101207957aa16cd708b7ddc46168ad968c144b3b35e48`。后续仅补文档、索引和验收回执的提交不改变部署标识。不要使用旧失败版本或将文档提交号替换到门禁中。
3. 重连时核对源文件、OPS-2、QUEUE_V3、挂载和本次启动身份、容量、待接管进程和双端认领。以私有目录下的 ledger/dispatch、ledger/CURRENT.json、accepted 及服务器实际进程、CLAIM、HEARTBEAT 和 CLOSE 为准。不得重签旧证据。已有协调器存活时仅跟踪。确认协调器退出且使用本版部署时，按以下命令重连。

```powershell
python -B -u -m scripts.pcss_phase9.coordinator run e4e136d01d65b7a3fc901158049fbb72fb0f2196 --gate e4e136d01d65_1
```

首次启动时已记录真实恢复事件。常规重连不重复使用 `--goal-resumed`，优先接管已认领项。用户再次暂停时禁止新派工。不要为单价、累计时长、HOLD、等待或临时失联停机。

### 恢复时的工作清单

首次恢复时 V3 共包含两次历史短段、12 次 Smoke、12 次冷恢复、三次限定历史补证、四次辅助关闭等价检查、一次 TRAIN 标定及 96 个正式分段，具体依赖以队列为准。首次派工前六臂双种子均未训练，全部从 COCO 初始化。每臂八段，每段 25 轮。正式预算为 50,400 次调用和 1,920 次评价。分段验真、恢复与全臂校验必须闭合。完成全部训练后统一进行 K0–K10、来源和类别等分析、私有归档核验、中文报告及 Git 交付。服务器结项仅按九项条件审查。后续纯本地工作可在合规关机后继续。

## PCSS-P9-OPS2-F01 · 历史 AdamW 验收断言修复

PASS_LOCAL_REGRESSION。首次服务器 CPU 准入识别到构造器默认值与实际参数组混用。已修正验收条件并保留历史签名，27 项回归通过。累计 30 次 CPU 合成更新，GPU 未启动。 [回执](../../results/pcss_phase9/OFFLINE_04.json)

## PCSS-P9-OPS2 · 运维策略修订和本地回归

PASS_OFFLINE_OPS2。26 项通过。OPS-2 与 V1.1 独立绑定，生效队列 V3。实验期保持开机，无费用或累计时长准入门槛。等待用户恢复目标模式，未启动训练。 [回执](../../results/pcss_phase9/OFFLINE_03.json)

## PCSS-P9-G1D · 训练中断与跨臂完整性离线回归

PASS_OFFLINE_ONLY。19 项通过。覆盖两种子的 8,400 步历史输入摘要和 16 个模拟中断场景。累计 CPU 工程 18 次，GPU 端仍须独立准入。 [回执](../../results/pcss_phase9/OFFLINE_02.json)

## PCSS-P9-G1C · 跨平台队列和白名单离线恢复

PASS_WINDOWS_RESTORE。662 个成员及 48 份完整状态已恢复。130 个候选仍未清理。有效队列 V2 把四次退化检查全部置于共同标定之前。 [回执](../../results/pcss_phase9/RECOVERY_01.json)

## PCSS-P9-G1B · 标定与分段执行代码离线验证

PASS_OFFLINE_ONLY。13 项通过。以 QUEUE_V1 为准。累计本地工程调用 12 次，真实 GPU 验收与正式训练尚未开始。 [回执](../../results/pcss_phase9/OFFLINE_01.json)

## PCSS-P9-G1A · 本地数值与模块验收

PASS_CPU_COMPONENTS。核对七份历史状态及学习率时钟，双辅助头四种活跃组合和对比损失独立计算测试通过。尚无 GPU 验收。 [回执](../../results/pcss_phase9/NUMERIC.json)

## PCSS-P9-G0A · Phase 9 协议及历史身份

PASS_LOCAL_ARCHIVES。冻结六臂、双种子和资源上限。历史 J0 两包逐成员核验通过，三个既定 VAL 端点只验身份。 [回执](../../results/pcss_phase9/HISTORY.json)

## P9-00 协议冻结

已获六臂双种子授权，按[冻结协议](PROTOCOL.md)执行。独立分支 codex/pcss-phase9-yolo11-final-study。私有材料由 P9_ARCH 指向独立 Windows 目录。训练与评价尚未认领。
