# Project state

## PCSS-P9-FINAL · YOLO11n-seg 六臂双种子科研结题

COMPLETE_VAL_ONLY。12/12 条轨迹、96/96 段、130/130 个节点已验收。50,400 次有效更新、1,920 次正式评价、3 次历史补证和 110 个有效观测完整。K0 约 +9.725 个百分点。K3、K4、K7、K9 均值为负，K5、K6、K8 为条件正增量，K10 为正。A0 的双种子 Best 均值最高。仅限冻结 VAL。完整材料和恢复回执已在 Windows 验真，服务器已按授权发出最终关机命令，平台停费未核实。无待恢复训练。下一步为独立科研审查。 [中文科研总结](../docs/pcss_phase9/FINAL_REPORT.md)

[独立审查](../docs/pcss_phase9/GPT_REVIEW.md) · [复现与恢复](../docs/pcss_phase9/REPRODUCE.md) · [交付清单](../results/pcss_phase9/DELIVERY.json)

## P9-FINAL-OPS · 双端归档验真与专用实例最终关机审查

ARCHIVE_PASS_SSH_REFUSED。142 次尝试全部独立读回，492 份状态、1,920 份逐图输出及补证、故障和恢复材料验真通过。按 P9-OPS-2 与 P9-ENG-3 核对九项条件后，于北京时间 12 月 26 日 17:36:56 发出一次正常关机命令。远端断开，三次复查均拒绝连接，平台实例页和停止计费时间未独立核实。 [九项复核与实际状态](../results/pcss_phase9/engineering/FINAL_POWER.json)

## PCSS-P9-SP-142 · 定制 SupCon 与 PCSS-AN Seed142 完整训练验收

PASS_H200_ARCHIVED。SP_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 12/12。详见 Phase 9 目录 ARM_SP_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/SP_142_H200.json)

## P9-STORAGE-SP142 · 最后分段的系统盘准入复核

PASS_CAPACITY_RESTORED。轮转 130 个已验真历史副本后，原白名单已用尽。末次历史申请在形成清单前被拒绝，未发生删除。重新测得尚缺 638,019 字节，在核验完整 Windows 诊断副本后，仅移除 115,198,612 字节的 probe_001 私有编译缓存。未触及训练状态、源码或其他项目。三卷预计缺口归零。 [回执](../results/pcss_phase9/engineering/DIAGNOSTIC_CACHE.json)

## P9-RESUME-A0142 · Windows 重启后接管 A0 Seed142 末段

PASS_ORIGINAL_OWNER。Windows 在 A0 末段训练中重启。服务器后台监督器独立完成 525 步与 20 次评价。核实唯一认领及原始闭合清单后恢复传输，逐成员核验通过。未重复更新、评价或签发恢复许可。 [回执](../results/pcss_phase9/engineering/RESTART_A0_142.json)

## PCSS-P9-A0-142 · 定制 SupCon 与 A-only Seed142 完整训练验收

PASS_H200_ARCHIVED。A0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 11/12。详见 Phase 9 目录 ARM_A0_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/A0_142_H200.json)

## PCSS-P9-P0-142 · 独立 PCSS Seed142 完整训练验收

PASS_H200_ARCHIVED。P0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 10/12。详见 Phase 9 目录 ARM_P0_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/P0_142_H200.json)

## P9-NET-SP42 · 从 SP Seed42 末段原任务恢复归档

PASS_ORIGINAL_OWNER。Windows 六次重试后仍无法解析 SSH 域名，协调器退出，服务器监督器独立闭合。恢复时双端均为 105 个签收，唯一待验收任务已完成。按同一认领、闭合及成员清单哈希补签，零重训、零重评。后续读取与可重入传输延长网络退避，启动命令不重发。复核前 9 条正式轨迹共 72 段。 [回执](../results/pcss_phase9/engineering/NETWORK_SP42.json)

## PCSS-P9-SP-42 · 定制 SupCon 与 PCSS-AN Seed42 完整训练验收

PASS_H200_ARCHIVED。SP_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 9/12。详见 Phase 9 目录 ARM_SP_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/SP_42_H200.json)

## PCSS-P9-A0-42 · 定制 SupCon 与 A-only Seed42 完整训练验收

PASS_H200_ARCHIVED。A0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 8/12。详见 Phase 9 目录 ARM_A0_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/A0_42_H200.json)

## PCSS-P9-P0-42 · 独立 PCSS Seed42 完整训练验收

PASS_H200_ARCHIVED。P0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 7/12。详见 Phase 9 目录 ARM_P0_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/P0_42_H200.json)

## PCSS-P9-S1-142 · 定制区域 SupCon Seed142 完整训练验收

PASS_H200_ARCHIVED。S1_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 6/12。详见 Phase 9 目录 ARM_S1_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/S1_142_H200.json)

## PCSS-P9-S0-142 · 普通区域 SupCon Seed142 完整训练验收

PASS_H200_ARCHIVED。S0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 5/12。详见 Phase 9 目录 ARM_S0_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/S0_142_H200.json)

## PCSS-P9-S1-42 · 定制区域 SupCon Seed42 完整训练验收

PASS_H200_ARCHIVED。S1_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 4/12。详见 Phase 9 目录 ARM_S1_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/S1_42_H200.json)

## PCSS-P9-S0-42 · 普通区域 SupCon Seed42 完整训练验收

PASS_H200_ARCHIVED。S0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 3/12。详见 Phase 9 目录 ARM_S0_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/S0_42_H200.json)

## P9-M42 · 九项辅助 Smoke 及冷恢复全部签收

PASS_N2_SMOKE_COLD。独立复核 18 个节点及 502 行故障前缀，原九个故障点数值精确重现。新增 45 个 Smoke 观测点的实际联合反向与独立 VJP 完全一致。九个 U106 冷恢复完整状态均匹配。修正复核入口的无效导入后重跑审计，无新增训练。原十处阻塞均已恢复，保留原始失败。52/130 签收，余 78 个正式分段。 [回执](../results/pcss_phase9/engineering/N2_SMOKE.json)

## P9-M41 · 断流残留读取进程与空间轮转复核

PASS_ROTATION_REVIEW。一项轮转在生成清单前因旧 SSH 的 tar 仍持有句柄而拒绝，零删除。已核验旧导出的独立归档、进程出生标识、只读成员、停滞偏移与阻塞状态，仅结束该 tar。后续分组带传输超时。累计复核 A 类预编译头 7、B1 成员 440、B2 成员 31，另记共享内存预取文件。P0 Seed42 冷恢复签收，累计 42/130。 [回执](../results/pcss_phase9/engineering/ROTATION_M41.json)

## P9-M38 · P0 Seed42 断流后复核与接续传输

PASS_ARCHIVE_RECONNECT。SSH 在服务端闭合后传输中断，保留故障原始日志与 CLOSE。归档改为分组重连，复用前重新核验每个已收成员，并限制传输错误输出。P0 Seed42 原 Smoke 已签收，未增加训练或评价调用。49 项回归通过。 [回执](../results/pcss_phase9/OFFLINE_M38.json)

## P9-M37 · S1 Seed142 第二段恢复和观测补采

PASS_E050_ARCHIVED。U946 至 U1039 的 94 步与原日志数值逐步一致，U1040 精确重现旧误差且独立加权 VJP 完全匹配。原 16 次评价和 E030 至 E045 检查点逐项同哈希，完成余下 11 步与 4 次评价。完整第二段归档签收。累计 34/130，18/96，2/12。后续资源准入遇到真实内存缺口时优先对有已验真副本的已关闭文件作只读页缓存回收提示，原文件不变。47 项回归通过。 [回执](../results/pcss_phase9/engineering/N2_U1040.json)

## P9-M35 · 恢复时隔离归档复制与 TRAIN 读取

PASS_PREFIX_REHEARSAL。一次资源认领前拒绝及一次归档复制被训练读取策略拒绝，均为零更新零评价。保留原故障与日志。监督器在训练子进程退出后按白名单复制并检验，Windows 演练复现 420 行前缀、94 行待重放日志和 76 个归档成员，拒绝额外路径。45 项回归通过。仅对实际系统盘缺口开放六个已关闭 Smoke 的可重建 GNU 预编译头，各有逐件验真副本，保留原输入、日志及模型。 [回执](../results/pcss_phase9/OFFLINE_M35.json)

## P9-M34 · AMP 计算路径与联合梯度验收修订

PASS_N2_QUALIFICATION。六组隔离 GPU 诊断完成，未调用 AdamW 或评价器。A 与 D、A 与 F 全部一致，复现旧域误差。G5 五分量 U1 损失与梯度哈希一致。45 项离线测试通过。P9-N2 以独立联合梯度严格验收并持续记录旧误差。原失败不改签，保留有效轨迹，按闭合边界重新认领。详见 docs/pcss_phase9/NUMERICAL_V2.md。 [回执](../results/pcss_phase9/OFFLINE_M34.json)

## PCSS-P9-ISOLATION · 故障输入、分域误差与末端求和复核

HOLD_UNCHANGED。10 次故障的 TRAIN 输入指纹一致。S1 种子 142 在 U1040 的原生重构误差平方中 Backbone 占 99.6483%。种子 142 的 U1 缓存上，三种空间方法的 P3 末端求和精度差异小于 0.00000325%。尚无法确定联合反向偏差根因。全队列已签收 33 / 130 个节点，无独立可执行项。U1040 未获重放许可。 [回执](../results/pcss_phase9/engineering/FAILURE_ISOLATION.json)

## PCSS-P9-S1-142-U1040 · 正式梯度重构失败与全队列双端复核

HOLD_FORMAL_GRADIENT_L2。S1 种子 142 于 U1040 观测后、更新前停止。E025 已签收，E045 有完整状态，U1039 为最后一次更新。正式 9,439 次、诊断 6 次已记账。全队列已签收 33 个，直接 HOLD 10 个，下游 87 个，独立可执行 0 个。服务器保持开机。[集中审查材料](pcss_phase9/NUMERICAL_HOLD.md)列出分域判据、观测缺口及恢复预算。 [回执](../results/pcss_phase9/engineering/HOLD_U1040.json)

## PCSS-P9-PREFLIGHT-050 · S1 种子 142 第二段认领前内存拒绝复核

REJECTED_BEFORE_CLAIM_RECOVERED。监督器在认领前拒绝首个请求，未产生计算。Windows 补充同口径复测，独立回归 21 项通过，按实际缺口处理 13 份 A 类缓存后恢复 E025 边界任务。 [回执](../results/pcss_phase9/engineering/REJECTED_formal_S1_142_050_1798074054822218500.json)

## PCSS-P9-SMOKE-AUDIT · 十项辅助 Smoke 与 G5 首步限值独立复算

HOLD_9_PASS_1。S1 种子 142 通过 Smoke 和冷恢复。九项在更新前触发 L2 保护，工程账本 1,483 / 2,500。种子 142 首步 37 项限值与归档梯度独立复算一致。详见实验目录内 NUMERICAL_HOLD.md。未重试或改变权重。 [回执](../results/pcss_phase9/engineering/SMOKE_L2.json)

## PCSS-P9-HOLD-SP-142 · SP Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，p3 误差 5.42254 超过 3.64605。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_SP_142.json)

## PCSS-P9-HOLD-A0-142 · A0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，p3 误差 5.36899 超过 3.64536。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_A0_142.json)

## PCSS-P9-HOLD-P0-142 · P0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U1 更新前停止，neck 误差 6.07137 超过 5.92330，p3 误差 5.41176 超过 3.27072。已发生 0 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_P0_142.json)

## PCSS-P9-HOLD-SP-42 · SP Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 42.9250 超过 14.5480，native 误差 43.1105 超过 17.9837。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_SP_42.json)

## PCSS-P9-HOLD-A0-42 · A0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 35.7883 超过 8.28013，native 误差 36.3284 超过 11.2606，other 误差 5.25723 超过 5.13244。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_A0_42.json)

## PCSS-P9-HOLD-P0-42 · P0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U64 更新前停止，backbone 误差 37.7244 超过 8.67810，native 误差 38.0035 超过 11.2494。已发生 63 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_P0_42.json)

## PCSS-P9-AUX-S1-142 · S1 Seed142 Smoke 与冷恢复核验

PASS_WINDOWS_RECHECK。连续 Smoke 106 步，通过预定分域重构检查。从 E005 冷恢复的 U106 完整数值状态相同。工程更新共 107 次，Windows 二次验真 56 个成员。 [回执](../results/pcss_phase9/engineering/AUX_S1_142.json)

## PCSS-P9-HOLD-S0-142 · S0 Seed142 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U106 更新前停止，backbone 误差 8.60033 超过 4.35680，native 误差 8.60672 超过 6.20668。已发生 105 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_S0_142.json)

## PCSS-P9-HOLD-S1-42 · S1 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U105 更新前停止，backbone 误差 5.97308 超过 5.20152。已发生 104 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_S1_42.json)

## PCSS-P9-HOLD-S0-42 · S0 Seed42 Smoke 梯度重构未通过

HOLD_GRADIENT_L2。U105 更新前停止，backbone 误差 5.63207 超过 4.02478，native 误差 5.65187 超过 5.59907。已发生 104 次工程更新。锁定该次 Smoke、冷恢复和对应正式分段，保留未通过的原始证据。独立任务继续。 [回执](../results/pcss_phase9/engineering/HOLD_smoke_S0_42.json)

## PCSS-P9-G5 · 两种子共享的 TRAIN 辅助监督标定

PASS_TRAIN_ONLY_G5。两种子共 14 个状态、103 个组合、618 次虚拟 AdamW。首轮通过，联合系数为 1。SupCon 与空间监督固定权重分别为 8.461185825001134 和 46.65712946367829。206 份缓存和 84 次交换已独立核对。 [回执](../results/pcss_phase9/engineering/G5_DECISION.json)

## PCSS-P9-OPS2-F04 · 标定归档接收端长路径修复

PASS_RECEIVER_RESUME。保留服务器已闭合的标定认领。Windows 改用同卷短暂存名，先前 464 个成员摘要保持一致，600 个成员独立恢复验真。无新增梯度、虚拟更新或正式调用。 [回执](../results/pcss_phase9/engineering/G5_RECEIVE.json)

## PCSS-P9-DISABLED · 两个种子的 P0 与 SP 辅助关闭等价检查

PASS_WINDOWS_RECHECK。四次各 105 步合计 420 次工程更新。原生输入、共同数值字段和 U105 原生完整参数及 EMA 与各自 J0 Smoke 一致。辅助梯度均未激活，144 个归档成员通过二次复核。 [回执](../results/pcss_phase9/engineering/DISABLED_01.json)

## PCSS-P9-J0-142 · 优化原生 Seed142 完整训练验收

PASS_H200_ARCHIVED。J0_142 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 2/12。详见 Phase 9 目录 ARM_J0_142.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/J0_142_H200.json)

## PCSS-P9-OPS2-F03 · J0 Seed142 的 E005 通信故障及 E025 恢复核验

PASS_REPLAY_AUDIT。独立复核故障与恢复两份归档。前 105 步及 E000、E005 状态数值一致，E005 评价后 U106 与 Smoke、冷恢复一致。首段正式 525 次更新和 20 次评价，另计 105 次重放与 1 次恢复评价。操作细节见 OPERATIONS_V2.md。 [回执](../results/pcss_phase9/engineering/REPLAY_formal_J0_142_025.json)

## PCSS-P9-J0-42 · 优化原生 Seed42 完整训练验收

PASS_H200_ARCHIVED。J0_42 完成八段、200 轮、4,200 次正式更新、41 个完整状态和 160 次评价。独立复核通过。已完成 1/12。详见 Phase 9 目录 ARM_J0_42.md。科研比较遵守全矩阵验收条件。 [回执](../results/pcss_phase9/engineering/J0_42_H200.json)

## PCSS-P9-OPS2-F02 · 首次 B1 轮转的进程占用检查中断与恢复

RECONCILED_NO_REPLAY。读取瞬时进程描述符发生权限异常。两份轮转已完成，第三份确认仍存在。保留中断意图，重新核查三次进程占用并按实际缺口重新准入，两张工单合计 6 份已验真 B1 副本。E026 已承接，零训练或评价重放。 [回执](../results/pcss_phase9/engineering/ROTATION_FIRST.json)

## PCSS-P9-J0-42-E025 · 首个正式分段与评价隔离验收

PASS_WINDOWS_RECHECK。原生 Seed42 E001–E025 已闭合。525 步、20 次正式评价、6 个完整检查点，184 个成员独立恢复校验通过。E005 四次评价后 U106 与 Smoke、冷恢复一致。 [回执](../results/pcss_phase9/engineering/J0_42_025.json)

## PCSS-P9-HISTORY-VAL · 三个限定 MASTER Standard 历史端点补证

PASS_WINDOWS_RECHECK。限定历史补证全部签收，逐图与原生排序证据已独立校验。三次额度已用完，禁止重复。正式 J0 Seed42 首段已派工，等待 E005 四次评价后 U106 验收。 [回执](../results/pcss_phase9/engineering/LEGACY_VAL.json)

## PCSS-P9-J0-SMOKE · 双种子 YOLO11-Opt 原生 Smoke 与 U106 冷恢复

PASS_WINDOWS_RECHECK。两次 106 步 Smoke 和两次 E005 冷恢复各续一步均通过。共 214 次工程更新，未使用正式更新和评价。两种子正式 E005 评价后的 U106 仍需分别复核。 [回执](../results/pcss_phase9/engineering/J0_RECOVERY.json)

## PCSS-P9-BRIDGE · 双种子历史 J0 短段等价验收

PASS_WINDOWS_RECHECK。两种子各完成 105 步历史配方等价验证。Windows 逐成员及完整状态复核通过，归档共 72 个成员。两个节点消耗 210 次工程调用，无正式更新、无评价。 [回执](../results/pcss_phase9/engineering/LEGACY.json)

## PCSS-P9-OPS2-RESUME · 目标模式正式恢复与首次派工

AUTHORIZED_FIRST_CLAIM。用户已正式恢复 Goal Mode。两端恢复许可与首次认领一致。首次派工为 legacy_42，认领前累计 CPU 合成更新 30 次。日常重连复用既有许可，先检查双端在途任务。实验期间保持开机。 [回执](../results/pcss_phase9/RESUME_01.json)

## PCSS-P9-OPS2-RECOVERY · 重启恢复、CPU 准入与任务清点

READY_FOR_USER_GOAL_RESUME。运维版本 OPS-2 生效，服务器保持开机。双端部署及 CPU 验收通过，累计 CPU 合成调用 30 次，正式训练 0/12，评价 0，队列 V3 认领 0/130。等待用户恢复目标模式后从 legacy_42 继续。 [回执](../results/pcss_phase9/RESTART_01.json)

## PCSS-P9-OPS2-F01 · 历史 AdamW 验收断言修复

PASS_LOCAL_REGRESSION。首次服务器 CPU 准入识别到构造器默认值与实际参数组混用。已修正验收条件并保留历史签名，27 项回归通过。累计 30 次 CPU 合成更新，GPU 未启动。 [回执](../results/pcss_phase9/OFFLINE_04.json)

## PCSS-P9-OPS2 · 运维策略修订和本地回归

PASS_OFFLINE_OPS2。26 项通过。OPS-2 与 V1.1 独立绑定，生效队列 V3。实验期保持开机，无费用或累计时长准入门槛。等待用户恢复目标模式，未启动训练。 [回执](../results/pcss_phase9/OFFLINE_03.json)

## PCSS-P9-G1D · 训练中断与跨臂完整性离线回归

PASS_OFFLINE_ONLY。19 项通过。覆盖两种子的 8,400 步历史输入摘要和 16 个模拟中断场景。累计 CPU 工程 18 次，GPU 端仍须独立准入。 [回执](../results/pcss_phase9/OFFLINE_02.json)

## PCSS-P9-G1C · 跨平台队列和白名单离线恢复

PASS_WINDOWS_RESTORE。662 个成员及 48 份完整状态已恢复。130 个候选仍未清理。有效队列 V2 把四次退化检查全部置于共同标定之前。 [回执](../results/pcss_phase9/RECOVERY_01.json)

## PCSS-P9-G1B · 标定与分段执行代码离线验证

PASS_OFFLINE_ONLY。13 项通过。以 QUEUE_V1 为准。累计本地工程调用 12 次，真实 GPU 验收与正式训练尚未开始。 [回执](../results/pcss_phase9/OFFLINE_01.json)

## PCSS-P9-G1A · 本地数值与模块验收

PASS_CPU_COMPONENTS。核对七份历史状态及学习率时钟，双辅助头四种活跃组合和对比损失独立计算测试通过。尚无 GPU 验收。 [回执](../results/pcss_phase9/NUMERIC.json)

## PCSS-P9-G0A · Phase 9 协议及历史身份

PASS_LOCAL_ARCHIVES。冻结六臂、双种子和资源上限。历史 J0 两包逐成员核验通过，三个既定 VAL 端点只验身份。 [回执](../results/pcss_phase9/HISTORY.json)

## PCSS-P8-G9 · Phase 8 最终科研收口

PASS_G9_CLOSED。八臂已完成，27,300 步、1,040 评价、268 状态、520 预测。K1 −0.676、K3 +0.270、K4 +1.355、K5 −1.085 pp。保留 COCO 原生主基线，Box 列为候选。停止当前配方搜索。 [记录](pcss_phase8/FINAL.md)

## PCSS-P8-00C2 · 五项配对的 TRAIN 冻结表征

PASS_TRAIN_READOUT。新增 38 个独立状态，累计 54 个、293 秒。K3 Last 的 P3 宏 F1 提高 0.894 pp，VAL Mask AP 降低 1.089 pp。 [记录](pcss_phase8/MATCHED_PROBE.md)

## PCSS-P8-C02 · box SupCon H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E155 为 45.76298%，Last 42.55839%，末六点 43.71454%，去 Tip 40.67348%。与 B02 的 4,200 批共同监督一致，K4 均差 +1.35483 pp，K5 均差 −1.08481 pp。最后一臂保留服务器副本。 [记录](pcss_phase8/C02.md)

## PCSS-P8-B02 · polygon SupCon H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E145 为 43.17110%，Last 41.44188%，末六点 41.82181%，去 Tip 39.29961%。K3 Best 双种子均差 +0.27003 pp，方向相反，末六点差 −1.29557 pp，未过复验门槛。 [记录](pcss_phase8/B02.md)

## PCSS-P8-C01 · box SupCon H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E190 为 44.36467%，Last 43.07291%，末六点 43.62375%，去 Tip 41.25045%。与 B01 的 4,200 批共同监督一致，U4200 P3 比率 1.393，联合裁剪 10，无跳步。 [记录](pcss_phase8/C01.md)

## PCSS-P8-B01 · polygon SupCon H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E145 为 44.78694%，Last 41.97775%，末六点 41.86603%，去 Tip 40.45699%。首次 U1 观测器中止，零更新零评价，从原 E000 恢复一次，11 个观测位置已核验。 [记录](pcss_phase8/B01.md)

## PCSS-P8-00D-C · 双种子共同梯度标定

PASS_G3_C。112 组合、224 次虚拟 AdamW，冻结共同系数 1.1262153102538146。所有常规格完整，最差中位投影损失 1.83934%，无需减半。 [记录](pcss_phase8/CALIBRATION.md)

## PCSS-P8-00D-S · COCO J0 三路径等价

PASS_G3_S。双种子 U106、真实 U3991 和 E200 通过 Windows 独立核验。含工程中止累计等价 1,182 步。 [记录](pcss_phase8/J0_MATCHED.md)

## PCSS-P8-A04 · COCO U32 F50 Seed142

PASS_G8_ARCHIVE。1,050 步与 40 次正式评价通过。MASTER E030 为 44.28739%，Last 43.71176%，末六点 43.65752%，去 Tip 40.60195%。起点 A02 E160，K2 种子方向相反。 [记录](pcss_phase8/A04.md)

## PCSS-P8-A03 · COCO U32 F50 Seed42

PASS_G8_ARCHIVE。1,050 步与 40 次正式评价通过。MASTER E015 为 43.23621%，Last 43.42163%，末六点 42.85971%，去 Tip 39.93391%。起点 A01 E170，按联合 Fitness 取点。 [记录](pcss_phase8/A03.md)

## PCSS-P8-K1 · DINO 固定前缀配对与初始化决策

COCO_FROZEN。DINO−COCO 的双种子 Best 均值 −0.67649 pp，方向相反。末六点 −0.40093 pp，去 Tip −0.87382 pp。预先冻结 COCO 为全程 SupCon 两臂共同起点。 [记录](pcss_phase8/INITIALIZATION.md)

## PCSS-P8-A02 · COCO U32 H200 Seed142

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E160 为 43.70741%，Last 42.68584%，末六点 43.00658%，去 Tip 39.26531%。E160 作为 A04 父状态。 [记录](pcss_phase8/A02.md)

## PCSS-P8-A01 · COCO U32 H200 Seed42

PASS_G8_ARCHIVE。4,200 步与 160 次正式评价通过。MASTER E170 为 43.71058%，Last 42.91140%，末六点 43.27241%，去 Tip 39.10817%。保留 E170 父状态和八个日程状态，初始化未选定。 [记录](pcss_phase8/A01.md)

## PCSS-P8-00D-H · 双初始化配对及历史 U32 资格

PASS_G3_H。双种子仅变化 126 个前缀键，718 个非前缀键一致。E000、前 105 步、E005 和 U106 恢复通过。214 次工程更新，历史新增推理为零。 [记录](pcss_phase8/U32_EQUIVALENCE.md)

## PCSS-P8-00D-M · 双种子 TRAIN 供数和逐实例身份重放

PASS_G2_N_M。两条 4,200 批轨迹与历史摘要一致，U3991 正确关闭 Mosaic。共同有效实例为 456,558 和 456,243，空监督批为零，标定名单已冻结。 [记录](pcss_phase8/REPLAY.md)

## PCSS-P8-00D-F · 历史原生 F50 运行时等价

PASS_G3_F。F01、F03 各 107 次工程更新通过，起点、短段、评价前整状态及 U106 恢复一致。 [记录](pcss_phase8/F50_EQUIVALENCE.md)

## PCSS-P8-00C · 历史 U32 与微调 TRAIN 冻结读出

PASS_TRAIN_READOUT。16 状态，90 秒，P3 类别读出与 cv2 前景质量方向可分离。仅作机制分析。 [记录](pcss_phase8/TRAIN_PROBE.md)

## PCSS-P8-00B · 历史评价及来源组工作点

PASS_H4_OFFLINE。240 份历史预测，12 个 MASTER 端点及四个工作点。留出组 FP 预算存在偏移，新增历史推理为零。 [记录](pcss_phase8/HISTORY.md)

## PCSS-P8-00A-H2 · 历史完整状态 CPU 核验

PASS_H2_CPU。六臂共 126 个状态，四个 F50 父矩与原生模型一致。运行时等价待验。 [记录](pcss_phase8/HISTORY.md)

## PCSS-P8-00P · PCSS 历史归档复用审计

AUDIT_ONLY。八包验真，Seed42 旧 C 臂缺原生 AdamW 签名。保留条件复用，未开放条件池。 [记录](pcss_phase8/PCSS_REUSE_AUDIT.md)

## PCSS-P8-00A-G0 · Phase 8 基线与保护验收

PASS_G0_H1。历史内容及训练输入封存通过，六个包逐成员验真。仅重启挂载号变化，未轮转历史文件。 [记录](pcss_phase8/G0.md)

## PCSS-P7-FINAL · Phase 7 科研交付及最终验收

PASS_PHASE7_COMPLETE。24 个正式任务共 69,000 步，监督 28.072 小时。推荐 U32 纯微调，双种子 VAL Best 44.541%。阶段式 SupCon 保留检出工作点价值，三条修复路线未显示稳定主增益。210 个归档包和在服保护验收通过，正式名额用完。 [记录](pcss_phase7/FINAL_REPORT.md)

## PCSS-P7-F04-FORMAL01 · F04 Seed142 U32 阶段式 SupCon F50

PASS_FULL_PAIRED_MIXED。阶段式 SupCon 第二种子 Best/Last 为 −0.163/−0.028 pp，93 FP 内两个种子均多 4 TP，主指标无稳定改善。 [记录](pcss_phase7/F04_RESULT.md)

## PCSS-P7-F04-SMOKE01 · F04 U32-SUPCON-142 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/F04_SMOKE01.md)

## PCSS-P7-F04-L101 · F04 U32-SUPCON-142 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/F04_L101.md)

## PCSS-P7-F03-FORMAL01 · F03 Seed142 U32 纯微调 F50

PASS_FULL_CONTROL。Seed142 纯微调 Best 43.902%，相对 R01 为 +1.726 pp，125 TP 下 FP 从 17 降至 10。 [记录](pcss_phase7/F03_RESULT.md)

## PCSS-P7-F03-SMOKE01 · F03 U32-CONT-142 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/F03_SMOKE01.md)

## PCSS-P7-F03-L101 · F03 U32-CONT-142 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/F03_L101.md)

## PCSS-P7-F02-FORMAL01 · F02 Seed42 U32 阶段式 SupCon F50

PASS_FULL_PAIRED_MIXED。F02 对 F01 的 Best/Last 为 +0.066/−1.187 pp，Corrosion Best +3.270 pp，固定阈值该类 TP 不变。 [记录](pcss_phase7/F02_RESULT.md)

## PCSS-P7-F02-SMOKE01 · F02 U32-SUPCON-42 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/F02_SMOKE01.md)

## PCSS-P7-F02-L101 · F02 U32-SUPCON-42 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/F02_L101.md)

## PCSS-P7-F01-FORMAL01 · F01 Seed42 U32 纯微调 F50

PASS_FULL_CONTROL。U32 Seed42 的纯微调 Best 45.181%，相对 B02 为 +1.292 pp，AP75 提高而固定阈值少 3 个 TP。 [记录](pcss_phase7/F01_RESULT.md)

## PCSS-P7-F01-SMOKE01 · F01 U32-CONT-42 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/F01_SMOKE01.md)

## PCSS-P7-F01-L101 · F01 U32-CONT-42 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/F01_L101.md)

## PCSS-P7-R04-FORMAL01 · R04 AN 第二下游种子 H200

PASS_FULL_PAIRED_NEGATIVE。AN 对 A-only 为 −4.867 pp，与首种子异向。相对原 J0 两种子均负，不推荐当前差分初始化。 [记录](pcss_phase7/R04_RESULT.md)

## PCSS-P7-R04-SMOKE01 · R04 D02N-142 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/R04_SMOKE01.md)

## PCSS-P7-R04-L101 · R04 D02N-142 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/R04_L101.md)

## PCSS-P7-R03-FORMAL01 · R03 A-only 第二下游种子 H200

PASS_FULL_CONTROL。Seed142 A-only 对 T06 的 Best/Last 为 +1.917/+1.331 pp，和 Seed42 方向相反。保留整组对照。 [记录](pcss_phase7/R03_RESULT.md)

## PCSS-P7-R03-SMOKE01 · R03 D02A-142 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/R03_SMOKE01.md)

## PCSS-P7-R03-L101 · R03 D02A-142 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/R03_L101.md)

## PCSS-P7-POOL-02 · 第二批配对复验与最终预算冻结

PASS_L0。补齐 D02 下游 Seed142 与 U32 起点的双种子 F50，合计预留 12,600 步。不追加预训练或超额复验。 [记录](pcss_phase7/POOL_02.md)

## PCSS-P7-R02-FORMAL01 · R02 配方桥接 H200

PASS_FULL_BRIDGE。R02 对 T02 的 Best/Last 为 +5.939/+6.447 pp，固定阈值 FP 由 131 降至 76。Best 仍低于完整 U32 1.840 pp。 [记录](pcss_phase7/R02_RESULT.md)

## PCSS-P7-R02-SMOKE01 · R02 A0-U32-OPT SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/R02_SMOKE01.md)

## PCSS-P7-R02-L101 · R02 A0-U32-OPT L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/R02_L101.md)

## PCSS-P7-R01-FORMAL01 · R01 官方 U32 Seed142 H200 复验

PASS_FULL_REPLICATION。U32 Seed142 对 T06 的 Best +8.121 pp，Last +6.986 pp。固定阈值多 33 TP、少 35 FP，两种子同向。 [记录](pcss_phase7/R01_RESULT.md)

## PCSS-P7-R01-SMOKE01 · R01 U32-142 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/R01_SMOKE01.md)

## PCSS-P7-R01-L101 · R01 U32-142 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/R01_L101.md)

## PCSS-P7-D03-FORMAL01 · D03 可信局部语义负监督 H200

PASS_FULL_NO_RETEST。局部负监督对 T02 的 Best −2.925 pp，Corrosion +5.654 pp，Burn −3.481 pp。3,574 步有效，未满足追加对照门槛。 [记录](pcss_phase7/D03_RESULT.md)

## PCSS-P7-D03-SMOKE01 · D03 LOCAL-CF SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/D03_SMOKE01.md)

## PCSS-P7-D03-L101 · D03 LOCAL-CF L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 6 步。未使用 VAL。 [记录](pcss_phase7/D03_L101.md)

## PCSS-P7-D02N-FORMAL01 · D02N 配对差分空间预训练下游 H200

PASS_REVIEW_POOL。D02N 对 D02A 的 Best +1.786 pp、Last +1.929 pp，整体对 T02 仍低 2.490 pp。保留第二种子匹配对照资格。 [记录](pcss_phase7/D02N_RESULT.md)

## PCSS-P7-D02N-SMOKE01 · D02N AN-J0 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/D02N_SMOKE01.md)

## PCSS-P7-D02N-L101 · D02N AN-J0 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/D02N_L101.md)

## PCSS-P7-D02A-FORMAL01 · D02A 单图空间预训练下游 H200

PASS_MATCHED_CONTROL。A-only 对 T02 的 Best −4.276 pp，去 Tip −1.801 pp，末六点 −3.314 pp。保留为 D02N 匹配对照。 [记录](pcss_phase7/D02A_RESULT.md)

## PCSS-P7-D02A-SMOKE01 · D02A A-J0 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/D02A_SMOKE01.md)

## PCSS-P7-D02A-L101 · D02A A-J0 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/D02A_L101.md)

## PCSS-P7-D02-PROBE01 · D02 单图 A 冻结读出 PROBE 01

PASS_D02_TRAIN_AUDIT。单图 A 读出完成 3 组配对。共 32 个状态与层组合，其中 0 个临界、0 个不可估计。未新增正式更新。 [记录](pcss_phase7/D02_PROBE01.md)

## PCSS-P7-D02NP-FORMAL01 · D02NP 配对差分空间预训练 FORMAL 01

PASS_UPSTREAM_ARCHIVE。完成一次 P2000 和 21 个正式恢复状态验收。Q1 共 10,736 次区域曝光，A 前向 63,640 图次，N 前向 9,844 图次。迁移 500 项原生状态。 [记录](pcss_phase7/D02NP_FORMAL01.md)

## PCSS-P7-D02NP-SMOKE01 · D02NP 配对差分空间预训练 SMOKE 01

PASS_SMOKE。完成 3 次 Smoke 更新，从 U2 恢复后重演 U3 一致。正式导入已拒绝 Smoke 前缀。 [记录](pcss_phase7/D02NP_SMOKE01.md)

## PCSS-P7-D02NP-L101 · D02NP 配对差分空间预训练 L1 01

PASS_L1。U4、U21、U355、U2129 四个真实批次通过梯度和状态检查，AdamW 更新数为 0。 [记录](pcss_phase7/D02NP_L101.md)

## PCSS-P7-D02AP-FORMAL01 · D02AP 异常图 A 空间预训练 FORMAL 01

PASS_UPSTREAM_ARCHIVE。完成一次 P2000 和 21 个正式恢复状态验收。Q1 共 10,736 次区域曝光，A 前向 63,640 图次，N 前向 0 图次。迁移 500 项原生状态。 [记录](pcss_phase7/D02AP_FORMAL01.md)

## PCSS-P7-B03-FORMAL01 · B03 融合 P3 蒸馏下游 H200

PASS_FULL_NO_RETEST。融合 P3 蒸馏对 T02 的 Best −0.401 pp，Last +0.618 pp。125 TP 时 FP 由 66 增至 84。未达复验条件。 [记录](pcss_phase7/B03_RESULT.md)

## PCSS-P7-D02AP-SMOKE01 · D02AP 异常图 A 空间预训练 SMOKE 01

PASS_SMOKE。完成 3 次 Smoke 更新，从 U2 恢复后重演 U3 一致。正式导入已拒绝 Smoke 前缀。 [记录](pcss_phase7/D02AP_SMOKE01.md)

## PCSS-P7-D02AP-L101 · D02AP 异常图 A 空间预训练 L1 01

PASS_L1。U4、U21、U355、U2129 四个真实批次通过梯度和状态检查，AdamW 更新数为 0。 [记录](pcss_phase7/D02AP_L101.md)

## PCSS-P7-B03-SMOKE01 · B03 DINO-P3-J0 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/B03_SMOKE01.md)

## PCSS-P7-B03-L101 · B03 DINO-P3-J0 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/B03_L101.md)

## PCSS-P7-B03P-FORMAL01 · B03P 融合 P3 蒸馏 FORMAL 01

PASS_UPSTREAM_ARCHIVE。完成一次 P2000 和 21 个正式恢复状态验收。固定 560 教师，64,000 次图像曝光，迁移融合 P3 及前序层的 348 项原生状态。 [记录](pcss_phase7/B03P_FORMAL01.md)

## PCSS-P7-B03P-SMOKE01 · B03P 融合 P3 蒸馏 SMOKE 01

PASS_SMOKE。完成 3 次 Smoke 更新，从 U2 恢复后重演 U3 一致。正式导入已拒绝 Smoke 前缀。 [记录](pcss_phase7/B03P_SMOKE01.md)

## PCSS-P7-B03P-L101 · B03P 融合 P3 蒸馏 L1 01

PASS_L1。使用固定 560 教师与 32 张 TRAIN 图像，验证单步更新和梯度。未占用正式名额。 [记录](pcss_phase7/B03P_L101.md)

## PCSS-P7-S04-FORMAL01 · S04 Seed142 阶段式 SupCon F50

PASS_FULL_MATCHED_F50。Seed142 配对 Best、Last、末六点分别 −0.373、−0.387、−0.560 pp。双种子平均 Best −0.058 pp，末六点接近零。 [记录](pcss_phase7/S04_RESULT.md)

## PCSS-P7-S03-FORMAL01 · S03 Seed142 无辅助 F50

PASS_FULL_MATCHED_CONTROL。Seed142 无辅助微调 Best 35.404%，Last 34.290%。保留完整配方与原生时钟，作为 S04 对照。 [记录](pcss_phase7/S03_RESULT.md)

## PCSS-P7-S04-SMOKE01 · S04 S-UP SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/S04_SMOKE01.md)

## PCSS-P7-S03-SMOKE01 · S03 S-CTRL SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/S03_SMOKE01.md)

## PCSS-P7-S02-FORMAL01 · S02 Seed42 阶段式 SupCon F50

PASS_FULL_MATCHED_F50。Seed42 阶段式 SupCon 相对匹配对照 Best、Last、末六点分别 +0.258、+1.182、+0.550 pp。关键类固定命中未增加。 [记录](pcss_phase7/S02_RESULT.md)

## PCSS-P7-S01-FORMAL01 · S01 Seed42 无辅助 F50

PASS_FULL_MATCHED_CONTROL。Seed42 匹配对照完成 1,050 步，原生 AdamW 3675 至 4725。MASTER Best 35.652%，Last 35.089%。 [记录](pcss_phase7/S01_RESULT.md)

## PCSS-P7-D01-FORMAL01 · D01 阶段性 PCSS J2 H200

PASS_FULL_NO_RETEST。阶段性 PCSS 相对全程 T05 提升 3.243 pp，相对无 PCSS 的 T04 低 0.515 pp。实际介入 1537 步，窗口复验关闭。 [记录](pcss_phase7/D01_RESULT.md)

## PCSS-P7-B04-FORMAL01 · Small J0 H200 及局部精度例外

PASS_REPAIRED_REVIEW_POOL。Small 在局部数值修复后相对历史 COCO Nano 高 1.757 pp，去 Tip 高 0.148 pp，Burn 低 5.558 pp。原精度失败单列。 [记录](pcss_phase7/B04_RESULT.md)

## PCSS-P7-S04-L101 · S04 S-UP L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/S04_L101.md)

## PCSS-P7-S03-L101 · S03 S-CTRL L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/S03_L101.md)

## PCSS-P7-S02-SMOKE01 · S02 S-UP SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/S02_SMOKE01.md)

## PCSS-P7-S02-L101 · S02 S-UP L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/S02_L101.md)

## PCSS-P7-S01-SMOKE01 · S01 S-CTRL SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/S01_SMOKE01.md)

## PCSS-P7-S01-L101 · S01 S-CTRL L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/S01_L101.md)

## PCSS-P7-D01-SMOKE01 · D01 PCSS-W SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/D01_SMOKE01.md)

## PCSS-P7-D01-L101 · D01 PCSS-W L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/D01_L101.md)

## PCSS-P7-B05-FORMAL01 · B05 P2 J0 H200

PASS_FULL_NO_RETEST。P2 相对 T02 的 MASTER Best、Last、末六点分别为 −2.517、−1.618、−2.283 pp。Corrosion 局部改善，Burn 误报上升。关闭复验。 [记录](pcss_phase7/B05_RESULT.md)

## PCSS-P7-B04-REPAIR02 · Small 续训包重复验证

PASS_TRAIN_REPLAY。续训包复现原 26 步、U3072 重算及修复后全部状态，回执逐字节相同。 [记录](pcss_phase7/B04_REPAIR.md)

## PCSS-P7-B04-COLD01 · Small 中断冷归档及独立恢复复验

VERIFIED_COLD_HOLD。460 个远端文件及 2 份清单入索引，5 个状态 CPU 抽验，E145 再次从包内恢复校验。保留原认领和全部服务端文件。 [记录](pcss_phase7/HELD.md)

## PCSS-P7-B04-REPAIR01 · Small 语义溢出隔离重放

PASS_TRAIN_REPLAY。确认 3 个值越过 FP16 有限范围，原 14 项一致，8 处梯度有限。该步仅用于修复验证。 [记录](pcss_phase7/B04_REPAIR.md)

## PCSS-P7-B05-SMOKE01 · B05 P2-B05 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/B05_SMOKE01.md)

## PCSS-P7-B04-INTERRUPT02 · Small U3072 语义卷积故障复现

HOLD_REPRODUCED。E145 后 26 步重放一致。U3072 语义卷积 3 个非有限值扩散，AdamW 尚未更新，保留原精度失败。 [记录](pcss_phase7/B04_NUMERICAL.md)

## PCSS-P7-B05-L101 · B05 P2-B05 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/B05_L101.md)

## PCSS-P7-B04-INTERRUPT01 · Small E115 中断验真和原认领恢复

HOLD_RESUMED。U2418 停滞，首段 13,749.701 秒含全部等待。E115 原策略回载，三步重放验真后续写。 [记录](pcss_phase7/B04_RECOVERY01.md)

## PCSS-P7-POOL01 · 条件复验 U32 双种子与单臂桥接

PASS_SCOPE_ONLY。以 B02 完整收益为据，冻结 R01 对 T06 与 R02 对 T02/B02。含 X 共 56,400 步，当前新增认领为零。 [记录](pcss_phase7/POOL_01.md)

## PCSS-P7-B04-SMOKE02 · B04 Small-COCO SMOKE 02

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/B04_SMOKE02.md)

## PCSS-P7-B04-L102 · B04 Small-COCO L1 02

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/B04_L102.md)

## PCSS-P7-B04-L101 · Small 首批锁页传输检查

HOLD_FORWARD。在首次 TRAIN 前向拒绝保存张量，未认领 H200。保留失败记录并单列零字节张量。 [记录](pcss_phase7/B04_HOLD01.md)

## PCSS-P7-B02-FORMAL01 · B02 官方 U32 同更新预算对照

PASS_REVIEW_POOL。MASTER Best 43.889%，对 T02 为 +7.779 pp，Last +9.245 pp，固定阈值 TP +38、FP −63。优先复验第二种子与配方桥接。 [记录](pcss_phase7/B02_RESULT.md)

## PCSS-P7-D03-CAL01 · 局部负监督双时钟梯度标定

PASS_D03_CALIBRATION。12 次 TRAIN 梯度探针确定唯一系数 0.0511636163。六批局部监督覆盖 33 个区域、4991 个有效格，其中 4 个区域仅有一格。 [记录](pcss_phase7/D03_CAL.md)

## PCSS-P7-ROTATION01 · 完整臂与阶段性诊断副本首次轮转

PASS_COMMITTED。Windows 638 个成员全部对账。逐件核销 133 个副本，净增约 3.04 GiB，保留关键端点、复审和 S 起点。 [记录](pcss_phase7/ROTATION_01.md)

## PCSS-P7-B03-DIAG · DINO 教师分辨率冻结

PASS_SELECT_560。1120 的留出读出只改善 Corrosion，Burn 和 Crack 下降。资源满足但多类增益未达准入，唯一选择 560。 [记录](pcss_phase7/B03_DIAG.md)

## PCSS-P7-A01-PROBE02 · 单 A 表征与空间分离复核

PASS_WITH_TWO_MISSING。30 个历史状态，240 项读出中 238 项可估计。全程 PCSS 提高原型层类别读出但位置 IoU 下降。 [记录](pcss_phase7/A01_RESULT.md)

## PCSS-P7-D01-REVIEW · 阶段性 PCSS 独立时窗复审

PASS_D01_SEPARATE_REVIEW。原 HOLD 保留。两组早期均 0/6，历史中期损害界 3/6 至 4/6。唯一冻结 E1～80，压力批风险保留。 [记录](pcss_phase7/D01_PROTOCOL.md)

## PCSS-P7-A03-SPATIAL · 同源修复空间对照

PASS_SPATIAL。521 条可信配对中 517 条可做来源组匹配。已知区域类读出增强，同源差分前背景分离下降。 [记录](pcss_phase7/A03_SPATIAL.md)

## PCSS-P7-A02-HISTORY · 双种子历史梯度与窗口诊断

PASS_DIAGNOSTIC_HOLD_WINDOW。94 个 TRAIN 探针已复算。T05 E050 U932 的 Proto 参考投影非正，原自动时窗判据暂停。 [记录](pcss_phase7/A02_HISTORY.md)

## PCSS-P7-A01-PROBE01 · 单 A 表征首次冻结读出

HOLD_PCA。T06 E005 读出触发原投影检查，保留 237.310 秒监督记录。独立编号修正后完整重跑。 [记录](pcss_phase7/A01_HOLD01.md)

## PCSS-P7-B01-FORMAL01 · HP80 完整 J0 对照

PASS_FULL_NO_RETEST。4,200 步完整完成。Best 34.863%，相对 T02 下降 1.247 pp，等 125 TP 少 16 FP。无 RESET 复验。 [记录](pcss_phase7/B01_RESULT.md)

## PCSS-P7-B02-SMOKE01 · B02 U32 SMOKE 01

PASS_SMOKE。105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。 [记录](pcss_phase7/B02_SMOKE01.md)

## PCSS-P7-A02-CAL · 两种子阶段式 SupCon 梯度标定

PASS_CALIBRATION。20 组 TRAIN 读数通过复核。两种子的末端时钟均放大 P3 相对梯度，唯一峰值系数冻结为 1.1145641293988857。 [记录](pcss_phase7/A02_CAL.md)

## PCSS-P7-B02-L101 · B02 U32 L1 01

PASS_L1。一次性 TRAIN 更新检查通过，主链 1 步。未使用 VAL。 [记录](pcss_phase7/B02_L101.md)

## PCSS-P7-R4-TRANSPORT · 完整状态传输与隔离故障验证

PASS_ISOLATED_TRANSFER。17 份真实 Smoke 成员恢复一致。续传、错误哈希、索引中断和重复发布测试通过。 [记录](pcss_phase7/ARCHIVE.md)

## PCSS-P7-A03-Q2 · 配对身份与全程局部监督支持核查

PASS_GRID。459 项历史接受及 62 项新增接受有效。Q2 的 19,050 次曝光中有 13,657 次具备局部负监督格。Crack 仅保留 114 次，其中单格 51 次。 [记录](pcss_phase7/A03_PROTOCOL.md)

## PCSS-P7-B01-SMOKE01 · HP80 完整链路验收

PASS_SMOKE。105 步、四项评价、双角色完整预测及 U106 恢复通过。正式 B01 认领 1 H200。 [记录](pcss_phase7/HP80_SMOKE.md)

## PCSS-P7-A04 · 历史预测与来源组复核

PASS_VAL_REPLAY。483 份历史预测复核通过。两种子 SupCon 主增量均值 −0.400 pp，PCSS 额外 −3.565 pp，去 Tip 后分别为 +0.252 和 −2.522 pp。 [记录](pcss_phase7/A04_HISTORY.md)

## PCSS-P7-P00-R4 · 第四轮精确轮转

CONFIRMED。432 份已归档中间预测逐件核销，实测净增 1.198 GiB。39 个在服状态全部保留，历史保护及回放复验通过。 [记录](pcss_phase7/ROUND4.md)

## PCSS-P7-B01-L1 · HP80 单步连通性

PASS_L1。与 T02 真实 U1 的输入与轨迹相同，一次 AdamW 与 EMA 更新通过。未使用 VAL，未保存新模型。 [记录](pcss_phase7/HP80_L1.md)

## PCSS-P7-P00 · 协议和保护清单冻结

PASS_DEPENDENCIES。X 档 16 臂共 48,000 步。现场单卡 12 GiB，历史 19,402 文件、39 个在服状态和 800 轮回放通过。第四轮治理单独验收，尚未启动正式训练。 [记录](pcss_phase7/EXECUTION.md)

## PCSS-P6-E02-FINAL · Phase 6E 最终收口

COMPLETE_VAL_ONLY。下游 8/8、预训练 1/1，两个种子的六臂完成。MASTER 联合 Best Mask AP50–95 均值 J0 35.083%、J1 34.683%、J2 31.118%。交付 T02 MASTER E175。Windows 38 包、299 项轮转及保护清单核对通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-E01-EXPORT · J0 联合 Best 导出与恢复

PASS_CPU_PARITY。T02 MASTER E175 已导出 FP32 ONNX。154 图全部通过，271 对掩膜在共用后处理下完全一致。Windows 独立恢复两个 J0 种子的四个 Best/Last 完整状态。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D08-H200 · T08 · Seed142 J2 SupCon 与 PCSS

PASS_H200。Seed142 的 J2 在 MASTER E195 取得联合 Best，Mask AP 31.114%。相对 J1，Best −3.372 pp，Last −2.618 pp，末六点 −3.639 pp。完整方法相对 J0 的 Best −2.942 pp。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D07-H200 · T07 · Seed142 J1 SupCon

PASS_H200。Seed142 的 SupCon 相对 T06，MASTER Best 为 34.486%，变化 +0.431 pp。末六点 +0.568 pp，Last −0.448 pp。125 TP 时误报从 52 增至 85，93 FP 上限内总 TP 从 131 降至 127。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D06-H200 · T06 · Seed142 J0

PASS_H200。Seed142 J0 的 MASTER 联合 Best 在 E180，Mask AP 34.055%。E200 为 34.184%，单独的 Mask 峰在 E190。与 Seed42 的同配置 J0 相比，联合 Best 相差约 2.05 pp，去 Tip 后只差约 0.20 pp。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D05-H200 · T05 · Seed42 J2 SupCon 与 PCSS

PASS_H200。Seed42 的 J2 联合 Best 和 Last 均为 E200，MASTER Mask AP 31.122%。J2 相对 J1 的 Best 为 −3.757 pp、去 Tip 为 −2.998 pp，末六点为 −3.971 pp。完整方法相对 J0 的 Best 为 −4.988 pp。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D04-H200 · T04 · Seed42 J1 SupCon

PASS_H200。Seed42 的 SupCon 相对 T02，MASTER Best Mask AP 降 1.230 pp 至 34.880%，Last 和末六点均降低。去 Tip 的 Best 高 0.222 pp，Box AP50–95 高 1.219 pp。125 TP 时误报 66→56。93 FP 上限内 TP 从 132 增至 138，Burn 21→22，corrosion 37→43。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-ROTATE01 · T02、T03 与私有缓存回查

CONFIRMED。T02、T03 与十个已结束工程任务共移除 83 项，逻辑 4,632,049,934 B，窗口实测净增 4,631,396,352 B。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-REPLAY01 · 双种子独立同源回放

CPU_REPLAY_VERIFIED。两个种子的独立 TRAIN 回放均完成 200 轮。共核对 8,400 步原生增强与曝光预算，四个极值批次一致。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D08-SMOKE01 · T08 J2 Seed142 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D07-SMOKE01 · T07 J1 Seed142 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D06-SMOKE01 · T06 J0 Seed142 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D05-SMOKE01 · T05 J2 Seed42 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D04-SMOKE01 · T04 J1 Seed42 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-H200 · T03 原生与密集头全程配对

PASS_NEGATIVE。T03 Best 32.024%，Last 同轮，等 125 TP 误报由 66 增到 174。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-PEAK01 · 原生 A0 B05 的 J2 峰值

PASS_L1_PEAK_ONLY。两个种子各验证最大 ROI 和最大 N，四处梯度与模型恢复通过，零参数更新。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-SMOKE01 · T03 J0 Seed42 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-H200 · A0 Seed42 J0 域蒸馏初始化

PASS_WITH_LIMITS。MASTER Best 36.110%，125 TP 时 66 FP。去 Tip 后 Best 仅增加 0.099 pp。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-L1 · Dense-only J0 A0 B05 初始和训练路径

PASS_L1_ZERO_UPDATE。三批真实输入、682 个共享张量、双角色输出和 E000 恢复通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-SMOKE01 · T02 J0 Seed42 B05 恢复与预测

PASS_SMOKE。105 步与独立 U106 恢复一致，四份评价和两份逐图深验通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C01-H200 · Recipe-S Seed42 J0 完整训练

PASS_NEGATIVE。160 份评价与 80 份逐图全部复核。MASTER Best Mask 33.687%，低于 A0 0.708 pp。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-INIT · DINOv2 域内空间蒸馏

PASS_FORMAL_INIT。2000 步完成，两个种子三臂移植通过，预训练已用 1/1。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-RS-03 · A0 双种子回放与首轮 N 供包

PASS_L1_CPU。双种子 8400 步与历史吻合，首轮 N 供包验真。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-RS-02 · 两种子 S 回放与严格同源供包

PASS_L1_CPU。两种子各 4,200 步严格预算一致，实例覆盖分别为 520 和 519。两种子首轮真实供包核对通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C01-SMOKE01 · Recipe-S J0 Seed42 恢复与逐图验真

PASS_SMOKE。完整 S42 清单封存。五轮 105 步与 U106 重载一致，四份回执和双角色逐图均通过独立复核。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-IO-01 · 首轮回放、初始化及逐图评价链验收

PASS_L1。双种子同臂原生起点、首轮三路供包、历史 J0 E200 四个评价摘要及独立 U1 更新通过。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B06-01 · 四结构压力、梯度、目标分配及 CPU ONNX

PASS_L1_WITH_LIMITS。10 个运行包复核通过。保留三条 OOM 和低阈值后处理差异，非实机测速。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B05-02 · Nano 空间蒸馏工程验证

PASS_SMOKE。隔离三步和 U2→U3 续跑一致，已核对移植及正式入口拒绝 Smoke 权重。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B04-02 · PCSS 同源预算与来源覆盖双种子审计

PASS_OFFLINE_ONLY。4,200 步 × 两种子完成几何复核，严格重排的共同覆盖实例 494→519、组 314→327。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B05-01 · 外部数据资格与 TRAIN 组间探针

PASS_L1。四路探针已复验，DINOv2 相对 Nano 局部空间恢复 +3.58 pp，极小 Burn 未同步获益。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B02-01 · B02 原生增强优化器及 B04 SupCon 诊断

PASS_L1。历史 200 轮和五配方原生回放已核对。五批优化器与八批区域特征诊断完成，无正式训练。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B01-01 · B01 冻结三臂补评与空间诊断

PASS_L1。3×154 图核对历史摘要与 AP。等 125 TP 对应 J0/J1/J2 的最少 FP 为 73/98/91。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B03-01 · B03 数据质量复核工作台

REVIEW_READY。已核 3,318 个输入，822 图 1,562 例全部单列未审。首批 TRAIN 70 图、VAL 72 图。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-P00-20261214 · Phase 6B–6E 运行预检与历史边界

PASS_METADATA_ONLY。2026-12-14 独立分支完成连接及资源核对。历史 Exp11 曾完成一次冻结评价，本轮保持 TEST 冻结。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## 第三轮 AutoDL 存储治理

2026-12-14 · PCSS-STORAGE-R3-20261214 · PASS。两批白名单共删除 3,138 项，实测释放 14.47 GiB。系统盘可用 20.26 GiB，数据盘可用 8.80 GiB。19,402 个保护文件无变化。Windows 增量归档 4 包、159 成员。未训练、推理或访问 TEST。Phase 5、Phase 6A 科研判断继续待审。 [治理交接](pcss_storage_r3/STORAGE_R3_HANDOFF.md) · [清理验收](pcss_storage_r3/DELETION_ACCEPTANCE.md) · [容量预算](pcss_storage_r3/FUTURE_CAPACITY_PLAN.md)

## Phase 6A · 冻结数据质量审计与论文收敛

2026-12-13。完成 822 张 TRAIN/VAL 图、1,562 个实例、721 个视觉组、4 臂 PCSS 账本与 2,262 份 VAL 回执复核。JSON 转换逐行一致。7 对跨划分画面需补来源核查。Phase 2–5 缺逐图预测，未计算配对 AP 区间。建议保留 V1，优先专家盲审和冻结模型补评。Phase 5 科研判断及 V2 变更均待独立授权。未训练、未推理、未访问 TEST。 [交接](pcss_phase6/PHASE6_HANDOFF.md) · [数据](pcss_phase6/DATASET_QUALITY_AUDIT.md) · [评价](pcss_phase6/EVALUATION_RELIABILITY.md) · [版本建议](pcss_phase6/DATASET_V2_DECISION.md) · [论文逻辑](pcss_phase6/THESIS_RESEARCH_LOGIC.md)

## PCSS Phase 5 YOLO26 Seed42 迁移

正式矩阵 COMPLETE，核验 480 份正式 VAL。等待独立科研审计。 [协议](pcss_phase5/PHASE5_PROTOCOL.md) · [结果](pcss_phase5/PHASE5_RESULTS.md) · [交接](pcss_phase5/PHASE5_HANDOFF.md)

## PCSS Phase 4 Seed142 跨随机种子验证

Seed142 正式状态 COMPLETE，本轮共提交 640 份 VAL。独立回放实测 495 个匹配 Polygon。C2 仍为本轮的冻结候选，等待科研审计。 [协议](pcss_phase4/PHASE4_PROTOCOL.md) · [结果](pcss_phase4/PHASE4_RESULTS.md) · [交接](pcss_phase4/PHASE4_HANDOFF.md)

## PCSS Phase 3 J0 E200 已完成，C5 配对公平性 HOLD

J0 E200 已完成，C5 配对公平性 HOLD。J0 提交 4,200 次有效更新与 160 份 VAL。 [协议](pcss_phase3/PHASE3_PROTOCOL.md) · [结果](pcss_phase3/PHASE3_RESULTS.md) · [交接](pcss_phase3/PHASE3_HANDOFF.md)

## PCSS Phase 2 五臂 Seed42 H200 已完成（2026-12-08）

C0–C4 共 21,000 次有效更新、800 份正式 VAL、205 个完整检查点。AMP Skip 和 TEST 为 0。E200 MASTER Standard 七类 Mask AP50–95 依次为 31.01%、28.39%、32.52%、29.24%、32.02%。C4 六类宏均值最高，C2 主指标和后期七类均值最高。归档与机器验收完成，等待 ChatGPT 独立科研审计。原 Pilot-AN 保持 HOLD。 [实测结果](pcss_phase2/PHASE2_RESULTS.md) · [交接](pcss_phase2/PHASE2_HANDOFF.md)

## PCSS v0.4 Phase 1 机制诊断完成（2026-12-07）

三臂 E200 MASTER 完成 497 个冻结 Polygon 的同源读出，其中 496 个通过匹配对照；九组 A-only GT ROI 探针覆盖全部 1,266 TRAIN 与 296 VAL 实例；八个真实 MASTER 检查点在四个冻结批次通过 32 个梯度用例。AN 的总体 Proto.cv2 探针相对 J1 −2.07 pp，Crack P3 +11.60 pp。AN Proto.cv2 加权辅助/主任务梯度中位比为 1.94、0.74、0.71。J1-H200 E50 完整张量已退役。原模型更新、TEST 访问为 0；Phase 2 等待 ChatGPT 独立科研审计。 [本轮结果](pcss_phase1/PHASE1_RESULTS.md) · [执行交接](pcss_phase1/PHASE1_HANDOFF.md)

## PCSS Pilot-AN E171 隔离重建（2026-12-06）

E170／3570 完整恢复和 Update3571 输入核验通过。一次隔离尝试在确定性 ROIAlign 的 Triton 临时缓存操作处中止，完整更新为 0，Update3572 前向为 0。未访问 VAL 或 TEST。原 Pilot-AN 继续 HOLD。 [取证交接](pcss_v04/PCSS_V04_AN_E171_ISOLATED_RECONSTRUCTION_HANDOFF_20261206.md)

## PCSS Pilot-AN Update3571 快照搜索（2026-12-03）

通过 borescope7 完成服务器只读回查。正式目录、临时目录、备份和保留归档内未发现可验证的 Update3571 后状态。E170/3570 实物检查点和末条 3571 账本均匹配原 SHA256。无模型执行、重建、VAL 或 TEST。AN 维持 HOLD。 [搜索交接](pcss_v04/PCSS_V04_AN_UPDATE3571_SNAPSHOT_SEARCH_HANDOFF_20261203.md)

## PCSS v0.4 Pilot-AN E171 只读取证（2026-12-03）

已核验 E171/3572 的原始异常、E170 完整 checkpoint 回执、3571 步账本以及同批 J1/Pilot-A 的有限 YOLO 记录。已知第一个被报告的非有限读数为 A 路 YOLO 汇总标量。首个异常层未定位，原因是封存证据缺少 3571 更新后张量，且当前远端会话未建立。本轮模型执行、更新、VAL、TEST 和 FP32 扫描均为 0，AN 维持 HOLD。 [只读取证交接](pcss_v04/PCSS_V04_AN_E171_FORENSICS_HANDOFF_20261203.md)

## PCSS v0.4 H200 续训终态（2026-11-30）

两臂按各自 E50 精确恢复，Update1051 LR 与 J1-H200 一致。Pilot-A E200 验收通过，新增 3,150 次更新和 120 个正式 VAL。Pilot-AN 完成 E170、96 个正式 VAL，E171 的 Update3571 已落盘，Update3572 在原生 YOLO 前向报非有限并 HOLD。最后完整恢复状态为 E170/3570。三臂同轮比较截至 E170，E200 只有 J1 与 A 的实测。TEST 访问为 0。等待科研审计。 [续训交接](pcss_v04/PCSS_V04_H200_CONTINUATION_HANDOFF_20261130.md)

## J1-H200 与 PCSS E5–E50 对照审计完成（2026-11-30）

三臂共 120 份既有 VAL，训练输入与 H200 前 1,050 步对齐。J1 AP50 从与结构化回执匹配的控制台恢复，保留显示精度。相对同轮 J1，Pilot-A 在 E50 四模式的全部 AP 指标落后。AN 的 Standard AP50–95 提升，AP50 与 Fixed 口径有各自边界。同轮差与长期稳定性分别留档。训练、新 VAL、TEST 和续训均为 0。[审计报告与交接](pcss_v04/PCSS_V04_J1_EARLY_AUDIT_HANDOFF_20261130.md)

## PCSS v0.4 两臂 50 Epoch Pilot 验收通过（2026-11-30）

按 Pilot-A → Pilot-AN 串行完成，两臂独立 Fresh COCO、各 1,050 次更新和 40 个正式 VAL Pass。共 102 份完整检查点、AMP Skip 和 TEST 均为 0。E50 MASTER Standard 的 Mask AP50–95 为 9.54% → 14.20%，Box AP50–95 为 10.72% → 17.03%。A 在 E45 的最高 Mask 指标高于 AN 的 E50，结论限本轮单种子和当前 VAL。200 Epoch 正式训练保持待审。[结果与交接](pcss_v04/PCSS_V04_PILOT_HANDOFF_20261130.md)

## PCSS v0.4 共同 Lambda 专项审计完成，Pilot HOLD（2026-11-30）

冻结 TRAIN 新增步骤 2060 的真实 Burn Batch32，六类各两例，与原三批在 Fresh/E5/E50 得到 12 组完整及 3 组 Burn 条件梯度。旧 1%–3% 参照仍无交集。按建议扰动上限，现行混合 PCSS 的实测共同范围为 `0 < λ ≤ 31.0139`，优先审计 λ=24。若对 Burn 条件梯度的局部支持也约束在 50%，共同上界为 19.9968，λ=16 是更保守的候选。正式 λ 为 `null`，训练、优化器更新、VAL、TEST 均为 0。Pilot-A、Pilot-AN 保持 HOLD。[专项交接](pcss_v04/PCSS_V04_LAMBDA_AUDIT_HANDOFF_20261130.md)

## PCSS v0.4 TRAIN 管线集成通过，Pilot HOLD（2026-11-30）

在独立分支 `codex/pcss-v04-preparation` 将 16×16 ROIAlign、1.3 倍 ROI 和同源 N 接入原生 J1。真实 Batch32 的三份正配对共 45/45 ROI 有前景，在 Fresh/E5/E50 通过 9 个 CUDA FP16 用例。N 复用 50 份 FP32 biased A 统计，270 个 BN 缓冲逐位一致。真实空批推进 J1，四个 Decoder 参数及其 AdamW 状态逐位相同。峰值 allocated/reserved 为 5,749.51/6,410 MiB。共同 Lambda 历史参考区间为空，折中测点 56.2490 待审，正式值为 `null`。本轮训练 Epoch、VAL、TEST 为 0。Pilot-A 与 Pilot-AN 保持 HOLD。[集成交接](pcss_v04/PCSS_V04_INTEGRATION_HANDOFF_20261130.md)

## PCSS v0.4 候选准备完成，待 ChatGPT 审计（2026-11-29）

独立工作树和分支 `codex/pcss-v04-preparation`。冻结 497 个 TRAIN 配对 Polygon 的 1.3× ROI 几何统计完成。16×16、28×28 均保留 497/497 个中心采样标签，stride 4 占用率诊断均保留 496/497。建议先审计 16×16，未冻结尺寸。真实 RTX 3080 Ti Smoke 通过，N 无梯度且停在 Proto.cv2，BN 的 270 个缓冲逐位一致，两尺寸的 A 梯度到达 Proto.cv2 / Neck / Backbone。按实际 22,437 曝光核算六类全局权重。本阶段优化器、正式训练、VAL、TEST 均 0，下一阶段仍待授权。[完整交接](pcss_v04/PCSS_V04_HANDOFF_20261129.md)

## EXP18 A1-Shuffled H200 验收通过（2026-11-29）

A1-Shuffled 完成 200 Epoch、4,200 次有效更新与 160 次 VAL，AMP Skip 为 0。E200 MASTER Standard 的 Mask mAP50–95 为 29.22%，Box 为 34.55%。三个实验臂均已完成。 TEST 为 0。[A1-Shuffled 交接](../results/exp18_gpu/formal_h200_seed42_20261128/a1_shuffled_HANDOFF.md)

## EXP18 A1-True H200 验收通过（2026-11-29）

A1-True 完成 200 Epoch、4,200 次有效更新与 160 次 VAL，AMP Skip 为 0。E200 MASTER Standard 的 Mask mAP50–95 为 29.28%，Box 为 33.06%。A1-Shuffled 已从独立 E0 启动，两个 A1 的状态头初值和 λ 均一致。 TEST 为 0。[A1-True 交接](../results/exp18_gpu/formal_h200_seed42_20261128/a1_true_HANDOFF.md)

## EXP18 J1 H200 验收通过（2026-11-29）

J1 已完成 200 Epoch、4,200 次有效更新和 160 个 VAL pass，AMP Skip 0。E200 MASTER Standard Mask mAP50–95 28.94%、Box 35.09%。E0/E100/E200、Best/Last 和 40 份诊断验收通过。后续由原监督器按顺序独立初始化 A1-True 和 A1-Shuffled，TEST 保持封存。[J1 完整交接](../results/exp18_gpu/formal_h200_seed42_20261128/j1_HANDOFF.md)。

## EXP18 V2 E10 恢复与 E15 验证（2026-11-29）

J1 运行中。按原 Checkpoint 从第 210 步恢复，第 211–240 步 30/30 重放 SHA 一致。E15 四个正式 VAL 汇总均提交，评价 worker 已释放。修复提交 41e09fe，原 HOLD 和 E5/E10 结果保留，TEST 为 0。[续训交接](exp18/EXP18_FORMAL_H200_RUN.md)。

## EXP18 H200 正式训练运行中（2026-11-28）

J1 已完成 E5 和四个 VAL pass。三臂以 d9db5c7 按冻结 H200 顺序执行，正在运行的 J1 后续由服务器监督器接续，之后启动 A1-True 和 A1-Shuffled。E5 四份汇总与 Journal SHA 一致，TEST 为 0。[运行交接](exp18/EXP18_FORMAL_H200_RUN.md)。

## EXP18 H200 原生 V2 和 VAL 汇总（2026-11-28）

**`EXP18_FORMAL_TRAINING_READY_PENDING_USER_APPROVAL`**。原生两轮缓存、汇总评价和 Last 导出通过定向 CPU 验收。按原频率保留 480 份评价汇总。项目 XFS 实测可用 41.83 GiB，三臂需 22.10 GiB（含预留）。正式 Claim、训练、VAL、TEST 为 0；保留历史 `FP32_NUMERICAL_HOLD`。[容量与运行入口](exp18/EXP18_VAL_SUMMARY_STORAGE.md)。

## EXP18 RTX 3080 Ti 工程审查（2026-11-28）

**`EXP18_FINAL_PRETRAINING_VALIDATION_HOLD`**。A1-Shuffled CUDA 跨进程恢复 PASS，两次 SIGKILL、4 次临时更新、2 次冷恢复逐位一致，仅退役 G1。正式 H200 三臂配置已冻结，A1-True/Shuffled λ=10.198122024536133，J1 关闭 A1。XFS 有效空闲 41.882 GiB，正式 VAL 逐图留存容量 HOLD。原生 V2 生产入口仍缺两轮原生缓存、评价与导出接线。正式 Claim、训练、VAL、TEST 均为 0。保留 FP32 数值 HOLD。[最终报告](../EXP18_FINAL_PRETRAINING_VALIDATION_REPORT.md)。

`V2_COLD_RESTORE_CPU_PASS_GPU_PENDING`。A1-Shuffled 冷恢复探针完成 CPU 验收。三份 TRAIN 包原位验签，三个独立 Linux 进程验证两次 SIGKILL、G2 重放与 G3 恢复、只退役 G1。孤儿代、挂起退役与断裂 Journal 均在构造前拒绝。真实 GPU 执行待独立许可，正式 λ=null，正式训练、VAL、TEST 为 0。[验收证据](../results/exp18_cpu/cold_restore_v2_20261128/README.md)。

三臂 AMP 短程 AdamW、EMA 与 Checkpoint 恢复通过，`AMP_SHORT_RESTORE_PASS_PENDING_REVIEW`。三臂均从第 2 步磁盘状态恢复并重做第 3 步，恢复点和末步完整状态哈希一致。共 12 A / 6 N / 12 联合反向 / 12 AdamW / 12 EMA / 3 恢复。最低设备空闲 4.182 GiB、allocator 余量 4.559 GiB。候选 λ=10.198122024536133 仅用于两条临时 A1 路径。正式 λ=null，正式训练、VAL、TEST 为 0，FP32 诊断暂停。跨进程和 V2 故障恢复仍待验证。[报告和封存账本](../results/exp18_gpu/3080ti_short_restore_20261128/README.md)。

TRAIN-only AMP 共同 λ 标定完成，`AMP_LAMBDA_CANDIDATE_PENDING_REVIEW`。24 A / 24 N / 72 VJP 全部完成，独立复算区间约 [6.259581923, 13.532887071]，共同候选 10.198122024536133。余量门槛通过，更新、训练、VAL、TEST 均 0。正式 λ=null，FP32 诊断暂停并维持 HOLD。[结果和调用回执](../results/exp18_gpu/3080ti_lambda_amp_20261128/README.md)。

共同 λ 的六份 TRAIN 包已通过 `PREPARED_LAMBDA_TRAIN_PASS`。恢复四份 R5 原始 A 并补齐 N 与匹配，复用 2064、2079。六份成品 SHA 和来源独立复核，Epoch 重建、GPU、标定、训练、VAL、TEST 均 0。正式 λ=null，等待独立审查，没有启动 GPU 标定。[封存回执和六批清单](../results/exp18_cpu/amp_lambda_prepare_20261128/README.md)。

TRAIN-only AMP 共同 λ 工程实现和 36 项合成 CPU/回归测试通过。六批、四权重、共享图、24 A / 24 N / 72 VJP 矩阵和求解审计已冻结。真实准备和标定均待独立许可，正式 λ=null，FP32 GPU 诊断暂停且保留 HOLD。[实现与验收](exp18/EXP18_AMP_LAMBDA_HANDOFF.md)。

AMP 数值稳定性离线综合审查完成。保留既有 `AMP_FEASIBILITY_PASS` 和 `FP32_NUMERICAL_HOLD`，暂停 FP32 GPU 诊断。正式 H200 与现行 FP32 共同 λ 标定均建议 HOLD。若继续，先独立审查 TRAIN-only AMP 共同 λ 候选标定方案。λ=null，本轮模型、GPU、更新、标定、训练、VAL、TEST 均 0。[综合审查报告](exp18/EXP18_AMP_NUMERICAL_STABILITY_REVIEW.md)。

J1 step 2071 固定完整监督诊断在 FP32 后进入显存 HOLD。恢复的连续 scores 摘要、YOLO loss 492.931427 和逐参数梯度均与前轮 FP32 参考一致。设备最低采样空闲 0.150 GiB、allocator 余量 0.518 GiB，低于 1 GiB。AMP 配对未启动，8.9770% 的残差中连续 TAL 目标的贡献待判断。实际 A/N/组件 VJP/联合 backward 为 1/0/1/0，参数更新、λ 标定、训练、VAL、TEST 均 0。维持 `FP32_NUMERICAL_HOLD`，停止诊断待审查。[固定监督 HOLD](../results/exp18_gpu/3080ti_fixed_targets_2071_20261128/README.md)。

J1 step 2071 固定 TAL 诊断完成。YOLO 全域相对 L2 从 13.3848% 降至 8.9770%，Backbone 从 13.8383% 降至 9.0027%，Neck16 从 10.9581% 降至 10.7506%。离散分配变化贡献部分误差，固定后的四域残差均超过 5%，维持 `FP32_NUMERICAL_HOLD`。原生梯度逐字节复现。实际 A/N/组件 VJP/联合 backward 为 2/0/3/0。参数更新、λ 标定、正式训练、VAL、TEST 均为 0。[固定 TAL 结果](../results/exp18_gpu/3080ti_fixed_tal_2071_20261128/README.md)。

前序 R4-C v3 分域诊断的直接联合梯度差为 13.3927%，主要来自 YOLO，Backbone 承载全参数平方误差的 89.70%。SupCon8 全域 4.4435%，Projection 联合 1.0716%。两精度原生 TAL 前景集合有 6 个位置的对称差。[分域报告](../results/exp18_gpu/3080ti_fp32_2071_diagnostic_20261128/README.md)。

`FP32_NUMERICAL_HOLD`。J1 step 2064 FP32 设备采样最低空闲 0.37 GiB，allocator 余量 0.75 GiB，未达到 1 GiB。唯一完整配对 J1 step 2071 的损失和梯度余弦通过容差，主及联合梯度相对 L2 13.39% 超出 5%。本阶段 A/N/Component/Joint 实际 3/0/3/3。λ=null，参数更新、λ 标定、正式训练、VAL、TEST 均 0。[FP32 回执](../results/exp18_gpu/3080ti_fp32_20261128/README.md)。此前 `AMP_FEASIBILITY_PASS` 为 17/17 独立用例通过。[AMP 重试回执](../results/exp18_gpu/3080ti_amp_retry_20261128/README.md) · [工程交接](exp18/EXP18_3080TI_ENGINEERING_HANDOFF.md)。

## EXP18 V2 storage CPU acceptance (2026-11-28)

`EXP18_STORAGE_REVISION_CPU_PASS_GPU_PENDING`。三臂 H200 永久完整状态共 9 份，训练期各臂另有最多两个滚动槽。V2 11 项 CPU 测试通过。H200 合成连续/中断恢复逐位一致，4,200 个逻辑更新、五次恢复、单次重算最多 105 步，160 模拟 VAL 无重复。封存账本补充覆盖完成。λ=null，真实 YOLO/CUDA/训练/VAL/TEST 均 0，正式容量 Gate 和真实 GPU 恢复待审。 [交接](../EXP18_STORAGE_V2_HANDOFF.md)。

## EXP18 CPU acceptance completed (2026-11-28)

已整理[GPT独立审查完整报告](../EXP18_CPU_GPT_REVIEW_REPORT_20261128.md)，证据基点`2c3c3cb`。这是封存数据的文档汇总与比例计算，不是新实验；真实GPU入口、λ和正式训练Gate未改变。

`EXP18_CPU_READY_GPU_PENDING`。完整200轮/4200批CPU回放、133600图次/253200原始实例次、前2100历史对照通过；4200具体匹配重算及独立最大闭合人口、P3/身份/N索引/权重、H100/H200数学、1899输入/446源码前后核对PASS。83项CPU测试/四固定包按冻结SHA复用；独立实际证据终验与E盘469成员/4样本/完整gzip核验PASS。K521/S497唯一区域；S316组，3901非空/299空匹配批。20CPU/30GiB下回放79.18分钟。lambda=null，正式H200未授权；真实模型/CUDA/GPU/VAL/TEST=0。科研覆盖、ChatGPT独立审查、GPU预算/AMP/真实恢复/λ/smoke/容量Gate仍待下一阶段；本轮停止。[当前交接](../EXP18_CPU_READY_HANDOFF_20261128.md)、[验收](../results/exp18_cpu/full_replay_20261128/README.md)。

## EXP18 CPU full replay resume log (start, 2026-11-28)

用户重新开启服务器并要求按原进度继续。实际容器恢复为20CPU/30GiB、数据盘约46GiB可用；1899输入、446冻结a10源码与原生环境源码SHA前置核对PASS。仅恢复获批CPU全量TRAIN数据回放，服务器记录`/root/autodl-tmp/exp18_cpu/20261125T131451Z/resume_20261128_01`。完整200轮/4200批、全轨迹匹配重算与独立总审查仍以最终回执为准；当前不能提前记CPU_READY。lambda=null，真实模型/GPU/VAL/TEST和正式训练均未启动。旧partial和全部历史产物保留。

## EXP18 CPU implementation (2026-11-25)

`EXP18_CPU_ENGINEERING_PASS_FULL_REPLAY_PENDING`. 83 CPU tests、固定TRAIN包1/7/11/21、21批预演PASS（S92/K502，仅首轮）。无卡0.5CPU/2GiB，全量启动SIGKILL；用户允许待算力恢复再测试。全量0/4200封存，尚非最终CPU_READY。1899输入/446源码复核和4658归档成员SHA通过。lambda=null、正式H200未授权；真实模型/GPU/newVAL/TEST=0，R5科研Gate未改变。[当前交接](../EXP18_CPU_ENGINEERING_HANDOFF.md)、[剩余清单](exp18/GPU_PENDING.md)。

## Exp17-J2-R5 completed connected training repair (2026-11-25)

`EXP17_J2_REPAIRED_SEED42_COMPLETE_PENDING_CHATGPT_RESULT_GATE`. The independent repaired experiment completed100 epochs,2100 effective updates and20 scheduled events/80 native VAL passes with exit0 and AMP skip0. Last FP32 MASTER Mask AP50–95 is0.24972101442002576 versus J1 Seed42 0.2727438798549706 (−2.3022865435pp); EMA0.24998586298529024. Both supplementary Best roles selectEpoch100. Running-statistics detection recovered relative to originalJ2 AP0, but this Seed42 experiment did not improveJ1. Independent final audit21168/21168PASS;20periodic/80TRAINprobes, frozen2100-step inputs and endpoint identities verified. Original105 checkpoint/221-line prefix, source migration, E5HOLD and approved post-observation E10GatePASS remain traceable. All originalJ2 results are preserved. Final report,16CSV, PNG/PDF and private archive are delivered; no TEST or extra seed. Do not automatically append142/242. [Handoff](../EXP17_J2_R5_CONNECTED_TRAINING_HANDOFF.md), [final evidence](../results/exp17_j2_repaired_seed42/formal_complete/README.md).

## Exp17-J2-R4-D offline temporal mechanism (2026-11-24)

EXP17_J2_R4_D_OFFLINE_TEMPORAL_ANALYSIS_COMPLETE_PENDING_CHATGPT_REVIEW.22 saved Checkpoints/20 temporal snapshots/80 saved probes, zero model/Autograd/update/VAL/TEST. Negative terminal detached-excess Pair direction aligns positively with all19 historical Neck16 intervals (median cosine.49782); terminal Conv radial excess largely disappears with connected statistics.20 saved AdamW snapshots support outward Neck16 scale pressure. These are descriptive endpoint/history associations, not causal decomposition. E5MASTER AP0 precedesR1; FP returnsE70–95.895 magnitude cross-checks PASS. Original Last0/80VAL preserved. R4-E early Mean-only2TRAINforward proposal only. [Handoff](../EXP17_J2_R4_D_TEMPORAL_MECHANISM_HANDOFF.md).

## Exp17-J2-R4-C v3 gradient mechanism complete (2026-11-24)

EXP17_J2_R4_C_V3_GRADIENT_DIAGNOSTIC_COMPLETE_PENDING_CHATGPT_REVIEW. Explicit v3 disk/budget approval; 19 guard +23 storage tests PASS; original12 CPU derivative checks reused. New2A+2N/6 Autograd complete. Both forward graphs and YOLO/SupCon8 gradients bitwise equal; Pair4 norm26.9690→2.41061, cosine.25608, real Conv-weight and Neck16 effects.672 original files/C1 unchanged. Original Last AP0/80VAL preserved. Endpoint detach effect confirmed; historical training cause unresolved. [Handoff](../EXP17_J2_R4_C_V3_GRADIENT_MECHANISM_HANDOFF.md).

## Exp17-J2-R4-C v2 host-memory HOLD (2026-11-24)

EXP17_J2_R4_C_V2_HOLD_HOST_MEMORY_LIMIT.19 pure-Python tests PASS; original12 CPU Autograd evidence reused. Graph A now passes exact dispatch and A/N forward checks; PairLoss=.052910733968019485. Holding A while constructing B crosses20GiB process RSS at module19, before B N or any model Autograd.650 original files/C1 unchanged. Cumulative3A attempts(1partial),2N; no retries/update/VAL/TEST. Proposed disk-backed A saved tensors and additional2A+2N require revised scope; no detach-gradient conclusion. [Handoff](../EXP17_J2_R4_C_V2_RESOURCE_HOLD_HANDOFF.md).

## Exp17-J2-R4-C diagnostic HOLD (2026-11-24)

EXP17_J2_R4_C_HOLD_DIAGNOSTIC_COUNTER_MISMATCH. Six CPU derivative fixtures PASS/12 Autograd calls. One A-full traversal committed and one N-prefix returned but remains pending; the new diagnostic incorrectly expected a direct self.forward call to trigger a root Module hook. Graph B/model Autograd=0; no retries, updates, VAL or TEST.634 original files and C1 production catalog unchanged. No real detach-gradient conclusion. Full two-graph restart would require an explicit additional2A+2N scope; proposal only. [Report](../EXP17_J2_R4_C_DETACH_GRADIENT_MECHANISM_REPORT.md).

## Exp17-J2-R4-B cross-batch BN statistics controls (2026-11-24)

EXP17_J2_R4_B_SIX_FORWARD_COMPLETE_PENDING_CHATGPT_GATE. Exactly6 new TRAIN forwards on fixed positions7/11/21 (32/32/28 images): running fixedconf TP0 in all; batch-both TP21/18/13 with FP9/7/7. New92TRAIN/168GT total52TP23FP; with sealed position1 total124TRAIN/230GT gives70TP29FP versus0. Four-batch Neck16 cv1 offsets share sign across all64 channels under both paths; current statistic mismatch repeats beyond one batch, training origin unresolved.25 CPU tests/93 independent checks PASS;585 protected files unchanged; RNG/state/source-runtime checks pass.0backward/update/VAL/TEST; original formal LastMaskAP0/80VAL remain. Six-call budget exhausted; separate R4-C derivative design remains unexecuted. [Report](../EXP17_J2_R4_B_CROSS_BATCH_BN_DIAGNOSTIC_REPORT.md).


## Exp17-J2-R4-A training-origin mechanism design (2026-11-24)

EXP17_J2_R4_A_MECHANISM_DESIGN_COMPLETE_PENDING_CHATGPT_GATE. Read-only four frozen TRAIN packets:124 unique images/230 augmented instances, including28-image tail; final full Checkpoint/projection and saved loss args verified. Six NumPy finite-difference fixtures establish a synthetic detached-statistics common-shift derivative distinction, not actual J2 causality. No model/gradient/GPU/update/VAL/TEST calls.11 targeted original file hashes unchanged. R4-B six-forward multi-batch proposal and separate R4-C2A+2N/6autograd design prepared; neither executed or authorized here. Original Last AP0/80VAL remain; training origin HOLD. [Handoff](../EXP17_J2_R4_A_TRAINING_ORIGIN_MECHANISM_HANDOFF.md).


## Exp17-J2-R3-E conditional Neck13/16 Mean controls (2026-11-24)

EXP17_J2_R3_E_TWO_FORWARD_COMPLETE_PENDING_CHATGPT_GATE. Two TRAIN forwards on the same32-image/62-GT packet, with common40 Backbone BN corrected and either4 Neck13 or4 Neck16 BN. Backbone+Neck13 gives fixedconf TP0/FP0; Backbone+Neck16 TP17/FP7 (lowconf TP53), versus sealed joint TP19/FP6. Prefix44 BN and first-Neck16 input moments match the respective sealed references exactly. Neck16 conditional functional rescue is supported; training origin/Pair causality unresolved.22 CPU tests/42 audit checks PASS;552 protected files unchanged. No backward/update/calibration/new VAL/TEST; formal Last Mask AP95=0 unchanged. Two-call budget exhausted; close module localization and design a discriminating training-origin study before any new model/gradient scope. [Report](../EXP17_J2_R3_E_CONDITIONAL_NECK_DIAGNOSTIC_REPORT.md).


## Exp17-J2-R3-D Backbone/P3-Neck Mean controls (2026-11-24)

EXP17_J2_R3_D_TWO_FORWARD_COMPLETE_PENDING_CHATGPT_GATE. Two TRAIN forwards completed on the same32-image/62-GT packet. Backbone0-10 Mean-only gives fixedconf TP0/FP0; P3Neck11-16 Mean-only TP2/FP19 (lowconf TP31). Sealed joint-prefix correction gives TP19/FP6. Neither individual region reproduces joint behavior; Neck16 and downstream activation mismatch remain after Backbone-only correction. First40 BN and first-Neck input moments match historical references exactly.21 CPU tests/40 audit checks PASS;522 protected files unchanged. No training/backward/calibration/new VAL/TEST; formal Last Mask AP95=0 unchanged. Two-call budget exhausted. Conditional Neck13/16 two-forward R3-E proposed only. [Report](../EXP17_J2_R3_D_BACKBONE_NECK_DIAGNOSTIC_REPORT.md).


## Exp17-J2-R3-C local Mean controls (2026-11-24)

EXP17_J2_R3_C_TWO_FORWARD_COMPLETE_PENDING_CHATGPT_GATE. Two TRAIN forwards completed on the bound 32-image/62-GT packet. Mean correction in shared modules0-16 (48 BN) restores fixed-conf TP19/FP6; correction only in17-23 (42 BN) gives TP0/FP2599, with TP17 at the pre-existing .001 threshold. Shared-prefix correction is sufficient on this batch, not a unique cause or Pair causal attribution. First48 BN moments match sealed references exactly. 20 CPU tests and40 independent checks pass;492 protected files unchanged. No backward, update, calibration, new VAL or TEST. Formal Last Mask AP95=0 remains. Two-call budget exhausted; R3-D Backbone/P3-Neck split proposed, not authorized or executed. [Report](../EXP17_J2_R3_C_LOCAL_MEAN_DIAGNOSTIC_REPORT.md).


## Exp17-J2-R3-B BN statistics source controls (2026-11-24)

EXP17_J2_R3_B_FOUR_FORWARD_COMPLETE_PENDING_CHATGPT_GATE. Four independent TRAIN forwards completed on the bound 32-image/62-GT packet. At confidence .25: Running TP0; Mean-only TP19/FP6; Variance-only TP0/FP9600; Batch-both TP18/FP6. Global Mean substitution is sufficient on this batch; local sufficiency and upstream Pair/optimizer causality remain unresolved. Actual BN moments show propagated mismatch; large absolute means alone are not defects. Four-call ledger exhausted; 14 CPU tests and 66 completion checks pass; 451 original files unchanged. No backward, update, calibration, new VAL or TEST. Formal Last Mask AP95=0 remains. Two local Mean controls are proposed for R3-C, not authorized or executed. [Report](../EXP17_J2_R3_B_BN_SOURCE_DIAGNOSTIC_REPORT.md).


## Exp17-J2-R3-A offline BN drift investigation (2026-11-24)

EXP17_J2_R3_A_OFFLINE_ANALYSIS_COMPLETE_PENDING_CHATGPT_GATE. CPU25checkpoint sources;90BN/8040channels;369840channel rows;2100savedsteps/80savedprobes. InitialBN hash matches historical preparation;COCOcounter1 explainsMASTER2101,EMAinteger1 is expected. GlobalvarianceL2 is extreme-channel dominated;sharedP3Neck mean/effectiveoffset andConv changes prioritize directactivation measurement. EMAfloatbuffersupdate andfollowMASTER. Pair/Clip causality unresolved;originalLastMaskAP0/80VAL unchanged.12arithmeticfixtures+108checks PASS;442protectedfilesSHAstable. Zero newforward/backward/update/VAL/TEST. Recommend separate4-forward R3-B;notauthorized/notexecuted. [R3 report](../EXP17_J2_R3_BN_DRIFT_REPORT.md).


## Exp17-J2-R2 BN-statistic inference mismatch investigation (2026-11-24)

EXP17_J2_R2_INVESTIGATION_COMPLETE_PENDING_CHATGPT_GATE. CPU25checkpoints and bounded18forwards=15TRAIN+3stride complete; newbackward/update/VAL/TEST0. Same32TRAIN/62GT, J2 running-stat0det versus BNbatchstat24det/18BoxTP (J1 24det/19TP); no saved-state change/calibration. Full/native/serialized and fused/backend control pairs bitwise equal; fusion roundoff retained. BN-stat-dependent train/eval mismatch supported as proximal mechanism; upstream drift/Pair/clip/AMP cause unresolved. Original442criticalfiles/80VALrecords unchanged, formal LastMaskAP95 stays0. CUBLAS warn_only limitation retained. SCIENTIFIC_HOLD_BN_MISMATCH_UPSTREAM_UNRESOLVED; stop before repair/retrain/re-VAL. [R2 report](../EXP17_J2_R2_ROOT_CAUSE_REPORT.md).


## Exp17-J2 Seed42 completed execution after R1 (2026-11-23 UTC)

EXP17_J2_SEED42_FORMAL_TRAINING_COMPLETE_PENDING_CHATGPT_RESULT_GATE. Actual100epochs/2100attempts=commits/20VALevents/80passes/20periodic; AMPskip0; exit0 at2026-11-23T20:36:15Z. Original105/C0 evidence preserved; R1 AUX5closed, MASTER2 retained/EMA2 added, resumed106 under C1. LastMASTER MaskAP95=0 vs J1=.2727438798549706, delta -27.27438798549706pp; all40standard roles zeroAP. SCIENTIFIC_INTERPRETATION_HOLD_UNEXPLAINED_ZERO_AP; static review found no definitive cause, no causal Pair claim, no additional seeds recommended before Result Gate. CPUtensor and46integrity checks PASS; private1.207GB archive copied Windows/SHAverified. No extraVAL/TEST or parameter changes. [Final handoff](../EXP17_J2_SEED42_FORMAL_TRAINING_HANDOFF.md).


## Exp17-J2-R1 isolation repair and exact AUX5 recovery (2026-11-24)

EXP17_J2_R1_EPOCH5_AUX_RECOVERED_TRAINING_CONTINUES. Native activation ownership isolated with original live-state guard retained; CPU72PASS/zero skips includes sealed105 model export and synthetic106 continuity. Original105 checkpoint/221-line journal prefix/authorizations/claim/seal remain; MASTER2 passes reused as explicitly posthoc-associated evidence, EMA2 new passes only, diagnostics reused. AUX5 committed at journal227; continuation starts106 under C1/Addendum and same2100/80 budget. Not a completed scientific result. [R1 handoff](exp17/EXP17_J2_R1_ENGINEERING_HANDOFF.md).


## Exp17-J2 Seed42 formal run: isolation hard gate at update105 (2026-11-23)

EXP17_J2_SEED42_FORMAL_HARD_GATE_AT_UPDATE_105_PENDING_REPAIR_GATE. Approved plan-level authority materialized unchanged G1 formal/VAL bindings; freshCOCO seed42 completed5 training epochs/105effective updates, AMPskip0. Epoch5 MASTER standard/fixed consumed2passes, but live-model isolation failed before role/AUXcommit; EMA not attempted. Preserve105checkpoint/journal/pendingAUX and private evidence. CPU shared-activation alias mechanism reproduced without forward/optimizer/CUDA. No source/Protocol/hyperparameter changes or restart; not a completed efficacy result. [Handoff](../EXP17_J2_SEED42_FORMAL_TRAINING_HANDOFF.md) · [Summary](../results/exp17_j2_seed42_formal/summary.json) · [Repair proposal](exp17/EXP17_J2_SEED42_ISOLATION_REPAIR_PROPOSAL.md).


## Exp17-G1 formal protocol and recovery preparation (2026-11-23)

EXP17_G1_FORMAL_PROTOCOL_AND_EXECUTOR_READY_PENDING_CHATGPT_GATE. Freeze fixed100epochs/2100updates J2 seed42 and independent non-authorizing execution/recovery/VAL/Best/Last/EMA protocol. All2100 nativeLR rows and63warmup positions match J1; AdamWbeta1 stays.937 and finalusedLR=.000199. CPU129PASS includes same-core2100syntheticupdates and committed-boundary/finalization recovery; no research updates or GPU/VAL/TEST. Future20VALevents mean40states/80nativepasses under nativebox+maskAP95fitness, separateFP32MASTER/EMA; fixedLast staysprimary. Permanentclaims,exactcode/data/protocolbindings and ambiguousattempt/AUXhardgates preventautomatic replay. Posttestdisk7.145GB is tight; old50/50Smokebudgetunchanged. Independent ChatGPT Gate and exact private records remain required. [Current handoff](exp17g/EXP17_G1_FORMAL_PROTOCOL_HANDOFF.md).

## Exp17 J2 real-TRAIN engineering (2026-11-23)

EXP17_J2_ENGINEERING_COMPLETE_PENDING_FORMAL_TRAINING_GATE. The explicit Data Gate admits 521 Aligned Polygons / 345 source images / 327 independent groups, preserving 459 historical and 62 new acceptances. Native 668/1266 TRAIN replay matched all 2100 batches with no updates; all 521 Polygons participated. Explicit augmentation replay, sparse shared prefix and A-BN-stat replay passed. Four-state TRAIN calibration retains the original seven-candidate weak-strength HOLD and separately accepts one disclosed additional candidate lambda_pair=4 under unchanged screens. Real 640/batch32 fresh-COCO seed42 Smoke passed 50/50 updates with zero AMP skips, strict master/EMA/AdamW/Scaler reload and native seven-class export. Seventy CPU tests and independent engineering review passed. The 50-attempt budget is exhausted; full 63-position warmup and formal long-run stability remain untested. Formal training, VAL/TEST and generation remain prohibited pending separate Gate. [Current handoff](exp17/EXP17_J2_ENGINEERING_HANDOFF.md).

## Exp17-F user review reconciliation (2026-11-22)

EXP17_F_USER_REVIEW_RECONCILIATION_PENDING_CHATGPT_DATA_GATE. Import the exact 69-row user CSV: 65 Polygon-scoped ACCEPT and four REJECT. The frozen Python importer has 30 coordinate int/float serialization failures; an independent exact-value adapter reproduces all 69 Candidate IDs and bindings without changing any historical file. Reconcile all 576 original rows as 499 inherited candidates, 65 user-accepted candidates, four exclusions and eight technical HOLD. The 564 pending candidates span 373 sources / 353 independent groups; retain 35 historical Raw inference cases separately from three new Raw acceptances and five target-pixel Crop/Bounded cases. Full B remains 668 TRAIN images / 632 groups. Data Gate NOT_GRANTED, formal trusted Pair zero; no models, registration, sampling changes or training. [Current handoff](exp17f/EXP17_F_HANDOFF.md).

## Exp17-E A10 S379 Polygon expansion (2026-11-22)

EXP17_E_A10_379_POLYGON_EXPANSION_COMPLETE_PENDING_HUMAN_AND_DATA_GATE. The authoritative A10 379-source/359-group manifest contains 576 original GT Polygons: 513 intersect B545 and 63 are outside it. Each source keeps one actual frozen A10 N. Current evidence queues are 499 inherited candidates, 14 targeted questions, 55 new human-review candidates and eight locked mapping/support exceptions. Raw inheritance is explicitly same-generation regional inference; Crop/Bounded target-pixel lineage is verified. Full original 668 TRAIN metadata remains the B reference scope. The offline page defaults to 69 human decisions; new user acceptance/Data Gate/Trusted Pair remain zero. Thirty-two CPU tests and actual offline Chrome import/export/identity tests passed; no model, training, generation or registration. [Current handoff](exp17e/EXP17_E_HANDOFF.md).

## Exp17-D historical review reconciliation (2026-11-22)

EXP17_D_HISTORICAL_RECONCILIATION_COMPLETE_PENDING_CHATGPT_DATA_GATE. All 545 current selected Polygons inherit same-version historical user regional acceptance; the new empty G1 form is not evidence of zero historical acceptance. Exact reconciliation yields 357 directly inherited candidates / 257 independent groups, 176 asset-binding-only records / 96 groups and 12 specific evidence questions / 12 groups. Group counts overlap between queues. Current selected user rejection, AI-only and identity mismatch are zero. Historical scope is preserved, no new human or formal approval is created, and no image/model work is repeated. Eleven audit CPU tests pass; existing engineering evidence is reused. [Current handoff](exp17d/EXP17_D_HANDOFF.md).

## Exp17 J2 source-aware Pair preparation (2026-11-22)

EXP17_J2_PREPARATION_COMPLETE_PENDING_HUMAN_PAIR_GATE. User accepted Exp15 three-seed SupCon stability and the separate Exp16 fixed-weight CE negative result. This isolated branch preserves both. All 545 Pair candidates pass identity audit across 376 images / 356 independent source groups; human G1 PASS and trusted Pair remain zero. The full offline review package, 21 CPU tests, three synthetic-only joint GPU updates and one 36-group read-only TRAIN diagnostic are complete. Context domain cues remain a risk. Real native paired augmentation is not implemented; lambda_p is unset; human/Data/calibration/engineering/Formal Gates remain. No real Pair optimization or VAL/TEST. [Handoff](exp17/EXP17_J2_HANDOFF.md).

## Exp15 J-E2 frozen VAL across three seeds (2026-11-22)

EXP15_JE2_MULTISEED_VAL_COMPLETE_PENDING_RESULT_GATE. Both new validation pairs completed eight native passes. All three Mask mAP50–95 paired effects were positive, mean +0.0123911540 and sample SD 0.0104685932. Tears AP and Dent Tiny Recall improved across seeds. Class and size trade-offs remain. Independent Result Gate pending. [Handoff](exp15/EXP15_JE2_HANDOFF.md).

## Exp15 J-E1 matched seed142 and seed242 formal TRAIN (2026-11-16)

EXP15_JE1_MULTISEED_FORMAL_TRAIN_COMPLETE_PENDING_VAL_GATE. Four authorized arms passed 100 epochs and 2,100 updates each with zero AMP skips. Both seeds matched all 2,100 native TRAIN batches and accepted the epoch-100 FP32 endpoints. Frozen VAL awaits independent authorization. [Handoff](exp15/EXP15_JE1_HANDOFF.md).

## Exp15 J-E0 paired multiseed preparation (2026-11-15)

EXP15_JE0_MULTISEED_READY_FOR_FORMAL_GATE. Preserve the accepted seed42 discovery pair and preregister matched seed142 and seed242 pairs. Each new seed matched all 70 initial augmented batches and 21 final-epoch replay batches between J0 and J1. Four one-attempt TRAIN-only GPU smoke arms all updated and strictly reloaded. Formal updates and VAL/TEST inference were zero. A separate formal authorization binds the machine protocol and preflight receipts. [Handoff](exp15/EXP15_JE0_HANDOFF.md).

## Exp15 J-D J0/J1 seed42 frozen VAL pair (2026-11-15)

EXP15_JD_FROZEN_VAL_COMPLETE_PENDING_RESULT_GATE. Four authorized native passes evaluated both epoch-100 FP32 masters on the same 154 frozen VAL images and 296 instances. Actual J0 reproduced historical E0 exactly. J1 Mask mAP50–95 was 0.272744 vs J0 0.249512, a seed42 gain of 2.323 percentage points. At conf 0.25, Mask TP/FP/FN changed from 95/57/201 to 98/56/198. Training updates and TEST inference were zero. [Handoff](exp15/EXP15_JD_HANDOFF.md).

## Exp15 J-C J0/J1 seed42 formal TRAIN (2026-11-15)

EXP15_J0_J1_FORMAL_TRAIN_COMPLETE_PENDING_VAL_GATE. Both arms completed 100 epochs and 2,100 effective optimizer updates each, with zero AMP skips. All TRAIN epochs, ordered sources, augmented tensors, exposure, native optimizer groups and learning rates matched. Epoch-100 FP32 master and EMA identities, optimizer state and strict native reload passed. J1 used fixed lambda 8. VAL and TEST inference, J2 updates and additional seeds were zero. [Handoff](exp15/EXP15_JC_HANDOFF.md).

## Exp15 J-B TRAIN-only SupCon strength calibration (2026-11-15)

EXP15_JB_PASS_READY_FOR_FORMAL_GATE. Eight frozen TRAIN batches at each of three snapshots support fixed J1 lambda 8. Lambda 10 remained a zero-update calibration candidate and exceeded the prespecified snapshot-median screen. J1 lambda 8 completed 70 of 80 allowed attempts, all effective with seven after warmup, zero AMP skips, matched native TRAIN tensors and strict reloading. Formal protocol is bound to calibrated evidence and awaits separate authorization. VAL/TEST inference and J2 updates were zero. [Handoff](exp15/EXP15_JB_HANDOFF.md).

## Exp15 J-A shared-backbone region SupCon (2026-11-15)

READY_FOR_J0_J1_FORMAL_REVIEW. The TRAIN-only J0/J1 prototype reuses the native fused P3 features and weights them by the augmented Polygon raster. Both arms completed 70 effective GPU updates with matching augmented tensors and native schedules, seven post-warmup updates, zero AMP skips and strict engineering-checkpoint reload. Independent auxiliary gradients reached all 120 backbone trainable tensors. Formal auxiliary strength and the matched 100-epoch comparison await independent review and authorization. VAL/TEST inference and J2 updates were zero. [Handoff](exp15/EXP15_JA_HANDOFF.md).

## Exp14 E0/E1-FULL seed 42 frozen VAL (2026-11-15)

EXP14_E0_E1_FULL_SEED42_VAL_COMPLETE_PENDING_CHATGPT_RESULT_GATE. The single authorized paired evaluation completed on frozen VAL, with 154 images and 296 instances in each pass. Mask mAP50–95 was 24.95% for E0 and 23.04% for E1-FULL. Fixed-confidence Mask FP rose from 57 to 66 and FN from 201 to 219. TEST inference remains zero. [Handoff](exp14/EXP14_E0_E1_FULL_SEED42_VAL_HANDOFF.md).

## Exp14 E0/E1-FULL seed 42 formal training (2026-11-15)

EXP14_E0_E1_FULL_TRAIN_COMPLETE_PENDING_VAL_GATE. E0/E1-FULL each completed 100 epochs with 2,100/3,300 effective optimizer updates and 66,800 original exposures per arm. Both epoch-100 FP32 master checkpoints and strict CPU reload passed. Frozen TRAIN data verified unchanged. VAL and TEST inference remain zero. [Handoff](exp14/EXP14_E0_E1_FULL_SEED42_TRAIN_HANDOFF.md).

## Exp14 E0/E1-FULL protocol freeze (2026-11-15)

EXP14_FORMAL_PROTOCOL_READY_PENDING_CHATGPT_GATE. Equal-epoch E0/E1-FULL is preregistered with 2,100/3,300 planned updates and 66,800 original-image exposures per arm. AutoDL verified the formal inputs, native loader with repeatable epoch augmentation, equal COCO initialization, and zero optimizer updates. The fixed epoch-100 master and separate VAL evaluator await authorized execution. [Handoff](exp14/EXP14_E0_E1_FULL_PROTOCOL_HANDOFF.md).

## Exp14-A11-1 bounded GPU Smoke (2026-11-14)

EXP14_A11_1_BOUNDED_SMOKE_COMPLETE_PENDING_CHATGPT_GATE. E0 and E1 each completed 50 effective native AdamW updates on the A10-frozen runtime. E1 consumed 575 repaired-image exposures, and separate mixed and all-empty backward probes passed. AMP skips were zero, engineering checkpoints reloaded strictly, and the frozen deployment passed before-and-after verification. Formal training awaits its own Gate. [Handoff](exp14/EXP14_A11_1_BOUNDED_GPU_SMOKE_HANDOFF.md).

## Exp14-A11-0 AutoDL preflight (2026-11-14)

EXP14_A11_0_COMPLETE_PENDING_CHATGPT_GATE. The A10 runtime release is deployed and byte-verified on the current AutoDL RTX 3080 Ti instance. Frozen VAL and TEST membership and file hashes passed. Ultralytics 8.4.117 read all 215 native TRAIN batches, including mixed and empty-label collations. The initialization checkpoint was hash-verified and loaded on CPU. No training or held-out inference. [Handoff](exp14/EXP14_A11_0_AUTODL_PREFLIGHT_HANDOFF.md).

## Exp14-A10 A dataset freeze (2026-11-14)

EXP14_A10_A_DATASET_FROZEN_WITH_EXCEPTIONS. Closed repair workflow. Imported 254 final selections and joined 138 historical human bindings. Exact selected-image evidence isolated 13 empty-label conflicts. Frozen A contains 379 images from 359 source groups. E0/E1 contain 668/1,047 TRAIN images with identical original labels and frozen holdouts. B evidence stays independent. Training awaits the separate experiment Gate. [Handoff](exp14/EXP14_A10_A_DATASET_FREEZE_HANDOFF.md).

## Exp14-A9D1 full 392-source recovery (2026-11-14)

EXP14_A9D1_FULL392_RECOVERY_COMPLETE_PENDING_HUMAN_CONFIRMATION. All 392 human whole-image positive sources have one disposition. Historical aligned assets are reusable for 138; 166 recovery suggestions await confirmation; 79 sources require a decision; 9 have evidence for proposed whole-image exclusion. No new human confirmations or formal admissions. A9B remains paused. [Handoff](exp14/EXP14_A9D1_FULL392_RECOVERY_HANDOFF.md).

## Exp14-A9-D0 admission diagnosis (2026-11-14)

EXP14_A9D0_DIAGNOSIS_PENDING_CHATGPT_GATE. A9 still has 200 A suggestions from 392 whole-image human-confirmed sources. Read-only diagnostics explain 192 holds and yield 119 deduplicated counterfactual follow-up hypotheses with zero new approvals. A separate regional G1 pilot viewed 36 cases, with six feasibility cases pending independent review. Formal Trusted Pair remains zero. A9B remains paused. [Handoff](exp14/EXP14_A9_D0_ADMISSION_ROOT_CAUSE_REVIEW.md).

## Exp14-A9 final candidate consolidation (2026-11-14)

EXP14_A9_FINAL_DATASET_CONSOLIDATED_PENDING_CHATGPT_DATA_GATE. Five pinned reviews reconcile 956 identities across 523 TRAIN sources and 901 Polygons. The independent candidate package contains 200 A suggestions, with 138 bound empty-label proposals and 62 awaiting pixel asset choice, and 545 B Polygon proposals across 376 sources. All B geometry remains pending the independent Gate. Identity quarantine and formal admissions are zero. New API calls, registration, generation and training are zero. [Handoff](exp14/EXP14_A9_FINAL_DATASET_CONSOLIDATION_HANDOFF.md).

## Exp14-A8 final V4 repair and registration (2026-11-13)

EXP14_A8_FINAL_V4_COMPLETE_PENDING_HUMAN_REVIEW. Four pinned human exports cover 523 frozen TRAIN sources and 901 targets. Final scope was 31 V4 requests across 46 Polygons. All 31 POSTs returned one Raw each, with 31 Aligned and Bounded outputs. Nine historical Raw rescue attempts produced no replacement alignment. Codex reviewed all 31 results with 18 PASS, 7 RETRY_REPAIR and 6 HOLD. The offline page and cross-version registry await human decisions and the independent data Gate. V5 and GPU training are zero. [Handoff](exp14/EXP14_A8_FINAL_V4_REPAIR_HANDOFF.md).

## Exp14-A7B third-round completion (2026-11-13)

EXP14_A7B_V3_COMPLETION_PENDING_HUMAN_REVIEW. All 82 remaining A7 request IDs were sent once, reaching 94/94 cumulative dispatch. All 82 new requests delivered images, including one response with three outputs recovered without another POST. Five prior delivery failures remain locked. The 84 new Raw, Aligned and Bounded outputs passed identity and pixel checks. Codex reviewed all 84, with 23 PASS, 42 RETRY_REPAIR and 19 HOLD. The Chrome-tested supplemental page keeps the prior 23 human-reviewed identities separate. V4 and training runs are zero. [Handoff](exp14/EXP14_A7B_V3_COMPLETION_HANDOFF.md).

## Exp14-A7 targeted repair and registration (2026-11-13)

EXP14_A7_V3_REPAIR_PARTIAL_PENDING_HUMAN_REVIEW. Two pinned human exports cover 523 frozen TRAIN sources and 901 selected Polygons. The combined plan authorized 94 requests for 147 Polygons. The relay stop rule ended dispatch at 12 unique POSTs, with 7 returned images and 82 requests unsent. All 7 new Raw images aligned. The 29 old Raw attempts added 16 Aligned candidates. Codex reviewed all 23 available new or changed candidates, with 13 PASS, 5 RETRY_REPAIR, 1 RETRY_ALIGNMENT and 4 HOLD. The offline reviewer passed Chrome and CSV/JSON validation. New human confirmations and training runs are zero. [Handoff](exp14/EXP14_A7_TARGETED_V3_REPAIR_HANDOFF.md).

## Exp14-A6 targeted repair and registration (2026-11-13)

EXP14_A6_V2_REPAIR_COMPLETE_PENDING_HUMAN_REVIEW. The pinned human export supports 185 distinct TRAIN V2 requests covering 315 Polygons. All 185 POSTs have terminal receipts with zero repeats. The gateway returned 200 Raw images from 181 sources. CPU processing produced 194 Aligned from new Raw and 88 new Aligned from existing Raw. Codex reviewed all 288 new or changed candidates and 598 Polygon decisions. The private comparison page passed Chrome testing and awaits explicit human confirmation. New human approvals and training runs are zero. [Handoff](exp14/EXP14_A6_TARGETED_V2_REPAIR_HANDOFF.md).

## Exp14-A5 full AI visual review (2026-11-12)

EXP14_A5_AI_REVIEW_COMPLETE_PENDING_HUMAN_CONFIRMATION. Codex viewed 530 variants from 523 TRAIN sources and recorded 911 per-variant Polygon decisions. AI PASS 177, RETRY_REPAIR 208, RETRY_ALIGNMENT 100 and HOLD 45. Whole-image A has 101 candidate sources and local B has 222. The private assisted page and original offline page passed Chrome checks. AI suggestions await explicit human confirmation and a separate A/B data Gate. New human approvals, API POSTs, registration and training are zero. [Handoff](exp14/EXP14_A5_FULL_AI_VISUAL_REVIEW_HANDOFF.md).

## Exp14-A5 Pilot40 visual evidence (2026-11-12)

EXP14_A5_PILOT40_VISUAL_EVIDENCE_READY. The fixed 40 variants from 39 TRAIN sources reconcile with the published repair bundle. Two blinded archives contain 20 cases each, with 31 Aligned, 9 alignment-unverified and 66 selected Polygons overall. All 280 archived images pass SHA256 and decode checks. The 120 original and Aligned crops match the frozen coordinates and pixels. Historical controls are private and both AI templates are blank. API POST, new registration, GPU training and review changes are all zero. [Handoff](exp14/EXP14_A5_PILOT40_VISUAL_EVIDENCE_HANDOFF.md).

## Exp14 large-scale repair (2026-11-12)

EXP14_LARGE_SCALE_REPAIR_COMPLETED_PENDING_HUMAN_REVIEW. The 523 audited TRAIN SELECT sources and 901 target Polygons are frozen. All 485 authorized POSTs have verified terminal evidence and at least one image, producing 488 new Raw images. Historical reuse brings native-frame Raw coverage to 523 sources. The private offline bundle has 530 review entries, 379 Aligned candidates across 374 sources and 151 alignment-unverified entries. Six requests needed response recovery with zero repeat POSTs. No new human approvals or Trusted Pairs. Human review and the A/B data Gate determine admission. [Handoff](exp14/EXP14_LARGE_SCALE_REPAIR_HANDOFF.md).

## Current extension (2026-11-11)

Exp14-A4-R1 completed both seed42 arms with 100 epochs and 2,200 effective updates each, zero scaler skips, and finite strictly reloaded final checkpoints. Both arms passed the scale 1→2 transition at update 2,000. Frozen VAL Mask mAP50–95 E0=0.266034 and E1=0.248838, delta −0.017197. At conf=0.25 mask FP fell by 1 and FN rose by 11. EXP14_A4_R1_PENDING_CHATGPT_RESULT_GATE. [Handoff](exp14/EXP14_A4_R1_FORMAL_E0_E1_REVIEW.md).

## Current extension (2026-11-11)

Exp14-A4-D1 paired AMP/FP32 diagnostics on six reconstructed TRAIN batches found all gradients finite. Both precisions produced entirely zero stride-32 box and mask branch gradients in the two batches with zero stride-32 foreground. The four foreground-positive cases retained gradients in both branches. PASS_CONDITIONAL_RESTART. [Handoff](exp14/EXP14_A4_D1_ZERO_GRADIENT_REVIEW.md).

## Current extension (2026-11-11)

Exp14-A4 formal E0 stopped at epoch 43 batch 2 on the predeclared three-batch zero-gradient rule. 42 complete epochs, 926 effective updates, zero native skips, finite checkpoint. E1 and VAL not started. EXP14_A4_PENDING_CHATGPT_RESULT_GATE. [Handoff](exp14/EXP14_A4_FORMAL_E0_E1_REVIEW.md).

## Current extension (2026-11-11)

Exp14-A3-D2 bounded Smoke passed both arms with native AMP init_scale=1. 2 epochs/44 batches/44 effective updates each, zero skips, matched slot and LR trajectories. One isolated E1 zero-gradient proportion spike is recorded. EXP14_A3_D2_PENDING_CHATGPT_FORMAL_TRAIN_GATE. No formal training or VAL/TEST. [Handoff](exp14/EXP14_A3_D2_SMOKE_REVIEW.md).

## Current extension (2026-11-11)

Exp14-A3-D1 replayed the A3 first batch, matched its loss exactly and completed five backwards with zero updates. Scale 65536/4096/256 had nonfinite gradients; AMP scale 1 and FP32 were finite. Native GradScaler probe skipped the underlying optimizer and backed off 65536 to 32768. AMP_SCALE_OVERFLOW_LIKELY. Formal training remains stopped. [Handoff](exp14/EXP14_A3_D1_NUMERICAL_REVIEW.md).

## Current extension (2026-11-11)

Exp14-A3 AutoDL TRAIN-only preflight passed in both arms (684 samples, 22 batches, tail 12). E0 stopped at the first training batch on a non-finite AMP-scaled gradient before AdamW. Effective updates=0; E1 update phase not started; no VAL/TEST. SMOKE_STOP_PENDING_CHATGPT_REVIEW. [Handoff](exp14/EXP14_A3_SMOKE_HANDOFF.md).

## Current extension (2026-11-11)

Exp14-A2 verified 21 A/B-common sources, retained 16 and placed 5 on full-frame support HOLD. Frozen baseline=668 images/1,266 instances; aligned=16 explicit empty labels. E0/E1=684 draws per epoch and 2,200 planned updates each. 38 CPU tests passed. FROZEN_DATA_PENDING_CHATGPT_SMOKE_GATE. [Handoff](exp14/EXP14_A2_HANDOFF.md).

## Current extension (2026-11-11)

Exp14-A1 imported 24 human-reviewed TRAIN variants and verified 22 A candidates and 21 B Pair candidates. All selected final images are aligned. Fifteen variants remain outside priority review. CANDIDATES_VERIFIED_PENDING_CHATGPT_DATA_GATE. No training dataset released. Twenty-seven CPU tests passed. [Handoff](exp14/EXP14_A1_HANDOFF.md).

## Current extension (2026-11-11)

Exp14-A0 completed the offline file audit for 36 frozen TRAIN sources and 39 repair variants. Geometry candidates=29; A/B human pending=39 each; A/B approved=0; label plans on HOLD=44. TRAINING_DATA_NOT_YET_APPROVED. Eleven CPU synthetic tests passed. Stop for ChatGPT data Gate and human review. [Handoff](exp14/EXP14_A0_HANDOFF.md).

Current frozen state (2026-11-09): **`G3D2_CLOSED_BOUNDED_PARTIAL_HUMAN_EVIDENCE`**. The user ended D2 manual landmark collection; no completion of the120 slots is required. The read-only private CSV audit verifies18 Pair variants/120 preset slots:22 CONFIRMED across4 pairs,98 PENDING,15 rule-valid points,7 NEAR-region exclusions and0 complete evaluable Pairs. Valid/confirmed:558_V1=5/6;570_V1=4/9;483_V1=1/1 confirmed (5 other slots PENDING);861_V1=5/6. Mechanical identities are not independently expert-verified. Fixed-transform partial-point TRE is exploratory only; **FORMAL_TRE_GATE=NOT_ESTABLISHED; TRUSTED_PAIR_PASS=0**. No Pair-quality JSON or judgment was reconstructed. Retain SIFT + proportional mapping/Similarity/Affine; future targeted registration repairs require an explicit failure case and scientific necessity. No60-source generation or Local Change formal training. See [final closeout](exp13_cloud/G3_D2_FINAL_CLOSEOUT.md), [handoff](exp13_cloud/G3_D2_HANDOFF.md). CSV/coordinates remain private; historical results, masks, images, permanent locks and protected script unchanged. Stop at ChatGPT Gate for research-route decision.

Latest local engineering state (2026-11-09): **`G3D2_BENCHMARK_READY_PENDING_HUMAN_REVIEW_AND_CHATGPT_GATE`**. An independent mechanical benchmark freezes 18 pair variants / 17 TRAIN sources across six classes, with 120 empty near/far landmark slots and recoverable offline HTML review. Saved C0/C2 transforms and four D1 full-match refits are separately frozen; human landmarks are evaluation-only and no transform is fitted. All current human points=0 and all 18 fresh Pair reviews/true TRE comparisons=PENDING; Trusted Pair PASS=0. D1 interpretation errata distinguish saved/fold/full-refit transforms, C0 16 versus full-cohort 17 passes, and 6 versus 9 test scope. Full frozen-mask audit finds source914's historical valid-target mask omitted441 pixels (saved full-target coverage94.077%); assistant inspection flags 645 V2 composite notch/seam for expert review. Tests: D2 Python8, JS10, Chrome14; existing Python9/UI10 all PASS. Private atlas: `E:\borescope_review_assets\g3d2_mechanical_benchmark_20261109_release_verified\index.html`. See [D2 report](exp13_cloud/G3_D2_MECHANICAL_BENCHMARK_REVIEW.md), [handoff](exp13_cloud/G3_D2_HANDOFF.md). No 60-source expansion or Local Change training; API/GPU/TEST/thesis=0. Stop for ChatGPT audit and actual human review.

Latest local engineering state (2026-11-09): **`G3D1_METHOD_STUDY_COMPLETE_PENDING_CHATGPT_AUDIT_GATE`**. CPU-only G3-D0/D1 compared the frozen 36 G3-C0 pairs and three G3-C2 V2 pairs with deterministic spatially held-out SIFT and ORB Similarity/Affine fits. On C0, SIFT holdout yielded 16 PASS / 17 FAIL / 3 insufficient and ORB 16 / 19 / 1; these diagnostics do not retroactively alter C0 geometry. C2 645 passes both held-out checks and remains a geometry candidate; 556 is insufficient/ORB-tail-fail; 640 fails both on P90. A synthetic known-affine control recovers 0.078 px median corner error. Local target-neighborhood footprint coverage is available for 28 existing C0 masks only and is not evidence of mechanical correspondence. `TRUSTED_PAIR_PASS=0`; six-class 60-source repair batch is not ready. See [G3-D0/D1 research](exp13_cloud/G3_D0_D1_ALIGNMENT_PAIR_QUALITY_RESEARCH.md) and [handoff](exp13_cloud/G3_D0_D1_HANDOFF.md). Private JSON and atlases remain under `E:\borescope_review_assets`; API POST/GPU/training/TEST=0.

Latest preceding state (2026-11-09): **`G3C2_V2_LIVE_READY`**. Five
frozen retry cases were diagnosed; four TRAIN sources are bound to a new
Prompt V2 request Manifest (SHA256
`2689a94ead5f8e395c20a0c38d807acec0af958d65d9001b2598f2e3cc5c0f52`), one
corrosion/UI-overlap source is HOLD, and the batch maximum is four POSTs.
Existing selected Polygon masks were copied unchanged because no supported
physical boundary justified expansion. Dry-run constructed four requests,
with no authorization and POST=0. Price remains `COST_UNKNOWN`; no V2 output,
alignment, composite, or Trusted Pair exists. See
[G3-C2 preparation](exp13_cloud/G3_C2_V2_PREPARATION_REVIEW.md). API/GPU/TEST=0.

Latest local engineering state (2026-11-08): **`G3C1_VISUAL_REVIEW_CLOSEOUT_READY`**. The SHA-pinned recovered review covers the exact 36-source set: 31 `VISUAL_PASS`, 5 `NEEDS_RETRY`, 0 unreviewed. Geometry cross-counts are PASS/CANDIDATE=24, PASS/UNVERIFIED=7, RETRY/CANDIDATE=4, RETRY/UNVERIFIED=1; Trusted Pair PASS remains 0. Five retry records concern changed boundary, three material-completion failures and one corrosion/UI-mask concern. One recorded visual pass has notes rejecting Pair use; it remains unchanged for clarification. Twenty-three unambiguous PASS/CANDIDATE sources are proposed for bounded Pair-fidelity review. No second-batch paid generation is authorized. See [G3-C1 closeout](exp13_cloud/G3_C1_VISUAL_REVIEW_CLOSEOUT.md). API/GPU/TEST=0.

Latest local engineering state (2026-11-08): **`G3C0_REVIEW_UI_RECOVERY_PASS`**. The recovered private four-field review CSV has 36 exact unique sources and 36 completed decisions (31 `VISUAL_PASS`, 5 `NEEDS_RETRY`); all six nonempty notes were preserved. Geometry values match the frozen 28/8 diagnostics. A new private review page restores these decisions, adds transactional CSV import, UTF-8-BOM export, clipboard fallback, read-only Geometry, and guarded local autosave. Node UI tests 10/10 and Python builder tests 3/3 pass. Original review assets are unchanged. See [review recovery handoff](exp13_cloud/G3_C0_REVIEW_UI_RECOVERY_HANDOFF.md). API/GPU/TEST/AutoDL=0.

Latest local engineering state (2026-11-08): **`G3C0_BATCH_ALIGNMENT_READY_FOR_VISUAL_REVIEW`**. A CPU-only, exact-manifest-checked pass processed the saved 36-source G3-B2 batch. SIFT-validated resize/Similarity/Affine geometry candidates=28; alignment unverified=8. The 28 candidates have native-size aligned output, valid masks, and target-only hard/inward-feather composites; outside-target pixels are unchanged. The 8 unsupported mappings retain raw outputs and resize-only display previews, with no aligned composites. All visual review states remain UNREVIEWED and Trusted Pair PASS=0. See [G3-C0 handoff](exp13_cloud/G3_C0_ALIGNMENT_HANDOFF.md). API POST/GPU/TEST=0.

Latest local engineering state (2026-11-08): **`G3B2_BATCH_GENERATION_COMPLETE_PENDING_VISUAL_REVIEW`**. The user-authorized 36-source batch completed with 36 HTTP 200 outputs, one POST per source, zero failures/skips/retries. Usage total was 12,161 tokens; all 36 responses omitted cost, so spend remains `COST_UNKNOWN`. Provider outputs used five dimensions, none matching source dimensions; outputs remain raw and Trusted Pair PASS=0. Private review atlas covers 36/36 sources with all decisions `UNREVIEWED`. See [G3-B2 generation review](exp13_cloud/G3_B2_BATCH_GENERATION_REVIEW.md).

Latest local engineering state (2026-11-07): **`G3B2A_DRY_RUN_READY_FOR_REVIEW`**. The G3-B1 selection CSV and audit hashes match; G3-A revalidation remains PASS (668 TRAIN images, 1,266 instances). The 523-source SELECT pool contains 901 targets; 356 rows meet metadata-only routine-shape filters and 167 need special handling, while confirmed safe-to-generate remains 0 because UI/mechanical-edge evidence is unknown. A separate 30-source/31-Polygon batch proposal has unique groups; every row remains PROPOSED, manually approved NO, paid POST authorized NO. Seven Prompt hashes are pinned; cost is unknown. Tests 4/4 PASS. No POST, GPU training, TEST access, AutoDL startup, or thesis access occurred. See [G3-B2-A review](exp13_cloud/G3_B2_A_BATCH_PREPARATION_REVIEW.md).

Latest local engineering state (2026-11-07): **`G3B1_REVIEW_EXPORT_FIX_READY`**. The user emergency review JSON was validated against all 668 baseline Source IDs and Polygon IDs, then restored to a separate private CSV (SELECT 53 with 172 explicit target Polygons, MAYBE 10, REJECT 28 with target IDs cleared, UNREVIEWED 577). Existing baseline CSV and original HTML remain byte-identical. A separately named repaired page supports corrected decision rules, review counters, CSV round-trip, and emergency JSON download. Regression tests: 15/15 PASS; Node VM workflow smoke and all 3,868 local links pass. No paid generation, GPU training, TEST access, AutoDL startup, or thesis access occurred. See [review export fix handoff](exp13_cloud/G3B1_REVIEW_EXPORT_FIX_HANDOFF.md).

Exp13-G3-B1 source-level human review preparation (2026-11-07): **`G3B1_HUMAN_SOURCE_REVIEW_READY`**. A private offline atlas covers 668 distinct sources and maps all 1,266 Polygon IDs to the existing instance-level review set. Trusted Training Pair remains a separate `PENDING_SEPARATE_GATE`. See [G3-B1 handoff](exp13_cloud/G3_B1_HUMAN_SOURCE_REVIEW_HANDOFF.md).

Exp13-G3-A export integrity and atlas Gate repair (2026-11-07): the frozen Manifest is SHA-verified separately from TRAIN-only `export_manifest.csv`; the export records source IDs derived from existing `stem`, source/export paths and hashes, group/class metadata, and JSON version. Verification checks exact 668-source/file sets, 1,266 Polygons, class counts, annotation identity/dimensions, and archive members/checksum. G2 aggregation promotes any per-source issue to top-level FAIL and separates execution evidence from unknown cost/upstream identity. One private G2 CPU re-audit: `PASS_WITH_LIMITATIONS`, zero source errors, execution verified, cost/upstream identity unknown, geometry and Pair states unchanged. See [fix review](exp13_cloud/G3_A_EXPORT_FIX_REVIEW.md).

Latest independent extension update (2026-10-26): **Exp13.2-H1 `EXP13_2_H1_COMPLETED_PENDING_CHATGPT_GATE`**. One exact historical failure case selected: TRAIN corrosion23/R2 `corrosion_23_mask_A_s055_v2`. Existing DreamShaper output reused; one offline SDXL512 call succeeded,0failure/retry,9.329s,5,528,461,312bytes peak allocated. Historical corrosion-generation prompt deliberately preserved; this does not test normal-metal restoration efficacy or model ranking. SDXL shows suspected invented cavity/arched-edge structures, unlike the specific DreamShaper panel/circular devices; semantic verdict remains pending. Historical crop retains90.94%polygon and is CASE_STUDY_ONLY/NOT_PRODUCTION_ELIGIBLE. Independent CPU validation PASS technical only. H1 successor inherits all16M1calls, cumulative17; Smoke4/4 remaining0, aggregate103/all-local283. Controlled ZIP7,170,070bytes/17PNG SHA256 `9b7251f3470ceef431287d0878d2ec9fb04fa52c3c852268ad1a36194c2bf9e8`. Historic assets preserved; VAL/TEST/raw writes/downloads/training/trusted pairs0. See [H1 review](exp13_2_h1_hallucination_replay_review.md), [handoff](exp13_2_h1_handoff.md). Stop for ChatGPT/user review; no new case, generation, model choice or training authorization.

Latest independent extension update (2026-10-26): **Exp13.2-M1 `EXP13_2_M1_COMPLETED_PENDING_CHATGPT_GATE`**. Explicit user input PASS and bounded12-call authority supersede the earlier M0-R1 pending state only for this run. Six frozen source/crop selections produced12/12 successful calls and6 complete DreamShaper/SDXL pairs,0 failures/retries. Technical CPU verification passed; semantic quality, model winner and24 blind-review fields remain PENDING, trusted pairs0. Controlled anonymous ZIP33,967,690bytes/6sheets, SHA256 `773e9a8942e336b6d96c10d253177f1639dff0dac9b2c4a3564a81f4f8841399`; mapping private. Successor inherits S5: Smoke4/4 remaining0, cumulative16calls, aggregate104/all-local284. Actual RTX3080Ti12GB; historical server checkout/untracked assets preserved; VAL/TEST/raw/split writes/downloads/training0. See [M1 review](exp13_2_m1_execution_review.md), [handoff](exp13_2_m1_handoff.md) and `results/exp13_2_m1_matched_restoration_benchmark/20261026T064000Z_m1/`. Stop for ChatGPT Gate and user blind review; no automatic model selection, extra generation, pair freeze, Local Change or training.

Latest independent extension update (2026-10-25): **Exp13.2-M0-R1 `EXP13_2_M0_R1_PREPARED_AWAITING_HUMAN_INPUT_REVIEW`**. Retained M0 defaults469/260/470/8 pass actual file/pixel-hash verification; new corrosion1/2 pass the unchanged geometry rules, yielding Crack3/corrosion3. Fixed-order expansion stopped after two inspections; supplemental scans0. All6 sources and selected crop IDs remain PENDING user input/whole-context review. Controlled AutoDL ZIP contains16 sheets (6 defaults +10 legal alternatives), exact RGB/grayscale/effective mask assets and pending template; ZIP SHA256 `6f683f6521737437ef37a5f24e24581865fd59467694dca779102c15a3bf53fc`,62,181,247 bytes. M0 exclusions9/23 and all historical evidence remain intact. Future proposed ceiling12, executable0; no model load/inference/download/reservation or VAL/TEST/raw writes/training. S5 stays4/4 occupied/actual, Smoke0, aggregate116/all-local296. See [M0-R1 review](exp13_2_m0_r1_source_reselection_review.md), [handoff](exp13_2_m0_r1_handoff.md), and `results/exp13_2_m0_r1/20261025T122430Z_m0r1/`. M1/A5/Pilot/SSL remain paused.

Latest independent extension update (2026-10-25): **Exp13.2-M0 `EXP13_2_M0_SOURCE_OR_PROTOCOL_HOLD` / `SOURCE_SELECTION_HOLD`**. Fixed pool469/260/470/9/23/8 has only four geometry candidates (Crack3/corrosion1);9 cannot fit all polygons in a native square and23 lacks border context. None is semantically approved. Shared input/protocol and static model hashes are prepared; M1 is not authorized or recommended with this pool. New user overlay accepts eight historical DreamShaper sources and S5 Crack260 visually while preserving scope/variant history; A5 and Local Change training are paused. S5 remains4/4 calls,0 Smoke remaining; new calls/loads/downloads/VAL/TEST/raw writes/training/pair freezes0. See [M0 review](exp13_2_m0_matched_comparison_preflight.md), [handoff](exp13_2_m0_handoff.md), and `results/exp13_2_m0_matched_model_benchmark/20261025T115110Z_m0/`. Historical closed-project facts below remain unchanged.

| Field | Final fact |
|---|---|
| Current phase | `PROJECT_COMPLETE` |
| Option decision | `OPTION_A_DIRECT_FINALIZATION` / `NO_MORE_MODEL_EXPERIMENTS` |
| Dataset | `/root/autodl-tmp/borescope-new-seg-data/v1`; 969 images; 1847 instances; 7 classes |
| Split | train 668/1266, val 154/296, test 147/285; SHA256 `35d577c18eee0a697c4eae9119b9950197f949e8c6c737b57f2018f7f9c9634d` |
| Candidate Freeze | `PASS`; commit `9991fcfcb9cf6c0ab8920ad7deadeed579ce5585`; completed before TEST access |
| Final method | `YOLO11n-seg Baseline`; seed44 |
| Final checkpoint | `/root/autodl-tmp/borescope-new-seg-repro/results/final_verify/exp10_controlled_restart/seed44/baseline100/formal/ultralytics/baseline/weights/best.pt` |
| Checkpoint SHA256 | `2dbec80d31d978bdadcd436cf243921be81903284e00b08c5beb75d9808948e9` |
| Frozen VAL Mask mAP50-95 | `0.3251567516159603` |
| Final TEST Mask mAP50-95 | `0.2716207089319057` |
| TEST access | `true`; phase `ONE_FINAL_FROZEN_EVALUATION` |
| Exp11 execution note | Initial premetric run interrupted and preserved; exactly one unchanged retry explicitly authorized and completed |
| Model selection closed | `true` |
| Post-TEST training | `NO` |
| Post-TEST threshold/model/seed selection | `NO` |
| Hard Mining | `HARD_MINING_NOT_CONFIRMED` |
| Resolution | `NOT_FORMALLY_ANSWERED / DEFERRED_BY_EVIDENCE / FUTURE_WORK_ONLY` |
| Formal training allowed | `NO` |
| Next allowed experiment | `NONE` |
| Exp11 results commit | `fb584621b816de8f344d49daeba2656caee46e92` |
| Final docs commit | `b094d16bacb325e44d61eb4bedad54b00d231790` |

No required experiment remains. Future work is outside the closed experimental phase.

## Post-project independent extension

- `Exp12.0` SimSiam encoder/audit design was added on 2026-08-21 as an independent post-project study.
- Status: `EXP12_3_PASS_SINGLE_SEED_FROZEN_VAL_POSITIVE`.
- It does not reopen model selection, modify Exp00–Exp11, replace the final Baseline, or alter the frozen TEST conclusion.
- Exp12.0 runtime probe PASS on instance `b67c4c8bad-03c084fc`: TRAIN exact-set 668, encoder layers 0–10, output `[2,256,16,16]`, 120 parameter tensors, 1,365,472 parameter elements and 240 state tensors.
- Framework load had `requires_grad=True` for `0/120` encoder parameters. No optimizer, backward, training, VAL/TEST image access or checkpoint occurred.
- Exp12.1-S PASS on 2026-08-22: explicit unfreeze changed `requires_grad=True` from 0/120 to 120/120; optimizer identity covered 120/120 exactly once with no duplicates.
- The first real TRAIN batch produced present/finite/non-zero gradients for 120/120 encoder parameters and changed 120/120 parameters. After one epoch, `changed_ratio=1.0`; checkpoint and export reload matched 120/120 parameter hashes; VAL/TEST image access remained 0/0.
- Exp12.1 formal TRAIN-only SimSiam completed 100/100 epochs with all metrics finite and no collapse threshold breach; fixed epoch 100 was used without early stopping or best-checkpoint selection.
- Exp12.2 PASS: 120/120 encoder parameter tensors and 1,365,471/1,365,472 parameter elements changed; final checkpoint and backbone export matched in-memory parameter hashes 120/120.
- Formal SSL used TRAIN exact-set 668; VAL/TEST image access remained 0/0.
- Exp12.3-S and formal Route A/B fairness Gates PASS: Route B changed 120/120 backbone parameters, survived Trainer construction exactly, and A/B neck/head plus first-batch hashes matched.
- Both routes completed 100/100 epochs, 66,800 TRAIN draws and 1,066 optimizer steps with finite TRAIN losses and reloadable checkpoints; TEST access was zero.
- Frozen VAL Mask mAP50-95 was 0.298981 for Route A and 0.321897 for Route B, delta +0.022916. Mask precision increased while mask recall decreased.
- This is a positive single-seed VAL signal only; it does not replace the final Baseline or modify Exp00–Exp11. Multi-scale work remains outside scope pending separate authorization.

### Authorized Exp12 continuation (2026-08-23)

- This section supersedes the earlier `Multi-scale work remains outside scope pending separate authorization` boundary: the user explicitly authorized completing the remaining Exp12 work.
- Current extension status: `EXP12_COMPLETE_LOCAL_CHANGE_VALID_PROXY_NO_FROZEN_VAL_MASK_GAIN`.
- Exp12.4-S and 30-epoch formal multi-scale local-change SSL PASS; first-step and formal final audits changed 120/120 backbone tensors, and formal changed all 1,365,472 elements.
- Exp12.4 formal proxy IoU ended at 0.952284 without collapse; checkpoint/export round trip matched 120/120 parameter hashes; SSL VAL/TEST access stayed 0/0.
- Exp12.5 Route C fairness and Trainer-initialization Gates PASS; 100 epochs, 66,800 TRAIN draws and 1,066 optimizer steps completed; TEST access was zero.
- Frozen VAL Mask mAP50-95: Route A COCO 0.298981, Route B SimSiam 0.321897, Route C local change 0.293530. Route C minus A = -0.005451; Route C minus B = -0.028367.
- The local-change proxy is valid but produced no single-seed frozen-VAL Mask mAP50-95 gain. Exp12 is complete and Exp00-Exp11 remain unchanged.


## Post-project Exp13 extension

- Exp13.1-R2 controlled generation diagnosis completed on 2026-09-21 with four fixed TRAIN-only sources and 48 successful outputs. It is waiting for visual review and does not reopen the closed project conclusions. No VAL/TEST access, SSL, YOLO training, or downstream training occurred.

### Exp13.1-R2-QA final quality archival (2026-10-21)

- Status: `EXP13_1_R2_QUALITY_GATE_ARCHIVED`; documentation archival only.
- Final quality Gate: `GENERIC_TEXT_ONLY_INPAINTING_NOT_APPROVED_FOR_CURRENT_SSL_SYNTHESIS`.
- This dated decision follows the waiting-review snapshot above; historical R1/R2 Gates and runs are retained. R1 completed 40/40 outputs but failed qualitative quality review; R2 completed 48/48 outputs from four TRAIN-only sources.
- Evidence is the user's authorized account of earlier ChatGPT qualitative review of uploaded contact/diagnosis sheets, not a new review, expert annotation, or complete quantitative scoring. Existing blank review scores remain blank.
- Scope: current DreamShaper-8-Inpainting checkpoint, Crack/corrosion task, and current generation/controlled-diagnosis protocol; no claim that all Diffusion models fail.
- `CURRENT_TEXT_ONLY_INPAINTING_SSL_AUTHORIZATION = NO`
- `SEVEN_CLASS_GENERATION_AUTHORIZATION = NO`
- `FURTHER_R3_PARAMETER_SWEEP = NO`
- `EXP13_2_GENERATION_AUTHORIZATION = NO`
- Ready for Exp13.2-A method research/design discussion only; generation requires separate authorization. Exp00–Exp11 and Exp12 conclusions remain unchanged.
- Evidence: [final quality review](exp13_1_r2_final_quality_gate_review.md); [QA handoff](exp13_1_r2_qa_archival_handoff.md).

### Exp13.2-A0 historical restoration review preparation (2026-10-21)

- Status: `RESTORATION_REVIEW_ASSETS_PREPARED_AWAITING_HUMAN_REVIEW`; user-authorized historical asset preparation only.
- R1 40 outputs/20 sources + R2 48 outputs/4 overlapping sources = 88 candidates/20 source groups (Crack/corrosion 10 sources each). Variants are correlated, not independent samples.
- All referenced source/mask/output files decoded; historical central crop/fit to 512x512 reproduced. Ten source masks are partly cropped (minimum retained area 44.1285%); cropped-away defects cannot count as restoration.
- Prepared 20 source review sheets, two class overviews, diagnostic differences, spatial/file reports and an 88-row human review CSV. All 792 human judgment cells remain blank; no candidate accepted or scored.
- All 195 historical R1/R2 files retained identical SHA256; Phase C1 untracked files, datasets, model caches and previous Gates/templates preserved. No generation/training or VAL/TEST image access.
- Annotation-derived polygon masks must be disclosed as supervision in any future design. Credible pseudo-normal pair count and source coverage remain unknown.
- SSL, seven-class generation, R3 sweep, Exp13.2 generation and Exp13.2-B authorizations remain NO. Stop for ChatGPT/user visual review.
- Evidence: [A0 preparation report](exp13_2_a0_restoration_feasibility_preparation.md); [A0 handoff](exp13_2_a0_restoration_feasibility_handoff.md); `results/exp13_restoration_feasibility/a0_20261021_081812/`.

### Exp13.2-A0-QA source visual screening archival (2026-10-21)

- Status: `EXP13_2_A0_SOURCE_VISUAL_SCREENING_COMPLETE`; source-level qualitative first-pass screening archived only.
- Screening of 20 source sheets: 15 promising for further review, 2 uncertain, 3 corrosion sources restricted. This is not 15 accepted training pairs or a pass-rate estimate.
- Candidate ledger covers all 88 historical variants. Crack 111 v1/v2 have qualitative notes only and still require variant review; remaining 86 are pending. No variant PASS.
- Original A0 blank quality template remains unchanged; 792 judgment cells blank. Formal candidate-level review incomplete; trusted repair-pair set not frozen.
- Exp13.2-A1 method discussion may continue. `FINAL_TRUSTED_PAIR_FREEZE = NO`, `RESTORATION_QUALITY_GATE_PASS = NO`, `EXP13_2_B_AUTHORIZATION = NO`, `SSL_AUTHORIZATION = NO`.
- Evidence source: ChatGPT qualitative screen of user-uploaded source-level review sheets, not industrial-expert review, full variant scoring, or statistical significance. See [screening report](exp13_2_a0_source_visual_screening_review.md), [handoff](exp13_2_a0_source_visual_screening_handoff.md), and `results/exp13_restoration_feasibility/qa_20261021_090000/`.

## Exp13.2-A1 method design (2026-10-21)

Status: `EXP13_2_A1_DESIGN_READY_FOR_CHATGPT_REVIEW`. This is documentation-only; the design is not frozen and no implementation, data construction, training, inference, generation, or pair selection is authorized. The source-level A0 screening is not candidate-level quality approval. `FINAL_TRUSTED_PAIR_FREEZE = NO`, `RESTORATION_QUALITY_GATE_PASS = NO`, `EXP13_2_B_AUTHORIZATION = NO`, and `SSL_AUTHORIZATION = NO`. See [A1 handoff](exp13_2_a1_design_handoff.md).

## Exp13.2-A1-R1 consistency repair (2026-10-23)

Status: `EXP13_2_A1_R1_DESIGN_READY_FOR_CHATGPT_REVIEW`. The user-relayed A1 review was conditional and requested specification repair. P/N/I localization regions, identical T2/T3 difference heads, proposed budgets and future artifact gates are clarified in [R1 response](exp13_2_a1_r1_design_review_response.md) and [R1 handoff](exp13_2_a1_r1_handoff.md). Historical statuses above remain snapshots. Formally trusted/frozen pairs remain 0; the proposed exploratory minimum is at least 10 independent trusted sources, Crack/corrosion each at least 5, pending approval and not statistical sufficiency.

`EXP13_2_A1_DESIGN_FROZEN = NO`; `FINAL_TRUSTED_PAIR_FREEZE = NO`; `RESTORATION_QUALITY_GATE_PASS = NO`; `EXP13_2_B_AUTHORIZATION = NO`; `SSL_AUTHORIZATION = NO`. Design approval is not Data Quality PASS, data approval is not training authorization, and smoke PASS is not formal SSL approval. No implementation, control-data generation, inference, training, or VAL/TEST image access.

## Exp13.2-A2 Batch 01 user decisions and spatial audit (2026-10-23)

Status: `EXP13_2_A2_BATCH01_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT`. User-supplied decisions for 8 historical candidates / 4 independent sources are registered in a separate [overlay](../results/exp13_restoration_feasibility/qa_20261023_batch01_user_review_overlay.csv); no historical screen, template or Gate was overwritten. Three decisions remain pending; Crack111 v2 is visually accepted, Crack470 v1/v2 retain the user's visual-accepted/pending-spatial status without ranking, and corrosion13 v1/v2 are accepted only within the historical crop. Crack146 green marking/blur originated in the input per user and cannot directly be called generation artifacts.

Read-only native-mask audit: Crack470 retains3134/3134 pixels (1.0), despite the preserved conflicting historical crop warning; corrosion13 retains2747/6225 (0.441285140562249) and excludes3478 annotated pixels. Spatial grid consistency is not semantic repair certification. Exact UTC/provenance, counts and hashes: [decision report](exp13_2_a2_batch01_human_review_decision.md), [spatial report](exp13_2_a2_batch01_spatial_audit.md), [handoff](exp13_2_a2_batch01_handoff.md). Historical A0 template remains88rows/792blank cells. No new visual review or model execution.

`FINAL_TRUSTED_PAIR_FREEZE = NO`; `RESTORATION_QUALITY_GATE_PASS = NO`; `EXP13_2_B_AUTHORIZATION = NO`; `SSL_AUTHORIZATION = NO`. A1 design remains unfrozen. Stop for ChatGPT audit; no Batch02, generation, training or subsequent-stage execution.

## Exp13.2-A2 Batch 02 review packet and Batch 01 audit archival (2026-10-23 UTC)

Status: `EXP13_2_A2_BATCH02_REVIEW_PACKET_PREPARED_AWAITING_CHATGPT_AUDIT`. The user-relayed Batch 01 registration/spatial audit is archived as `PASS / BOUNDED` in [audit record](exp13_2_a2_batch01_chatgpt_audit.md). Its three pending user decisions and original overlay remain unchanged. Crack470's registration-time pending-spatial label is preserved separately from the completed technical audit (3134/3134 pixels retained); historical warning remains. corrosion13 acceptance remains crop-only (2747/6225 retained). The original Batch01 manifest is now archived byte-identically with its expected hash.

Prepared only historical TRAIN R1 Crack86/260 and corrosion2/8 v1/v2: 8 candidates / 4 independent sources, 0 join failures, 5 review PNGs. All file/dimension/crop checks agree; corrosion2 mask retained1314/2394 (0.5488721804511278), so cropped-away annotation cannot count as repaired. Other three source fractions are1.0. All user decisions pending; quality/comment fields blank; technical audit and visual decisions are separate. Original A0 template stays88rows/792blank cells. No new quality judgment or models. See [review report](../results/exp13_restoration_feasibility/qa_20261023_batch02_review_report.md), [manifest](../results/exp13_restoration_feasibility/qa_20261023_batch02_manifest.csv) and [handoff](exp13_2_a2_batch02_handoff.md).

`FINAL_TRUSTED_PAIR_FREEZE = NO`; `RESTORATION_QUALITY_GATE_PASS = NO`; `EXP13_2_B_AUTHORIZATION = NO`; `SSL_AUTHORIZATION = NO`. Historical entries remain snapshots; this authorization permits review materials only. Stop after Git delivery for ChatGPT audit and user visual review; no generation, inference, training or subsequent-stage execution.

## Exp13.2-A2 Batch 02 subsequent user decision registration (2026-10-23T09:14:43.048190+00:00)

`EXP13_2_A2_BATCH02_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT`. [Decision report](exp13_2_a2_batch02_human_review_decision.md), [overlay](../results/exp13_restoration_feasibility/qa_20261023_batch02_user_review_overlay.csv), [handoff](exp13_2_a2_batch02_user_review_handoff.md). Exactly 8 user decisions / 4 source groups: 4 ACCEPT, 2 crop-scoped ACCEPT_WITH_SCOPE_LIMITATION, 1 REJECT, 1 ACCEPT_WITH_RESERVATION. These are user visual decisions only, not quality PASS or frozen pairs. corrosion2 retains 1314/2394 annotation pixels; outside1080 remain outside acceptance. corrosion8 v1/v2 decisions stay separate. Original A0/Batch01/Batch02 preparation records are unchanged historical snapshots. Freeze/quality/Exp13.2-B/SSL remain NO. No subsequent experiment; await ChatGPT audit.

## Exp13.2-A2 cross-batch source eligibility audit (2026-10-23T09:34:10.618872+00:00)

`EXP13_2_A2_CROSS_BATCH_SOURCE_ELIGIBILITY_AUDITED_AWAITING_CHATGPT_AUDIT`. [Audit/handoff](exp13_2_a2_cross_batch_source_eligibility_audit.md), [JSON](../results/exp13_restoration_feasibility/qa_20261023_cross_batch_source_eligibility.json). Deduplicate16variants to8sources (Crack5/corrosion3);7sources have user acceptance (4/3), but0have sufficient documented formal admission evidence. Exclusive strata:3 ordinary candidates,1 historical-note-conflict acceptance,2 crop-scoped acceptances,1 reservation acceptance,1 pending-only source. Proposed10/5/5 threshold unfrozen; formal-evidence deficit10/5/5. Batch01 three pending variants and both overlays unchanged. Two Batch02 wording corrections clarify normalized summaries are not verbatim quotes. Freeze/quality/Exp13.2-B/SSL remain NO; no model or next-stage execution.

## Exp13.2-A2 Batch03 review preparation (2026-10-23T09:56:39.699942+00:00)

`BATCH03_REVIEW_PACKET_PREPARED_AWAITING_HUMAN_REVIEW`. [Handoff](exp13_2_a2_batch03_20261023T095257Z_handoff.md); [packet](../results/exp13_restoration_feasibility/batch03_20261023T095257Z_g3l3/README.md). Recomputed20sources minus8covered leaves12; select corrosion1/9/6 and Crack469 by status diversity then numeric ID,3corrosion+1Crack.8R1variants/4sources;13review PNGs; no models or new decisions. Historical overlays and A0 unchanged; all freeze/quality/Exp13.2-B/SSL remain NO. Stop for human/ChatGPT review.

## Exp13.2-A2 Batch03 user decision registration (2026-10-23T10:43:43.207444+00:00)

`EXP13_2_A2_BATCH03_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT`. [Decision report](exp13_2_a2_batch03_human_review_decision.md); [overlay](../results/exp13_restoration_feasibility/qa_20261023_batch03_user_review_overlay.csv); [validation](../results/exp13_restoration_feasibility/qa_20261023_batch03_registration_validation.json); [handoff](exp13_2_a2_batch03_user_review_handoff.md). 8variants/4sources:3REJECT,2crop-scoped ACCEPT_WITH_SCOPE_LIMITATION,1ACCEPT,2blank pending. corrosion6 retains2789/4757 (0.5862938826991801),outside1968excluded; Crack469 versions independent; corrosion9 mechanical-hallucination feedback retained. Formal quality72cells blank; A0/Batch01/02 and original Batch03 unchanged. Freeze/quality/Exp13.2-B/SSL all NO. Stop for ChatGPT audit.

## Exp13.2-A2 Post-Batch03 source eligibility audit (2026-10-23T11:13:32.760984+00:00)

`EXP13_2_A2_POST_BATCH03_SOURCE_ELIGIBILITY_AUDITED_AWAITING_CHATGPT_REVIEW`. [Post-Batch03 audit](exp13_2_a2_post_batch03_source_eligibility_audit.md); [source ledger](../results/exp13_restoration_feasibility/qa_20261023_post_batch03_source_eligibility.json). Rebuilt from A0/manifests/three independent overlays: 20A0 sources; 12covered, 8uncovered; 5pending variant decisions; formal admission evidence sufficient=0. Visual acceptance, scope limitation, reservation and historical contradiction are separate strata. 10/5/5 remains an unconfirmed proposal. No freeze, quality PASS, training or Batch04 authorization; stop for ChatGPT review.

### Exp13 Phase 0 read-only data and ROI audit (2026-10-24)

- Status: `EXP13_PHASE0_AUDIT_COMPLETED_PENDING_CHATGPT_GATE`.
- Frozen TRAIN-only audit completed on 668 images and 1,266 valid polygon instances; all seven classes were covered and 844 native-coordinate ROIs were planned.
- Gates: 0-A PASS, 0-B CONDITIONAL_PASS (geometry usable; gray/padding/FOV border remains heuristic), 0-C PASS, 0-D PASS, 0-E PASS.
- No VAL/TEST access, model download/inference, diffusion, synthetic generation, training, SSL, or raw-data write occurred. No trusted pair or Exp13.2-B/SSL authorization is implied.
- Evidence: `results/exp13_phase0_readonly/20261024T093428Z/`; audit and handoff: `docs/exp13_phase0_readonly_audit.md` and `docs/exp13_phase0_readonly_handoff.md`.

### Exp13 Phase 0-R1 budget and geometry audit repair (2026-10-24)

- Status: `EXP13_PHASE0_R1_AUDIT_COMPLETED_PENDING_CHATGPT_GATE`; R0 outputs remain unchanged.
- Frozen TRAIN-only recheck: 668 images, 1,266 polygons, original 844 ROI merge reproduced; exact polygon and source-union coverage ratio 1.0.
- R1 budget: revised 21-source proposal contains 27 ROIs and 54 planned pilot calls; actual model calls 0. Smoke 4, pilot/revision 74, mean 100-source total 284, p90 total 400; budget is `CONDITIONAL_FEASIBLE`.
- Boundary-risk recomputation is 317/1266 (25.04%) across 202 sources under the documented geometric rule; gray/black/padding remains `UNRESOLVED_HEURISTIC`; merge/re-paste risks remain disclosed.
- Gates: R1-A CONDITIONAL_PASS, R1-B PASS, R1-C CONDITIONAL_PASS, R1-D CONDITIONAL_PASS, R1-E PASS. No Diffusion, training, SSL, trusted-pair freeze, or Exp13.2-B authorization.
- Evidence: `results/exp13_phase0_r1/20261024T100624Z/`; review and handoff: `docs/exp13_phase0_r1_audit_review.md` and `docs/exp13_phase0_r1_handoff.md`.
### Exp13 Phase 1-A model and geometry protocol (2026-10-24)

- Status: `EXP13_PHASE1A_COMPLETED_PENDING_CHATGPT_GATE`.
- Deterministic TRAIN-metadata protocol audit completed without downloading/loading/running a Diffusion model. Polygon edit-core, transition halo, immutable background, FOV uncertainty, clamped ROI, non-square canvas mapping, inverse mapping, order-independent grouping, deterministic overlap ownership, and explicit `ROI_COMPOSITION_HOLD` are implemented and tested.
- Deterministic tests: 8/8 direct assertion tests PASS; result JSON/CSV schema checks PASS. Real frozen TRAIN pilot metadata verifies Burn source `50`; boundary and thin-Crack candidates are recorded with status/risk fields. No image decode, VAL/TEST access, raw-data write, model call, generation, training, SSL, pair freeze, or Exp13.2-B authorization.
- Candidate model and configuration are audit-only. Online license/revision/mask/cache facts remain unverified and runtime fields remain `NEEDS_RUNTIME_SMOKE`; no generated images are stored. Budget counters separate planned/actual/retry calls and block local calls above the 300 cap; GPT fallback remains unauthorized.
- Evidence: `results/exp13_phase1a/20261024T_PHASE1A_PROTOCOL/`; docs: `docs/exp13_phase1a_model_protocol.md`, `docs/exp13_phase1a_geometry_design.md`, `docs/exp13_phase1a_smoke_pilot_protocol.md`, `docs/exp13_phase1a_handoff.md`.

### Exp13 Phase 1-A-R1 implementation repair (2026-10-24)

- Status: `EXP13_PHASE1A_R1_COMPLETED_PENDING_CHATGPT_GATE`.
- Evidence: `results/exp13_phase1a_r1/20261024T113936Z/`; implementation review and handoff are `docs/exp13_phase1a_r1_implementation_review.md` and `docs/exp13_phase1a_r1_handoff.md`.
- Real test execution used the documented standard-library fallback because pytest was unavailable; 9 direct tests passed, exit code 0, with command/stdout/stderr captured in `test_execution.log`.
- TRAIN-only raster compatibility compared all 1,266 polygons against Phase 0-R1 Pillow `ImageDraw.polygon(round(x/y), fill=1)` and retained Pillow as normative. No VAL/TEST access or raw-data writes occurred.
- Native RGB multi-ROI full-image composition is implemented and validated on real TRAIN sources including source `50` with all 7 polygons; shape/dtype, target coverage, and immutable outside-support pixels passed.
- BudgetProtocol now persists an atomic ledger, resumes STARTED calls as occupied, rejects duplicate IDs without double charging, enforces 4/120/300 calls, 100 production sources, 10 retry sources, and unauthorized GPT fallback.
- Smoke protocol is revised to 3 planned ROI calls across one single-ROI and one double-ROI TRAIN source; it remains protocol-only and was not run. No Diffusion, generation, training, SSL, or downstream authorization is implied.

### Exp13 Phase 1-A-R2 minimal engineering closure (2026-10-24)

- Status: `EXP13_PHASE1A_R2_COMPLETED_PENDING_CHATGPT_GATE`.
- R2 repaired the three bounded R1 findings: non-identity RGB re-paste evidence, strict persistent budget accounting, and independent raster-statistics category sets. Evidence: `results/exp13_phase1a_r2/20261024T123606Z/`.
- Standard-library tests passed 9/9 with captured command, interpreter, stdout/stderr and exit code. Real TRAIN RGB composition passed for sources `2`, `17`, `50` and `13`; source `50` covered all 7 polygons in 5 independent ROI groups, with 72 overlap pixels audited.
- Native output shape/dtype, polygon-level changes, immutable support outside the edit mask, padding preservation, mask/RGB synchronization and RGB order independence passed. Overlap conflicts are explicitly held when `hold_on_overlap` is requested.
- BudgetProtocol schema v2 uses a single locked ledger with RESERVED/STARTED/terminal accounting, atomic writes and restart/corruption HOLD. Caps, retry/source limits, group atomicity, GPT denial and two-process contention passed.
- Corrected independent raster sets report boundary 118 polygons/90 sources, thin-Crack-or-small 97/81 and small-area 2/1; each satisfies affected sources <= affected polygons. Historical R0/R1 evidence and the frozen manifest hash remain unchanged.
- No Diffusion/model call, generation, SSL, YOLO training, evaluation, VAL/TEST access or raw-data write occurred. Smoke remains unrun and no trusted pair, downstream training or Exp13.2-B authorization is implied.
- Review and handoff: `docs/exp13_phase1a_r2_final_engineering_review.md` and `docs/exp13_phase1a_r2_handoff.md`.

### Exp13 Phase 1-B SDXL engineering Smoke preflight (2026-10-24)

- Status: `EXP13_PHASE1B_SMOKE_HOLD` / `PREFLIGHT_HOLD`.
- The authorized Smoke did not start. The required Hugging Face metadata request for `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` timed out from `borescope7`; exact revision, license and file manifest could not be verified.
- Environment facts were recorded: RTX 3080 Ti 12 GiB with about 11.9 GiB free at probe time, Python 3.12.3, Torch 2.8.0+cu128, CUDA 12.8, Diffusers 0.35.1, Transformers 4.55.4, Accelerate 1.10.1, and about 30 GiB free on `/root/autodl-tmp`.
- No model download/load/inference, API call, fallback checkpoint, budget reservation, VAL/TEST access, or raw-data write occurred. No contact sheet was produced because no model output exists.
- R2 identifies source `2` as a one-ROI candidate and source `17` as a two-ROI candidate with zero edit-support overlap, but final source/mask hash freeze and Smoke execution remain undone.
- Evidence, review and handoff: `results/exp13_phase1b_smoke/20261024T130500Z/`, `docs/exp13_phase1b_smoke_review.md`, and `docs/exp13_phase1b_smoke_handoff.md`.

### Exp13 Phase 1-B-R1 SDXL preflight recovery (2026-10-24)

- Status: `EXP13_PHASE1B_SMOKE_HOLD` / `NETWORK_HOLD`.
- AutoDL DNS resolved Hugging Face IPv4, but IPv4 TCP 443 failed and IPv6 had no usable route. The Windows controlled host resolved DNS but its bounded HTTPS request timed out. No proxy, TLS bypass, token, certificate or third-party mirror was used.
- Exact model revision, `openrail++` license text, component/file manifest, LFS hashes and FP16 completeness remain unverified. No model download, transfer, load, inference, fallback model or budget reservation occurred.
- Runtime facts were recorded: RTX 3080 Ti 12 GiB; Python 3.12.3; Torch 2.8.0+cu128; CUDA 12.8; Diffusers 0.35.1; Transformers 4.55.4; Accelerate 1.10.1; about 30 GiB free on `/root/autodl-tmp`.
- R2 candidate geometry remains source `2` single ROI and source `17` double ROI, but final source/mask hash freeze and Smoke execution are deferred. No Pilot, pair freeze or SSL authorization is implied.
- Evidence, review and handoff: `results/exp13_phase1b_r1/20261024T132018Z/`, `docs/exp13_phase1b_r1_review.md`, and `docs/exp13_phase1b_r1_handoff.md`.

### Exp13 Phase 1-B-R2 trusted model channel validation (2026-10-24)

- Status: `NETWORK_HOLD` / `MODEL_ARTIFACT_HOLD`.
- This run was read-only network validation only. Windows and AutoDL system DNS returned different unverified answers; Google DoH was unreachable and Cloudflare DoH was reset. Hugging Face root HTTPS, fixed-revision API/resolve, and official `cdn-lfs.huggingface.co` were unreachable within bounded timeouts.
- The supplied reference revision `115134f363124c53c7d878647567d04daf26e41e` and `openrail++` label remain unverified references. No metadata, file list, weights, transfer, cache, model load, inference, or budget use occurred.
- No DNS/hosts/proxy/TLS changes, third-party mirror, token, VAL/TEST access, raw-data write, Pilot, SSL, or training occurred. Evidence and handoff: `results/exp13_phase1b_r2/20261024T134647Z/`, `docs/exp13_phase1b_r2_review.md`, and `docs/exp13_phase1b_r2_handoff.md`.

### Exp13 Phase 1-B-R3 offline SDXL artifact verification (2026-10-25)

- Status: `EXP13_PHASE1B_R3_ARTIFACT_VERIFIED_PENDING_CHATGPT_GATE`.
- User-provided Windows Hugging Face snapshot evidence identifies revision `115134f363124c53c7d878647567d04daf26e41e` and license label `openrail++`; AutoDL did not independently query Hugging Face. Server-side SHA256 verification matched all 19 files against the uploaded Windows manifest (0 size/hash mismatch; 6,941,223,330 verified bytes).
- Archive path safety, isolated extraction, required FP16 component structure, JSON parsing, safetensors header/layout inspection, and offline dependency imports passed. The old partial model directory was left untouched. Model weights and TAR remain outside Git.
- This was static-only: no `from_pretrained`, GPU model load, inference, Smoke budget reservation, VAL/TEST access, raw-data write, SSL, or YOLO training. Diffusers runtime load and 12 GiB Smoke feasibility remain unestablished.
- Evidence: `results/exp13_phase1b_r3/20261025T042354Z/`; review and handoff: `docs/exp13_phase1b_r3_artifact_review.md` and `docs/exp13_phase1b_r3_handoff.md`. Stop for ChatGPT Gate; no Smoke/Pilot/SSL authorization is implied.

### Exp13 Phase 1-B-S1 authorized GPU Smoke preflight (2026-10-25)

- Status: `EXP13_PHASE1B_S1_HOLD`; stopped before model load or inference.
- Source 2 passed its one-ROI TRAIN geometry check. Source 17 has two independent ROIs, but `roi_1` reaches x=718.008 in a 720-pixel image, clamps at the right boundary and overlaps the bright frame/FOV/overlay region; safe support is unresolved. The exact two-source plan was not changed and source 2 was not run by itself.
- R3 local model artifact recheck passed against the supplied manifest (19/19, 6,941,223,330 bytes). This did not invoke `from_pretrained` or GPU loading. Persistent ledger has zero reserved/started/actual calls; VAL/TEST and raw-data writes are zero.
- Input-only source/FOV preview is retained on AutoDL at `results/exp13_phase1b_s1/20261025T044024Z/source_fov_review_contact.png` and not committed. Review/handoff: `docs/exp13_phase1b_s1_smoke_review.md`, `docs/exp13_phase1b_s1_handoff.md`.
- Stop for ChatGPT Gate and explicit resolution of source eligibility; no substitution, Pilot, trusted-pair freeze, SSL, or downstream training is implied.

### Exp13 Phase 1-B-S2 safe source reselection and bounded GPU Smoke (2026-10-25)

- Status: `EXP13_PHASE1B_S2_COMPLETED_PENDING_CHATGPT_GATE`; three real SDXL ROI calls completed, but semantic restoration quality failed and no result is approved for training.
- Source 17 remained excluded for right-edge/FOV/annotation-overlay risk. Source 2 was used for the single-ROI call. Source 65 was the first visually approved dual-ROI candidate in numeric filename order; its supports were disjoint and native round-trip validation passed.
- Pinned local SDXL Inpainting loaded offline. GPU peak was 5,764,813,824 bytes allocated / 6,247,415,808 reserved. Calls took 13.489, 11.473 and 10.400 seconds. The durable S2 ledger records 3/4 Smoke calls, zero retries and one remaining call; future phases must inherit it.
- Native output shapes/dtypes and paste-back checks passed; changed pixels outside edit support were 0 for both images. Visual inspection found a black rectangular artifact in source 2 and dark/implausible output in source 65's small ROI; both outputs are rejected as pseudo-normal samples.
- Audit traceability caveat: the safe-candidate JSON is still `VISUAL_REVIEW_REQUIRED` with null selection, while the frozen pre-inference config and source manifest identify sources 2 and 65 and include source/hash provenance. The malformed process exit-code capture is preserved and not interpreted as success; stdout and terminal ledger report completion.
- TRAIN-only; VAL/TEST access 0/0, raw-data write 0, SSL/YOLO training 0. Generated images/contact sheets and all model files remain outside Git. See [S2 review](exp13_phase1b_s2_smoke_review.md), [handoff](exp13_phase1b_s2_handoff.md), and `results/exp13_phase1b_s2/`.
- Stop for ChatGPT Gate. No Pilot, batch repair, trusted-pair freeze, SSL or downstream training is authorized.

### Exp13 Phase 1-B-S3 zero-inference artifact root-cause audit (2026-10-25)

  - Status: `EXP13_PHASE1B_S3_DIAGNOSIS_COMPLETED_PENDING_CHATGPT_GATE`; CPU-only audit of persisted S2 outputs, with zero new model loads and zero new inference calls.
  - Source 2's black bar first appears in raw SDXL Canvas output: 1,172 new-dark pixels versus input, all inside edit support and 1,154 inside the original polygon. Source 65 roi_1 has 810 new-dark raw-output pixels. Inverse mapping and hard paste do not create these artifacts.
  - Manual review confirms source 2's full context includes GE/UI, physical metal boundaries, dark background and defect; source 65 roi_0 has repeated reflect-padded metal edges; source 65 roi_1 is 66x63 native pixels enlarged 15.515x. These are eligibility risks beyond white-mask overlap.
  - S2 ledger remains authoritative at 3 occupied calls of 4, with one slot held. No output is approved as a pseudo-normal pair. Selection reconciliation and malformed exit-code evidence are preserved without rewriting history.
  - See [S3 review](exp13_phase1b_s3_root_cause_review.md), [handoff](exp13_phase1b_s3_handoff.md), and `results/exp13_phase1b_s3/20261025T141700Z/`. No Pilot, batch repair, trusted-pair freeze, SSL or training is authorized.

### Exp13 Phase 1-B-S4 restoration eligibility feasibility (2026-10-25)

  - Status: `RESTORATION_ELIGIBILITY_PREPARED_AWAITING_HUMAN_REVIEW`; TRAIN-only CPU scan, no model load/inference and no consumption of the remaining Smoke slot.
  - Frozen TRAIN contains 668 images/1,266 polygons. 816 polygons from 530 sources pass geometry proxies; 20 human-review sheets cover all seven labels and 20 distinct sources. Automatic `RESTORATION_ELIGIBLE=0`; machine selection remains null.
  - Exploratory sensitivity: `scale<=4x` plus valid Canvas content `>=75%` leaves 26 polygons/26 sources; `scale<=8x` plus content `>=75%` leaves 116/110. These are engineering filters, not validated science thresholds.
  - Full-context UI/FOV, normal-metal continuity, physical-boundary and padding/mirror risks remain human review requirements. S2 connected components were added as a new CPU addendum without rewriting S3. Route B is suitable only as a separate deterministic CPU control; no pseudo-normal training data is approved.
  - See [S4 review](exp13_phase1b_s4_eligibility_review.md), [handoff](exp13_phase1b_s4_handoff.md), and `results/exp13_phase1b_s4/20261025T075800Z/`. No fourth Smoke, Pilot, pair freeze, SSL or training is authorized.

### Exp13 Phase 1-B-S4-R1 strict candidate review preparation (2026-10-25)

- Status: `EXP13_PHASE1B_S4_R1_STRICT26_REVIEW_PREPARED_PENDING_CHATGPT_GATE`.
- The persisted S4 screening CSV and threshold-sensitivity evidence were independently recomputed. Strict conditions (`train`, geometry eligible, scale <=4, Canvas content >=75%, native short side >=16, unclamped, edge distance >=24px, no support overlap) yield exactly 26 polygons from 26 independent sources: Material missing 14, Burn 8 and corrosion 4. Rebuilt Phase 0-R1 polygon/support hashes match all 26 records.
- The strict set has zero intersection with the original S4 20-sheet packet. A complete 26-sheet CPU review package, category overview, pending CSV and ZIP is on controlled AutoDL under `results/exp13_phase1b_s4_r1/20261025T171500Z_s4r1/strict26_review_package/`; industrial PNG/ZIP assets are not committed.
- UI/FOV, normal-metal continuity, physical boundaries and semantic restoration remain human-review requirements; formal restoration eligibility and selection remain zero/null. S2 remains 3/4 calls with one slot unused; new model load/inference, VAL/TEST, raw writes, SSL and YOLO training remain zero.

### Exp13 Phase 1-B-S4-R2 visual review archival and independence audit (2026-10-25)

- Status: `EXP13_PHASE1B_S4_R2_COMPLETED_PENDING_CHATGPT_GATE`; TRAIN-only, CPU-only, zero model inference.
- The 26 S4-R1 review images were bridged from `CHATGPT_PRELIMINARY_VISUAL_REVIEW`: 24 are not recommended for the current compact ROI text-only SDXL protocol; `285:roi_0` and `378:roi_0` remain method-design review only. Formal restoration eligibility and trusted pseudo-normal pairs remain 0; the bridge is not user acceptance or industrial-expert sign-off.
- The audit verified 26 unique source IDs, image hashes and annotation hashes, no exact collisions, and 325 pairwise proxy comparisons. The exploratory near-duplicate proxy found 0 pairs, but capture metadata and physical-part identity are absent; visual similarity only supports related-scene hypotheses.
- Current compact SDXL remains `HOLD_NO_GO_FOR_CURRENT_PROTOCOL`; historical DreamShaper remains `HOLD_AUDIT_ONLY_NO_DIRECT_TRAINING_REUSE`; classical CPU texture repair is only `CONDITIONALLY_WORTH_A_SEPARATE_CPU_CONTROL_ONLY`. No new experiment is authorized.
- S2 ledger remains 3/4 occupied with one call remaining. This audit added 0 model loads/inference, VAL/TEST access 0/0, raw-data writes 0, SSL/YOLO 0, and did not alter historical assets or split. See [S4-R2 review](exp13_phase1b_s4_r2_review.md), [handoff](exp13_phase1b_s4_r2_handoff.md), and `results/exp13_phase1b_s4_r2/20261025T092025Z/`.

### Exp13.2-A3 DreamShaper historical review preparation (2026-10-25)

- Status: `EXP13_2_A3_DREAMSHAPER_REVIEW_PREPARED_PENDING_CHATGPT_GATE`; TRAIN-only, CPU-only, no new inference or training.
- The historical inventory contains 88 candidates (R1 40, R2 diagnostic 48) across 20 source groups. Sixteen prior user decisions map to R1 variants from eight groups; formal quality PASS and trusted pairs remain zero. All new quality fields remain pending.
- A compact review ZIP for the eight decision-bearing groups is on controlled AutoDL; it is 14,554,299 bytes, SHA256 `cb0160dba7bc957ff8ae8c48615c381fa2898febc32337b049db335bba895565`. Industrial imagery and ZIP are excluded from Git.
- Historical crop truncation affects ten sources; nonzero outside-support changes and unresolved semantic/structure risks require candidate-level review. Crop-scoped acceptances and Crack 470 / corrosion 8 historical caveats remain intact.
- S2 ledger is unchanged at 3/4 occupied with one remaining. This stage added zero SDXL/DreamShaper calls, model loads, VAL/TEST access, raw writes, SSL or YOLO training. Audit generation code ran at server HEAD `787a3be0190dfa9b11c5416a5b686a6bae4598d9`, distinct from reporting branch start `35a2405d549ccdc21ea06eff0a8e91b9face1749`. See [A3 review](exp13_2_a3_dreamshaper_quality_review_preparation.md), [handoff](exp13_2_a3_handoff.md), and `results/exp13_2_a3_dreamshaper_review/20261025T203500Z_a3/`.

### Exp13.2-A4 DreamShaper targeted quality evidence (2026-10-25)

- Status: `EXP13_2_A4_TARGETED_QUALITY_EVIDENCE_PREPARED_PENDING_CHATGPT_GATE`.
- CPU-only TRAIN audit covered five preliminary shortlist variants from three source groups. Pixel-level crop/mask/output evidence and controlled review sheets were created without model loading, generation, training, VAL/TEST access or raw-data writes; semantic restoration quality and trusted-pair admission remain zero.
- The corrected crosswalk reconciles all 16 A3 decisions to the immutable Batch 01/02 overlays with 16/16 decision labels preserved. The source-2 cross-protocol case study is explicitly non-ranking; actual DreamShaper and S2 source hashes differ (`514d...bc03` vs `4993...44c44`) and S2 mask/native dimensions are not directly comparable.
- S2 ledger remains 3/4 occupied with one Smoke slot held; this phase added zero model calls. Controlled five-sheet ZIP remains outside Git on AutoDL. See [A4 review](exp13_2_a4_targeted_quality_review.md), [handoff](exp13_2_a4_handoff.md), and `results/exp13_2_a4_targeted_quality/20261025T221500Z_a4/`.

### Exp13 Phase 1-B-S5 matched-input SDXL single-call study (2026-10-25)

- Status: `EXP13_PHASE1B_S5_COMPLETED_PENDING_CHATGPT_GATE`; one TRAIN-only source (`Crack:260`) and one authorized SDXL call.
- The historical DreamShaper center crop and exact reconstructed 512 mask were reused, enlarged to 1024 without reflect padding, and processed by the pinned offline SDXL model. The model loaded and the call succeeded; the inherited successor ledger ends at 4/4 occupied/actual calls with zero Smoke calls remaining.
- The raw aligned output changed 66,735 pixels outside the mask at threshold >5. Therefore semantic quality remains pending, formal quality PASS is 0, and trusted-pair admission is 0. DreamShaper comparisons are CPU-only and explicitly non-ranking.
- No VAL/TEST access, raw-data writes, Pilot, SSL, YOLO or further inference occurred. See [S5 review](exp13_phase1b_s5_matched_input_review.md), [handoff](exp13_phase1b_s5_handoff.md), and `results/exp13_phase1b_s5/20261025T230000Z_s5/`.

### Exp13 cloud repair G1B–G1F historical synchronization (2026-11-01)

- Independent cloud-extension record: [unified index](exp13_cloud/EXP13_CLOUD_INDEX.md), [Gate summaries](exp13_cloud/reports/), [handoff](exp13_cloud/GITHUB_AUDIT_HANDOFF.md). Exp11 frozen TEST and Exp12 conclusions remain unchanged.
- G1B recorded 1 corrosion23 image-edit POST; G1C/G1D retain `FAIL_PAIR_FIDELITY / HOLD_EXPANSION`. G1E-1 recorded 2 synthetic control POSTs and `MASK_CONDITIONED_SPATIAL_RESPONSE_OBSERVED`; strict mask compliance, direct upstream forwarding and training-pair eligibility are not proven.
- The user selected frozen TRAIN corrosion2 B4:3 ROI `[0,0,320,240)`, 320×240, with 2394 transparent mask pixels (3.1171875%). G1F-0B configuration loading passed. G1F-1A is `PREFLIGHT_PASS`; G1F-1 remains `LIVE_NOT_STARTED` / HOLD for independent ChatGPT GitHub audit and separate paid-call approval.
- This synchronization adds zero API POSTs, generation, probes, DPAPI loads, GPU, training, TEST evaluation or scientific reruns. Only code, fixed prompts, sanitized text and hash-only asset evidence are added; private images/results/approvals stay local. Historical source and metrics are preserved with explicit limitations.

### Exp13-G1F-1 saved single cloud-repair result (2026-11-01)

- Current Gate: `G1F_1_RAW_AUDIT_PREPARED / PENDING_CHATGPT_VISUAL_GATE`; [result summary](exp13_cloud/reports/G1F_1_summary.md), [current index](exp13_cloud/EXP13_CLOUD_INDEX.md), [handoff update](exp13_cloud/GITHUB_AUDIT_HANDOFF.md).
- After the independently audited code baseline and separate user authorization, the user executed one corrosion2 request: `SINGLE_LIVE_TERMINAL`, HTTP 200, one generation POST, no retry, permanent budget occupied. Raw PNG/RGB is 1024x1024, SHA256 `5554bfd54f54709fd20f325c1914b8582b083fce860c70567d26ce7ff85d4a1a`. Historical cloud POST total is now 4; this audit/sync adds 0.
- Output aspect is 1:1 versus 4:3 input. Uniform diagnostic resize/letterbox is not registration. Valid fixed-coordinate >10 change fractions are 96.9507% inside the mask and 65.8497% outside; these conflate layout/scale/appearance and do not automatically fail structure fidelity. CORROSION_REMOVAL, MECHANICAL_GEOMETRY, OUTSIDE_MASK_FIDELITY and PAIR_USABILITY all remain PENDING_HUMAN_REVIEW.
- All 69 files in the original preflight tree remain hash-identical. CPU review material is private; only sanitized text/hash records are synchronized. No new API request, output regeneration, GPU, training, TEST, G2 Pilot or Pair admission occurred. Earlier preflight LIVE_NOT_STARTED records remain historical snapshots; Exp11/Exp12 and prior conclusions are unchanged.

### Exp13-G1F-2 fixed CPU correspondence audit (2026-11-01)

- `GEOMETRY_CANDIDATE` / `G1F_2_ALIGNMENT_AUDIT_COMPLETE / PENDING_CHATGPT_AND_USER_PAIR_GATE`. User acceptance of pseudo-normal appearance is independent of geometric/Pair evidence. See [report](exp13_cloud/reports/G1F_2_summary.md), [fixed protocol/code](../tools/exp13_cloud/g1f2/) and [handoff](exp13_cloud/GITHUB_AUDIT_HANDOFF.md).
- Frozen SIFT/Lowe .75 and Similarity/Affine RANSAC at 3 ROI pixels: after excluding UI, defect and neighborhood, 85 distinct matches yield 85/85 inliers in both models; median/P90 errors 0.256/0.707 and 0.239/0.716 ROI pixels. Inliers span 190.73x142.60 pixels and four supported spatial cells. UI-allowed evidence is not used to grant candidate status.
- Mapping is near-uniform raw-to-ROI scale .31265; ROI corresponds approximately to the raw's top 1024x768 field, rather than full-square letterboxing. Both valid-overlap masks cover >99.85% of ROI. These are engineering candidates only; most target pixels lie outside the normal-feature hull, so repaired boundary continuity and cavity preservation still require explicit Pair Gate. No trusted pair or training eligibility is granted.
- First attempt completed calculation/views but failed NumPy-boolean JSON serialization; a documented serialization-only fix reran the identical protocol in a separate directory. All 33 shared CSV/image files and the protocol are byte-identical across attempts. No scientific parameter tuning occurred. Private assets remain local, inputs unchanged; added API POST/GPU/training/VAL/TEST=0. No G2 or further cloud request is authorized; Exp11/Exp12 and all prior results remain frozen.

### Exp13 G2 three-source preparation (2026-11-02)

- Status: `G2_THREE_SOURCE_PREPARATION_COMPLETE / PENDING_CHATGPT_GATE`; offline source, Polygon, ROI, mask, prompt and hash freeze only. See [sanitized manifest](exp13_cloud/g2/G2_THREE_SOURCE_MANIFEST.json), [preparation report](exp13_cloud/reports/G2_three_source_preparation.md), and [cloud index](exp13_cloud/EXP13_CLOUD_INDEX.md).
- Pilot-4 ZIP and frozen Split Manifest SHA256 match the expected values. Package integrity passes source membership, original image/JSON pairing, dimensions, Polygon bounds, copied-file hashes and package manifest checks for TRAIN Crack260 (`singleton_260`), Crack470 (`near_0007`) and corrosion23 (`singleton_23`). Complete native frames are frozen as ROIs; professional JSON Polygons generate the masks. corrosion23's G1B/G1C/G1D exposure is disclosed; G1F corrosion2 is excluded from the new cohort and all success denominators.
- The planned ceiling is three first-generation POSTs, one per source; retries/fallback/prompt search/concurrency are zero. This preparation does not authorize paid execution. All three outcomes must be recorded and the exploratory Gate requires at least one credible candidate from each class; no significance claim or training authorization follows.
- Preparation and Git sync added API POST=0, GPU/training=0, VAL/TEST access=0 and AutoDL=0. M1 private unblinding data and the thesis repository were not accessed. Industrial images, professional JSON, masks, overlays, outputs and authorization material remain outside Git. Exp11 final TEST and Exp12 conclusions remain frozen.

### Exp13 G2 evaluation correction and three-source executor preparation (2026-11-02)

- Status: `G2_PROTOCOL_CORRECTED / THREE_SOURCE_EXECUTOR_PREPARED / PENDING_CHATGPT_CODE_GATE_AND_USER_PAID_AUTHORIZATION`. The original three-source manifest, sources, images, JSON, full-frame ROI, masks and prompts are unchanged. Versioned [evaluation revision](exp13_cloud/g2/G2_EVALUATION_REVISION_2.json) records Crack260 and Crack470 as `NEW_CLOUD_SOURCE`; corrosion23 is `HISTORICAL_FAILURE_TARGETED_RETEST` due G1B/G1C/G1D Pair Fidelity FAIL. G1B is not a new G2 result; G1F corrosion2 is excluded.
- Evaluation counts are two new Crack-source outcomes, one separate historical corrosion retest, and three independent new-request execution/usage/cost records. No claim of three independent new-source generalization is made. The mixed-class exploratory Gate requires all three request outcomes, at least one credible new Crack, and a credible corrosion23 retest. It does not claim significance or authorize training.
- The final execution bundle SHA256 is `cee4f8efacab9027dcbcfa8b97e17d1edfb5ed72947bb3fc459fcd317ddfa115`. After correcting an undefined source-lock path found in static review and refreshing the executor hash, all three dedicated source wrappers passed offline multipart validation and a DPAPI CurrentUser Dry Run against this final bundle; each verified frozen source/Polygon/mask hashes, prompt file and transmitted-text hashes, and request structure. Child credentials were present only in the Python process environment and removed there; DPAPI ciphertext was unchanged.
- Per-source permanent locks are created exclusively outside the result directory immediately before a future single POST. Matching source receipt, exact source confirmation, bundle SHA and empty source slot are mandatory. Global live concurrency is zero; each source has one slot and the G2 maximum is three. No real receipt or production STARTED marker was created. Actual API POST=0, network requests=0, GPU/training/VAL/TEST/AutoDL=0. See [executor preparation report](exp13_cloud/reports/G2_protocol_executor_preparation.md) and [result audit protocol](exp13_cloud/g2/G2_RESULT_AUDIT_PROTOCOL.md).
- The DPAPI check only confirms that the configured ciphertext decrypts and the child receives/removes a nonempty value; it does not validate relay authentication or establish API compatibility. Exp11 final TEST and Exp12 conclusions remain frozen.

### Exp13 G2 closeout and G3-A preparation (2026-11-07)

Status: `G3A_WAITING_AUTODL_TRAIN_EXPORT`. G2 three-source execution closeout
completed with one fixed CPU audit over Crack260, Crack470 and corrosion23.
User visual acceptance is recorded separately; execution checks are verified at
one POST/HTTP 200 each, while billing evidence remains incomplete because
reported cost was not returned. Geometry states are Crack260
`GEOMETRY_CANDIDATE`, Crack470 and corrosion23 `GEOMETRY_UNVERIFIED`; all three
remain `PAIR_USABILITY_PENDING`, with trusted pairs and training authorization
at zero. Windows does not contain the complete frozen 668-image TRAIN
image/professional-JSON export, so no full atlas was generated. Export,
verification and seven-class private atlas tools are prepared and fixture-tested.
API POST=0 for this local work, GPU training=0, TEST image access=0. See
[G3-A handoff](exp13_cloud/G3_A_PREPARATION_HANDOFF.md),
[G2 closeout](exp13_cloud/reports/G2_closeout_20261107.md) and
[G3-B reuse plan](exp13_cloud/G3_B_REUSE_PLAN.md).
# Latest local engineering state (2026-11-08): **`G3B2B_EXECUTOR_READY_FOR_HUMAN_REVIEW`**. The private expanded proposal contains 36 distinct TRAIN sources (Burn/Crack/Dent/Material missing/Tears/corrosion=6 each), retaining the prior 30 and adding six corrosion sources (10 selected Polygons); all review rows are PENDING and manual approval/paid authorization=0. Expanded Manifest SHA256 `2f9d0ca453bd277a61f5b8a3a4dd6e721b9218f98ef8334a00ff952b63720faa`. G3 executor dry-run prepared 36 requests with API POST=0. Mock regression tests 9/9 PASS. Provider legal identity, resolution compatibility and price remain unverified/COST_UNKNOWN; no Trusted Pairs. See [G3-B2-B handoff](exp13_cloud/G3_B2_B_EXECUTOR_PREPARATION.md).
