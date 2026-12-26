# Decision log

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

COMPLETE_VAL_ONLY。按冻结口径选 J0。SupCon 跨种子主增量反向，PCSS 额外增量两次均负。保留负结果和去 Tip 对照，结束搜索。未审不判优，TEST 继续冻结，CPU 导出通过，未上板。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-E01-EXPORT · J0 联合 Best 导出与恢复

PASS_CPU_PARITY。保持 T02 MASTER E175，T06 独立复现。仅报告静态 FP32 图和相同后处理的输出一致性。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D08-H200 · T08 · Seed142 J2 SupCon 与 PCSS

PASS_H200。93 FP 上限内 J1→J2 总 TP 127→118，Burn 20→23，tiny 2→3，corrosion 36→34。125 TP 时误报 85→124。[两种子三臂公平性](../../results/pcss_phase6b/d08/fairness01/FAIRNESS.json)与[全部八臂证据](../../results/pcss_phase6b/e00/evidence01/EVIDENCE.json)已核对。完整 PCSS 供包与独立 CPU 记录一致。八次下游名额已用完，正式训练结束，进入模型选择和交付。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D07-H200 · T07 · Seed142 J1 SupCon

PASS_H200。同一误报上限内 Burn 从 21 到 20，tiny 从 3 到 2。corrosion 从 38 到 36，large 从 2 到 4，腐蚀命中组数从 10 到 12。两个种子的 Best 和等召回误报变化方向相反。去掉 Tip 后两种子 Best 增量同向但较小。保持 T08 已通过 Smoke 的原配置，完成最后一次正式启动。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D06-H200 · T06 · Seed142 J0

PASS_H200。本臂固定用作 Seed142 的 J0。125 TP 时误报 52 个，93 FP 上限内实际为 131 TP、85 FP，Burn 21/81，corrosion 38/109，其中 tiny Burn 3/31、large corrosion 2/19。跨种子差异只用来描述波动，T07 和 T08 分别按同种子比较。沿用联合 Best，不改用 E190 选模。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D05-H200 · T05 · Seed42 J2 SupCon 与 PCSS

PASS_H200。同为 125 TP，误报由 J1 的 56 增至 72。93 FP 上限内 J1→J2 总 TP 138→132，Burn 22→23，tiny Burn 仍为 3/31。corrosion 43→40，large 6→3，命中组从 14 降到 11。虽有局部收益，当前种子不支持额外加入 PCSS。独立回放 4,200 步一致，[三臂公平性](../../results/pcss_phase6b/d05/fairness01/FAIRNESS.json)通过。按原计划从 T06 开始 Seed142 的三臂，不据此重设系数或曝光。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D04-H200 · T04 · Seed42 J1 SupCon

PASS_H200。这一种子支持等召回下减少误报。Burn 的 Mask AP 下降，tiny 仍为 3/31。93 FP 上限内总体命中组从 66 降至 63，收益并未覆盖更多组。保留两种方向的结果，T05 按冻结计划在此基础上加入严格同源 PCSS，第二种子独立复核。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-ROTATE01 · T02、T03 与私有缓存回查

CONFIRMED。双索引与服务器回查通过。T02 的早期操作因目录占用停在移除前，本次重新测量净变化。保留最近两份恢复状态及两角色端点。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-REPLAY01 · 双种子独立同源回放

CPU_REPLAY_VERIFIED。严格同源日程继续用于 T05、T08。完整训练结束后再逐行核对九个字段，区分独立供包一致性和检测性能。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D08-SMOKE01 · T08 J2 Seed142 B05 恢复与预测

PASS_SMOKE。仅允许 T08 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D07-SMOKE01 · T07 J1 Seed142 B05 恢复与预测

PASS_SMOKE。仅允许 T07 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D06-SMOKE01 · T06 J0 Seed142 B05 恢复与预测

PASS_SMOKE。仅允许 T06 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D05-SMOKE01 · T05 J2 Seed42 B05 恢复与预测

PASS_SMOKE。仅允许 T05 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D04-SMOKE01 · T04 J1 Seed42 B05 恢复与预测

PASS_SMOKE。仅允许 T04 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-H200 · T03 原生与密集头全程配对

PASS_NEGATIVE。选择 T02 原生 A0 加 B05。后续五次仅用于双种子三臂，B03 未审项维持原状。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-D00-PEAK01 · 原生 A0 B05 的 J2 峰值

PASS_L1_PEAK_ONLY。本步允许原生 J2 进入资源评估，正式准入还需独立 Smoke 与容量检查。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-SMOKE01 · T03 J0 Seed42 B05 恢复与预测

PASS_SMOKE。仅允许 T03 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-H200 · A0 Seed42 J0 域蒸馏初始化

PASS_WITH_LIMITS。保留 B05，比较一次同初始化的 Dense-only，余下五臂留给核心。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C03-L1 · Dense-only J0 A0 B05 初始和训练路径

PASS_L1_ZERO_UPDATE。可进入候选比较。训练目标和头结构一起改变，归因限整体。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-SMOKE01 · T02 J0 Seed42 B05 恢复与预测

PASS_SMOKE。仅允许 T02 同策略正式训练，启动前重新核算存储。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C01-H200 · Recipe-S Seed42 J0 完整训练

PASS_NEGATIVE。不将 Recipe-S 作为后续配方。等 125 TP 误报增加 9，Burn 受损。T02 回到 A0。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C02-INIT · DINOv2 域内空间蒸馏

PASS_FORMAL_INIT。只迁移主干 0～6 层，效果按匹配的完整 H200 核定。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-RS-03 · A0 双种子回放与首轮 N 供包

PASS_L1_CPU。A0 Seed42 的 R3 历史控制只可用于身份相符的比较。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-RS-02 · 两种子 S 回放与严格同源供包

PASS_L1_CPU。保留严格重排。微小 Burn 新增实例同图集中，不据此声称跨组改善。T01 正式进行中。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-C01-SMOKE01 · Recipe-S J0 Seed42 恢复与逐图验真

PASS_SMOKE。仅准入同一身份的 T01 J0 正式运行，短程结果不参与比较。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-IO-01 · 首轮回放、初始化及逐图评价链验收

PASS_L1。准许按完整清单进入 T01 工程验证。正式训练仍须独立恢复等价、资源和输入准入。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B06-01 · 四结构压力、梯度、目标分配及 CPU ONNX

PASS_L1_WITH_LIMITS。Small 和 P2 成本按卸载估算。原生 Nano 保留首项 Recipe-S 严格对照，不提前指定最终胜者。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B05-02 · Nano 空间蒸馏工程验证

PASS_SMOKE。技术准入不等于性能收益。保留一次正式预训练上限。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B04-02 · PCSS 同源预算与来源覆盖双种子审计

PASS_OFFLINE_ONLY。全局再分配未增加独立覆盖且使极小 Burn 集中，仅允许逐步策略进入真实供包验真。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B05-01 · 外部数据资格与 TRAIN 组间探针

PASS_L1。外部数据暂不准入。优先评估 TRAIN 内空间蒸馏，留出探针不代表下游 AP。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B02-01 · B02 原生增强优化器及 B04 SupCon 诊断

PASS_L1。Recipe-S 固定 V1 仅改缩放。保留现有 AdamW、stride4 互斥池化与两处局部 FP32。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B01-01 · B01 冻结三臂补评与空间诊断

PASS_L1。保留 640 整图，960 与固定切片的实际检出与误报不足。固定点不能证明等召回误报普遍降低。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-B03-01 · B03 数据质量复核工作台

REVIEW_READY。仅收取审核意见，模拟记录不得纳入裁决。冻结配置前须再次汇入实际回执。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-P6-P00-20261214 · Phase 6B–6E 运行预检与历史边界

PASS_METADATA_ONLY。采纳用户六项修订。严禁短程 AP 淘汰，最多八次新增下游和一次预训练。历史 TEST 已用，不能作为首次盲测。 [执行与交接](pcss_phase6b/PHASE6_FINAL_HANDOFF.md)

## PCSS-STORAGE-R3-20261214 · 存储维护通过

已退役 TRAIN 扫描缓存须具备同一代次提交记录和退役回执，训练回放与原始标注继续保护。保留两次故障的 227 份缓存和全部关键端点。后续按臂归档、逐成员验真和轮转，P2 与 Small 须另行获准后以 Smoke 实测判定。[治理交接](pcss_storage_r3/STORAGE_R3_HANDOFF.md) · [清理验收](pcss_storage_r3/DELETION_ACCEPTANCE.md) · [容量预算](pcss_storage_r3/FUTURE_CAPACITY_PLAN.md)

## PCSS-PHASE6A-AUDIT-20261213 · 仅执行 CPU 审计

本轮不更改冻结成员、标注、评价和 PCSS 资产。521 个可信候选在 Seed42 / Seed142 分别实际覆盖 497 / 495 个。YOLO26 同架构完整方法相对 J0 的 Best Mask +0.54 pp，去 Tip curl 为 −0.20 pp。现有证据不足以裁定普遍增益或触发重训。建议先核实来源、监督规则和逐图评价。独立科研 Gate 待定。 [交接](pcss_phase6/PHASE6_HANDOFF.md) · [数据](pcss_phase6/DATASET_QUALITY_AUDIT.md) · [评价](pcss_phase6/EVALUATION_RELIABILITY.md) · [版本建议](pcss_phase6/DATASET_V2_DECISION.md) · [论文逻辑](pcss_phase6/THESIS_RESEARCH_LOGIC.md)

## PCSS Phase 5 YOLO26 Seed42 迁移

正式矩阵 COMPLETE，核验 480 份正式 VAL。等待独立科研审计。 [协议](pcss_phase5/PHASE5_PROTOCOL.md) · [结果](pcss_phase5/PHASE5_RESULTS.md) · [交接](pcss_phase5/PHASE5_HANDOFF.md)

## PCSS Phase 4 · 独立 Seed142 回放与四臂 H200

Seed142 正式状态 COMPLETE，本轮共提交 640 份 VAL。独立回放实测 495 个匹配 Polygon。C2 仍为本轮的冻结候选，等待科研审计。 [协议](pcss_phase4/PHASE4_PROTOCOL.md) · [结果](pcss_phase4/PHASE4_RESULTS.md) · [交接](pcss_phase4/PHASE4_HANDOFF.md)

## PCSS Phase 3 · C2 冻结及 C5 配对准入

用户确认 Phase 2 PASS 并冻结 C2 候选。J0 E200 已完成，C5 配对公平性 HOLD。J0 提交 4,200 次有效更新与 160 份 VAL。等待独立科研审计。 [协议](pcss_phase3/PHASE3_PROTOCOL.md) · [结果](pcss_phase3/PHASE3_RESULTS.md) · [交接](pcss_phase3/PHASE3_HANDOFF.md)

## PCSS-V04-PHASE2-SEED42-H200-20261207 · 五臂完成，最终方法待审

完整执行达到 21,000 次有效更新和 800 份提交 VAL，原 Pilot-AN 继续 HOLD。冻结主指标的最高读数出现在 C2，六类宏均值最高出现在 C4，C3 的受控组合在本轮低于 C2。Phase 2 在五臂 Seed42 停止，最终方法选择等待 ChatGPT 独立审计。 [五臂结果](pcss_phase2/PHASE2_RESULTS.md)

## PCSS-V04-PHASE2-SEED42-H200-20261207 · Phase 1 Gate PASS 与正式五臂授权

用户转达 ChatGPT 对 `58d503a725cf0b18876b0268f60091bfad704877` 的独立科研审计 PASS，批准五臂 Seed42 H200。C3 冻结 P3+Proto.cv2 的 12+12，C4 冻结 Proto.cv2 当前批的梯度限幅与 ε=1e−12。所有臂从首步使用已验收局部 FP32。工程 Smoke 通过后串行执行。 [协议](pcss_phase2/PHASE2_PROTOCOL.md)

## PCSS-V04-PHASE1-MECHANISM-20261207 · 科研 Gate 待审

同源 N 的空间选择性主要来自背景响应下降。A-only 读出表现有类别和层差异，历史 AP 不能只由单一 ROI 探针解释。Phase 1 提名 Neck P3 与 Proto.cv2 的两尺度组合和 Proto.cv2 梯度强度上限，四臂矩阵及原固定 PCSS 继续验证均待 ChatGPT 独立审计。J1-H200 E50 保留原回执及缺失标记，原 Pilot-AN 维持 HOLD。 [审计材料](pcss_phase1/PHASE1_RESULTS.md)

## PCSS-V04-AN-UPDATE3571-SNAPSHOT-SEARCH-20261203 — 所查范围无可验真快照

已连接 borescope7，核验 E170 实物、3571 末条步账本与数值 HOLD。正式及临时目录、备份和本地归档的候选均可排除。账本证明 3571 已更新，未发现该步完整状态。停止，保持原 HOLD，等待单独授权。 [交接](pcss_v04/PCSS_V04_AN_UPDATE3571_SNAPSHOT_SEARCH_HANDOFF_20261203.md)

## PCSS-V04-AN-E171-FORENSICS-20261203 — 档案核验完成，根因定位 HOLD

依据原日志和代码确认 Update3572 在反传前于 A 路 YOLO 汇总损失报非有限。J1/Pilot-A 的同一封存批次有限，当前步 N/PCSS 输出晚于该标量。Update3571 更新已落盘至账本，完整可恢复状态止于 3570。未获得可验证的 3571 张量状态，未运行重放或更改参数。保留原数值 HOLD，等待审计。 [证据与交接](pcss_v04/PCSS_V04_AN_E171_FORENSICS_HANDOFF_20261203.md)

## PCSS-V04-H200-CONTINUATION-SEED42-20261130 — A E200 PASS，AN E171 HOLD

用户授权从各自 E50 完整恢复，冻结 λ=24 及 H200 调度。隔离恢复通过，先验收 A 再启动 AN。AN E55 的数据传输故障由短 IPC 路径修复，从完整 E55 状态完成待提交评价，重放训练更新为 0。AN 在 E171 的 Update3572 出现前向 YOLO 非有限，保留完整 E170 checkpoint 和 Update3571 账本并停止。A E200 的七类 Mask AP50–95 小幅升，Mask AP50 与 Box AP50–95 降，六类敏感性转负。AN 的 E170 局部优势与数值 HOLD 均如实保留。 [终态报告与交接](pcss_v04/PCSS_V04_H200_CONTINUATION_HANDOFF_20261130.md)

## PCSS-V04-J1-H200-EARLY-AUDIT-20261130 — 只读三臂主任务对照

复用 J1-H200 与 PCSS 既有 TRAIN 指纹和 E5–E50 的四种 VAL。J1 AP50 从控制台按原评价顺序和精度提取。E50 A 的同轮总体指标下降，AN 的 Standard AP50–95 改善与 AP50 下降并存。Tip curl 类别对宏平均的影响单独量化。保持原实验与 λ，等待后续审计和决定。[对照交接](pcss_v04/PCSS_V04_J1_EARLY_AUDIT_HANDOFF_20261130.md)

## PCSS-V04-PILOT-SEED42-20261130 — 两臂串行 50 Epoch 已验收

按用户授权 λ=24，H200 学习率前 50 轮，先完成并验收 A 再从独立 Fresh COCO 启动 AN。验收兼容修正原生 FP32 摘要的字段格式，保留原始停止回执，额外更新与 VAL 均为 0。两臂训练输入逐步一致，共 2,100 次更新、80 个 VAL Pass，AMP Skip 和 TEST 为 0。AN 的同轮 E50 Mask 与 Box 均更高；Best Mask 与类别结果保留差异。停止等待下一步决策。[结果与交接](pcss_v04/PCSS_V04_PILOT_HANDOFF_20261130.md)

## PCSS-V04-LAMBDA-AUDIT-20261130 — 共同尺度与局部 Proto.cv2 梯度

原始配对规则下确定步骤 2060，并与原三批在三种状态上测量完整梯度和 Burn 条件梯度。完整及局部 Proto.cv2 激活余弦均接近正交，λ=56.249 的 E5 Proto.cv2 参数最大转角约 46°。EXP18 中位数区间作为历史参照，本轮扰动范围作为新的待审建议。λ=24 是混合目标的优先候选，λ=16 覆盖更严格的 Burn 局部条件压力，两个数值均未冻结。优化器更新、训练、VAL、TEST 为 0。[专项交接](pcss_v04/PCSS_V04_LAMBDA_AUDIT_HANDOFF_20261130.md)

## PCSS-V04-TRAIN-INTEGRATION-20261130 — Batch32 接线和 Lambda 审计

按授权集成 16×16、1.3 倍 ROI、同源回放和冻结六类权重。三个固定真实 Batch32 在 Fresh/E5/E50 做两臂同图标定。历史尺度参照产生空区间，记录折中测点及越界，正式 Lambda 保持 `null`。空配对以真实封存共同曝光为口径，完成一次隔离 J1 更新和 Decoder AdamW 状态一致性检查。Pilot-A / Pilot-AN 未获放行。配对定义沿用冻结共同曝光口径，Burn 只覆盖合成标签，供下一轮审计。[集成交接](pcss_v04/PCSS_V04_INTEGRATION_HANDOFF_20261130.md)

## PCSS-V04-PREPARATION-20261129 — 配对几何与最小 CUDA Smoke

按授权复用冻结 TRAIN 配对身份统计 497 例几何，检测共同 Valid、其他 GT、截断和 16/28 的标签及 stride 4 支持。16 为建议，28 保留作敏感性对照。新隔离实现验证 A 原生训练前向、N 停止梯度且使用当前 A 的 FP32 biased BN 统计至 Proto.cv2、同参数量 A-only 对照、双掩膜 Dice 及全局权重按实例数归约。真实 CUDA Smoke 通过，只使用合成模型输入和冻结曝光统计。无研究参数冻结或短程实验放行。[证据与交接](pcss_v04/PCSS_V04_HANDOFF_20261129.md)

## EXP18-FORMAL-H200-COMPLETE — 三臂通过运行验收

依批准次序完成 J1、A1-True 和 A1-Shuffled，每臂 200 Epoch、4,200 次有效更新、160 个 VAL pass。三臂输入和学习率逐步对账，两条 A1 的 N 输入和状态头初值相同。E0/E100/E200 及 Best/Last 保留，TEST 封存。[完整交接](exp18/EXP18_FORMAL_H200_RUN.md)。

## EXP18-VAL-WORKER-RECOVERY — 修复后从原 E10 续训

原 E5/E10 评价结果保留。按用户授权修复 VAL worker 清理，37 项 CPU 回归通过。从第 210 步完成 30/30 SHA 一致重放再继续正式三臂。E15 按原计划评价，四个 pass 结束后无残留 worker。[恢复与验收](exp18/EXP18_FORMAL_H200_RUN.md)。

## EXP18-FORMAL-H200 — 用户批准启动三臂正式训练

批准部署 a05b160，冻结 H200 依次执行 J1、A1-True、A1-Shuffled，每五轮四个 VAL pass 各保留一份汇总。普通工程修复后用 d9db5c7 运行，正式配置文件逐字节一致。保留两次失败现场。当前 J1 已完成 E5，TEST 保持封存。[运行与重启记录](exp18/EXP18_FORMAL_H200_RUN.md)。

## EXP18-FORMAL-V2-SUMMARY — 评价汇总留存和容量通过

用户批准只保留 480 个既定 VAL pass 的汇总指标。固定阈值和分尺度统计在原 pass 内完成。现有项目配额足够，正式入口接通 V2 两轮缓存和导出。保留正式执行的独立授权边界。[容量与运行入口](exp18/EXP18_VAL_SUMMARY_STORAGE.md)。

## EXP18-FINAL-PRETRAINING-VALIDATION — CUDA 冷恢复通过，正式训练 HOLD

正式 H200 冻结 J1 → A1-True → A1-Shuffled。两条 A1 正式系数共用 10.198122024536133，J1 无 A1。当前配额及逐图 VAL 留存规划不满足容量证明，生产路径缺原生 V2 接线。保持执行授权 false，未创建正式 Claim 或发起训练和 VAL/TEST。[报告](../EXP18_FINAL_PRETRAINING_VALIDATION_REPORT.md)。

## EXP18-V2-COLD-RESTORE — 冷启动与双槽探针 CPU 验收

固定 A1-Shuffled、步 2064/2071/2079、两处进程中断，真实 CPU Linux 持久化与合成状态通过， V2 轮换只退役 G1。未来真实 GPU 工程预算为 4 A、3 N、4 联合反向与更新、2 次恢复，正式 λ=null，等待独立审查。[验收](../results/exp18_cpu/cold_restore_v2_20261128/README.md)。

## EXP18-AMP-SHORT-RESTORE — 三臂短程恢复通过

用户独立授权候选 λ=10.198122024536133 的短程临时路径。采用封存步 2064、2071、2079，连续三步后从第 2 步恢复并重做末步，按原预算限制为 12 次更新。三臂完整状态哈希一致，触发 HOLD 的条件均未出现。范围为同进程单步重放，跨进程冷恢复、真实 V2 槽位与 Journal 故障恢复、正式存储容量待审。正式 λ=null，训练、VAL、TEST 均为 0。[证据与范围](../results/exp18_gpu/3080ti_short_restore_20261128/README.md)。

## EXP18-AMP-LAMBDA-CAL — 共同 AMP 候选待审查

按独立授权执行冻结的四状态六批。完成 24 A / 24 N / 72 VJP，联合反传和优化器更新均 0。共同区间约 [6.259581923, 13.532887071]，封存 FP32 候选 10.198122024536133。独立 CPU 复算一致，正式 λ=null，未执行训练、VAL 或 TEST。FP32 GPU 诊断保持暂停。[结果](../results/exp18_gpu/3080ti_lambda_amp_20261128/README.md)。

## EXP18-AMP-LAMBDA-PREP — 六份 TRAIN 输入封存

用户授权 CPU 准备。四份 R5 原始 A 按归档与成员 SHA 恢复，补齐 N 与冻结匹配。2064、2079 通过原封存 manifest 引用。独立字节复验六份成品，确认 4 次 CPU 包载入、4 次写入、0 次 Epoch 重建。本轮 GPU、标定、更新、训练、VAL、TEST 均为 0。[封存与来源](../results/exp18_cpu/amp_lambda_prepare_20261128/README.md)。

## EXP18-AMP-LAMBDA — TRAIN-only 共同候选工程验收

按原草案六批、四权重和比例约束实现独立 AMP 入口。两臂在同一 A/N 图上取组件梯度，使用两个独立执行许可。36 项 CPU 测试通过。实际准备和标定待授权，λ=null，FP32 GPU 诊断暂停并保留历史 HOLD。[交接](exp18/EXP18_AMP_LAMBDA_HANDOFF.md)。

## EXP18-AMP-NUMERICAL-REVIEW — 暂停 FP32 GPU 排查

用户要求仅审查封存证据。保留 AMP Smoke `AMP_FEASIBILITY_PASS` 及 FP32 `FP32_NUMERICAL_HOLD`。按现行草案共同 λ 与正式训练均建议 HOLD。可以单独评审按拟训练精度进行的 TRAIN-only AMP 共同 λ 候选标定。本轮零模型和 GPU 调用，判据及授权均沿用既有记录。[综合审查](exp18/EXP18_AMP_NUMERICAL_STABILITY_REVIEW.md)。

## EXP18-FP32-J1-2071-FIXED-TARGETS — 完整监督对照在显存检查停止

仅在封存 J1 step 2071 的固定锚点上恢复 FP32 连续分数和回归目标。分类 BCE 入口的 dtype 行为和 DFL 目标等值通过定向 CPU 测试。GPU 上 FP32 loss 与梯度复现，但设备最低采样空闲 0.150 GiB 和 allocator 余量 0.518 GiB 均低于 1 GiB，停止 AMP。固定完整监督的梯度差和连续 TAL 贡献均未测得，5% 与 0.99 判据仍冻结。[实测与审计](../results/exp18_gpu/3080ti_fixed_targets_2071_20261128/README.md)。

## EXP18-FP32-J1-2071-FIXED-TAL — 离散分配对照

按用户授权只执行 J1 step 2071。各精度先用原生 TAL 建立基线，再共享 FP32 的离散前景和 GT 归属，保留各精度原生连续权重。固定分配回代逐项验证，原生 YOLO 梯度复现。全域相对 L2 从 13.3848% 降至 8.9770%，余弦从 0.991005 到 0.996273。双阈值保持 5% 和 0.99，数值状态维持 `FP32_NUMERICAL_HOLD`。按范围停止，等待审查。[报告](../results/exp18_gpu/3080ti_fixed_tal_2071_20261128/README.md)。

## EXP18-FP32-J1-2071 — 复用 R4-C v3 的定向证据

旧摘要无法恢复分域梯度，按用户范围只执行封存 J1 step 2071。沿用 R4-C v3 的未缩放 VJP、按参数名导出 NPZ 和独立 NumPy 比较。FP32/AMP 各一张图，各直接取得 YOLO、SupCon8 和联合梯度。首次加载器初始化问题无 A 前向，在 CPU 回归后独立重试，初始化调用累计保留。联合全域 13.3927%，误差主要沿 YOLO 分支，状态保持 `FP32_NUMERICAL_HOLD`，5% 和 0.99 判据保持冻结。[定向报告](../results/exp18_gpu/3080ti_fp32_2071_diagnostic_20261128/README.md)。

## EXP18-FP32-NUMERICAL-A01 — 数值验证与显存 HOLD

用户批准独立 FP32 验证。沿用原三批、双精度和组件调用预算，FP32 关闭 TF32。J1 step 2071 的主及联合梯度相对 L2 均为 13.39%，超过原候选 5% 阈值；该例损失、BN 计数和梯度余弦记录完毕。J1 step 2064 FP32 的两个显存余量均低于 1 GiB，停止剩余用例。保留独立 AMP Smoke PASS、既有数据及阈值，未启动 λ 标定、恢复、训练或验证。[数值回执](../results/exp18_gpu/3080ti_fp32_20261128/README.md)。

## EXP18-AMP-SMOKE-A02 — 重试授权与验收

用户批准用 `14ffdaa` 重试原七批 AMP Smoke，并授权在本阶段内自主修复普通工程错误、做定向回归及开展所需诊断。每次物理尝试保留调用账本，失败调用不计为成功用例。OOM、NaN/Inf、BN Buffer 异常、身份不一致或显存低于门槛时封存并 HOLD。Seed42、Batch32、AMP、Clip10、数据、配对和正式配置保持冻结。重试通过 17/17 用例，首次 HOLD 保留。λ 标定、正式训练、VAL、TEST 未执行。[重试交接](../results/exp18_gpu/3080ti_amp_retry_20261128/README.md)。

## EXP18-3080TI-ENGINEERING — 资源路线修订

优先用 RTX 3080 Ti 12 GiB 实测，不沿用早期 22 GiB 设备假定或 20 GiB 静态门槛。冻结首轮 AMP 的七批和 17 A / 10 N / 17 联合反向预算，实际 GPU 执行仍为 0。原 G0 记录和正式研究定义保留。下一关为独立 checkout、存储与三份历史 A 包的可用性。[工程交接](exp18/EXP18_3080TI_ENGINEERING_HANDOFF.md)。

## EXP18-STORAGE-V2-20261128 — Three permanent states and rolling recovery

用户批准 V2 作为独立存储修订。H200 每臂永久保存 E0/E100/E200，交替保留两个每 5 轮恢复槽。先提交边界状态再发起既定 VAL。已提交评价使用回执恢复，未提交训练段记录为放弃并计量额外物理更新。冻结的数据、匹配和训练定义沿用原 CPU_READY。仓库交付通过合成 CPU 测试。真实 CUDA、VAL、TEST 和正式训练仍为零预算。详见 [V2 交接](../EXP18_STORAGE_V2_HANDOFF.md)。

## EXP18-CPU-FULL-20261128 — Full CPU acceptance; stop before GPU Gate

用户重新开启服务器并要求延续进度，恢复已授权CPU范围；不据此启动模型或训练。20CPU/30GiB环境使用原a10源码和同一H200 CPU协议，完成200轮/4200批、前2100历史精确匹配、4200带种子地图重算与独立0/1最大闭合人口核验、N own-ROI索引/复用、权重、P3及全轨迹身份审查。83项测试和四固定包按原SHA复用，1899输入/446源码前后一致。469成员E盘包、4个样本恢复和完整gzip核验PASS；全部失败/partial及服务器资料保留。

K521区域/327组，S497区域/316组；累计K100867/S22437曝光，3901非空/299空匹配批。曝光和活动条件不表示独立样本或实际模型更新。当前`EXP18_CPU_READY_GPU_PENDING`，λ=null、正式H200未授权，真实模型/CUDA/GPU/VAL/TEST=0。技术终验不替代科研覆盖、ChatGPT独立审查及GPU/λ/smoke/容量Gate。按原授权完成后停止。[交接](../EXP18_CPU_READY_HANDOFF_20261128.md)。

## EXP18-CPU-20261125 — Engineering delivered; full replay deferred by user

用户授权独立worktree的EXP18代码、TRAIN回放、CPU验证及Commit/Push，冻结三臂/H200候选、lambda=null和GPU/真实模型/VAL/TEST预算0。保留R5整批A统计导数和P3覆盖定义，闭合置换只改池化后N索引；类别等权，空head的AdamW/EMA冻结。83项CPU测试、四固定包、21批数据/trace对齐与匹配预演通过。

实际无卡0.5CPU/2GiB，多次外部SIGKILL、无内核OOM计数增长。用户说明CPU固定并允许待算力恢复再测试。因此停止全量并封存现场；不改科研定义、不假报4200完成、不自动开GPU。当前`EXP18_CPU_ENGINEERING_PASS_FULL_REPLAY_PENDING`，未达到最终CPU READY；R5科学Gate、真实网络/AMP/λ和正式容量Gate仍待下一阶段。[交接](../EXP18_CPU_ENGINEERING_HANDOFF.md)。

## D102 — R5 completed repair, negative Seed42 gain over J1 (2026-11-25)

Complete the already-approved100epoch/2100update experiment after the reviewed E10 observation PASS. Final normal-running Last MASTER Mask AP50–95=0.24972101442002576, versus J1 Seed42=0.2727438798549706 (−2.3022865434944864pp); EMA=0.24998586298529024. BothBest roles selectEpoch100 by frozenfitness. Independent final audit passes21168 checks with80VAL/80TRAINprobes/20periodic and all2100 frozen input comparisons; no additional evaluation or TEST. Keep originalJ2 AP0 and initialE5 HOLD immutable; disclose that E10 observation was approved after the E5 result.

Separate the recovered running-statistics functionality from the absent J1 benefit. Pair was active2095/2100 updates, with validABN onall2100; logged probes do not show persistent global gradient conflict. Neck16 endpoint scales are much lower than originalJ2, but still grow; fourTRAIN sentinel gaps cannot certify every running-eval BN distribution. FixedMaskTP decreases98→88 andFN198→208. Preserve the full negative/partial-positive evidence, request independent result review and do not automatically expandSeed142/242. A Best-slot reporting bug was fixed only in offline analysis with9 regression tests; frozen training source, original logs and model state were unchanged. [Handoff](../EXP17_J2_R5_CONNECTED_TRAINING_HANDOFF.md).

## D101 — R5 Connected repair and reviewed early observation extension (2026-11-24)

User approved independent repairedSeed42 execution. Native-forward statistics VJP passed58CPU tests andv5AMP smoke after two sealed output-fingerprint errors; cumulativeSmoke4A4N/6componentVJP/1disposableUpdate. FreshCOCO formal run reached105updates/4VAL and preserved originalE5scienceHOLD because bothrolesAP0. FourTRAIN-A sentinel gaps<3 did not establish completeeval compatibility. Three separately approvedTRAIN controls recovered17Box/9MaskTP only with currentbatchstats at.001; J1E5running had4Box/3MaskTP plus manyFP. J1earlyloss andclip histories are available, butE5formalVAL is absent. Keep these evidence boundaries.

User explicitly approved extending the same105-step state toEpoch10, preserving the originalHOLD and all100ep/2100update/80pass scientific parameters and budgets. EngineeringAddendum binds oldR5catalog928f… to fullcatalog6c549… including only the new observation entry. OriginalProtocol/Runtime/auth/Claim/executionID/105store/221journalprefix remain intact; B1recovery/Best namespaces and immutablederived105 artifact preserve provenance.9targetedCPUtestsPASS, sourceMigration committed and firstnew106committed. E10uses originalPASS/HOLD rules;PASSstrictreload210→211thencomplete100, HOLDstop210. This window revision follows observedE5results and is disclosed as an exploratory decision. [Handoff](../EXP17_J2_R5_CONNECTED_TRAINING_HANDOFF.md).

## D100 — R4-D temporal geometry and next early-state question (2026-11-24)

Continue authorized offline work after R4-C.22 saved Checkpoints and original tables align actual historical parameter displacement with terminal detached excess d=gA−gB; negative d is positively aligned in all19 Neck16 intervals. Actual terminal Conv radial directions and saved AdamW outward proxies support a scale-dynamics hypothesis. Do not infer historical gradient shares or mismatch onset from buffer growth. FirstE5MASTER failure predatesR1 and laterFPs recur. Preserve originalLast0/80VAL; propose exactly2 earlyE5 running/Mean-only TRAIN forwards to determine whether early failure shares the terminal proximal mechanism, without executing them. [Handoff](../EXP17_J2_R4_D_TEMPORAL_MECHANISM_HANDOFF.md).

## D099 — R4-C v3 endpoint detach effect confirmed (2026-11-24)

User explicitly approved v3 lossless disk saved tensors and additional2A+2N/6-gradient scope. Completed within all resource limits; original12 CPU Autograd evidence reused. Forward values, YOLO and SupCon8 gradients are bitwise identical. Pair4 parameter norm26.9690→2.41061, cosine.25608; actual convolution weights change, while projection and direct focus N-gradient controls agree. This establishes an endpoint mechanism, not historical drift causality or improved training. Preserve v1/v2 partial attempts and formal Last AP0/80VAL. Recommend offline temporal alignment before any separately reviewed new numerical experiment. [Handoff](../EXP17_J2_R4_C_V3_GRADIENT_MECHANISM_HANDOFF.md).

## D098 — R4-C v2 host-memory boundary (2026-11-24)

User explicitly approved another2A+2N/6-component-gradient scope.19 non-model tests pass and the frozen bridge reuses12 prior CPU Autograd checks. Graph A validates, but the second graph reaches the20GiB RSS ceiling before N or component backward. Preserve partial B attempt and stop; no automatic limit increase or retry. A disk-backed saved-tensor design would change the prior no-disk constraint and needs an explicit revised numerical budget. No scientific gradient conclusion follows. [Handoff](../EXP17_J2_R4_C_V2_RESOURCE_HOLD_HANDOFF.md).

## D097 — Exp17-J2-R4-C diagnostic budget HOLD (2026-11-24)

User approved implementing the full R4-C plan. The independent diagnostic passed12 CPU Autograd calls but failed after1A+1N because its Module hook assertion confused direct forward method recursion with Module.__call__. Preserve the pending N attempt and all source/evidence bytes; no automatic retry or budget reset. Graph A is lost, so a new paired run would consume an additional2A+2N and requires an explicit revised scope. This is an instrumentation failure, not evidence for or against the J2 detach mechanism. [Handoff](../EXP17_J2_R4_C_DETACH_GRADIENT_MECHANISM_REPORT.md).

## D096 — Exp17-J2-R4-B cross-batch statistic dependence (2026-11-24)

User approved continuing the6-forward R4-B scope. Preserve original32/32/28 packets, strict source/model/precision identity and independent durable budget. All3 new batches reproduce running0TP versus current-stat positiveTP; reuse sealed position1 only. Four-batch channel offsets support a systematic current mismatch, but upstream batch normalization constrains between-batch means: no historical lag estimate or Pair/Clip attribution follows. Keep formal Last0/80VAL and original weights untouched. Stop after6calls/delivery; recommend the separately scoped equal-forward derivative test, not further localization scans or retraining. [Evidence](../EXP17_J2_R4_B_CROSS_BATCH_BN_DIAGNOSTIC_REPORT.md).


## D095 — Exp17-J2-R4-A discriminating training-origin design (2026-11-24)

Continue with read-only assets and mechanism design after conditional Neck16 localization. Keep formal Last0/80VAL unchanged. Reuse position1 sealed results; propose exactly6 new A traversals on positions7/11/21 to test cross-batch statistics. A later independent2A+2N/6autograd design would compare identical forward values with detached versus connected A-statistics derivatives. Six NumPy fixtures verify a structural distinction, not measured parameter gradients or historical causation. Preserve tail28; restore projection and bound saved args for any future loss diagnostic. No numerical model scope is executed or issued in this phase. [Handoff](../EXP17_J2_R4_A_TRAINING_ORIGIN_MECHANISM_HANDOFF.md).


## D094 — Exp17-J2-R3-E conditional Neck16 functional rescue (2026-11-24)

User approved two fixed-Backbone conditional controls. Exact44/44 BN selections share40 Backbone BN; only Neck13 or16 differs, with original remaining Mean/all Variance. Neck16 addition gives TP17/FP7, Neck13 addition TP0. Two historical/new matched pairs have identical prefix44 BN and Neck16 input moments, supporting the intervention boundary. Preserve the Backbone condition and single-batch limitation; no unique-cause/Pair or formal VAL recovery claim. Close module localization rather than automatically scan individual BN. Next work requires a discriminating training-origin design with explicit input, forward and autograd budgets. [Evidence](../EXP17_J2_R3_E_CONDITIONAL_NECK_DIAGNOSTIC_REPORT.md).


## D093 — Exp17-J2-R3-D combined-prefix Mean dependence (2026-11-24)

User approved the two Backbone/P3-Neck controls. Exact40/8 BN selection leaves all42 downstream BN untouched; all variance sources remain original. Backbone-only yields TP0; Neck-only partially restores TP2/FP19 (lowconf31), versus sealed joint TP19/FP6. Interpret as conditional functional dependence across tested regions, not per-BN necessity or Pair causality. Neck16 propagation and head variance changes prioritize a bounded conditional Neck13/16 comparison. Stop after delivery; no automatic finer scanning or causal training verdict. [Evidence](../EXP17_J2_R3_D_BACKBONE_NECK_DIAGNOSTIC_REPORT.md).


## D092 — Exp17-J2-R3-C shared-prefix Mean sufficiency (2026-11-24)

The user explicitly approved two complementary local Mean controls. Preserve all original identities and budgets; use independent copies and a new two-call ledger. Correcting only shared0-16 restores fixed-conf TP19/FP6, while correcting only17-23 does not (TP0/FP2599; low-conf TP17). Downstream inputs improve without downstream Mean intervention. This establishes conditional local sufficiency, not necessity, unique origin, Pair causality, or repaired VAL performance. Stop after two calls and delivery; propose Backbone0-10 versus P3Neck11-16 as two new controls requiring a new approved scope. [Evidence](../EXP17_J2_R3_C_LOCAL_MEAN_DIAGNOSTIC_REPORT.md).


## D091 — Exp17-J2-R3-B Mean-source intervention (2026-11-24)

The user explicitly approved continuing the four-forward proposal; engineering authorization binds this scope without claiming a new external signature. Preserve original Protocol, weights, runtime and all historical budgets. Same-batch Mean-only rescue establishes global functional sufficiency, not Pair causality or a repaired model. Actual healthy-path means near1000 refute treating absolute buffer magnitude as a defect. Stop after four calls and delivery; propose two complementary local Mean controls under a new scope. [Evidence](../EXP17_J2_R3_B_BN_SOURCE_DIAGNOSTIC_REPORT.md).


## D090 — Exp17-J2-R3-A offline BN drift (2026-11-24)

Keep formalLastMaskAP95=0 and80VAL intact. Separate learnedscale changes from currentactivation mismatch;do not label largevariance orcounter2101 as a BNbug. COCOinitialBN identity andEMAfloat-update semantics verified. Prioritize sharedP3Neck mean/variance source separation;Pair/clip correlations do not establish causality. Stop afterCPUdelivery and propose4 independentlybudgeted TRAIN forwards;no automaticR3-B/calibration/retraining/re-VAL. [Evidence](../EXP17_J2_R3_BN_DRIFT_REPORT.md).


## D089 — Exp17-J2-R2 BN-statistic investigation (2026-11-24)

Preserve formal100epochs/2100updates/80VAL and LastMaskAP95=0. Treat disposable TRAIN-only BN-stat substitution as mechanism evidence, not a repaired checkpoint, calibration or replacement metric. Same input/weights and eval head yield TP0 with running statistics and18 with batch statistics; inference-state mismatch is supported locally, upstream origin/Pair/clip causality unresolved. Do not change protocol or re-evaluate before a separately reviewed next scope. The18forward diagnostic budget is exhausted; CUBLAS reproducibility warnings remain disclosed. [Evidence](../EXP17_J2_R2_ROOT_CAUSE_REPORT.md).


## Exp17-G1 formal protocol and recovery preparation (2026-11-23)

Decision D088. Freeze existing Pair4/SupCon8/replay_a without further search. Audit native100epoch/2100update scheduling rather than assume an LRendpoint or AdamWmomentum warmup. Use originaltwo-worker epoch streams sealed into hashedCPUbatch caches for exactremaining-batch recovery. Define recovery at durablycommitted boundaries; ambiguous physicalsteps or incompleteepoch events hard-stop. Keep fixedepoch100FP32MASTER primary, EMAseparate and nativefitnessLatestTieBest supplementary;20futurevalidationevents requireexplicit80passscope and cannotbecomparedasJ2Best versus historicalJ1Last. Preserve20fullperiodicarchives with boundedactiveLast/Best and explicitlyownedephemeralcache retention. CPU129PASS is software evidence only; no newGPUrun or scientific performance evidence. Formal protocol remains unauthorized pending independentGate. [Handoff](exp17g/EXP17_G1_FORMAL_PROTOCOL_HANDOFF.md).

## Exp17 J2 real-TRAIN engineering (2026-11-23)

Decision D087. Use only the explicitly admitted 521 Aligned regional pairs; keep the 43 Raw/Crop/Bounded and 12 excluded records outside the main release. Preserve native J1 sampling, augmentations, YOLO and SupCon. Select detached A-statistics replay for counterfactual normalization and the numerically equivalent original N prefix, without activation checkpointing. The suggested lambda grid 0.05-1 remains a preserved weak-strength HOLD; transparently evaluate one additional TRAIN-only lambda4 against the same 16 gradient bases and unchanged screens. This yields a fixed engineering recommendation, not VAL selection or formal authorization. The sole real 50-update Smoke passed and exhausted its budget. Independent Training Protocol Gate must assess the candidate extension, local conflicts, early/late variation, class limits and detached-statistics assumption; formal duration/schedule/endpoint stay pending. [Handoff](exp17/EXP17_J2_ENGINEERING_HANDOFF.md).

## Exp17-F user review reconciliation (2026-11-22)

Decision D086. Preserve the original CSV, bundle, page and Python importer. Treat only exactly equal finite coordinate int/float serialization as compatible in a separate read-only adapter; reject other identity/type/value differences. Bind each imported user decision to its exact current A10 N, Polygon, H and both Valid masks. Retain all 576 original records unchanged inside new merge wrappers; four rejects exclude only their own Polygons and do not affect other accepted targets in the same image. Keep historical Raw inference distinct from new current-Raw user acceptance and exact Aligned/Crop/Bounded evidence. The 564-candidate count does not grant Data Gate, trusted Pair or training. [Handoff](exp17f/EXP17_F_HANDOFF.md).

## Exp17-E A10 S379 Polygon expansion (2026-11-22)

Decision D085. Define A/N scope only from the 379 actually frozen A10 N assets, retaining one exact N per source and all 576 original GT Polygons. Preserve D's exact 513-record intersection without transporting decisions to another asset. Recover old regional evidence via exact Aligned pixels, verified Crop/Bounded target-pixel lineage or explicitly identified same-generation Raw/frozen-H semantic inference; none grants Data Gate. Keep 55 new J2 review candidates and 14 current-asset questions actionable, eight geometry/support exceptions locked, and full 668 TRAIN metadata as the independent B population. Do not replace N, refit geometry, alter GT/SupCon/sampling or execute models/training. [Handoff](exp17e/EXP17_E_HANDOFF.md).

## Exp17-D historical review reconciliation (2026-11-22)

Decision D084. Inherit exact same-version user Polygon acceptance and its original scope from the five frozen human CSVs. Do not require 545 new G1 forms, independent geometric points or G2/TRE, and do not let new Codex HOLD suggestions replace historical human decisions. Preserve A9 recommended assets and pending pixel choices; classify 357 inherited candidates, 176 asset-only bindings and 12 precise evidence questions while retaining all 545 historical acceptances. Other-version failures, source flags and ROI-only risks do not propagate automatically. Independent ChatGPT Data Gate and all real-training engineering/calibration permissions remain pending. [Handoff](exp17d/EXP17_D_HANDOFF.md).

## Exp15 J-E2 frozen VAL across three seeds (2026-11-22)

Decision D081. Retain all three preregistered seeds and unrounded paired effects. Apply the fixed 3/3 positive interpretation as preliminary stability on frozen VAL, alongside class and size trade-offs. Preserve the report-only CRLF identity stop and canonical-source correction. Wait for independent Result Gate. [Handoff](exp15/EXP15_JE2_HANDOFF.md).

## Exp15 J-E1 matched seed142 and seed242 formal TRAIN (2026-11-16)

Decision D080. Accept seed142 and seed242 only after complete per-arm numerical and checkpoint audits and full matched TRAIN audits. Freeze the four epoch-100 FP32 masters as the sole new inputs for an independently authorized VAL run. [Handoff](exp15/EXP15_JE1_HANDOFF.md).

## Exp15 J-E0 preregistered multi-seed verification (2026-11-15)

Decision D079. Record EXP15_JD_PASS_SINGLE_SEED_POSITIVE and keep seed42 as the completed discovery pair. Add matched seed142 and seed242 pairs with fixed lambda 8, temperature 0.10, epoch-100 FP32 endpoints and frozen VAL scoring. Preregister unrounded paired effects, sample standard deviation and sign-based interpretation. Stop after TRAIN-only adapter preflight and one-step smoke pending independent formal approval. [Handoff](exp15/EXP15_JE0_HANDOFF.md).

## Exp15 J-D seed42 frozen VAL result (2026-11-15)

Decision D078. Record the separately authorized four-pass native VAL comparison for the exact J-C epoch-100 FP32 masters. Require actual J0 consistency with the historical E0 receipts before J1. Preserve the positive seed42 primary metric change together with fixed-threshold and class-specific trade-offs. Stop at independent result review. [Handoff](exp15/EXP15_JD_HANDOFF.md).

## Exp15 J-C formal J0/J1 execution (2026-11-15)

Decision D077. Execute the authorized seed42 formal pair under the exact J-B protocol, accept J0 independently before launching J1, and retain both epoch-100 FP32 master states as the sole inputs for any separately authorized frozen VAL evaluation. Preserve the matched TRAIN evidence and the isolated TRAIN-only gradient replay. [Handoff](exp15/EXP15_JC_HANDOFF.md).

## Exp15 J-B strength and formal protocol (2026-11-15)

Decision D076. Select fixed lambda 8 after the lambda 10 late-snapshot median exceeded the prespecified engineering screen. Retain both TRAIN-only probes and the independent J1 budget. Bind the formal matched pair to frozen E0 settings, fresh COCO starts and the epoch-100 FP32 master. Start only after independent approval of the exact protocol. [Handoff](exp15/EXP15_JB_HANDOFF.md).

## Exp15 J-A engineering mechanism (2026-11-15)

Decision D075. Use the one-forward fused P3 Polygon pool and current-batch cross-group SupCon for the bounded prototype. Preserve the original E0 sampler, augmentation and native optimizer schedule. Record a conservative training-only weight for Smoke, strict checkpoint and independent gradient proofs, and limit the recommendation to formal review. Keep J2 Pair admission and all performance conclusions under independent Gates. [Handoff](exp15/EXP15_JA_HANDOFF.md).

## Exp14 E0/E1-FULL seed 42 frozen VAL (2026-11-15)

Decision D074. Record the authorized frozen VAL pair from the two epoch-100 FP32 master checkpoints. Treat the observed primary metric decline and rise in fixed-confidence FP and FN as descriptive seed 42 results. Submit the pair for independent result review before any follow-up experiments. [Handoff](exp14/EXP14_E0_E1_FULL_SEED42_VAL_HANDOFF.md).

## Exp14 E0/E1-FULL seed 42 formal training (2026-11-15)

Decision D073. Accept the two frozen seed 42 training trajectories after independent budget, numeric, and checkpoint verification. Retain the wrapper tail failure separately from both successful training exits. Keep the two epoch-100 master checkpoints as the only VAL inputs and await the separate evaluation Gate. [Handoff](exp14/EXP14_E0_E1_FULL_SEED42_TRAIN_HANDOFF.md).

## Exp14 E0/E1-FULL protocol freeze (2026-11-15)

Decision D072. Preserve equal original TRAIN epoch exposure as the primary comparison. Lock native AdamW, batch 32, AMP Scale 1, fixed epoch-100 FP32 master and the paired VAL protocol. Keep update-matched E0 and additional paired seeds as later controls. Freeze the execution identity after zero-update preparation and stop at formal authorization. [Protocol](exp14/EXP14_E0_E1_FULL_FORMAL_PROTOCOL.md).

## Exp14-A11-1 bounded GPU Smoke (2026-11-14)

Decision D071. Bound both A10 TRAIN arms to 50 effective updates with single-image augmentation, batch 32 and native AMP at initial scale 1. Isolate mixed and all-background backward checks from optimizer updates. Preserve engineering checkpoints and data hashes. Submit the validated initial configuration and untested later schedule segments for the formal experiment Gate. [Handoff](exp14/EXP14_A11_1_BOUNDED_GPU_SMOKE_HANDOFF.md).

## Exp14-A11-0 AutoDL preflight (2026-11-14)

Decision D070. Deploy the A10 runtime subset to an independent path and reuse immutable v1 originals after byte verification. Verify held-out identities and native TRAIN reading on the current environment with isolated caches. Submit these checks for the A11-1 smoke Gate. [Handoff](exp14/EXP14_A11_0_AUTODL_PREFLIGHT_HANDOFF.md).

## Exp14-A10 A dataset freeze (2026-11-14)

Decision D069. Import final exact-asset human decisions and preserve earlier reviews. Isolate the 13 same-selected-image conflicts documented against professional targets. Release the other 379 A images with explicit zero-instance labels and preserve the pure 668 baseline. Keep B separate and defer all training to the experiment Gate. [Handoff](exp14/EXP14_A10_A_DATASET_FREEZE_HANDOFF.md).

## Exp14-A9D1 full 392-source recovery (2026-11-14)

Decision D068. Reuse historically bound exact pixels and review the remaining 254 sources, including all A9 HOLD outside the D0 shortlist. Use existing whole-image assets and limited verified crop previews for explicit human confirmation. Preserve frozen labels, historical decisions and B candidates. Defer final data admission and model work. [Handoff](exp14/EXP14_A9D1_FULL392_RECOVERY_HANDOFF.md).

## Exp14-A9-D0 admission diagnosis (2026-11-14)

Decision D067. Keep A9 frozen, explain A holds at the original human review identity, and evaluate edge handling, Raw, Bounded and human arbitration as counterfactuals. Study region-level geometric eligibility independently of Formal TRE and dense change-mask objectives. Keep A9B paused and wait for the independent Gate. [Handoff](exp14/EXP14_A9_D0_ADMISSION_ROOT_CAUSE_REVIEW.md).

## Exp14-A9 final candidate consolidation (2026-11-14)

Decision D066. Preserve all five human exports by review ID and keep unresolved V4 choices explicit. Require full original GT coverage and source-frame pixel support for A label proposals. Require same-version regional confirmation and target coverage for B proposals, with formal correspondence adjudicated at the independent data Gate. Deliver private manifests and a read-only audit page. [Handoff](exp14/EXP14_A9_FINAL_DATASET_CONSOLIDATION_HANDOFF.md).

## Exp14-A8 final V4 repair and registration (2026-11-13)

Decision D065. Arbitrate four human exports at source, version and Polygon level. Freeze V4 only for explicit eligible targets without a historical pass and retain unresolved structures. Complete the final registration check with existing Raw and unchanged geometric screens. Keep human version choice, historical A/B evidence, new AI suggestions and independent data admission separate. [Handoff](exp14/EXP14_A8_FINAL_V4_REPAIR_HANDOFF.md).

## Exp14-A7B third-round completion (2026-11-13)

Decision D064. Continue the unconsumed A7 request IDs with the original authorization, version, inputs and permanent locks. Check one real request serially before raising concurrency. Keep all recovered outputs under their original POST identity. Publish only the new review IDs in an independently stored offline batch. Record dispatch completion, cumulative image delivery and human review independently. [Handoff](exp14/EXP14_A7B_V3_COMPLETION_HANDOFF.md).

## Exp14-A7 targeted repair and registration (2026-11-13)

Decision D063. Merge both pinned human reviews at source, version and Polygon level, preserve existing passes, and reuse Raw for registration. Freeze one new request per authorized source with separate version identity. Consecutive relay or transport failures stopped dispatch with 82 requests unsent. Retain every terminal receipt and the completed offline review. Keep A/B candidate counts separate from human confirmation and stop for the independent data Gate. [Handoff](exp14/EXP14_A7_TARGETED_V3_REPAIR_HANDOFF.md).

## Exp14-A6 targeted repair and registration (2026-11-13)

Decision D062. Use the pinned final human export for source-level arbitration. Combine confirmed repair Polygons in one V2 request per source, preserve approved regions through verified input pixels, and reuse existing Raw when registration is requested. Hold uncertain mechanical structure and UI overlap. Record provider response, geometry and image-based review independently. Require explicit human confirmation and a separate data Gate for A/B admission. [Handoff](exp14/EXP14_A6_TARGETED_V2_REPAIR_HANDOFF.md).

## Exp14-A5 full AI visual review (2026-11-12)

Decision D061. Keep the 530 image-based AI suggestions in the private assisted review bundle as drafts. Preserve the frozen human decisions and allow the user to restore additional decisions from an earlier CSV or JSON export. Retain individual Polygon outcomes when a repair succeeds only in part. A full-image registration retry can coexist with a visibly successful local repair. Use the AI queues for human prioritization and require human confirmation followed by the data Gate for A/B admission. [Handoff](exp14/EXP14_A5_FULL_AI_VISUAL_REVIEW_HANDOFF.md).

## Exp14-A5 Pilot40 evidence export (2026-11-12)

Decision D060. Freeze the user-specified 40 repair variants for independent AI visual review. Bind every case to the published review ID and byte-verified imagery. Assign case IDs independently of historical decisions. Keep human notes and reference groups in the private control file. The two previously discussed examples are excluded from independent agreement, and historical HOLD retains its original support or review scope. The first stage delivers imagery and blank AI suggestion templates. User review governs subsequent acceptance. [Handoff](exp14/EXP14_A5_PILOT40_VISUAL_EVIDENCE_HANDOFF.md).

## Exp14 large-scale TRAIN repair (2026-11-12)

Decision D059. The user authorized one paid native-frame V1 request for each
uncovered source in the audited final G3-B1 SELECT set and the independently
identified, unexecuted V2 for a documented repair failure. The frozen scope is
523 TRAIN sources and 901 selected Polygons. Reuse hash-verified full-frame
results from G3 and G2. Preserve the earlier crop-only exposure and the
UI-overlap HOLD. The exact request plan permits 484 V1 POSTs and one V2 POST.
Permanent locks cover every dispatch, including uncertain outcomes. Reuse the
fixed CPU registration methods with the corrected Raw-to-Source overlap
calculation. Preserve separate records for gateway output, alignment, repair
quality, whole-image confirmation and local-region eligibility. Further paid
versions require human failure evidence and distinct request identities. A/B
admission awaits review and a data Gate. The next supervised comparison is
668 original images versus 668+N reviewed augmentations with independent
initialization from the same COCO weights. [Handoff](exp14/EXP14_LARGE_SCALE_REPAIR_HANDOFF.md).

## Exp13-G3-D2 final bounded closeout (2026-11-09)

Decision D058: at the user's explicit direction, end D2 landmark collection without filling the120 planned slots. Independently read-only verify the supplied private CSV:18 Pair variants;22 confirmed/98 pending;15 rule-valid/7 NEAR-region exclusions;0 complete evaluable Pairs. Preserve this as `G3D2_CLOSED_BOUNDED_PARTIAL_HUMAN_EVIDENCE`, `FORMAL_TRE_GATE=NOT_ESTABLISHED`, `TRUSTED_PAIR_PASS=0`. Rule-valid points do not establish expert-verified mechanical identity. Compute exploratory TRE only from the existing fixed C0 and D1 transforms on identical retained points; do not fit, change thresholds, invent quality JSON/expert judgments or promote Pairs. Keep SIFT + proportional mapping/Similarity/Affine as current baseline; reopen targeted repair only for explicit failures and scientific necessity. Existing evidence and source-group evaluation roles remain frozen. CSV stays private; historical data/outputs/locks/protected script unchanged. No60-source generation or formal Local Change training. Stop for ChatGPT Gate and next-route decision. See [final report](exp13_cloud/G3_D2_FINAL_CLOSEOUT.md).

## Exp13-G3-D2 independent mechanical benchmark (2026-11-09)

Decision D057: freeze a diagnostic 18-variant/17-TRAIN-source, six-class cohort and saved C0/C2 plus D1 full-match refit matrices before human mechanical annotation. Human near/far identity-confirmed landmarks must never fit these evaluated transforms; report identical-point TRE median/P90/max globally and per Polygon with exclusions and no automatic Pair admission. D1 15/12/1 is a cross-count of new fits, not saved C0 correctness; correct 16 C0 versus17 whole-cohort passes and6 versus9 test scopes. Full-mask audit shows914 omitted441 target pixels; preserve its original outputs and flag incomplete target coverage. Keep645 V2's apparent local composite defect as assistant observation pending expert review. All120 point slots and18 fresh quality reviews remain PENDING, Trusted Pair PASS=0; reserve all selected source groups for independent evaluation and separate any future development use. D2 backend8/JS10/Chrome14 and existing Python9/UI10 PASS. Stop for ChatGPT research audit and actual human annotation; no60-source generation or Local Change training; API/GPU/TEST/thesis=0. See [D2 report](exp13_cloud/G3_D2_MECHANICAL_BENCHMARK_REVIEW.md), [handoff](exp13_cloud/G3_D2_HANDOFF.md).

## Exp13-G3-D0/D1 geometry registration and Pair-quality study (2026-11-09)

Decision D056: retain the mature G3-C0 SIFT + fixed proportional resize/Similarity/Affine RANSAC + target-only composite implementation as the reusable baseline, while adding independent spatial holdout and ORB as diagnostics. On the same 36 C0 pairs, spatial holdout gives SIFT 16 PASS / 17 FAIL / 3 insufficient and ORB 16 / 19 / 1; do not convert these into new geometry labels or automatically promote any prior candidate. C2 source 645 has convergent held-out SIFT/ORB support for geometry only; 556 remains insufficient/ORB-tail-fail and 640 fails both on large P90. A known-affine synthetic control passes at 0.078 px median corner error. Existing target-neighborhood footprint coverage reaches 28 candidate masks but cannot establish local mechanical correctness; eight C0 masks are unavailable in review renders. `TRUSTED_PAIR_PASS=0`. Stop for ChatGPT research audit Gate; six-class 60-source repair expansion is not ready. API POST/GPU/training/TEST=0. See [research](exp13_cloud/G3_D0_D1_ALIGNMENT_PAIR_QUALITY_RESEARCH.md), [handoff](exp13_cloud/G3_D0_D1_HANDOFF.md), and `tools/exp13_cloud/g3/validate_alignment_g3d.py`.

## Exp13-G3-B2-A offline batch proposal (2026-11-07)

Decision D050: prepare a CPU-only, source-deduplicated proposal from the audited G3-B1/G3-A TRAIN records. Record 523 SELECT sources / 901 selected Polygons, 356 metadata-only routine-shape candidates and 167 special-review sources; because UI and mechanical-edge evidence are unknown, confirmed safe sources remain zero. Prepare 30 proposed sources across five classes and 31 explicit targets, with one source per group/known near-duplicate key; preserve all as PROPOSED, manually approved NO, paid POST authorized NO. Freeze seven Prompt V1 file/wire hashes and verify reused G2 protocol against its execution bundle. Provider limits and cost remain UNKNOWN; no API POST, GPU, TEST, AutoDL, thesis access, or Trusted Pair decision. See [review](exp13_cloud/G3_B2_A_BATCH_PREPARATION_REVIEW.md). Await independent ChatGPT review and separate user authorization.

## Exp13-G1F-2 fixed offline geometry candidate (2026-11-01)

Decision D049: separate the user's acceptable corrosion2 pseudo-normal appearance judgment from geometric correspondence. Execute the prewritten CPU SIFT/Lowe .75 scheme with full-frame versus UI-excluded diagnostics and exactly Similarity/Affine RANSAC at 3 ROI pixels, without scientific retuning or nonrigid fits. Both non-UI models meet the fixed engineering screen (85/85 distinct inliers; dispersed support; median errors <0.26px); record GEOMETRY_CANDIDATE, not automatic Pair/training PASS. Original ROI maps approximately to the square raw's top 1024x768 field; earlier letterbox diagnostics do not establish this geometry. Target-local repaired boundary and cavity preservation remain human Pair-Gate questions. Preserve a failed first JSON serialization attempt and the separately completed identical-parameter attempt; 33 shared images/CSVs are byte-identical and only serialization changed. API/GPU/training/VAL/TEST=0, cloud budget unchanged, no G2/further generation. See [report](exp13_cloud/reports/G1F_2_summary.md), [code/protocol](../tools/exp13_cloud/g1f2/) and [handoff](exp13_cloud/GITHUB_AUDIT_HANDOFF.md).

## Exp13-G1F-1 saved-result review preparation (2026-11-01)

Decision D048: record the user-executed single corrosion2 cloud repair after the independent code Gate for `8e269a38e869bd8bf1d841f75009a3661b93005e` and separate one-call approval. Saved evidence agrees on one POST, HTTP 200 and SINGLE_LIVE_TERMINAL; the permanent budget stays occupied and no resend is authorized. Preserve original PNG/RGB 1024x1024 bytes and frozen 320x240 inputs. Prepare only CPU diagnostics and sanitized records: square-vs-4:3 aspect mismatch is explicit, resize/letterbox is not registration, and nonzero outside-mask differences do not decide substantive redraw. All four visual Gates and Pair usability remain pending; no VISUAL_PASS/TRAIN_PAIR_ELIGIBLE is granted. This audit adds zero API requests/GPU/training/TEST/G2; original preflight/output files and Exp11/Exp12 conclusions stay unchanged. See [result](exp13_cloud/reports/G1F_1_summary.md) and [handoff](exp13_cloud/GITHUB_AUDIT_HANDOFF.md).

## Exp13 cloud G1B–G1F Git synchronization (2026-11-01)

Decision D047: register the completed Windows cloud-repair stages as an independent extension on `phase/exp13-cloud-repair`, based on remote `exp13/vlm-semantic-audit`, without merging local main or rewriting history. The user accepts existing public historical images/commits; new content is restricted to audited code, fixed prompts, sanitized Gate records and SHA256 linkage. G1B/G1E-1 historical POSTs are 1/2; this sync adds 0. G1C/G1D pair-fidelity failure is retained; G1E shows bounded spatial conditioning only. User-selected corrosion2 B4:3 preparation and G1F-1A preflight are recorded, while G1F-1 stays LIVE_NOT_STARTED and requires independent ChatGPT GitHub audit plus separate explicit paid-call authorization. No generation, DPAPI loading, new science, GPU, TEST evaluation, Pair admission, batch generation or training is authorized. See [index](exp13_cloud/EXP13_CLOUD_INDEX.md) and [handoff](exp13_cloud/GITHUB_AUDIT_HANDOFF.md). Exp11/Exp12 conclusions and old outputs remain frozen.

## Exp13.2-H1 single historical hallucination replay (2026-10-26)

Decision D046: `EXP13_2_H1_COMPLETED_PENDING_CHATGPT_GATE`. Freeze only source23/R2 `corrosion_23_mask_A_s055_v2`, supported by archived source-level review plus direct original-artifact inspection; no retrospective variant-level user decision is fabricated. Reuse historical DreamShaper; execute exactly one SDXL512 call using exact archived input transform/mask/old corrosion-generation prompt and parameters. One success,0retry; inherited M1 successor totals17, Smoke4/4 remains0, aggregate103/all-local283. SDXL suspected invented cavity/arched structures require human review; not the same specific invented DS device. This historical-generation-prompt case cannot establish normal-metal restoration efficacy, production eligibility, statistical model ranking or a winner. Geometry retains90.94%target and context risks; production HOLD remains. Independent CPU checks pass technical only; controlled image ZIP stays private, no pair freeze, VAL/TEST, raw writes or training. Stop; remaining budget is not additional authorization. See [review](exp13_2_h1_hallucination_replay_review.md), [handoff](exp13_2_h1_handoff.md).

## Exp13.2-M1 bounded execution (2026-10-26)

Decision D045: record the explicit user M0-R1 input PASS and separate M1 authorization, preserving historical PENDING decisions. Freeze469 alt_2,260/470/8 default,1/2 alt_1; corrosion1/2 remain HIGH_RISK_BUT_USER_ACCEPTED. Execute only the twelve approved practical paired calls with inherited persistent budget and no search/retry:12success,0failure,6complete pairs. `EXP13_2_M1_COMPLETED_PENDING_CHATGPT_GATE`; technical checks pass while semantic quality, model winner and trusted-pair admission remain pending/zero. Successor preserves S5 Smoke4/4 remaining0; cumulative16calls, aggregate104/all-local284. Private mapping committed by hash before inference; six-source anonymous review stays controlled. VAL/TEST/raw/split writes/downloads/training0; historical server checkout/assets preserved. Stop for ChatGPT and user blind review; no automatic generation, model choice, pair freeze, Local Change, SSL or YOLO. See [review](exp13_2_m1_execution_review.md) and [handoff](exp13_2_m1_handoff.md).

## Exp13.2-M0-R1 revised pool and human input protocol Gate (2026-10-25)

Decision D044: `EXP13_2_M0_R1_PREPARED_AWAITING_HUMAN_INPUT_REVIEW`. Fixed-order corrosion1/2 are the first two geometry passes, making Crack469/260/470 plus corrosion8/1/2 a3+3 pool; stop expansion, preserve immutable M0 defaults and9/23 exclusions. Geometry grants no semantic qualification: all6 user decisions and selected crops remain PENDING. Prepare16 input-review sheets,10 legal alternatives and actual thresholded mask support with exact hashes; assistant spot checks flag UI/physical-context risks without user PASS. Preferred future ceiling12 calls, executable0;2+2 fallback keeps469/260 and holds470, subject to explicit accepted corrosion. S5 ledger unchanged4/4, Smoke0, aggregate116/all-local296; no inference/model load/download/reservation/VAL/TEST/raw writes/training/trusted pairs. User input approval and separate M1 authorization are required. See [review](exp13_2_m0_r1_source_reselection_review.md), [handoff](exp13_2_m0_r1_handoff.md), `results/exp13_2_m0_r1/20261025T122430Z_m0r1/`. Do not enter M1/A5/Pilot/SSL automatically.

## Exp13.2-M0 matched model preflight (2026-10-25)

Decision D043: `EXP13_2_M0_SOURCE_OR_PROTOCOL_HOLD` / `SOURCE_SELECTION_HOLD`. Freeze the common native-square/no-padding input rules and paired practical comparison protocol, but do not approve M1: fixed-source exclusions9 (all-target span643>540) and23 (target at x=0, no normal-context margin) leave Crack3/corrosion1, below the two-per-class minimum. Whole-context semantic eligibility remains pending. Record latest source-level DreamShaper and S5 Crack260 user visual acceptance in a new overlay without changing historical variants/scopes; pause A5 and Local Change training. Static local model verification is complete but DreamShaper's immutable upstream commit remains unknown. S5 ledger stays4/4, new calls/model loads/downloads/VAL/TEST/raw writes/training/trusted pairs0. See [M0 review](exp13_2_m0_matched_comparison_preflight.md) and [handoff](exp13_2_m0_handoff.md). Stop for ChatGPT Gate; no silent source replacement or M1 execution.

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-08-12 | D001 | 是否复现旧 9 类实验？ | 不复现。 | 当前研究主线是新数据集的实例分割与历史四类任务的方法思想重建。 | All |
| 2026-08-12 | D002 | 是否复现 GAN、CutPaste、DRAEM、医学息肉迁移？ | 不复现。 | 属于明确排除的外围路线。 | All |
| 2026-08-12 | D003 | 当前主任务是什么？ | 以 instance segmentation 为主。 | 新数据提供 polygon 标注，研究问题围绕定位、mask 与分类。 | Exp01+ |
| 2026-08-12 | D004 | 旧 537 张四类任务如何使用？ | 只作为历史方法思想来源，不追求旧数字或 bit-exact reproduction。 | Exp02–Exp08 |
| 2026-08-12 | D005 | SimSiam 的历史定位是什么？ | 后续新增扩展，不冒充旧 537 张实验。 | Exp09 |
| 2026-08-12 | D006 | GPU 规划采用哪种事实？ | 当前单张约 22GB RTX 2080 Ti 的实测拓扑覆盖初始“双 2080 Ti × 11GB”假设。 | Environment and all training |
| 2026-08-12 | D007 | 当前能否进入 Exp01？ | 不能；Data Gate STOP。 | Exp00.4/00.5, Exp01 |
| 2026-08-12 | D008 | 专业 JSON 是否需要继续人工复核或自动统一类别？ | 不需要。全部专业 JSON 作为权威 Ground Truth，原标签保持不变。 | Exp00.5, Exp01+ |
| 2026-08-12 | D009 | 24 张无 JSON 图片如何处理？ | 统一记录为 `excluded_unpaired`，不删除、不补空 JSON、不当作 background、不进入任何 split。 | Exp00.4, Exp01 |
| 2026-08-12 | D010 | 22 个 near-duplicate cross-label groups 如何处理？ | 保留全部原专业标签；连通组不可拆分，仅作为 split 防泄漏约束和后续混淆分析证据。 | Exp01+ |
| 2026-08-12 | D011 | 本轮允许推进到哪里？ | Data Gate PASS FOR EXP01；只执行 Exp01.0--01.2 和 Dataset Freeze Gate，禁止启动 Exp02。 | Exp01 |
| 2026-08-12 | D012 | Dataset Freeze Gate PASS 后本轮允许哪些 Exp02 工作？ | 明确授权 Exp02.0--02.2；只用 train/val，test 禁止评估或调参；Exp02.3 和后续方法禁止执行。 | Exp02 |
| 2026-08-21 | D013 | Exp12 是否改变已关闭的最终实验结论？ | 不改变。Exp12 是 `PROJECT_COMPLETE` 后的独立表征学习扩展，不能替换 Exp11 Baseline、重开模型选择或使用 TEST 调参。 | Exp12 |
| 2026-08-21 | D014 | Exp12 普通 SimSiam 何时可进入下游？ | 先通过 TRAIN-only、结构、optimizer/gradient、单步与正式 checkpoint 参数更新 Gate；`changed_ratio == 0` 时标记 `INVALID_BY_BACKBONE_NO_UPDATE` 并停止。 | Exp12.0–12.3 |
| 2026-08-21 | D015 | Exp12.0 现场结构探针是否通过，加载后能否直接训练？ | 结构与 TRAIN-only Gate PASS，但加载时 encoder `requires_grad=True` 为 `0/120`；Exp12.1-S 必须显式解冻并在任何 step 前通过 optimizer/gradient/update Gate。 | Exp12.0–12.1 |
| 2026-08-22 | D016 | Exp12.1-S 是否证明 YOLO backbone 被真实更新，能否自动进入正式 SSL？ | 工程 Gate PASS：单步和一整个 epoch 均改变 `120/120` encoder 参数，梯度、collapse、checkpoint/export reload 和 TRAIN-only Gate 全 PASS；但只授权到 smoke，正式 SSL 仍需单独确认。 | Exp12.1-S–12.2 |
| 2026-08-22 | D017 | Exp12.1/12.2 是否完成且可否自动进入下游？ | 100-epoch TRAIN-only SimSiam 与正式参数审计 PASS：120/120 encoder 参数变化且 checkpoint/export round-trip 120/120；但这只证明真实域适配更新，不能证明 mAP 收益，Exp12.3 Route A/B 仍需单独确认。 | Exp12.1–12.3 |
| 2026-08-22 | D018 | Exp12.3 公平下游是否支持普通 SimSiam 的表征收益结论？ | 工程和公平性 Gate PASS；单 seed42 冻结 VAL 上 Route B Mask mAP50-95 比 Route A 高 0.022916，但 precision 上升、recall 下降。结论限定为单种子 VAL 正信号，不替换最终 Baseline、不推断 TEST 泛化、不自动进入 Multi-scale。 | Exp12.3 |
| 2026-08-23 | D019 | 是否授权在普通 SimSiam 通过后进入 Multi-scale Local Change？ | 已明确授权。仍按 TRAIN-only SSL、smoke-first、backbone-update hard Gate 执行；任何 changed_ratio=0 立即标记 INVALID_BY_BACKBONE_NO_UPDATE 并停止。 | Exp12.4 |
| 2026-08-23 | D020 | Exp12.4/12.5 是否证明局部变化表征优于 COCO 或 SimSiam？ | 否。工程与代理任务 Gate 均 PASS，但单 seed42 冻结 VAL Mask mAP50-95 Route C=0.293530，低于 A=0.298981 与 B=0.321897。结论为代理任务有效但无下游 Mask 增益；不访问 TEST，不改变 Exp00-Exp11。 | Exp12.4-12.5 |
| 2026-10-21 | D021 | R1/R2当前text-only inpainting产物能否进入SSL或继续扩展？ | `GENERIC_TEXT_ONLY_INPAINTING_NOT_APPROVED_FOR_CURRENT_SSL_SYNTHESIS`；归档状态 `EXP13_1_R2_QUALITY_GATE_ARCHIVED`。SSL、七类生成、R3参数扫描及Exp13.2生成授权均为NO；仅准备进入Exp13.2-A方法研究与设计讨论。 | 根据用户本次授权转述的此前ChatGPT sheets定性审核：裂纹修复/旧裂纹保留不足以证明新形态；腐蚀存在机械幻觉和语义漂移。不是本次新审核、专家标注或48张完整量化评分。仅限定当前DreamShaper checkpoint、Crack/corrosion和当前协议；原历史Gate保留，详见[QA归档](exp13_1_r2_final_quality_gate_review.md)。 | Exp13.1-R1; Exp13.1-R2-QA; Exp13.2 planning only |
| 2026-10-21 | D022 | Can historical R1/R2 outputs be reviewed as potential restoration pairs? | Prepare existing TRAIN-only review assets only: `RESTORATION_REVIEW_ASSETS_PREPARED_AWAITING_HUMAN_REVIEW`; no quality PASS or Exp13.2-B authorization. | 88 candidates from 20 source groups; historical center crop partially truncates 10 defect masks. Pixel changes and smooth surfaces do not establish repair. Human fields remain blank; annotated polygon supervision must be disclosed. Existing R1/R2-QA decisions and all generation/training prohibitions retained. See [A0 report](exp13_2_a0_restoration_feasibility_preparation.md). | Exp13.2-A0 only |
| 2026-10-21 | D023 | What did the Exp13.2-A0 source-level visual screen establish? | Archive `EXP13_2_A0_SOURCE_VISUAL_SCREENING_COMPLETE` for source-level triage only: 15 promising for further review, 2 uncertain, 3 restricted. No variant PASS, trusted-pair freeze, Restoration Quality Gate pass, SSL, or Exp13.2-B authorization. | User-provided report of ChatGPT qualitative first-pass review of uploaded source sheets; not independent industrial expertise, complete variant scoring, statistical significance, or a pass rate. Crack 111 notes remain qualitative and pending variant review. | Exp13.2-A0-QA |

| 2026-10-21 | D024 | Is Exp13.2-A1 design ready to implement or train? | Archive `EXP13_2_A1_DESIGN_READY_FOR_CHATGPT_REVIEW` only; design remains unfrozen and implementation/training are unauthorized. | Proposed shared layers 0-10 restoration-guided method, T0-T4 controls and future gates are documented from inspected Exp12 code. A0 source-level triage is not candidate PASS; Crack 470 crop warning conflicts with reported retained fraction 1.0 and needs coordinate verification. Polygon-guided losses are annotation-assisted. | Exp13.2-A1; see design handoff |

## Exp13.2-A1-R1 subsequent design decision (2026-10-23)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-23 | D025 | Does A1 consistency repair authorize data admission or training? | `EXP13_2_A1_R1_DESIGN_READY_FOR_CHATGPT_REVIEW` only; design/pairs unfrozen and all quality/training authorization flags remain NO. | Clarify disjoint localization regions, identical T2/T3 differences, source/annotation/update budgets and future artifact controls. Trusted pairs remain 0; proposed minimum is 10 independent trusted sources with each class at least 5, pending approval. See [R1 response](exp13_2_a1_r1_design_review_response.md). | Exp13.2-A1-R1 documentation only |

## Exp13.2-A2 Batch 01 subsequent user decision record (2026-10-23)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-23 | D026 | Does user visual acceptance admit trusted restoration pairs or training? | `EXP13_2_A2_BATCH01_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT`; record8user decisions in independent overlay only. Trusted-pair freeze, Restoration Quality Gate PASS, Exp13.2-B and SSL remain NO. | Native-mask audit confirms Crack470 retained1.0 with historical warning preserved, corrosion13 retained0.441285140562249 with crop-only acceptance. Three candidates await user decision; no ranking, full-RAW upgrade or new visual scoring. Exact UTC and evidence in [decision record](exp13_2_a2_batch01_human_review_decision.md) and [spatial audit](exp13_2_a2_batch01_spatial_audit.md). | Exp13.2-A2 Batch01 only; stop for ChatGPT audit |

## Exp13.2-A2 Batch 02 preparation decision (2026-10-23 UTC)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-23 | D027 | Does Batch01 ChatGPT audit or Batch02 packaging authorize restoration quality PASS or training? | Archive user-relayed Batch01 `PASS / BOUNDED` for registration/spatial consistency; prepare Batch02 review packet only, Gate `EXP13_2_A2_BATCH02_REVIEW_PACKET_PREPARED_AWAITING_CHATGPT_AUDIT`. Freeze/quality/Exp13.2-B/SSL remain NO. | Batch01 original manifest preserved verbatim; pending decisions/overlay unchanged. Batch02 has8 historical R1 variants/4 independent sources, no acceptance or quality scoring. corrosion2 retains54.8872% annotation; outside-crop defects are unreviewed. See [audit](exp13_2_a2_batch01_chatgpt_audit.md) and [handoff](exp13_2_a2_batch02_handoff.md). | Exp13.2-A2 Batch01 archival and Batch02 review assets only |

## Exp13.2-A2 Batch 02 user decision registration (2026-10-23T09:14:43.048190+00:00)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-23 UTC | D028 | Do the eight Batch02 user visual decisions authorize trusted pairs or training? | `EXP13_2_A2_BATCH02_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT` only; freeze/quality/Exp13.2-B/SSL remain NO. | Preserve exact ACCEPT, scope-limited ACCEPT, REJECT and reservation ACCEPT in a new overlay; corrosion2 outside-crop1080 pixels are not accepted as repaired, corrosion8 v1/v2 remain distinct. See [record](exp13_2_a2_batch02_human_review_decision.md). No new visual scoring or model operation. | Exp13.2-A2 Batch02 registration only; stop for ChatGPT audit |

## Exp13.2-A2 cross-batch source eligibility decision (2026-10-23T09:34:10.618872+00:00)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-23 UTC | D029 | Do cross-batch user acceptances meet the proposed trusted-source minimum? | `EXP13_2_A2_CROSS_BATCH_SOURCE_ELIGIBILITY_AUDITED_AWAITING_CHATGPT_AUDIT`; no Gate PASS, freeze or training authorization. | 8 independent sources,7 with visual acceptance,0 with sufficient formal admission evidence; 10/5/5 remains an unfrozen proposal. Keep crop/reservation/conflict/pending strata and all original decisions. Correct only two inaccurate verbatim-comment claims. See [audit](exp13_2_a2_cross_batch_source_eligibility_audit.md). | Exp13.2-A2 metadata audit only; stop for ChatGPT |

## Exp13.2-A2 Batch03 review preparation (2026-10-23T09:56:39.700015+00:00)

Decision D030: prepare only new historical review assets, without a semantic quality or admission decision. `BATCH03_REVIEW_PACKET_PREPARED_AWAITING_HUMAN_REVIEW`. [Handoff](exp13_2_a2_batch03_20261023T095257Z_handoff.md); [packet](../results/exp13_restoration_feasibility/batch03_20261023T095257Z_g3l3/README.md). Recomputed20sources minus8covered leaves12; select corrosion1/9/6 and Crack469 by status diversity then numeric ID,3corrosion+1Crack.8R1variants/4sources;13review PNGs; no models or new decisions. Historical overlays and A0 unchanged; all freeze/quality/Exp13.2-B/SSL remain NO. Stop for human/ChatGPT review.

## Exp13.2-A2 Batch03 user decision registration (2026-10-23T10:43:43.207444+00:00)

Decision D031: register only explicit user visual decisions; no quality PASS or formal admission. `EXP13_2_A2_BATCH03_USER_REVIEW_RECORDED_AWAITING_CHATGPT_AUDIT`. [Decision report](exp13_2_a2_batch03_human_review_decision.md); [overlay](../results/exp13_restoration_feasibility/qa_20261023_batch03_user_review_overlay.csv); [validation](../results/exp13_restoration_feasibility/qa_20261023_batch03_registration_validation.json); [handoff](exp13_2_a2_batch03_user_review_handoff.md). 8variants/4sources:3REJECT,2crop-scoped ACCEPT_WITH_SCOPE_LIMITATION,1ACCEPT,2blank pending. corrosion6 retains2789/4757 (0.5862938826991801),outside1968excluded; Crack469 versions independent; corrosion9 mechanical-hallucination feedback retained. Formal quality72cells blank; A0/Batch01/02 and original Batch03 unchanged. Freeze/quality/Exp13.2-B/SSL all NO. Stop for ChatGPT audit.

## Exp13.2-A2 Post-Batch03 source eligibility audit (2026-10-23T11:13:32.760984+00:00)

Decision D032: separate user visual decisions, current-view candidacy and formal admission evidence; preserve all historical decisions and gates. `EXP13_2_A2_POST_BATCH03_SOURCE_ELIGIBILITY_AUDITED_AWAITING_CHATGPT_REVIEW`. [Post-Batch03 audit](exp13_2_a2_post_batch03_source_eligibility_audit.md); [source ledger](../results/exp13_restoration_feasibility/qa_20261023_post_batch03_source_eligibility.json). Rebuilt from A0/manifests/three independent overlays: 20A0 sources; 12covered, 8uncovered; 5pending variant decisions; formal admission evidence sufficient=0. Visual acceptance, scope limitation, reservation and historical contradiction are separate strata. 10/5/5 remains an unconfirmed proposal. No freeze, quality PASS, training or Batch04 authorization; stop for ChatGPT review.
## Exp13 Phase 1-A protocol decision (2026-10-24)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-24 | D033 | Does Phase 1-A protocol audit authorize Diffusion smoke or restoration training? | `EXP13_PHASE1A_COMPLETED_PENDING_CHATGPT_GATE`; no runtime authorization. | Deterministic geometry/composition/budget tests pass, but model compatibility and runtime behavior are unverified; FOV/gray-padding and composition conflicts remain explicit hold/risk states. Burn source50 was checked from frozen TRAIN metadata. | Exp13 Phase 1-A only; Diffusion smoke, generation, training, SSL and Exp13.2-B remain NO |

## Exp13 Phase 1-A-R1 implementation repair decision (2026-10-24)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-10-24 | D034 | Does the Phase 1-A implementation repair pass its execution, raster, RGB composition, and budget hard gates? | `EXP13_PHASE1A_R1_COMPLETED_PENDING_CHATGPT_GATE`; ChatGPT gate required before any model smoke. | Standard-library test runner passed 9/9 with captured evidence; all 1,266 TRAIN polygons were compared to the historical Pillow raster; real TRAIN RGB composition passed including Burn source50/all 7 polygons; persistent budget recovery and limits passed. | Exp13 Phase 1-A-R1 only; Diffusion/model download/inference, training, SSL, VAL/TEST and Exp13.2-B remain NO |
| 2026-10-25 | D035 | Does the bounded S2 SDXL Smoke establish usable restoration pairs or authorize the next stage? | `EXP13_PHASE1B_S2_COMPLETED_PENDING_CHATGPT_GATE`; engineering geometry passed/conditional, semantic restoration quality failed; stop for independent Gate. | Three TRAIN-only ROI calls completed under the persistent ledger (3/4 Smoke calls). Outside-support changes were zero, but source 2 contains a black rectangle and source 65's small ROI is dark/implausible. Preserve the audit-selection serialization and malformed exit-code capture gaps; neither output is admitted as a training pair. See [review](exp13_phase1b_s2_smoke_review.md) and [handoff](exp13_phase1b_s2_handoff.md). | Exp13 Phase 1-B-S2 only; no Pilot, batch generation, trusted-pair freeze, SSL, YOLO or downstream training |
| 2026-10-25 | D036 | Where does the S2 semantic artifact first appear, and should the last Smoke call be spent? | `EXP13_PHASE1B_S3_DIAGNOSIS_COMPLETED_PENDING_CHATGPT_GATE`; source 2's black bar and source 65 roi_1 localized darkening first appear in persisted raw SDXL Canvas output; hold the remaining Smoke slot. | CPU-only stage comparisons show source-2 new-dark pixels 1172/1172 inside support (1154 inside polygon), source-65 roi_1 has 810 new-dark pixels, no mask padding leakage, and exact outside-support preservation. Manual review adds UI/FOV/structure contamination and reflect-padding context risks. One call cannot establish a general repair. See [S3 review](exp13_phase1b_s3_root_cause_review.md), [handoff](exp13_phase1b_s3_handoff.md), and `results/exp13_phase1b_s3/20261025T141700Z/`. | Exp13 Phase 1-B-S3 CPU audit only; no new model call, Pilot, pair freeze, SSL or training |
| 2026-10-25 | D037 | Does frozen TRAIN contain enough safely reviewable restoration candidates to justify another SDXL call? | `RESTORATION_ELIGIBILITY_PREPARED_AWAITING_HUMAN_REVIEW`; 816 geometry-proxy polygons from 530 sources and 20 cross-class/source-diverse contact sheets exist, but automatic restoration eligibility remains 0 and selection=null. | Full-context UI/FOV, normal-metal continuity and physical-boundary semantics cannot be inferred from geometry/luma proxies. Representative scale/content filters leave 26 polygons/26 sources, while the fourth Smoke call remains unused. Route B deterministic repair is worth a separate CPU control only; no model or training authorization follows. See [S4 review](exp13_phase1b_s4_eligibility_review.md). | Exp13 Phase 1-B-S4 only; human review required; no fourth Smoke, Pilot, pair freeze, SSL or training |
| 2026-10-25 | D038 | Does the strict S4-R1 review packet reproduce the exploratory 26-candidate set? | `EXP13_PHASE1B_S4_R1_STRICT26_REVIEW_PREPARED_PENDING_CHATGPT_GATE`; 26 polygons from 26 independent TRAIN sources (Material missing 14, Burn 8, corrosion 4), zero overlap with the original 20-sheet packet, and all rebuilt polygon/support hashes match. | The persisted S4 CSV and threshold-sensitivity JSON agree under the strict predicate; contact sheets are CPU input previews only and all semantic fields remain pending. No restoration eligibility, trusted pair, fourth Smoke call or training authorization follows. See [S4-R1 review](exp13_phase1b_s4_r1_strict_review_preparation.md). | Exp13 Phase 1-B-S4-R1; ChatGPT/human review required |
| 2026-10-25 | D039 | Does the S4-R2 preliminary visual bridge and source audit authorize restoration or a new Smoke call? | `EXP13_PHASE1B_S4_R2_COMPLETED_PENDING_CHATGPT_GATE`; retain `RESTORATION_ELIGIBILITY=HOLD / NO_APPROVED_INPUTS`, keep the final Smoke slot unused. | The bridge records 26/26 preliminary visual reviews, 24 unsuitable for the current compact ROI text-only SDXL protocol and 2 method-design-only candidates; this is not formal acceptance. CPU audit found 26 unique files/source IDs, no exact hash collisions and zero exploratory near-duplicate proxy pairs, but physical scene/part independence remains unproven. Current SDXL is held, DreamShaper is audit-only, and CPU texture repair is only a separately authorized control. S2 remains 3/4; no model/inference, VAL/TEST, raw write, Pilot, SSL or training occurred. See [S4-R2 review](exp13_phase1b_s4_r2_review.md) and [handoff](exp13_phase1b_s4_r2_handoff.md). | Exp13 Phase 1-B-S4-R2; stop for ChatGPT Gate |
| 2026-10-25 | D040 | Does the historical DreamShaper review preparation establish any trusted restoration pairs or authorize training? | `EXP13_2_A3_DREAMSHAPER_REVIEW_PREPARED_PENDING_CHATGPT_GATE`; archive the candidate-level review package and keep formal admission at zero. | The immutable A0/A2 crosswalk covers 88 outputs / 20 source groups; 16 prior user decisions map to eight R1 source groups, while R2 remains diagnostic and unreviewed by inheritance. Crop limits, nonzero background changes, historical decision scope, and unresolved semantic quality prevent automatic promotion. Review package is controlled and excluded from Git. S2 remains 3/4; this phase adds zero model calls, model loads, training, VAL/TEST access, or raw writes. See [A3 review](exp13_2_a3_dreamshaper_quality_review_preparation.md), [handoff](exp13_2_a3_handoff.md), and `results/exp13_2_a3_dreamshaper_review/20261025T203500Z_a3/`. | Exp13.2-A3 review preparation only; stop for ChatGPT Gate |
| 2026-10-25 | D041 | Does targeted A4 evidence establish DreamShaper restoration quality or a trusted pair? | `EXP13_2_A4_TARGETED_QUALITY_EVIDENCE_PREPARED_PENDING_CHATGPT_GATE`; keep formal quality PASS and trusted-pair freeze at zero. | Five shortlist variants from three source groups were audited CPU-only with persisted images, masks and A0 spatial reports. The corrected overlay crosswalk preserves 16/16 historical decisions. The source-2 comparison is a non-ranking case study and actual persisted DreamShaper/SDXL source hashes differ, so no cross-protocol quality claim is valid. S2 remains 3/4 with one slot held; this phase adds zero model calls, model loads, training, VAL/TEST access or raw writes. See [A4 review](exp13_2_a4_targeted_quality_review.md), [handoff](exp13_2_a4_handoff.md), and `results/exp13_2_a4_targeted_quality/20261025T221500Z_a4/`. | Exp13.2-A4 targeted evidence only; stop for ChatGPT Gate |
| 2026-10-25 | D042 | Does the matched-input S5 call establish a general SDXL restoration result or admit a training pair? | `EXP13_PHASE1B_S5_COMPLETED_PENDING_CHATGPT_GATE`; retain semantic quality pending, formal quality PASS=0, and trusted-pair admission=0. | One TRAIN Crack 260 source was run once with the historical DreamShaper center crop and exact mask, enlarged to 1024 without reflect padding. Offline SDXL loaded and completed; the inherited successor ledger ends at 4/4 occupied/actual calls and zero remaining. The aligned raw output still has 66,735 >5 changes outside the mask, so this is only a bounded input-protocol study and not model ranking. See [S5 review](exp13_phase1b_s5_matched_input_review.md), [handoff](exp13_phase1b_s5_handoff.md), and `results/exp13_phase1b_s5/20261025T230000Z_s5/`. | Exp13 Phase 1-B-S5 only; no further Smoke, Pilot, trusted-pair freeze, SSL, YOLO or training |

## Exp13 G2 three-source input freeze (2026-11-02)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-11-02 | D043 | Are the revised three G2 sources and inputs verifiably frozen, and does this authorize generation? | `G2_THREE_SOURCE_PREPARATION_COMPLETE / PENDING_CHATGPT_GATE`; freeze Crack260, Crack470, corrosion23 and hold generation pending later explicit user authorization. | Pilot-4 ZIP/frozen Split hashes match; package integrity, source mapping and frozen TRAIN rows verify all three original image/professional JSON pairs and Polygon bounds. Full-frame native ROI and JSON-derived masks are hash-frozen. corrosion23's prior G1B/G1C/G1D exposure is disclosed; corrosion2/G1F is excluded. Ceiling is 3 first calls, but this stage sends 0 POSTs. All three outcomes must be recorded and at least one credible candidate is required per class; no significance or training claim. See [manifest](exp13_cloud/g2/G2_THREE_SOURCE_MANIFEST.json) and [report](exp13_cloud/reports/G2_three_source_preparation.md). | G2 preparation only; await ChatGPT Gate and explicit paid-call authorization; no generation, retry, replacement source or training |

## Exp13 G2 evaluation correction and source executor preparation (2026-11-02)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-11-02 | D044 | Does the three-input cohort represent three new-source generalization cases, and are the individual future request executors prepared without spending calls? | `G2_PROTOCOL_CORRECTED / THREE_SOURCE_EXECUTOR_PREPARED / PENDING_CHATGPT_CODE_GATE_AND_USER_PAID_AUTHORIZATION`; Crack260/470 are `NEW_CLOUD_SOURCE`, corrosion23 is `HISTORICAL_FAILURE_TARGETED_RETEST`. | Preserve G2 v1 inputs and add an evaluation-only v2. G1B/C/D corrosion23 history, including Pair Fidelity FAIL, is not a new G2 result; G1F corrosion2 is excluded. New-source n=2, targeted retest n=1, and three request usage/cost records. Static review corrected an undefined source-lock path in the Live path and retained response credential redaction. Three source-specific single-call wrappers bind exact inputs/Prompt wires/execution bundle, require matching future receipt + source confirmation, and use a permanent exclusive pre-POST lock; no receipt/production lock is created now. Final execution bundle SHA256 is `cee4f8efacab9027dcbcfa8b97e17d1edfb5ed72947bb3fc459fcd317ddfa115`; offline multipart, Python compile/contract tests, PowerShell parse, and all three DPAPI Dry Runs pass against it. Actual POST/network=0. No significance or training claim. See [report](exp13_cloud/reports/G2_protocol_executor_preparation.md), [revision](exp13_cloud/g2/G2_EVALUATION_REVISION_2.json), and [audit protocol](exp13_cloud/g2/G2_RESULT_AUDIT_PROTOCOL.md). | G2 protocol and executor preparation only; wait for independent ChatGPT code Gate and explicit user paid authorization |
## Exp13 G3-B2-B batch executor preparation (2026-11-08)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
## Exp13 G3-B2 batch generation (2026-11-08)

| Date | Decision ID | Question | Decision | Reason | Affected experiments |
|---|---|---|---|---|---|
| 2026-11-08 | D051 | Did the explicitly authorized first batch complete, and are returned outputs trusted pixel pairs? | `G3B2_BATCH_GENERATION_COMPLETE_PENDING_VISUAL_REVIEW`; Trusted Pair PASS=0. | User directly authorized the exact 36-source batch without price-range calculation or spend cap. 36 serial POSTs returned HTTP 200 and one image each; 36/36 responses omit cost. Usage totals 12,161 tokens. All outputs differ in dimensions from source and remain unregistered. Private offline atlas and review CSV cover all 36 with `UNREVIEWED` status. See [generation review](exp13_cloud/G3_B2_BATCH_GENERATION_REVIEW.md). | G3-B2 first batch only; await concentrated visual review; no Local Change training |
| 2026-11-08 | D052 | Can the saved 36-source G3-B2 outputs be mapped to TRAIN source coordinates for human review? | `G3C0_BATCH_ALIGNMENT_READY_FOR_VISUAL_REVIEW`; geometry candidates=28, unverified=8, Trusted Pair PASS=0. | Existing G1C local-composite and G1F-2 SIFT/RANSAC methods were adapted without carrying over the fixed 320x240 thresholds. Every source image, professional JSON, selected Mask and raw output was hash-checked. Four proportional resize candidates passed distributed SIFT checks, five Similarity RANSAC and nineteen Affine RANSAC candidates passed the fixed scale-normalized screen. Unsupported outputs remain raw with display-only resize previews. Native-size composites preserve all pixels outside valid selected targets. Visual and Pair review remain independent. See [G3-C0 handoff](exp13_cloud/G3_C0_ALIGNMENT_HANDOFF.md). | G3-C0 offline post-processing only; wait for concentrated visual review; no API, GPU training, TEST access or Pair admission |
| 2026-11-08 | D053 | Can the user's saved G3-C0 decisions be restored and reliably carried through offline review UI sessions? | `G3C0_REVIEW_UI_RECOVERY_PASS`; all 36 records restored, 31 `VISUAL_PASS`, 5 `NEEDS_RETRY`, Geometry unchanged. | The provided UTF-8 recovered CSV matches the exact source set and frozen per-source Geometry statuses. Its six nonempty notes are preserved in a new private page. CSV import is all-or-nothing; export uses UTF-8 BOM, delayed Blob URL release, and a manual copy fallback. Autosave failures are caught and disclosed. Original page/CSV and alignment assets are unchanged. See [G3-C0 review recovery handoff](exp13_cloud/G3_C0_REVIEW_UI_RECOVERY_HANDOFF.md). | G3-C0 offline review UI repair only; no API, training, TEST access, AutoDL startup or new alignment |
| 2026-11-08 | D054 | What do the final 36 visual decisions and frozen geometry diagnostics support next? | `G3C1_VISUAL_REVIEW_CLOSEOUT_READY`; Visual PASS=31, NEEDS_RETRY=5, Trusted Pair PASS=0. | Exact source set, recovery CSV SHA and Geometry crosswalk validate. PASS/CANDIDATE=24, PASS/UNVERIFIED=7, RETRY/CANDIDATE=4 and RETRY/UNVERIFIED=1. One VISUAL_PASS note explicitly rules out Pair use and is retained for clarification. The 23 unambiguous PASS/CANDIDATE sources are proposed for a bounded CPU Pair-fidelity audit; material-completion V2 is prepared as a proposal only, and the corrosion UI-overlap case stays on hold. No paid batch expansion follows. See [G3-C1 closeout](exp13_cloud/G3_C1_VISUAL_REVIEW_CLOSEOUT.md). | G3-C1 offline review closeout only; await user/ChatGPT Gate; no API, GPU training, TEST access or Pair admission |
| 2026-11-09 | D055 | Are the five frozen G3-C1 failure cases prepared for a bounded Prompt V2 retry? | `G3C2_V2_LIVE_READY`; four TRAIN sources are prepared, one corrosion/UI-overlap source is HOLD, max four POSTs, paid authorization absent. | Failure analysis separates prompt conflict, incomplete material reconstruction, geometry uncertainty, and UI/mask overlap. Three category V2 Prompts are hash-pinned. New private attempt Manifest binds source/JSON/Polygon/mask identity and the G3-C1/C0 evidence; copied masks remain equal to selected V1 Polygon masks because no supported expansion boundary was established. Dry-run 4/4, API POST=0, cost `COST_UNKNOWN`, Trusted Pair PASS=0. See [G3-C2 preparation](exp13_cloud/G3_C2_V2_PREPARATION_REVIEW.md). | G3-C2 offline preparation only; await independent Gate and explicit exact-batch paid authorization; no training or batch expansion |
## Exp17 J2 source-aware Pair preparation (2026-11-22)

Decision D083. Preserve accepted Exp15/Exp16 references and prototype the simplest shared-head source-group relative A/B/N ranking in a separate branch. Do not interpret numerical support, historical feasibility or Codex suggestions as human G1 PASS. Audit 545 Polygons as 356 independent source groups, provide a full offline review queue, and keep trusted Pair at zero. Three synthetic GPU updates establish engineering paths only; read-only 36-group context diagnostics retain artifact/confounding concerns. Formal lambda_p is unset, the real native augmentation adapter is unimplemented, and user G1, independent Data Gate, admitted-data engineering/calibration and Formal Gate remain mandatory. [Handoff](exp17/EXP17_J2_HANDOFF.md).
