# Phase 8 运行与恢复入口

当前分支的正式认领以服务器 CLAIM、CLOSE 和 RESULT 及 Windows 镜像账本为准。移交或重连时先运行 scripts.pcss_phase8.mirror，按任务、阶段、序号和版本核对未结项。任何尚未关闭的认领保留完整预算，不重复启动。scripts.pcss_phase8.follow 读取监督心跳、PID 和进程出生时间，临时断连最多退避六次。监督进程独立于 SSH。A01 绑定 src_arm02，同臂恢复保留原部署。工程和正式预测不能混用。

已通过 G2、G3-H 和 G3-F。A01 正式认领前累计监督 895 秒。A01 首次正式认领预占 8,521 秒、4,200 步、160 次评价、80 份预测和 41 份完整状态。实际结算以后续回执为准。额外额度、充值和条件实验均关闭。账户五小时额度、周额度和重置卡没有可用工具接口，不能以科研预算代替账户余额。

## 有序执行

1. 通过正式闭合后使用 scripts.pcss_phase8.delivery 接收、清单核验与独立恢复。scripts.pcss_phase8.formal_eval 读取留存的正式预测进行离线复算，scripts.pcss_phase8.paired 负责工作点、变化分层和共同重抽。按 P7、P8 命名空间区分同名任务。
2. 按需执行 scripts.pcss_phase8.replicas 的 inspect 核对活动依赖，只有 G8 成立和独立副本验真后才轮转已解除依赖的 P8 PT 与 NPZ 副本。保留微调父状态，标定状态在移出前须在目标卷再次校验。历史 GCC 缓存另由 scripts.pcss_phase8.storage 仅针对核实缺口处理。
3. A02 通过独立 L1、Smoke、读回和容量检查后认领。A01 与 A02 复算通过后调用 scripts.pcss_phase8.decision，一次冻结统一初始化。历史 fcheck 为 TRAIN 等价核验，不参与选模。
4. A03、A04 继承各自 MASTER 联合 Best。已选 J0 的 late、off、zero 逐臂受限，随后仅一次 joint 标定。上游 TRAIN 探针与工程验证不能修改初始化判断。B01、C01、B02、C02 依赖 G3-C，按此顺序执行各自的 L1、Smoke 和正式准入。
5. 结束前用 scripts.pcss_phase8.readout.selected 确定各比较 Best、Last、E100 及同轮并集。只对历史 16 个状态之外的去重名单执行冻结探针，所有状态累计不超过 60 且探针监督不超过 3,600 秒。梯度、工作点和探针禁止用于增加任务。

若中断，先检查当前任务最近完整的五轮提交与未提交后缀。resume 仅绑定原认领和来源版本，核对检查点、缺失评价及旧进程后方可继续。若尚无可信恢复点或发生身份冲突，保留现场并暂停该路径。其他工作不获得额外预算。
