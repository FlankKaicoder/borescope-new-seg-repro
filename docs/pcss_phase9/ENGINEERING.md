# Phase 9 工程验收

## Windows 离线证据

在独立分支使用 Python 3.12，设置 P9_ARCH 为私有根，PYTHONPATH 依次指向已封存的 Phase 8 torch_cpu 和 runtime。禁用字节码写入。所有调用从仓库根执行。

```powershell
python -B -m scripts.pcss_phase9.policy
python -B -m scripts.pcss_phase9.history
python -B -m scripts.pcss_phase9.checks
python -B -m unittest discover -v -s tests/pcss_phase9
```

历史 J0 归档各 2848 个成员，使用独立 SHA256 清单逐文件检查，恢复 E000/E005 和三个补证检查点。检查两种子 E000 与 E005 的模型、EMA、优化器、调度器、AMP、随机状态与后端摘要。三个补证只允许 42 的 160、200 轮及 142 的 200 轮 MASTER Standard。当前 [检查点回执](../../results/pcss_phase9/NUMERIC.json) 未消耗评价资格。

[全程时钟](../../results/pcss_phase9/PROTOCOL.json) 包含字段名的字典摘要。检查点回执另行复核预注册的有序五列值数组，哈希 568e8d1f…94dc。历史与新配方权重组衰减乘积分别为 0.98955747、0.99904624，仅表示每步都有梯度时的理论 AdamW 衰减因子。

第一批离线测试包括独立 SupCon 公式、四种活跃状态、未活跃梯度拒绝、时钟和恢复、空间不足和设备身份变化。合成 AdamW 每次运行六步，按调用前预留方式登记到私有账本。工程代码仅在服务器签发同版本准入后启动真实任务。

## 执行队列

[生效队列](../../results/pcss_phase9/QUEUE_V1.json) 包含 130 个节点和 96 个独立正式分段。名义更新 52,314 次，评价 1,923 次，另计实际离线工程调用。初稿 QUEUE.json 的 physical 和 all_val 为未汇总的零占位，已废止。服务器和协调器均从同一依赖图重算预算，不读取初稿。任务、回执、计费、故障与传输记录保存在私有归档中。未闭合任务不重复认领。

[第二批离线测试](../../results/pcss_phase9/OFFLINE_01.json) 包含梯度域 L2 重构、一次共同减半后的 S1 条件参考、精确并列顺序、冷恢复、路径约束、队列预算及分段保护。13 项均通过。结果仅覆盖本次所列 CPU 合成和离线检查，服务器全链路及权重决策仍待独立验收。

## 资源

TRAIN 临时包在独占的共享内存目录中跨进程物化。独立租约、每轮至多 2 GiB，另计 2 GiB IPC 与余量，合计计入 cgroup。系统盘只存放源码、当段状态、评价、日志及必要恢复材料。分段准入按当时可用量扣除既有占用后再计算新增字节。第一段预估新增 1.205 GiB，后续一段约 1.151 GiB，按实测文件峰值上调。历史清理必须另外核验实际缺口。

[平台计费规则](https://www.autodl.com/docs/price/)及[关机说明](https://www.autodl.com/docs/save_money/)仅用于确认按量实例计时、停机方式和额外存储费用边界。账户实际成交价由当前实例账单绑定。关机前检查实例身份、其他作业、保存和归档完整性，并确认平台脚本不会移除任何未授权资产。
