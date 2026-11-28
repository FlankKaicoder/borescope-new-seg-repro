# EXP18 TRAIN-only AMP 共同 λ 标定结果

**`AMP_LAMBDA_CANDIDATE_PENDING_REVIEW`**。共同可行区间约为 **[6.259581923, 13.532887071]**，两臂共用的 FP32 候选为 **10.198122024536133**。正式 `lambda_state=null`。执行源码为 `341c339d3c484e75fb5bb77331cc05bb349690f4`，四个权重状态 × 六个 TRAIN 批次全部完成。

## 共同区间和候选

区间下界来自 **E50 Shuffled 的 Backbone 中位数 ≥ 1%**，上界来自 **E5 Shuffled 的 Backbone 中位数 ≤ 3%**。四个状态的逐例 10% 上限单独给出 **16.62669346**，最紧单例为 E100、step 2068、Shuffled、Backbone。最终 FP32 候选在共同区间内部，按候选计算的实际最大逐例比例为 **6.1336%**。

| J1 MASTER 状态 | 实验臂 | Backbone 中位数，未乘 λ | 乘候选后的 Backbone 中位数 |
|---|---|---:|---:|
| E5 | True | 0.2207757% | 2.251497% |
| E5 | Shuffled | 0.2216822% | 2.260742% |
| E50 | True | 0.1598021% | 1.629682% |
| E50 | Shuffled | 0.1597551% | 1.629202% |
| E100 | True | 0.2145265% | 2.187768% |
| E100 | Shuffled | 0.2122553% | 2.164605% |

区间内可表示的 FP32 端点为 `6.259582042694092` 和 `13.532886505126953`。候选 FP32 位型为 `41232b82`，符合六个中位数和全部逐例约束。独立 CPU 进程从封存的 72 份命名梯度复算出同一候选，核对了精确分数边界和每图调用次序。 [执行结果](lambda_result.json) · [独立复算与精确区间](CALIBRATION_VERIFICATION.json)

## 实际调用与显存

2026-11-28，北京时间 21:16:54 至 21:18:25，标定进程用时 90.96 秒、退出码 0。启动前逐字节核验了六份 TRAIN 输入、Fresh COCO 源权重和 E5/E50/E100 三份 J1 MASTER。单卡 RTX 3080 Ti，总显存 12 GiB，启动空闲约 11.63 GiB，无其他 GPU 计算进程。 [预检回执](PREFLIGHT_RECEIPT.json) · [进程退出](PROCESS_EXIT.json)

| 调用 | 实际 | 预算 |
|---|---:|---:|
| CUDA 初始化、模型构造、COCO 读取、stride 探测、初始化 EMA 克隆 | 各 1 | 各 1 |
| J1 MASTER 文件 CPU 载入 | 3 | 3 |
| 封存 TRAIN 包 CPU 载入 | 6 | 6 |
| 图前快照恢复、A 全网、N 前缀 | 各 24 | 各 24 |
| 组件 `autograd.grad` | 72 | 72 |
| 联合 backward、optimizer update、EMA update、训练、VAL、TEST | 各 0 | 各 0 |

Torch allocated 峰值 **7.325 GiB**，reserved 峰值 **7.826 GiB**。设备最低采样空闲 **3.430 GiB**，allocator 最小余量 **3.807 GiB**，均满足 1 GiB 门槛。退出后计算进程为 0。所有用例通过有限性、身份和 BN 检查。 [逐次调用](attempts.jsonl) · [逐阶段显存](memory.jsonl) · [原始运行日志](calibrate_amp.log)

72 份原始梯度共 832,220,928 字节，保留在服务器 `/root/autodl-tmp/exp18_gpu_engineering_v2/lambda_amp01`。独立回执包含每份梯度的服务器文件名、字节数和 SHA-256，复核回执同步保留在同项目的 `lambda_amp01_control`。两臂候选等待独立审查。正式 λ 保持 null，FP32 GPU 诊断继续暂停，`FP32_NUMERICAL_HOLD` 保留。 [执行许可](calibrate_amp_approval.json) · [本地证据 SHA-256](SHA256SUMS)
