# EXP18 RTX 3080 Ti AMP Smoke 首次尝试

2026-11-28 18:49:02 至 18:49:19，北京时间。结果为 **`AMP_FEASIBILITY_HOLD`**。已完成固定用例 **0/17**。启动前实测 RTX 3080 Ti 12,288 MiB，空闲 11,912 MiB。17 个用例的梯度、BN、True/Shuffled 一致性和显存高水位仍待实测。

| 操作 | 已用 | 审批上限 |
|---|---:|---:|
| 封存 TRAIN 包反序列化 | 7 | 7 |
| CUDA 初始化 | 1 | 1 |
| 七类模型构造、COCO 加载、stride 前向 | 各 1 | 各 3 |
| A 全网前向 / N 前缀前向 / 联合反向 | 0 / 0 / 0 | 17 / 10 / 17 |
| Component Autograd、Optimizer Update、VAL、TEST | 各 0 | 各 0 |

### 故障与定向修复

启动前修复了三个临时环境变量重复创建同一目录的错误，首次实际运行固定于 `763e76c97632f3b1f3b4c625f954c146cac2e9d5`。J1 原生模型完成 COCO 权重转移，在 AdamW 延迟导入 PyTorch 分布式 JIT 辅助模块时停止。该模块创建 `tempfile.TemporaryDirectory`。Python 为选取临时根执行试写和删除，文件保护拒绝删除。目录确实存在，现场保留了三个内容相同的 4 B 试写文件。流程停在初始状态哈希验收之前。[运行日志](amp_smoke.log) · [调用账本](attempts.jsonl) · [HOLD 审计](HOLD_AUDIT.json)。

修复提交 `14ffdaa08824ac55a65988505c2bb0a02493ca6f` 复用现有 CPU 流程的临时目录保留逻辑。AMP 在安装写入保护前固定运行目录下的临时根，内部临时目录仍保留，原有文件保护继续生效。同一服务器 Torch `2.8.0+cu128` 上，合成标记的保留和 CPU AdamW 延迟导入通过定向回归。回归 CUDA、真实模型、优化器更新均 0。[CPU 修复回执](CPU_TEMP_REPAIR_RECEIPT.json) · [修复代码绑定](REPAIR_CODE_BINDING.json)。

### 封存与重试条件

- 服务端失败现场 `/root/autodl-tmp/exp18_gpu_engineering_v2/amp01`，独立审计位于同级 `amp01_control/HOLD_AUDIT.json`。进程退出码为 1，复查 GPU 上无计算进程。[退出回执](PROCESS_EXIT.json)。
- 七份固定 TRAIN 包继续绑定 manifest `e03252b36fc1beff41d9d573a78d9c699f7c60bf08697465893a0aa95a7a7190`。原审批唯一 CUDA 初始化额度已使用。下一次需独立批准一个新尝试，绑定修复代码、新输出目录与原七批方案。[原审批](amp_smoke_approval.json) · [证据 SHA-256](SHA256.csv)。

正式训练、λ 标定、VAL 和 TEST 均为 0。正式 λ 为 null。
