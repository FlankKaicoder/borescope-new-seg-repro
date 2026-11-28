# EXP18 共同 λ 标定 TRAIN 批次准备

**`PREPARED_LAMBDA_TRAIN_PASS`**。2026-11-28，北京时间 21:06:44 至 21:07:02，CPU 正式进程用时 17.71 秒，退出码为 0。独立 checkout 固定为 `137865268d18f00d82880fcb840826bf1421bc6e`。

## 六份封存包

| 步 | 来源 | A 图像 | 去重 N | 共同匹配 S | 成品 SHA-256 |
|---:|---|---:|---:|---:|---|
| 2060 | R5 原始 A `batch_001.pt`，本轮补齐 N 和匹配 | 32 | 12 | 12 | `58af30a0c88ef540856a39c07271e53d27af2dc9b8ede2c5f1103186ff4cd0e3` |
| 2059 | R5 原始 A `batch_000.pt`，本轮补齐 N 和匹配 | 32 | 2 | 2 | `c5c96d4667ab22cf88b69600939ae29f572eb7f97a38201c4a32a46c59d69e29` |
| 2064 | 原封存 EXP18 包，直接引用 | 32 | 9 | 12 | `073f42f56c179d869b95668c6f23fc391fcb4babc8573d0f7040d7337cc83a3b` |
| 2068 | R5 原始 A `batch_009.pt`，本轮补齐 N 和匹配 | 32 | 2 | 4 | `110ee6b97ed248373589cb61c75ef16777c60c85a42ca80765da7d6ac9b15560` |
| 2076 | R5 原始 A `batch_017.pt`，本轮补齐 N 和匹配 | 32 | 11 | 14 | `82bede7a67982e2d075707cd46e552273bab2e1ee709b0d2c2435ccbced2023a` |
| 2079 | 原封存 EXP18 尾批，直接引用 | 28 | 6 | 6 | `97acc5a38bcfaa3fe2c336c12f55d42e7c20bfc8aaf0e227a6ab45bfed067c85` |

四份原始 A 来自 R5 `epoch_098`，合计 180,417,748 字节。整份本地归档和四个成员分别做 SHA-256 核验，服务器收件后和 CPU 准备结束后再次核对成员字节。四次 CPU 反序列化均通过固定包白名单。四份新成品保存前通过冻结原生 A 张量、历史 J1/R5 记录、增强轨迹、N 回放及匹配记录核验，合计 314,050,548 字节。两份原封存包沿用原始路径及 SHA。六份成品共 472,859,214 字节。 [原始成员回执](EXTRACTION_RECEIPT.json) · [服务器传输回执](TRANSFER_RECEIPT.json) · [六批路径与完整身份](TRAIN_PACKET_SHA256.csv)

## 封存和停止点

服务器标定输入 manifest 为 `/root/autodl-tmp/exp18_gpu_engineering_v2/lambda_prep01/lambda_packets.json`，SHA-256 为 `1669bb403251e6c9c9b0aae6f37d3a7d5e99a1fb5c75d1d4a0ff91154eb729e4`。独立复核器完整读取六份成品字节，验证两个来源 manifest、各成品大小及 SHA、原始 R5 A 的身份和调用账本。复核未导入 Torch 或反序列化张量。已将回执封存在 `/root/autodl-tmp/exp18_gpu_engineering_v2/lambda_prep01_control/VERIFICATION_RECEIPT.json`。 [组合 manifest](lambda_packets.json) · [独立封存回执](VERIFICATION_RECEIPT.json) · [证据 SHA-256](SHA256SUMS)

实际历史 A 读取 **4**、新包写入 **4**、Epoch 重建 **0**。原生 TRAIN 标签缓存写入独立准备目录。CUDA 初始化、GPU 查询、真实模型构造、模型 Checkpoint 加载、λ 标定、参数更新、正式训练、VAL、TEST 均为 **0**。正式 `lambda_state=null`，FP32 GPU 诊断继续暂停。本轮结束于 CPU 封存，等待审查。 [调用账本](attempts.jsonl) · [进程退出回执](PROCESS_EXIT.json) · [执行日志](prepare_lambda_train.log)
