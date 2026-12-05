# PCSS v0.4 Pilot-AN E171｜Stage 0.2 冷缓存预检报告

**PASS。** RTX 3080 Ti 上的 2 ROI/2 张 N 和 5 ROI/5 张 N 两档均通过合成 ROIAlign 前反向、Triton 编译发布与临时清理。49 个原实验文件在执行前后均匹配既有 SHA256。原 Pilot-AN 正式 HOLD 保留，历史 Update3572 的非有限 YOLO Loss 位置仍待真实取证。

2026-12-06 02:12:12–02:13:31（北京时间），`borescope7`，仓库 `FlankKaicoder/borescope-new-seg-repro`，取证基线 `2753c09bd5812ff9b84e6621113266ca534c7af4`。成功执行目录 `/root/autodl-tmp/pcss171c_rcgTNyWI`。首次未完成的工程尝试保留于 `/root/autodl-tmp/pcss171c_W4l7BVNl`。

## 实测

| 指标 | 2 ROI / 2 N（对应 Update3571） | 5 ROI / 5 N（对应 Update3572） |
| --- | ---: | ---: |
| A/N 特征 FP32，A batch / N batch | 32 / 2 | 32 / 5 |
| 合成前向 / 反向调用 | 1 / 1 | 1 / 1 |
| 合成差分损失，等于理论常量 | 32,768 | 81,920 |
| A 梯度有限 / 非零元素数 | 是 / 131,072 | 是 / 327,680 |
| A 梯度 min / max | 0 / 0.25 | 0 / 0.25 |
| N 原叶张量无梯度 | 是 | 是 |
| 合成前向耗时，含冷编译 | 29.866 s | 29.982 s |
| 合成反向调用耗时 | 0.167 s | 0.177 s |
| CUDA 峰值 allocated / reserved | 1,271,793,152 / 1,302,331,392 B | 1,292,830,208 / 1,335,885,824 B |
| 有证据的 Triton 原子发布与临时目录移除 | 105 | 105 |
| 生成的 CUDA cubin 文件 | 13 | 13 |
| PTX 临时文件删除审计次数 | 13 | 13 |
| Python 保护生效的进程数 | 4 | 4 |

使用原 Python 3.12.3、Torch 2.8.0+cu128、torchvision 0.23.0+cu128、Triton 3.4.0、CUDA 12.8 和 cuDNN `91002`。历史 Ultralytics 部署包通过原件哈希核验，本预检的 ROIAlign 调用无需导入 Ultralytics。保留历史确定性标志与 CUDA FP16 外层 autocast，ROIAlign 内层关闭 autocast，FP32 特征，`16×16`、`spatial_scale=0.25`、`sampling_ratio=2`、`aligned=True`。每档初始缓存只含哨兵，N 在进入 ROIAlign 前 detach。 [2 ROI 计算回执](C2_COMPUTE.json) · [5 ROI 计算回执](C5_COMPUTE.json)

两档均有 `CompiledFunctionBackward`、AOT `Forward graph`/`Backward graph`，及相应带 `async_compile.triton` 的生成 wrapper 路径与 SHA256。前向和反向 wrapper 与 Inductor 实际输出日志对齐，CUDA cubin 已落盘。原子发布证据同时核对 `os.rename` 审计、最终产物存在、对应 `os.rmdir` 审计和临时叶目录确实消失。无遗留 Triton `tmp.pid_*`，两档各 9 个哨兵仍在。生成的缓存产物保留在专用工作根。 [2 ROI 编译与清理证据](C2_EVIDENCE.json) · [5 ROI 编译与清理证据](C5_EVIDENCE.json)

## 工程变更和保护范围

复用上次取证的 Python 审计方式。只有本轮专用 `tmp/triton/inductor/cuda` 的严格后代可由 Python 清理，替换限同一缓存根。拒绝缓存根、哨兵、历史及正式路径的删除。编译 Python 子进程通过 `sitecustomize` 安装同一规则。CPU 合成夹具验证了原子发布、叶目录与多层空父级清理、普通和 PTX 临时文件清理。合成的越界写、删除、截断、跨根替换、路径别名、缓存根和哨兵均被拒绝，另验证一次 Python exec 子进程越界拒绝。 [CPU 回执](CPU_CACHE_GUARD.json) · [CPU Python 路径审计](CPU_PYTHON_AUDIT.jsonl)

首次 2 ROI 尝试在 Triton `NamedTemporaryFile` 创建 PTX 时中止，前向调用 1、反向 0。CPython 在真正调用 opener 前对传入的临时目录发出 `open` 审计事件，初版规则将这个目录占位事件判成对缓存根的写入。修正后仅放行本次 `TMPDIR` 根的这一类目录打开审计，实际临时文件的打开仍逐路径检查，缓存根删除仍拒绝。将进程工作目录绑定到本次 `TMPDIR`，随后在全新冷缓存中重跑并通过。两份实际执行 guard 版本均有 SHA256。 [首次失败计算回执](FIRST_C2_COMPUTE.json) · [首次失败编译日志](FIRST_C2_COMPILER.log.gz) · [最终执行脚本 SHA256](EXECUTED_SOURCE_SHA256.txt)

本轮依据已批准的可信代码工程边界。Python 路径审计不会给原生编译器、C/C++ 扩展或其他直接系统调用提供完整的内核隔离。缓存位置由本次环境和工作目录固定，原件保护同时通过独立监督进程的前后哈希验证。 [2 ROI Python 审计](C2_PYTHON_AUDIT.jsonl) · [5 ROI Python 审计](C5_PYTHON_AUDIT.jsonl) · [2 ROI 编译全量日志](C2_COMPILER.log.gz) · [5 ROI 编译全量日志](C5_COMPILER.log.gz)

## 原件身份和停止点

核验清单由验收归档索引、原隔离输入绑定和历史源码固定指纹合并，含 E170、AN 步与 Epoch 账本、HOLD、配置、21 个真实 Packet、E171 Manifest/接续身份和 commit、冻结 TRAIN 的引用与历史部署包。监督进程只读取不透明文件字节做 SHA256，合成进程未装载这些内容。前后各 49 项均为 `OK`，回执逐字节一致。 [原件期望 SHA256](ORIGINAL_SHA256_EXPECTED) · [执行前核验](ORIGINAL_SHA256_BEFORE.txt) · [执行后核验](ORIGINAL_SHA256_AFTER.txt)

两档模型参数、优化器更新均为 0，真实 Checkpoint/Batch 加载、Update3571/3572、VAL/TEST 均为 0。正式训练代码、已冻结的 Lambda=24、AMP FP16、Batch32 与正式实验账本保持原样。Stage 0.2 PASS 只覆盖合成编译路径和已批准的工程保护边界。真实 Update3571 重建与 Update3572 前向仍需单独授权。 [证据 SHA256 清单](SHA256SUMS)
