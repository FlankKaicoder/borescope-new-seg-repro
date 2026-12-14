# Recipe-S 双种子原生 TRAIN 冻结与按批重放

本模块独立运行在 CPU 上。它沿用 Phase 5 已核对的 Ultralytics 8.4.117 与历史 TRAIN 构造流程，记录真正进入训练的六张量身份、增强轨迹和可复查的 PCSS 候选池。它没有训练、评价、导出或选择模型的入口。

## 1. B02 之后冻结的边界

- 沿用 V1 TRAIN 的 668 张图、1,266 个实例和 521 个确认配准的 PCSS 目标，Tip curl 没有 PCSS 候选。J0/J1 在加载器建立前启用禁止打开 N 图的独立审计钩子，PCSS 按出现的实际来源解码 N。所有进程使用独立的新目录。CPU 子进程启用 TRAIN 读写守卫，限制原始数据、VAL/TEST、CUDA、模型构造、历史文件写入、删除、未授权反序列化。
- 保持 640、原生 Batch32、每轮 20 个完整批和 1 个 28 张尾批、两名加载 worker、overlap、mask_ratio=4、translate=0.1、Fliplr 0.5、历史 HSV、无拼图、H200 和 4,200 个时钟位置。唯一的配方变化是 A0 的 scale=0.5 收窄为 S 的 0.2。Seed142 沿用 Phase 4 的随机源与匹配种子替换，Seed42 采用历史默认。种子、配方均写入 recipe_sha256。该摘要只约束数据和匹配配置，优化器、模型结构、初始化、精度保护和训练预算由运行器另行绑定。
- 同一配方、同一种子的 J0/J1/J2 必须用相同清单。同一轮重新构建加载器，核验源顺序、六张量、增强轨迹、几何、HSV 和逐槽身份。不同配方的六张量允许变化。跨种子的绝对步号相同不表示图像相同。A0/42 对比历史 CORE，A0/142 对比 Phase 4 冻结回放，S/42 在 E1、51、101、151、200 额外对比 [B02 代表回放](B02_REPRODUCE.md)。S/142 没有独立的历史结果，以新清单和重新运行的复现性作为证据。
- 该冻结与 B02 的连续几何投影分开。每次通过原生数据集的 RandomPerspective、过滤、排序、overlap 栅格化和 collate。冻结时仅读入 PCSS 共用有效域，不预解码 N。每批保留全部可供重排的候选，包括原配方未被选中的 K。额外逐批核验 N 的模式见下。

## 2. E1 端到端校验

四个组合均完成 native、baseline 和 identity 三次独立回放。native 同批分别构造 J0/J1，baseline 使用旧的配对与 N 回放，identity 使用新 TruePlan 但锁定为原选择，只允许在 E1 做等价探针。identity 使用新的匹配身份。核验要求原始 A、轨迹、N 回放、目标字节和匹配数量逐批相同。12 次回放各有 21 批，合计 252 个批次检查，7 个守卫计数均为零。列内时间是独立 CPU 回放加初始化、检查时间，不包含训练。

| 配方 | 种子 | 旧匹配 ROI | N 图 | native / 秒 | baseline / 秒 | identity / 秒 | A 与轨迹 SHA256 前 12 位 |
|---|---:|---:|---:|---:|---:|---:|---|
| A0 | 42 | 92 | 85 | 27.41 | 40.92 | 62.47 | 5308af814fda |
| A0 | 142 | 130 | 113 | 26.58 | 43.60 | 65.24 | 1b3d5d3b697e |
| S | 42 | 129 | 122 | 26.53 | 44.13 | 65.68 | 03b9d1df7ea9 |
| S | 142 | 170 | 146 | 26.25 | 46.46 | 68.14 | 21461b51ccd1 |

S 改变了原生几何和既有 PCSS 配对机会，两种子的 E1 都有更多匹配。不能用 A0 的 N 数、预算或重排清单代替 S，也不能从这张表推断 AP 增益、收敛或泛化。四份私有凭证名为 `rs_{a0,s}_{42,142}_proof01.json`。完整 SHA256、逐步复核和独立合成反例在 [checks.py](../../scripts/pcss_phase6b/replay_s/checks.py)。

S/42 在 E1 另用内存管道实测，J0、J1、PCSS 各 21 批，分别耗时 35.11、35.98、64.92 秒。三个独立压缩包验证了退出码、逐成员内容、守卫、父进程 RNG、回放次数、A 和轨迹联合摘要。PCSS 还核对 129 个 ROI、122 张 N 及目标与 N 联合摘要。其余两臂 N 和 ROI 均为零。U106 的控制流通过本地合成测试，真实 U106 仍需用完整清单及实际训练恢复状态核验。

## 3. 落盘结构与重现

以下变量分别指原 Phase 5 的解释器、增补代码根、R3 源码根、当轮服务器专属根及本地私有凭证目录。固定增补代码使用本次 `rs_src01`，源码上传采用 LF。每次写入新目录，已有目录一律中止。写入路径只使用当轮根下的新 `rs_*` 目录。

```bash
export PYTHONPATH="$ADDON:$R3"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED="$SEED" CUDA_VISIBLE_DEVICES=''
MOD=scripts.pcss_phase6b.replay_s.produce

"$PYTHON" -B -u -m "$MOD" freeze --seed "$SEED" --recipe S \
  --start 1 --stride 1 --end 1 --out "$BASE/rs_s_${SEED}_preview"
"$PYTHON" -B -u -m "$MOD" verify --root "$ROOT" --manifest "$PIN" \
  --epoch 1 --mode native --out "$BASE/rs_s_${SEED}_native"
```

- `ROOT` 与 `PIN` 为冻结根和外部留存的 `SEALED.json` 文件 SHA256。E1 逐模式复核时依次使用 native、baseline、identity 并变更新输出目录。若要核对 A0，切换为 `--recipe A0` 并指定专用新目录。
- H200 可以取 `--start 1 --end 200 --stride 1`。三片并行时每片的 `--start` 分别为 1、2、3，`--stride 3 --end 200`。每片每轮固定原生随机种子、数据及匹配依赖，分片不改变批次。冻结时每轮预留至少 2 GiB。低于门槛停止生成，保留已写证据。单片仅允许作为部分凭证。合并拒绝缺漏、重复、依赖或代码不一致的组合。预览与全量运行写入相互独立的目录。
- 每个 `epochs/E001.jsonl.gz` 记录 21 个按顺序排列的批次。`slots` 是本批图像及各自 trace 哈希。`candidate_rows` 按 A 池顺序记录 Polygon、A 行、A 槽、排序后实例序号、mask 和身份摘要。`b04.candidates` 对同一顺序另存 Polygon、A 槽、P3 格数、前景/背景中心数、无效目标中心数和独立目标哈希。`b04.historical`、`b04.matching` 与 `b04.target` 是原匹配结果。`b04.count` 统计候选数。`b04.slots` 统计实际选中 N 的不同来源槽数。压缩成员与解压记录分别核验 SHA256，`SEALED.json` 绑定种子、配置、源码、环境、成员、守卫和分片来源。正式用途要求 status 为 SEALED_H200，严禁用 E1 局部清单替代。
- [离线重排](../../scripts/pcss_phase6b/b04/build_plan.py) 通过完整原生清单、真实审核意见和候选池建立单独计划。重排仅采用同一步、同类、更换真实同源 A/N 目标，保留当步七类计数、ROI 总数和 N 图数。原新两套匹配记录分开。B04 计划获得自己的文件 SHA 后，与原生清单 SHA 一同传给 `verify --mode strict --plan "$PLAN" --plan-sha "$PLAN_SHA"`。原生端重新构造候选并复核每个目标字节、有效域、原生 RNG 和预算。E1 identity 只证明回放路径的等价性。实际重排后仍需独立核验出现更换的批次。

```bash
"$PYTHON" -B -u -m "$MOD" merge --out "$BASE/rs_s_${SEED}_merged" \
  --shard "$ROOT1" "$PIN1" --shard "$ROOT2" "$PIN2" --shard "$ROOT3" "$PIN3"
"$PYTHON" -B -m scripts.pcss_phase6b.replay_s.checks --proofs "$PROOFS"
"$PYTHON" -B -m scripts.pcss_phase6b.replay_s.checks --root "$ROOT" --manifest "$PIN"
```

## 4. 按批重放及恢复入口

[ReplayStream](../../scripts/pcss_phase6b/replay_s/stream.py) 通过独立 Python CPU 子进程运行 TRAIN 守卫和原生数据集。新旧增补根依次位于 PYTHONPATH，随后是 R3 源码。前端进程直接读取带类型、形状、SHA256 的受限二进制张量。每批确认后才发下一批，避免另建整轮张量包。不使用 pickle 或 torch.load 传输，不改变父进程的 CUDA 设备或线程数。J1 与 PCSS 在接收端使用六张量、源文件名和组别重新建立 Regions 并比对摘要。完整 trace 在 CPU 端逐批复核，消费端保留其身份，不传原生内部 trace 对象。该接口适配 Phase 5 的 `runtime._batch`，不用于依赖未传输调试数据的任意调用方。

```python
from scripts.pcss_phase6b.replay_s.stream import ReplayStream

with ReplayStream(root, pin, out, arm="j1") as replay:
    for packet, selected in replay.epoch(0):
        inspect_packet(packet, selected)

with ReplayStream(root, pin, new_out, arm="pcss", plan=plan, plan_sha=plan_sha) as replay:
    packet, selected = replay.first_batch(5)
    assert packet["source_step"] == 106
```

- Python API 以 0 为首轮，CLI 以 1 为首轮。`arm` 只能为 j0、j1、pcss。无 plan 的 pcss 走历史选择规则，有 plan 必须提供其外部 SHA。正式清单缺一轮即拒绝。仅 CPU 接口核验时可给 `probe=True`，限 E1。只读 E6 首步时使用独立加载器、仅消费 U106，退出前等待 CPU 加载器关闭。普通轮次中途退出亦记录真实消费数。完整运行验收须按实际请求逐项比对 history，不能将取消记录计为完整轮次。
- 工作目录 `out` 位于本轮根内、在训练器已授权的新目录下，不能与输入重叠。其 `ipc` 路径最多 82 字节。保留 SPEC.json、CPU.log、WORKER.json 与 STREAM.json。每个进程独立封存，禁止复用旧工作目录。CLI 单独产生 CHECKED.json。异常退出或守卫拒绝必须核查日志，禁止视为通过。
- 这一版本优先保证逐步对齐和可恢复性，CPU 物化与管道验真会增加每批耗时。训练总时长需按实际联调测量。若计划较快的异步预取，仍须固定原生身份、顺序、预算和有限在途张量数量。

```bash
"$PYTHON" -B -u -m scripts.pcss_phase6b.replay_s.stream \
  --root "$ROOT" --manifest "$PIN" --arm pcss --probe --out "$BASE/rs_pipe_preview"
"$PYTHON" -B -u -m scripts.pcss_phase6b.replay_s.stream \
  --root "$FULL" --manifest "$FULL_PIN" --arm j0 --epoch 6 --first --out "$BASE/rs_pipe_restore"
```

## 5. 双种子初始化

[initialize.py](../../scripts/pcss_phase6b/engine/initialize.py) 复用 Phase 5 的拓扑断言、AdamW 分组、EMA、双头损失和时钟、AMP 初始值 1 及两处局部 FP32。原始模型构造器只允许 42，因此单臂进程在调用期间局部替换构造器，退出或异常时恢复。原始代码与历史结果不写入。官方 COCO 80 类模型只负责提供兼容的初值。七类头等不兼容参数由各下游种子初始化。J1 投影通过 fork_rng 继承构建原生七类网络后的 CPU 随机状态，随后恢复。PCSS 解码器在独立 fork_rng 作用域显式使用同一下游种子。没有给 142 固定使用 42 的投影或解码器。

S、无蒸馏、两种子各三个独立初始化已实测。每个种子内部三臂原生参数与 RNG 一致，J1 和 PCSS 投影一致，两种子间对应四个摘要均不同。六份原生 AdamW 参数分组签名相同。初始化不提交训练更新。以下均为 SHA256 前 12 位。

| Seed | 原生 state | J1 与 PCSS 投影 | PCSS 解码器 | 原生初始化后的 CPU RNG |
|---:|---|---|---|---|
| 42 | 37baeaa58fd3 | 9912b89daa02 | c3960257500a | c1320537e487 |
| 142 | 4d729ab777e7 | ddc4321da957 | fd56c70a506e | 58e432ab9ac8 |

Seed42 的参照来自 [Phase 5 汇总](../../results/pcss_phase5/seed42_h200_20261210/summary.json) 锁定的 run-03 三份正式 START.json。当前回执为 b06/engine02 中的 INITIAL.json，文件 SHA256 为 `2e0c3bea5ab2102840714eb185e70aece387829655842c63891a9eb24e0a4441`。原生 state 和旧版 legacy 哈希算法不同，不能混比。

可选 B05 前缀输入由独立的文件路径和 SHA256 指定。调用 [install_prefix](../../scripts/pcss_phase6b/distill/prefix.py)，仅允许完整 2,000 步的 Nano 正式迁移包，在 COCO 转移后、投影及优化器构建前更新 model.0～6，验证其余参数和 RNG 保持一致。B05 来源固定为 Seed42。若最终选择该前缀，两种子应共享同一上游资产，继续独立初始化下游七类头。上表没有对蒸馏后模型做实测。

## 6. 限额预取

[ReplayPool](../../scripts/pcss_phase6b/engine/prefetch.py) 是串行接口的可选上层。每个 CPU 子进程复用独立的 ReplayStream 和两个原生数据加载 worker。每个接收线程负责一个完整轮次，模型所在主线程按轮、按批消费。线程不重设种子、线程总数、CUDA、模型或优化器。每五轮设置屏障，提交末批之前结束当前组全部接收线程。训练器在按原程序派生两个 VAL worker 前可调用 `assert_idle()` 确认。预取严格限制在本组，不能跨越下一评价边界。恢复允许从组内任一轮开始，随后按顺序消费。`first_batch(5)` 仅在空闲边界独立请求 U106。

- 构造参数为 `ReplayPool(root, pin, out, arm, plan=None, plan_sha=None, workers=2, last_epoch=200, ram_mib=8192, timeout=300)`。last_epoch 是实际最后一轮的一基编号，smoke 传 5。Python 的 epoch 和 first_batch 仍用零基。可设置 1～5 个子进程，out 下 p0/ipc 等完整路径需在 82 字节内。任意只读异常、身份不符或超时都会拒绝继续，超时仅终止本次创建且仍不响应的 CPU 子进程。
- ram_mib 是各接收队列中的 CPU 张量合计上限，按进程均分，每路从本路份额中预留 256 MiB 供接收一批。它不含当前已交给训练器的批次、库和进程常驻开销、loader 的预读、元数据和独立的 GPU 显存。队列满时阻塞本路。并行数需根据主机 RAM、CPU 和 I/O 实测选择。多路预取不保证线性提速。
- [本地检查](../../scripts/pcss_phase6b/replay_s/checks_engine.py) 用合成数据覆盖 1～5 路、53 个完整轮次、组内续跑、暂停、取消、异常、独立 U106 及屏障。该检查不能替代实机测量。实机命令核对完整清单，额外记录父进程 RNG、各轮原生和辅助联合摘要、消费数以及单独的 E6 首批身份。运行后逐项对照普通管道的 E1 或单批摘要。

```bash
"$PYTHON" -B -m scripts.pcss_phase6b.replay_s.checks_engine --initial "$ENGINE02"
"$PYTHON" -B -u -m scripts.pcss_phase6b.engine.prefetch \
  --root "$FULL" --manifest "$FULL_PIN" --out "$BASE/rs_pool01" \
  --arm j0 --workers 4 --ram-mib 8192 --start 1 --end 5 --restore
```
