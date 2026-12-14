# B02 与 B04 SupCon · 诊断验收与复核入口

本页记录本轮 L0/L1 的复核方法。所有目录按独立编号新建，历史文件均为只读。下面的命令中 `ARCHIVE` 是 Windows 上已有 exp18 私有归档，`WORK` 和 `TABLES` 是独立诊断目录与新建汇总目录。Python 使用 UTF-8 和 `-B`。代码从本次 checkout 根运行。GPU 输入在服务器保持原样，Windows 留存验收清单及无图像结果。

## 1. 先查历史 TRAIN 与优化器

```powershell
& $python -B -m scripts.pcss_phase6b.b02.history $ARCHIVE "$WORK/history01"
& $python -B -m scripts.pcss_phase6b.b02.paired_h200 $ARCHIVE $TABLES
& $python -B -m scripts.pcss_phase6b.b02.trajectory $ARCHIVE $TABLES
& $python -B -m scripts.pcss_phase6b.b02.layouts $ARCHIVE "$TABLES/layouts.csv"
& $python -B -m scripts.pcss_phase6b.b02.checks --source $ARCHIVE
```

- `history.py` 固定 CORE SHA256、200 个压缩成员、21 批/轮、668 个源身份、1,266 个 Polygon、TRAIN 标签 SHA256 和三个 steps.jsonl 的摘要。归档中仅读取指定训练成员。原始修复资料与图像不在 Windows 复核路径内。输出历史总计、分组表、优化器表，以及用于服务器复现 A0 的代表批次双摘要。仅前三项发布到结果目录。
- `paired_h200.py` 从 A0 保存的 FP32 仿射矩阵还原平移。按相同随机分位把缩放从 [0.5,1.5] 变为 [0.8,1.2]，反射不改变图像内面积。根据连续裁剪后轮廓面积计算可见率。所有原生保留、P3 格数及锚点均只取 A0。S 仅给几何投影。
- `trajectory.py` 按 12,600 条已提交记录逐项核对三臂六张量、增强身份、双头和 LR 时钟、AMP 跳步、Clip10 及 FP32 输出。仅在该次运行正式接收的日志内复核。
- `layouts.py` 固定整图、四图等分与按 tiny Burn 中心的 1.5 倍局部裁剪。只用已授权 TRAIN 轮廓。独立面积与有效格不含原生重采样、同图遮挡或 box_candidates 过滤。连续积分代码与几何裁剪独立核对，`checks.py` 不带参数时仅运行合成检查。

## 2. 固定 CPU 原生诊断

在原 Phase 5 的已验证工作环境，增补根和旧源码根依次加入 PYTHONPATH。CPU 阶段固定 CUDA 不可见、PYTHONHASHSEED=42，OMP、OPENBLAS、MKL 与 Torch 各 1 线程，沿用原生 2 个载入 worker、Batch32、尾 28。服务器新根 `BASE` 仅指本轮专属目录。提取脚本不会运行模型。

```bash
"$PYTHON" -B -u -m scripts.pcss_phase6b.b02.representative \
  --reference "$BASE/b02_inputs01/representatives.json" --out "$BASE/b02_rep02"
"$PYTHON" -B -u -m scripts.pcss_phase6b.b02.extra --out "$BASE/b02_extra03"
```

`representative.py` 保持真实 A/N 同步、同一批次顺序和几何随机抽样。仅在原生 Format 进行 overlap 排序前旁路复制 1,000 点重采样轮廓，要求 stride4 重栅格与实际原生排序和 mask 逐项一致。stride2 独立按面积重排后恢复原身份，另以每实例独立 stride4 mask 计算被覆盖像素数。结果只用于估计标签信息，未改变原生训练损失分辨率或 ROI 支持定义。HSV 使用同一随机向量。颜色以 160 栅格的有效前景对两格宽局部环带 RGB 均值距离、纹理以目标内灰度标准差、过曝代理以任一通道达到 255 的比例计算。排除填充和环带内其他可见 GT，前景及环带均需至少 4 像素。记录组别和成对方向，未作病理或质量裁决。

`extra.py` 重建 U9、15、2129，核对历史六张量及匹配身份，验证 N 重放、共同有效域与前景。三批在原生 CPU 守卫下新建独立包。后两项 L1 使用这些封存文件时须以原始 EXTRA.json 摘要核验成员。首次准备遇到 matplotlib 字体索引锁在守卫内尝试清理，随后旧设置文件的重写请求被拒绝。重新运行使用新缓存提前构建字体索引，把私有运行目录加入历史 settings 快照机制。守卫计数要求仍然为零。首次代表轮次脚本从 FP32 矩阵反推随机值时因舍入导致 S 首批无法与 A0 逐项闭合，此次结果不进入表格。修订后用独立 RNG 镜像八次仿射抽样，要求其结束状态与原生 RNG 相同，跨配方比较八个未舍入原值和 HSV、翻转、身份的摘要。只有浮点矩阵反推的一致性检查采用 0.0001 像素容差。A0 重新从第一批核验。

## 3. 固定 GPU 表征与隔离优化器诊断

使用已验真的 Phase 5 环境和单张 RTX 3080 Ti，显式设备 0，Seed42，OMP、OPENBLAS、MKL 及 Torch 各 2 线程。禁用在线安装与自动下载，独立写缓存。原始 GPU 守卫用于限制输入与写入范围，读取数据固定为 TRAIN，无 CUDA 初始化禁令。CPU 守卫计数与 GPU 权限不可混读。

```bash
"$PYTHON" -B -u -m scripts.pcss_phase6b.b02.isolation --out "$BASE/b02_gpu01" \
  --extra "$BASE/b02_extra03" --extra-sha "$VERIFIED_EXTRA_SHA256"
```

`isolation.py` 校验原始 FIXTURES.json、模型文件和 MASTER 状态。J0 以 COCO 转七类初始模型、已完成 E200 两个端点独立探测。J1 在 E195 读取冻结表征并做梯度诊断。每次更新只作用于从模型克隆的参数。模型在每次回放后恢复 BN、梯度、RNG 并复核整份 MASTER 身份。不写 checkpoint，不推进原有优化器、EMA、调度和正式训练时钟。所有学习率在固定单次更新中显式给出，不使用短程性能排名。

## 4. 汇总与证据

```powershell
& $python -B -m scripts.pcss_phase6b.b02.reduce $ARCHIVE $TABLES --j0 "$WORK/gpu01" --j1 "$WORK/gpu01"
& $python -B -m scripts.pcss_phase6b.b02.reduce $ARCHIVE $TABLES --cpu "$WORK/rep02" --reference "$WORK/history01/representatives.json"
```

清单必须精确列出所需成员，输出按 SHA256 核验。运行源码在服务器统一为 LF，入库只去掉末尾多余的一个空行。按[源码摘要映射](../../results/pcss_phase6b/b02/runtime_modules.json)逐一验证当前源码、执行字节和末尾 LF 数。observer.py 未包含在原生输出清单的模块列表中，其原始摘要已与两个实际 CPU 发布包逐一比对。

脱敏结果仅保留聚合、逐批数值、不可逆身份摘要及必要日志字段。服务器包与详细逐实例记录保持私有。一次本地汇总误将输出指向输入根，新增两张派生表后遇到已有文件，以独占创建模式退出。所有认证成员和归档原包均未变动，复核使用独立结果目录，脚本已拒绝在输入根及其子目录下写汇总。

[历史与配方](B02_DIAGNOSTICS.md) · [SupCon](b02/B04_SUPCON.md) · [版本化结果](../../results/pcss_phase6b/b02) · [脚本](../../scripts/pcss_phase6b/b02)
