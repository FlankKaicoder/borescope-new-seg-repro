# P00 · 本轮 Windows 私有结果增量归档

仅处理本轮已经结束、可独立封存的 Windows 结果。每个批次在归档根目录下的 `exp18/pcss-phase6-final-20261214/_packages/<tag>/` 新建专用目录。旧档、服务器、训练环境和论文仓库均不作为打包输入。增量由明确选择的新文件或已关闭结果子树构成。以下命令不授予发布或删除权限。

## 操作及检查

从版本库根运行。变量 `$py` 和 `$privateArchiveRoot` 分别指向分析环境 Python 和既有 Windows 归档根。每次新批次使用新编号，同一批次支持多次传入 `--source`。若上一步返回非零，立即停止本批次并检查原因。

```powershell
$cli = @('-B','-m','scripts.pcss_phase6b.p00.archive','--index-root',$privateArchiveRoot,'--tag','b01-input-01')
$p = & $py @cli plan --source b01/j0.npz --source b01/j1.npz --source b01/pcss.npz | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
$p
```

核对 `PLAN.json` 的来源范围、成员身份、件数、总字节及剔除项。受保护的路径和未定版人审件一律排除，不进入清单。目录中剔除的是直接遇到的文件或子树数，不统计被剔除子树内的文件。请只指定已收口结果，文件名筛查不能确定内容是否定版。B03 只允许精确指定 `b03/index.html` 静态工作台，禁止将人工裁决返回目录并入。不要把包含历史包、正在写入的产物或暂存文件的目录当作封存范围。

```powershell
$s = & $py @cli stage --plan-sha256 $p.plan_sha256 | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Stage failed' }
& $py @cli verify --receipt-sha256 $s.receipt_sha256
if ($LASTEXITCODE -ne 0) { throw 'Verify failed' }
```

- `stage` 在压缩前后复核文件集合、身份和 SHA256，生成 `RESULTS.tar.gz`、`LOCAL_SHA256SUMS` 和 `VERIFIED.json`。逐一核对成员、大小、模式、秒级修改时间和 SHA256，读至 gzip 尾部并检查 TAR 尾块。抽取优先级最高的一个大成员到独立临时文件复核，若为 NPZ、ZIP 或 ZIP 格式的 PT，再验证内部 CRC。该检查不执行模型反序列化。
- `verify` 凭已记录的回执摘要独立复验包，不依赖原始结果树继续存在。前三个操作均不改总索引。若发生中断，保留现场。相同摘要允许重试 `stage`，源文件已经变化或现有成品与冻结清单不符时，另起新批次。
- 文件夹联接、软链接、硬链接、非规范路径、大小写冲突、重复来源和已存在的批次名会被拒绝。中间文件及疑似受保护子树不作为输入。归档内容与事务前像仅留私有盘。

## 显式发布与故障处理

收到发布指令后单独运行 `& $py @cli publish --receipt-sha256 $s.receipt_sha256`。重启后从已保留的独立回执摘要重建参数，核对批次和摘要。复用 Phase 3 的 `index_lock`、`revised_index`、`replace_if_stable` 及两张表原有表头。预先留足归档、恢复抽样、索引前像及临时替换文件的容量。

1. 持有共享索引锁后复验归档，保存两表原始字节及 `PREPARED.json`。先处理 `files.csv`，再处理 `index.csv`。逐表稳定性检查和替换，核对写入字节及成员行后生成 `INDEX_UPDATE.json`。两次文件替换之间存在短暂中间状态，其他读写程序应使用同一锁。
2. 异常时只回退仍精确匹配本次写入结果的表。断电后使用同一发布命令重入，只接受两张表各自处于原样或预定终态的组合。同批次重复发布会复核两表已有记录，不重复追加。若出现第三方变更，拒绝覆盖，保留回执及前像供复核。
3. 本地条目的 `server_path` 留空，`server_status=LOCAL_ONLY`，`resident_files=0`。本地包不构成服务器副本身份或可删除证明。以后如需清理远端副本，必须另有同名源文件身份、远端清单、单独复核及批准的白名单。

## 隔离测试

把 `P00_FIXTURE_PARENT` 设置为允许创建临时测试目录的独立私有路径，执行 `python -B -m unittest -v scripts.pcss_phase6b.p00.check_archive`。夹具只在临时子目录内模拟两张索引，覆盖指定成员、排除与身份变化、截断及清单篡改、无效 ZIP、回滚、断电重入、未决事务阻塞、重复发布及后续增量。夹具通过仅说明工具在合成输入上的行为，真实发布以各包的事务回执为准。
