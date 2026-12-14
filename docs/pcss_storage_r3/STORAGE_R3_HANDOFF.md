# 第三轮 AutoDL 存储治理交接

**PCSS-STORAGE-R3-20261214 · PASS**。两批精确清理共 3,138 项，释放 14.47 GiB。系统盘由 5.79 GiB 增至 20.26 GiB，数据盘保持 8.80 GiB。保护文件变化为零。

| 入口 | 主要内容 |
|---|---|
| [清理验收](DELETION_ACCEPTANCE.md) | 磁盘实测、删除分类、逐项核销和例外 |
| [存储审计](STORAGE_AUDIT.md) | 运行依赖、历史保留、第二批 TRAIN 缓存资格 |
| [归档与恢复](ARCHIVE_VERIFICATION.md) | 新增 4 包、159 成员、本地清单入口及恢复限制 |
| [保护验收](PROTECTED_ASSET_ACCEPTANCE.md) | 19,402 个文件、93 个目录及三模型加载检查 |
| [后续容量](FUTURE_CAPACITY_PLAN.md) | Phase 6B、Baseline、P2、Small 的容量预算 |
| [机器结果](../../results/pcss_storage_r3/summary.json) | 两张白名单摘要、回执摘要、盘点和保护统计 |
| [离线复核脚本](../../scripts/pcss_storage_r3/verify_delivery.py) | 校验逐项回执、两批索引变更和新增包 |

## 下一步

当前空间可覆盖 Phase 6B 预计补评增量及历史规模的 Baseline。尚未实测 P2、Small 和组合模型，具体准入以独立授权后的 Smoke 和存储门禁为准。保留 227 份故障运行缓存、必要训练回放、关键 Best/Last、E171 证据和历史恢复链。未为达到 25 GiB 目标继续移除这些文件。

原 Phase 5 和 Phase 6A 科研判断继续等待独立审计。[Phase 6A 交接](../pcss_phase6/PHASE6_HANDOFF.md)仍为科研入口。本轮没有训练或重新评价。

## 私有存档

在 Windows 总归档的 `exp18/pcss-phase6a-storage-governance-20261214` 下，`authorized-cleanup` 和 `cache-cleanup` 分别保存精确名单、预演、日志、逐项回执、两次回查和磁盘记录。`index` 和 `cache-index` 保存发布前备份、行迁移及新摘要。`final-protection` 保存最终保护比对。完整路径和原始取证不纳入 Git。

离线审计在仓库根运行 `python -B scripts/pcss_storage_r3/verify_delivery.py <本轮私有目录>`。需要两轮历史治理程序、匹配本次交付时点的总索引及归档文件。日后总索引有新发布时，使用独立副本重建当时视图。不得向当前总索引回写旧快照。两张删除清单均已消费，后续治理须重新审计并冻结身份。
