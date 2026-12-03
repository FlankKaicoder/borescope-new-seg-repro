# Pilot-AN E171 只读取证交接

2026-12-03 在基线 `1f77315ced5bba78a3ec63db1e1e428af48f7881` 上核查归档。证据指向原生 A 路 YOLO 汇总标量在 E171、Update3572 非有限。首个出错层、具体原生损失项和 NaN/Inf 类型未定位。最近的完整恢复边界为 E170 / Update3570，最近一次仅有账本的更新为 Update3571。原 AN 继续维持 HOLD。 [取证报告](../../results/pcss_v04/an_e171_forensics_20261203/REPORT.md)

## 证据指纹

| 现场文件 | SHA256 |
|---|---|
| AN E170 / Update3570 完整检查点 | `b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7` |
| Checkpoint E170 回执 | `0770ab836e58a766a684b98c095694931be01b4ff324a746f18bbb42b6cfed34` |
| AN 步账本 | `8ba9d9dc22a1bbcce544f9856fba90b5328b9b81d2eacf0837a83e3fbde18d72` |
| AN Update3571 单步规范 JSON 指纹 | `60cee03b5172eb5487ebe349dc23fff15d63d2bfdca9dde9e1ed0151b0b5b010` |
| AN E171 Batch Index 0 封存包 | `4026573269f4f30c50cbd43b2051351ba792e7608836fa46463b785ad1929093` |
| AN E171 Batch Index 1 封存包 | `f41e84de086afc70896c3f573c28b48c5c4c22706bca19337856dcad026cb867` |
| AN 恢复 worker 原始日志 | `522ce33c784823dff4f899ad4b85016fcf3b147726dc3ebcbb61d01268606f10` |
| 原始数值 HOLD 回执 | `d72403f047252e7842ecad8d1bd62ee72dbe9a76596213119e3ab0bcf60caf49` |
| A 的续训步账本 | `b251ae98e43a33216ce9ba7ab6e2198d07a8e99e3464d2f418f14648a6acef2a` |
| J1-H200 完整 TRAIN Journal | `2e803e74aeeb6f114a30414ef415ad230f8171f13207f2b7ba33613666ff4fe6` |

E170 检查点及两份批次的二进制 SHA 来自原封存回执。该轮 SSH 在会话建立前关闭，本地证据包只含元数据和日志。隔离恢复、两步前向、反传、优化器更新、EMA 更新、VAL、TEST 和 FP32 扫描次数均为 0。 [机器证据](../../results/pcss_v04/an_e171_forensics_20261203/FORENSIC_EVIDENCE.json) · [交付 SHA256](../../results/pcss_v04/an_e171_forensics_20261203/SHA256SUMS)

## 只读复核入口

```text
python -B -m tools.pcss_v04.continuation_e171_forensics \
  --archives <A与AN证据包以及原终态日志和SHA目录> \
  --j1 <J1已核验的TRAIN归档目录> \
  --output <新的JSON证据路径>
```

输入目录包含原 `pilot_a_e200_evidence.tar.gz`、`pilot_an_hold_e171_evidence.tar.gz`、`terminal_sources.sha256` 及 `worker_pilot_an_recovery.log`。J1 使用已有的 `provenance.json`、`journal.jsonl` 和 `training_steps.jsonl`。命令只读取既有归档并在指定位置生成证据。服务端原路径及档案 SHA 见先前交接。 [上轮 H200 交接](PCSS_V04_H200_CONTINUATION_HANDOFF_20261130.md)

## 留待审计的决定

若能找到可验真的 Update3571 完整状态，原 FP16 的单批前向足以尝试定位。若该状态缺失，精确构造前置状态需要另行授权隔离的一次 Update3571 完整重放。该诊断的状态、日志和结果必须独立，原 HOLD 继续保留。只有出现可重复的首个异常边界后，才有证据选择具体的数值修复。
