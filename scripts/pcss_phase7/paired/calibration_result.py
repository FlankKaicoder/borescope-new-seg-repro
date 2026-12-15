"""Publish only the aggregate TRAIN gradient calibration table for D03."""
import json
import os
from pathlib import Path
from statistics import median

from scripts.pcss_phase6b.p00.archive import BATCHES,COMMITTED,RECEIPT,load_bytes,digest,encoded,save_once,require
from ..account import report
from ..preflight import OUT,HERE
from ..record import record
from .receipts import d03

COMMIT="8980e904c316f65d7920aed2d171f9b6d8ece084"
SOURCE="4ff4e4367244417e89980e422d0e60347b25b57bffa26d6cafbe487dc2d3e590"


def group(group,rows,value):
    clock=group["clock"]
    key=group["domain"]
    probes=[r["domains"][key] for r in rows if r["clock"]==clock]
    ratios=[v for v in group["ratios"] if v is not None]
    cos=[p["cosine"] for p in probes if p["cosine"] is not None]
    return dict(clock=clock,domain=key,valid=len(ratios),unit_median=group["median"],
                scaled_median=median(ratios)*value if ratios else None,
                scaled_max=max(ratios)*value if ratios else None,
                cos_median=median(cos) if cos else None,negative=sum(v<0 for v in cos),n_cos=len(cos))


def publish():
    home=Path(os.environ["P7_ARCH"])
    raw=load_bytes(home/"d03/cal01/GATE.json")
    pin=digest(raw)
    doc=json.loads(raw)
    value=d03(doc)
    job,=[r for r in report(home/"logs") if r["job"]=="d03_cal_01"]
    receipt=home/BATCHES/"d03-cal01"
    index=json.loads(load_bytes(receipt/COMMITTED))
    require(job["status"]=="PASS" and job["exit"]==0 and job["bundle"]==SOURCE and
            index["status"]=="PUBLISHED" and index["verified_receipt_sha256"]==digest(load_bytes(receipt/RECEIPT))
            and load_bytes(home/"d03/cal01/SHA256SUMS").split()[0].decode()==pin,"D03 evidence chain")
    rows=doc["probes"]
    groups=[group(g,rows,value) for g in doc["scale"]["groups"]]
    require(len(rows)==12 and len(groups)==6 and max(g["scaled_median"] or 0 for g in groups)<=.1000000001,
            "Calibration bound exceeded")
    unique=[r["local"] for r in rows if r["clock"]==0]
    audit=dict(status=doc["status"],gate=pin,entry=job["begin"],closed=job["receipt"],bundle=SOURCE,
               archive=index["verified_receipt_sha256"],seconds=job["seconds"],supervised_updates=0,
               peak=max(r["peak"] for r in rows),qualification=doc["qualification"],support=doc["support"],
               initial=doc["start"],unit_R=doc["scale"]["unitR"],coefficient=value,groups=groups,
               counts_at_one_clock={k:sum(r[k] for r in unique) for k in ("n","rois","single","cells")},
               probes=len(rows),TEST=0,VAL=0,formal_updates=0)
    folder=OUT/"d03/calibration01"
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"AUDIT.json"
    save_once(path,encoded(audit))
    def fmt(v):
        return "缺失" if v is None else f"{v:.5g}"
    data=[]
    for r in groups:
        fields=[r["clock"],r["domain"],r["valid"],*[fmt(r[k]) for k in
            ("unit_median","scaled_median","scaled_max","cos_median")],f'{r["negative"]}/{r["n_cos"]}']
        data.append("|"+"|".join(map(str,fields))+"|")
    c=audit["counts_at_one_clock"]
    summary=f'12 次 TRAIN 梯度探针确定唯一系数 {value:.9g}。六批局部监督覆盖 {c["rois"]} 个区域、{c["cells"]} 个有效格，其中 {c["single"]} 个区域仅有一格。'
    body=f"""# D03 局部负监督标定

{summary} 同一批在双头权重起点与末端各计算一次，区域计数只取一个时钟。六批是指定的非空和高负荷批次，不能用于推断普通训练的出现率。所有探针都用同一 E000 权重。末端仅改变损失权重，无法代表 E200 的真实特征或梯度。

|时钟|参数域|有效比值数|单位系数范数比中位数|标定后中位数|标定后最大值|余弦中位数|负余弦数 / 有效数|
|---:|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(data)}

各有效格的中位数最大值 R 为 {audit["unit_R"]:.9g}。按 min(8, 0.1/R) 固定系数。中位数上限不能保证单批比例，缺少梯度通路的域不以零代填。负余弦只描述当批梯度方向，不能据此判定最终 AP 变化。正式曝光由完整步账本另算。

监督墙钟 {job["seconds"]:.3f} 秒，峰值分配 {audit["peak"]/2**30:.3f} GiB。无优化器更新。仅标定通过，完整训练仍需 L1、Smoke 和恢复准入。

[协议](D03_PROTOCOL.md) · [标定验收](../../results/pcss_phase7/d03/calibration01/AUDIT.json)
"""
    save_once(HERE/"docs/pcss_phase7/D03_CAL.md",body.encode())
    record("D03-CAL01","局部负监督双时钟梯度标定",audit["status"],job["start"],
           "scripts/pcss_phase7/paired/calibrate.py",path.relative_to(HERE).as_posix(),summary,
           "D03_CAL.md",COMMIT,job["end"])
    print(summary,pin)


if __name__=="__main__":
    publish()
