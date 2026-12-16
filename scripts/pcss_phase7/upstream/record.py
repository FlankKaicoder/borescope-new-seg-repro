"""Publish only closed Phase 7 upstream receipts. No network, GPU, Git or resource-ledger writes."""

import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re

from scripts.pcss_phase6b.p00.archive import (BATCHES, COMMITTED, INVENTORY, PACKAGE, RECEIPT, digest,
                                             exists, guarded, load_bytes, require, save_once)
from tools.exp18.common import sha256
from .. import record as registry
from ..a01 import rank
from ..a01.reduce import LAYERS
from ..d02 import plan
from ..storage import member, pre, scope
from . import collect, review, runner as run

LABELS = {"B03P":"融合 P3 蒸馏","D02AP":"异常图 A 空间预训练","D02NP":"配对差分空间预训练","D02":"单图 A 冻结读出"}
LOGS = ("docs/PROJECT_STATE.md","docs/DECISION_LOG.md","docs/experiment_index.md","docs/pcss_phase7/HANDOFF.md")
REG = "results/experiment_registry.csv"
PROBE_TABLES = {"paired.csv","upstream.csv","windows.csv","states.csv","probes.csv","subsets.csv"}


def table(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")),strict=True))


def ledger(lease):
    """Match the precise accounting batch and all public fields to its original supervision bundle."""
    name = lease["job"]
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",name) and "test" not in name, "Job identifier")
    base = run.private()
    batches = [f for f in (base/"logs").iterdir() if re.fullmatch("batch[0-9]{3}",f.name)
               and exists(f/("log_"+name))]
    require(len(batches)==1, "No unique resource batch")
    batch, = batches
    dest = base/BATCHES/("logs-"+batch.name)
    marker = run.core.read(dest/COMMITTED)
    public = run.OUT/"resources"/(batch.name+".csv")
    rows = [x for x in table(load_bytes(public)) if x["job"]==name]
    require(marker["status"]=="PUBLISHED" and marker["verified_receipt_sha256"]==digest(load_bytes(dest/RECEIPT))
            and rows == [{k:("" if v is None else str(v)) for k,v in lease.items()}], "Resource publication")
    raw = load_bytes(batch/("log_"+name)/"BEGIN.json")
    require(digest(raw)==lease["begin"], "Missing supervised operation")
    return json.loads(raw)["command"], public


def package(item, tag, formal=False):
    base = run.private()
    dest = base/BATCHES/tag
    checked = load_bytes(dest/RECEIPT)
    proof, marker = json.loads(checked),run.core.read(dest/COMMITTED)
    archive = dest/(member.ARCHIVE if formal else PACKAGE)
    require(marker["status"]=="PUBLISHED" and marker["verified_receipt_sha256"]==digest(checked)==item["receipt_sha256"]
            and proof["status"]=="VERIFIED" and proof["member_count"]==item["members"]>0
            and proof["archive_bytes"]==item["bytes"]==guarded(archive).st_size
            and archive.relative_to(base).as_posix()==item["package"]
            and item["sha256"]==proof["sha256"]==sha256(archive), "Unpublished result package")
    if formal:
        return
    raw = load_bytes(dest/INVENTORY)
    require(proof["plan_sha256"]==digest(raw), "Local inventory")
    return {m["member"]:m["sha256"] for m in json.loads(raw)["members"]}


def tables(job, doc):
    names = {"windows.csv"} if job.stage=="formal" else PROBE_TABLES if job.stage=="probe" else set()
    require(set(doc["tables"])==names,"Result table set")
    data = {}
    for name in sorted(names):
        raw = load_bytes(job.result.parent/name)
        require(digest(raw)==doc["tables"][name],"Result table changed")
        data[name] = table(raw)
    return data


def formal(job, doc, receipts, argv):
    task = job.task
    spec,r,folder,archive = collect.evidence(run.private(),task,"01",doc["source"])
    require(spec["l1"]==job.number and spec["trial"]==job.trial and archive==doc["archive"]
            and doc["claim"]==spec["claim_sha256"] and doc["checkpoints"]==21
            and doc["sessions"]==len(pre.folders(task,spec["execution"]["last"]))
            and doc["prefix"]==r.pin(spec["protection"]["prefix"])
            and doc["restored"]==archive["members"]-archive["states"], "Wrong archive, trial or prefix")
    package(archive,task.lower()+"-formal01",True)
    name = doc["lease"]["job"]
    tag = ("logs/upstream/log_"+name).replace("/","-").replace("_","-")
    logs = package(doc["log_archive"],tag)
    require(logs["logs/upstream/log_"+name+"/log_"+name+"/END.json"]==doc["lease"]["receipt"],
            "Missing terminal supervision")
    cmd,_,smoke = run.inputs(job,receipts)
    a = collect.parse(job.collection(doc["source"]))
    collect.command(a,argv)
    a.lease,a.export = doc["lease"],doc["prefix"]
    p,done = r.doc(folder+"/POLICY.json"),r.doc(folder+"/DONE.json")
    review.check_receipt(a,done,p)
    require(a.command["--gate"]==doc["gate"]==smoke["gate"]==r.doc("CLAIM.json")["gate"]
            and a.command["--l1-sha" if task=="B03P" else "--l1"]==doc["decision"]==smoke["decision"]
            and doc["policy"]==smoke["policy"] and doc["policy"]==r.doc("CLAIM.json")["policy_sha256"]
            and ((a.operation=="resume" and doc["sessions"]>1)
                 or (a.operation=="formal" and doc["sessions"]==1 and name==job.name and argv==cmd)),
            "Formal operation does not match gates")
    if task=="B03P":
        data,_ = review.kd_formal(a,r,spec["execution"],r.doc("CLAIM.json"),p,done)
        require(all(doc[k]==v for k,v in data.items()), "KD completion")
    else:
        require(run.trained_arm(task,receipts)==doc and doc["transferred_keys"]==500
                and doc["frames"]==63640 and doc["rois"]==sum(plan.TOTAL) and doc["normal"]==done["normal_used"]
                and doc["classes"]==done["classes"]==plan.TOTAL, "Q1 execution")


def probe(job, doc, receipts, argv):
    tasks = doc["formal"]
    require(tasks and set(tasks)<=set(plan.TASKS) and doc["probe_lease"]==doc["lease"]["begin"]
            and doc["pairs"]==(3 if len(tasks)==2 else 1) and doc["upstream_updates"]==len(tasks)*2000
            and doc["fit_rois"]==1016 and doc["valid_rois"]==248 and doc["readout_groups"]==126
            and doc["analyses"]==(len(tasks)+2)*8 and doc["split"]=="TRAIN","Invalid single-A cohort")
    only = next(iter(tasks)) if len(tasks)==1 else None
    current = run.Job("D02","probe",job.number,only)
    cmd,pins,_ = run.inputs(current,receipts)
    rel = "d02/probe"+job.num
    refs = package(doc["archive"],"d02-probe"+job.num)
    raw = load_bytes(run.private()/rel/"DONE.json")
    done = json.loads(raw)
    require(doc["lease"]["job"]==job.name and argv==cmd and refs[rel+"/DONE.json"]==digest(raw)==doc["source"]
            and done["status"]=="PASS_D02_READOUT" and done["updates"]==done["VAL"]==done["TEST"]==0
            and done["lease"]==doc["probe_lease"] and done["completed"]==tasks and done["actual"]==doc["population"]
            and tasks=={t:pins[t+"/formal/DONE.json"] for t in tasks},"Probe from another execution")


def verified(job):
    raw = load_bytes(job.result)
    doc = json.loads(raw)
    receipts = {r["job"]:r for r in run.core.latest()[0]}
    run.validate_report(doc,job.task,job.stage,receipts)
    argv,batch = ledger(doc["lease"])
    if job.stage=="formal":
        formal(job,doc,receipts,argv)
    elif job.stage=="probe":
        probe(job,doc,receipts,argv)
    else:
        first = run.gate(run.Job(job.task,"l1",job.number),receipts) if job.stage=="smoke" else None
        require(run.gate(job,receipts,first)==doc and argv==run.command(job,first),"Unmatched gate")
    return doc,tables(job,doc),batch,digest(raw)


def describe_probe(d, data):
    states = {"COCO","T02_E000",*d["formal"]}
    probes = data["probes.csv"]
    require(len(probes)==d["analyses"] and {(r["state"],r["layer"]) for r in probes}==
            {(state,layer) for state in states for layer in LAYERS} and all(
                r["readout"] in (rank.OK,rank.WEAK,rank.MISSING) for r in probes),"Probe coverage")
    weak = sum(x["readout"]==rank.WEAK for x in probes)
    missing = sum(x["readout"]==rank.MISSING for x in probes)
    pairs = [("T02_E000",k) for k in plan.TASKS if k in states]
    if len(pairs)==2:
        pairs.append(plan.TASKS)
    subsets = ("all","Burn","Crack","corrosion","Burn_tiny","corrosion_large")
    rows = data["paired.csv"]
    values = {(r["reference"],r["candidate"],r["layer"],r["subset"]):r for r in rows}
    require(len(rows)==d["pairs"]*8*6 and set(values)=={
        (a,b,l,s) for a,b in pairs for l in LAYERS for s in subsets},"Incomplete paired tables")
    def delta(row):
        if not int(row["scored"]):
            require(not row["iou_pp"] and rank.MISSING in (row["reference_readout"],row["candidate_readout"]),
                    "Missing probe scored")
            return "缺失"
        value = float(row["iou_pp"])
        require(math.isfinite(value) and abs(value)<=100 and row["scored"]==row["instances"], "Invalid paired result")
        return f"{value:+.2f}"+(" *" if rank.WEAK in (row["reference_readout"],row["candidate_readout"]) else "")
    details = ["按相同 248 个 TRAIN 留出 ROI 比较单图 A 表征。下表为候选减参照的区域 IoU 差，单位为百分点。"
               "星号表示至少一侧的 PCA64 读出临界，无法估计的值保留为空缺。",
               "|候选 − 参照|层|整体|Burn|Crack|Corrosion|\n|---|---|---:|---:|---:|---:|"]
    for a,b in pairs:
        for layer in ("L6","L16","cv2"):
            details[-1] += "\n|"+f"{b} − {a}|{layer}|"+"|".join(
                delta(values[a,b,layer,k]) for k in subsets[:4])+"|"
    details.append("1,016 个 ROI 用于拟合，留出集覆盖 126 个来源代理组。"
                   "完整八层、各子集和按组差值见配对表。该读出不能代替七类下游验证。"
                   +("单臂读出不提供两种上游方法间的直接比较。" if len(pairs)==1 else ""))
    return (f"单图 A 读出完成 {len(pairs)} 组配对。共 {len(probes)} 个状态与层组合，"
            f"其中 {weak} 个临界、{missing} 个不可估计。未新增正式更新。","\n\n".join(details))


def describe(j,d,data):
    kd = j.task=="B03P"
    if j.stage=="probe":
        return describe_probe(d,data)
    if j.stage=="l1":
        if kd:
            return ("使用固定 560 教师与 32 张 TRAIN 图像，验证单步更新和梯度。未占用正式名额。",
                    f"首步摘要为 `{d['first']}`。后续 Smoke 需复现这一步。")
        return ("U4、U21、U355、U2129 四个真实批次通过梯度和状态检查，AdamW 更新数为 0。",
                "检查覆盖尾批以及最多 21 个 ROI 和 15 个同源 N 槽位。"
                +("该臂仅用 A 做模型前向。" if j.task=="D02AP" else "该臂对 N 分支停止梯度。"))
    if j.stage=="smoke":
        need = run.capacity(run.Job(j.task, "formal", j.number), d)
        data_need = f"、数据盘 {need['data_required']/2**30:.3f} GiB"
        return ("完成 3 次 Smoke 更新，从 U2 恢复后重演 U3 一致。正式导入已拒绝 Smoke 前缀。",
                f"恢复状态 {d['checkpoint_bytes']:,} 字节。正式启动时需重新核对系统盘 "
                f"{need['system_required']/2**30:.3f} GiB{data_need} 的可用量。恢复证明为 `{d['recovery']}`。")
    windows = data["windows.csv"]
    require(len(windows)==20 and all(x["task"]==j.task and int(x["start"])==i*100+1
            and int(x["end"])==i*100+100 and math.isfinite(float(x["loss"])) for i,x in enumerate(windows)),
            "Missing 100-update windows")
    text = ("固定 560 教师，64,000 次图像曝光，迁移融合 P3 及前序层的 348 项原生状态。" if kd else
            f"Q1 共 10,736 次区域曝光，A 前向 63,640 图次，N 前向 {d['normal']:,} 图次。迁移 500 项原生状态。")
    summary = "完成一次 P2000 和 21 个正式恢复状态验收。"+text
    detail = (f"使用第 {j.num} 组门检，正式执行共 {d['sessions']} 个会话。"
              f"首、末百步平均训练损失分别为 {float(windows[0]['loss']):.5f} 和 {float(windows[-1]['loss']):.5f}。"
              f"后续待由 {j.task[:-1]} 的完整 H200 判断下游表现。训练损失不用于淘汰候选。\n\n"
              f"正式认领回执为 `{d['claim']}`。可迁移前缀为 `{d['prefix']}`。")
    return summary,detail



def publish(j,d,data,batch,pin):
    root = registry.ROOT
    require(root == run.HERE and run.OUT == root/"results/pcss_phase7" and j.result.is_relative_to(run.OUT)
            and re.fullmatch("[a-f0-9]{40}",run.core.COMMIT), "Publication root or deployment missing")
    receipt = j.result.relative_to(root).as_posix()
    command = "scripts/pcss_phase7/"+j.module.replace(".","/")+".py"
    lease = d["lease"]
    start,end = lease["start"],lease["end"]
    require(datetime.fromisoformat(start) <= datetime.fromisoformat(end) and
            0 < lease["elapsed_ns"] <= lease["total_ns"] <= 162000*10**9, "Supervision time")
    num = "01" if j.stage=="formal" else j.num
    key = f"{j.task}-{j.stage.upper()}{num}"
    title = f"{j.task} {LABELS[j.task]} {j.stage.upper()} {num}"
    filename = key.replace("-","_")+".md"
    path = root/"docs/pcss_phase7"/filename
    summary,details = describe(j,d,data)
    arc = d["archive"]
    require(all(scope.is_sha(x) for x in (pin,d["source"],lease["bundle"],lease["receipt"],arc["sha256"],
                                          arc["receipt_sha256"])) and type(arc["members"]) is int
            and type(arc["bytes"]) is int and arc["members"]>0 and arc["bytes"]>0,"Archive digest or size")
    peak = lease["max_mib"]
    require(peak is None or isinstance(peak,(float,int)) and math.isfinite(peak) and peak >= 0,"Invalid sample")
    gpu = "无有效显存采样" if peak is None else f"显存采样最大值 {peak:,.0f} MiB"
    protocol = "B03_PROTOCOL" if j.task=="B03P" else "D02_PROTOCOL"
    links = [f"[验收回执](../../{receipt})", f"[监督记录](../../{batch.relative_to(root).as_posix()})",
             f"[实验协议]({protocol}.md)", "[归档方法](UPSTREAM_AUDIT.md)"]
    for name,label in (("windows.csv","更新窗口"),("probes.csv","逐层读出"),("subsets.csv","子集"),("paired.csv","配对差值")):
        if name in data:
            links.append(f"[{label}](../../{(j.result.parent/name).relative_to(root).as_posix()})")
    timing = ("以下时段仅指最后一个作业，中断和恢复开销已在连续总账中保留。"
              if d.get("sessions",1)>1 else "")
    body = (f"# {title}\n\n{d['status']}。{summary}\n\n{details}\n\n"
            f"## 资源与恢复\n\nSeed42，仅用 TRAIN，本阶段计入 {d['formal_updates']:,} 次正式更新。"
            f"{timing}{start} 至 {end}。监督 {lease['elapsed_ns']/1e9:,.3f} 秒，"
            f"至此累计 {lease['total_ns']/3.6e12:.4f} GPU 监督小时。{gpu}。\n\n"
            f"主归档 {arc['members']:,} 项，压缩后 {arc['bytes']:,} 字节，已完成验真和索引发布。\n\n"
            f"- 部署源码包 SHA256 为 `{lease['bundle']}`。\n"
            f"- 监督结束回执 SHA256 为 `{lease['receipt']}`。\n"
            f"- 本次执行回执 SHA256 为 `{d['source']}`。\n"
            f"- 归档包 SHA256 为 `{arc['sha256']}`。\n"
            f"- 验真回执 SHA256 为 `{arc['receipt_sha256']}`。\n"
            f"- 公开验收文件 SHA256 为 `{pin}`。\n\n"+" · ".join(links)+"\n")
    raw = collect.public(body.encode())
    ident = ("PCSS-P7-"+key).encode()
    for rel in (command,REG,*LOGS):
        guarded(root/rel)
    require(digest(load_bytes(j.result))==pin and json.loads(load_bytes(j.result))==d,"Publication input changed")
    if not exists(path):
        for rel in (REG,*LOGS):
            before = load_bytes(root/rel)
            tag = ident+b"," if rel==REG else b"- **"+ident+b"** " if rel.endswith("index.md") else b"## "+ident+b" "
            require(not any(x.startswith(tag) for x in before.splitlines()), "Prior record without matching Markdown")
    # These two immutable reports predate the correction in UPSTREAM_AUDIT.md.
    # A retry must verify both original hashes and the corrected formal calculation.
    prior = {
        "bb960d24b7fca7593b4a072c04e15c8e36b116ae8c8b4b0e9dc6667a07301581":
            "65a3021f3bf970f9c918503cc0d8bd099e772a2f1e0491f376d2eed3ee44f202",
        "185c63016b0c5623553668282db0b787cae104596c886b56b4a7462ef7e61729":
            "98c8a17276c663d0497b87fc60dcdc9ae0c94e49a6e3018f9adb9eee5a691a4a",
    }
    if pin in prior:
        raw = load_bytes(path)
        require(j.stage=="smoke" and digest(raw)==prior[pin],"Original Smoke report changed")
        erratum = (path.parent/"UPSTREAM_AUDIT.md").read_text(encoding="utf-8")
        require(details in erratum,"Missing verified formal capacity correction")
    save_once(path,raw)
    registry.record(key,title,d["status"],start,command,receipt,summary,filename,commit=run.core.COMMIT,end=end)
    require(load_bytes(path)==raw and digest(load_bytes(j.result))==pin,"Readback changed")
    for rel in (REG,*LOGS):
        lines = load_bytes(root/rel).splitlines()
        tag = ident+b"," if rel==REG else b"- **"+ident+b"** " if rel.endswith("index.md") else b"## "+ident+b" "
        matches = [x for x in lines if x.startswith(tag)]
        require(len(matches)==1 and (rel!=REG or pin.encode() in matches[0]),"Incomplete registry or handoff")
    return path


def write(task,stage,number=None):
    j = run.Job(task,stage,1 if number is None else number)
    if stage=="formal" and number is None:
        spec = run.core.read(run.private()/BATCHES/(task.lower()+"-formal01")/member.PLAN)
        pre.expected(spec,task,"pre")
        j = run.Job(task,stage,spec["l1"])
    path = publish(j,*verified(j))
    print("RECORDED",path.relative_to(registry.ROOT).as_posix(),sha256(path))


def selfcheck():
    """Use the actual registry writer against a synthetic scratch tree. No production publication."""
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from scripts.pcss_phase6b.p00.archive import encoded

    def reject(fn,*args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("Conflicting publication accepted")
    pin = "a"*64
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        out = root/"results/pcss_phase7"
        stack.enter_context(patch.multiple(run,HERE=root,OUT=out))
        stack.enter_context(patch.object(collect,"OUT",out))
        stack.enter_context(patch.object(registry,"ROOT",root))
        stack.enter_context(patch.object(registry.subprocess,"check_output",side_effect=AssertionError("External command")))
        stack.enter_context(patch.object(run.core,"remote",side_effect=AssertionError("Network")))
        stack.enter_context(patch.object(run.core,"launch",side_effect=AssertionError("Launch")))
        for file in (REG,*LOGS,"scripts/pcss_phase7/kd/run.py","scripts/pcss_phase7/d02/run.py",
                     "scripts/pcss_phase7/d02/probe.py"):
            (root/file).parent.mkdir(parents=True,exist_ok=True)
            (root/file).write_bytes(b"registry\n" if file==REG else b"# Demo\n\nHistorical content\n")
        batch = out/"resources/batch001.csv"
        batch.parent.mkdir(parents=True)
        batch.write_bytes(b"synthetic\n")
        for task in run.TAGS:
            for stage in (("probe",) if task=="D02" else ("l1","smoke","formal")):
                j = run.Job(task,stage,2)
                lease = dict(job=j.name,seed="42",exit=0,status="PASS",start="2026-12-15T11:00:00+08:00",
                             end="2026-12-15T11:01:00+08:00",elapsed_ns=60*10**9,total_ns=130*10**9,
                             max_mib=None,bundle=run.core.SOURCES[j.tag],receipt=pin)
                archive = dict(sha256=pin,receipt_sha256=pin,members=24,bytes=300)
                status = dict(probe="PASS_D02_TRAIN_AUDIT",formal="PASS_UPSTREAM_ARCHIVE",l1="PASS_L1",smoke="PASS_SMOKE")
                d = dict(task=task,stage=stage,status=status[stage],lease=lease,archive=archive,seed=42,source=pin,
                         budget=scope.PIN,TEST=0,VAL=0,formal_updates=2000 if stage=="formal" else 0,
                         first=pin,recovery=pin,claim=pin,prefix=pin,sessions=2,normal=9844 if task=="D02NP" else 0)
                data = {}
                if stage=="smoke":
                    size = 32*run.volume.MiB
                    d.update(checkpoint_bytes=size,system_required=9*run.GIB+24*(size+run.volume.MiB) if task=="B03P"
                             else run.volume.SYSTEM_MIN,data_required=run.GIB if task=="B03P" else
                             run.volume.DATA_MIN+22*run.volume.allowance(size))
                if stage=="formal":
                    data["windows.csv"]=[dict(task=task,start=i*100+1,end=i*100+100,loss=.5) for i in range(20)]
                if stage=="probe":
                    d.update(formal=dict.fromkeys(plan.TASKS,pin),analyses=32,pairs=3)
                    data["probes.csv"]=[dict(state=s,layer=l,readout=rank.OK)
                                        for s in ("COCO","T02_E000",*plan.TASKS) for l in LAYERS]
                    data["paired.csv"]=[dict(reference=a,candidate=b,layer=l,subset=s,scored="9",instances="9",
                                              iou_pp="-0.52",reference_readout=rank.OK,candidate_readout=rank.OK)
                       for a,b in (("T02_E000","D02AP"),("T02_E000","D02NP"),plan.TASKS) for l in LAYERS
                       for s in ("all","Burn","Crack","corrosion","Burn_tiny","corrosion_large")]
                    reject(describe_probe,d,dict(data,**{"paired.csv":data["paired.csv"][:-1]}))
                run.validate_report(d,task,stage,{j.name:lease})
                reject(run.validate_report,d,task,stage,{j.name:dict(lease,bundle=pin)})
                j.result.parent.mkdir(exist_ok=True,parents=True)
                raw = encoded(d)
                j.result.write_bytes(raw)
                files = [root/n for n in (REG,*LOGS)]
                args = j,d,data,batch,digest(raw)
                path = publish(*args)
                files.append(path)
                before = [p.read_bytes() for p in files]
                publish(*args)
                require(before==[p.read_bytes() for p in files],"Duplicate or changed publication")
                reject(publish,j,d,data,batch,"b"*64)
                if stage=="formal":
                    reject(publish,j,d,{"windows.csv":data["windows.csv"][:-1]},batch,digest(raw))
                if stage=="smoke":
                    need = run.capacity(run.Job(task,"formal",j.number),d)
                    for key in ("system_required","data_required"):
                        require(f"{need[key]/2**30:.3f} GiB".encode() in path.read_bytes(),"Incorrect formal capacity")
                    reject(describe,j,dict(d,system_required=0),data)
                if stage=="probe":
                    require(b"-0.52" in path.read_bytes(),"Dropped negative result")
                require(before==[p.read_bytes() for p in files],"Conflict changed a record")
        for file in LOGS:
            text = (root/file).read_bytes()
            require(text.count(b"PCSS-P7-")==10 and text.endswith(b"Historical content\n"),"Historical log changed")
        require(len((root/REG).read_bytes().splitlines())==11,"Incorrect milestone count")
        # Exercise recovery of an interrupted publication in the disposable tree.
        (root/LOGS[0]).write_bytes(b"# Demo\n\nHistorical content\n")
        publish(*args)
        require((root/LOGS[0]).read_bytes().count(b"PCSS-P7-")==1,"Missing log not restored")
        (root/LOGS[0]).write_bytes((root/LOGS[0]).read_bytes().replace(b"PASS_",b"HOLD_"))
        reject(publish,*args)
        require(b"HOLD_" in (root/LOGS[0]).read_bytes(),"Disputed log overwritten")
    print("PASS 10 synthetic milestones, exact retry, negative readout, missing log and conflict rejection")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task",choices=(*run.TAGS,"selfcheck"))
    cli.add_argument("stage",nargs="?",choices=("l1","smoke","formal","probe"))
    cli.add_argument("--number",type=int,metavar="NN",choices=range(1,100),help="Gate or probe attempt, formal archive stays 01")
    args = cli.parse_args(argv)
    if args.task=="selfcheck":
        require(args.stage is None and args.number is None,"Selfcheck accepts no operation")
        return selfcheck()
    write(args.task,args.stage,args.number)


if __name__=="__main__":
    main()
