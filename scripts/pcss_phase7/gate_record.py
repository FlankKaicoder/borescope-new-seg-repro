"""Log verified training gates in the four handoff records. No AP-based trial selection."""
import argparse
import json
from pathlib import Path
import re

from scripts.pcss_phase6b.p00.archive import require,load_bytes,save_once
from .preflight import HERE,OUT
from .record import record
from .receive import SLOTS


def write(task,stage,number,source):
    spec=SLOTS[task]
    dest=OUT/task.lower()/f"{stage}_{number:02d}.json"
    doc=json.loads(load_bytes(dest))
    lease=doc["lease"]
    require(doc["task"]==task and doc["seed"]==spec["seed"] and doc["formal_updates"]==doc["TEST"]==0 and
            re.fullmatch("[a-f0-9]{40}",source),"Invalid gate metadata")
    title=task+" "+spec["name"]+" "+stage.upper()+f" {number:02d}"
    key=f"{task}-{stage.upper()}{number:02d}"
    name=key.replace("-","_")+".md"
    sub="paired" if task in ("D01","D03") else "engine"
    if stage=="l1":
        require(doc["status"]=="PASS_L1" and doc["VAL"]==0,"Missing disposable probe")
        summary=f'一次性 TRAIN 更新检查通过，主链 {doc["steps"]} 步。未使用 VAL。'
        detail=f'初始原生状态摘要 `{doc["native"]}`。首个更新摘要 `{doc["first_update"]}`。'
        command=f"scripts/pcss_phase7/{sub}/probe.py"
    else:
        require(source==doc["source_commit"] and doc["status"]=="PASS_SMOKE" and doc["steps"]==105
                and doc["val_passes"]==4 and doc["amp_skips"]==0,"Missing smoke result")
        summary="105 次更新和 4 次评价通过。E005 回载后的 U106 与连续执行一致，AMP 无跳步。"
        command="scripts/pcss_phase7/engine/downstream.py"
        detail=(f'完整状态 {doc["checkpoint_bytes"]:,} B，首个预测时点 {doc["prediction_bytes"]:,} B。'
                f'正式准入预计系统盘至少 {doc["system_required"]/2**30:.3f} GiB，'
                f'额外数据盘门槛 {doc["data_required"]/2**30:.3f} GiB。'
                f'\n\n恢复证据 `{doc["resume"]}`。本次验收不进行短程 AP 筛选。正式训练须重新核对预算和实际空间。')
    receipt=dest.relative_to(HERE).as_posix()
    body=(f"# {title}\n\n{summary}\n\n{detail}\n\n"
          f"Seed{spec['seed']}。更新分配峰值 {doc['peak_allocated_bytes']/2**30:.3f} GiB，"
          f"监督 {lease['elapsed_ns']/1e9:.3f} 秒。正式名额消耗为 0。\n\n"
          f"[验收回执](../../{receipt}) · [协议](EXECUTION.md)\n")
    save_once(HERE/"docs/pcss_phase7"/name,body.encode())
    record(key,title,doc["status"],lease["start"],command,receipt,summary,name,commit=source,end=lease["finish"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=SLOTS)
    p.add_argument("stage",choices=("l1","smoke"))
    p.add_argument("number",type=int,choices=range(1,100))
    p.add_argument("source")
    write(**vars(p.parse_args()))
