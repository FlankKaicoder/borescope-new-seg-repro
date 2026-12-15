"""Append one immutable milestone row and add the same entry to the four research logs."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2]


def record(key, name, status, start, command, receipt, summary, link, commit=None, end=None):
    ident="PCSS-P7-"+key
    if not re.fullmatch(r"[A-Z0-9-]+",key):
        raise ValueError("Invalid experiment ID")
    end=end or datetime.now().astimezone().isoformat(timespec="seconds")
    if not datetime.fromisoformat(start)<=datetime.fromisoformat(end):
        raise ValueError("Inverted time")
    commit=commit or subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if not all((ROOT/s).is_file() for s in (receipt,command,"docs/pcss_phase7/"+link)):
        raise ValueError("Missing supporting evidence")
    sha=hashlib.sha256((ROOT/receipt).read_bytes()).hexdigest()
    reg=ROOT/"results/experiment_registry.csv"
    new={}
    entries={}
    buffer=io.StringIO()
    csv.writer(buffer).writerow([ident,name,status,start,end,commit,"FROZEN_METADATA_OR_TRAIN_VAL",sha,command,receipt,summary])
    new[reg]=reg.read_bytes().rstrip(b"\r\n")+b"\r\n"+buffer.getvalue().encode()
    for file in ("PROJECT_STATE","DECISION_LOG","experiment_index","pcss_phase7/HANDOFF"):
        path=ROOT/"docs"/(file+".md")
        raw=path.read_bytes()
        nl=b"\r\n" if b"\r\n" in raw else b"\n"
        head,rest=raw.split(nl+nl,1)
        target=link if "/" in file else "pcss_phase7/"+link
        entry=(f"- **{ident}** " if file=="experiment_index" else f"## {ident} · {name}\n\n")
        entry+=f"{status}。{summary} [记录]({target})"
        entries[path]=entry.encode().replace(b"\n",nl)
        new[path]=head+2*nl+entries[path]+2*nl+rest
    # Retry only an exact publication. Check every existing entry before filling missing files.
    pending={}
    for p,raw in new.items():
        prior=p.read_bytes()
        if p==reg:
            matches=[r for r in prior.splitlines() if r.startswith(ident.encode()+b",")]
            if matches and matches!=[buffer.getvalue().encode().rstrip(b"\r\n")]:
                raise ValueError("Conflicting registry row")
        else:
            nl=b"\r\n" if b"\r\n" in prior else b"\n"
            expected=entries[p]
            tag=expected.split(ident.encode(),1)[0]+ident.encode()
            tag+=b"** " if p.stem=="experiment_index" else " · ".encode()
            matches=[r for r in prior.splitlines() if r.startswith(tag)]
            if matches and (len(matches)!=1 or nl+nl+expected+nl+nl not in prior):
                raise ValueError(f"Conflicting research log {p.name}")
        if not matches:
            pending[p]=raw
    for p,raw in pending.items():
        p.write_bytes(raw)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("key","name","status","start","command","receipt","summary","link"):
        parser.add_argument(k)
    parser.add_argument("--commit")
    parser.add_argument("--end")
    record(**vars(parser.parse_args()))
