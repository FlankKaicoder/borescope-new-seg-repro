"""Bind D01 and D03 to immutable T05 A0 stream and initial-model evidence."""
import math
from pathlib import Path

from tools.exp18.common import digest,require,sha256
from scripts.pcss_phase7.stages.state import weights
from . import calibrate

# T05 final journal, checked through DONE -> START + steps.
START="2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
FIELDS=("native_batch_sha256","trace_sha256","n_replay_sha256","matching_sha256","roi_target_sha256")
UPSTREAM={
    (1,5):"6516b967aba9ce85b8f254742ec570aa4de0ac5d96397031fb255e2ca4b3489f",
    (1,79):"a3527b57e1a571115f18ad5c5fcfd3e2affdfe6a1f15b83bdf58cda0458cec09",
    (41,119):"46b56a0e5467fa0e84f34a7481079467b4aa04b243f2f11a0ebd30bd57ed9856",
    (1,200):"5dffb973099cb13ad668645351efe1a78724560fd36e8033a13dbaed04e4ef0a",
}
FIXED="d8fccd5ed7baeee6ead6ca86c421695b7fe807d7794921aca058ad0156065c3e"


def d03(doc):
    coefficient=calibrate.verify(doc)
    require(doc["start"]==START and doc["code"]=={module:sha256(Path(__file__).with_name(module+".py"))
            for module in ("semantic","calibrate")} and math.isfinite(coefficient) and 0<coefficient<=8,
            "D03 initial state, implementation or coefficient")
    reference={}
    for clock in calibrate.CLOCKS:
        selected=[r for r in doc["probes"] if r["clock"]==clock]
        require(digest([[r["batch"][f] for f in FIELDS[:2]] for r in selected])==FIXED,
                "D03 changed calibration inputs")
        for r in selected:
            state,local=r["criterion"],r["local"]
            require(state["updates"]==clock and state["o2m"]==weights(clock) and state["o2o"]==1.-weights(clock)
                    and all(r["batch"][f] is None for f in FIELDS[2:]) and local["n_bn_unchanged"]
                    and 0<local["n"]<=local["rois"]==sum(local["classes"])<=local["cells"]
                    and local["weight"]==1. and math.isfinite(local["loss"]) and local["loss"]>=0.
                    and local["sha256"]==reference.setdefault(r["step"],local["sha256"])
                    and set(r["domains"])==set(calibrate.GROUPS),"D03 probe state or Q2 identity")
            for d,x in r["domains"].items():
                require(all(math.isfinite(x[k]) and x[k]>=0 for k in ("native_norm","unit_norm")
                    if x[k] is not None) and (d=="p3" or None not in (x["native_norm"],x["unit_norm"])),
                    "Invalid D03 VJP")
    return coefficient


def raw(packet):
    ev=packet["evidence"]
    return [ev[f] for f in ("native_batch_sha256","replay_trace_sha256","normal_replay_sha256",
                             "matching_sha256","target_bytes_sha256")]


def journal(rows,assignment):
    if len(rows) not in (105,4200):
        return  # Only short, non-checkpoint L1 fixtures.
    if assignment["task"]=="D01":
        first,last=assignment["window"]
        if len(rows)==105 and first==41:
            require(not any(r["n_replay_sha256"] for r in rows),"Middle-window smoke acquired N")
            return
        key=(first,min(last-1,len(rows)//21))
        stream=[[r[f] for f in FIELDS] for r in rows[(first-1)*21:key[1]*21]]
    else:
        key=(1,len(rows)//21)
        stream=[r["local"]["raw"] for r in rows]
        require(all([r[k] for k in FIELDS[:2]]==s[:2] for r,s in zip(rows,stream,strict=True)),"D03 A mismatch")
    require(digest(stream)==UPSTREAM[key],"Strict T05 PCSS stream drift")
