"""Consume strict P6 packets by Q0/Q1 Polygon or Q2 local cell without changing the A stream."""
from collections import Counter
import gzip
import json

from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
from scripts.pcss_phase7.stages.inputs import P6,REPLAY
from scripts.pcss_phase7.stages.state import check_path
from tools.exp18.common import digest,require
from .identity import load,PIN,CATALOGUE,TRAIN


class Qualification:
    def __init__(self,qual,seed,*,support=None,support_sha=None):
        from tools.pcss_v04.train_packets import _train_index
        require(seed in REPLAY and (support is None)==(support_sha is None), "A03 credentials")
        self.seed=seed
        self.index=_train_index()
        self.rows=load(qual,self.index)
        self.cache={}
        self.local=None
        self.support_sha=support_sha
        if support is not None:
            from .d03 import summarize
            receipt=check_path(support,support_sha)
            doc=json.loads(receipt.read_bytes())
            require(seed==42 and doc["status"]=="PASS_D03_CPU_GEOMETRY" and doc["schema"]=="P7_D03_SUPPORT_V1"
                    and doc["qualification"]==PIN and doc["plan"]==REPLAY[seed][1] and doc["native"]==REPLAY[seed][0]
                    and doc["steps"]==4200 and not any(doc["guard"].values()) and doc["TEST"]==doc["VAL"]==0,
                    "Missing full strict D03 support")
            path=check_path(receipt.with_name("support.jsonl.gz"),doc["support"])
            with gzip.open(path,"rb") as f:
                self.local=[json.loads(line) for line in f]
            require(len(self.local)==4200 and len(doc["epochs"])==200
                    and all(d["epoch"]==e+1 and d["digest"]==digest(self.local[e*21:e*21+21])
                            for e,d in enumerate(doc["epochs"]))
                    and summarize(self.local,self.rows)==doc["summary"],"Local support ledger changed")
            self.summary=doc["summary"]

    def plan(self,step):
        require(type(step) is int and 1<=step<=4200,"Strict A0 update")
        e,i=divmod(step-1,21)
        if e not in self.cache:
            self.cache[e]=read_plan_epoch(P6/f"rs_plan_a0_{self.seed}_01",REPLAY[self.seed][1],e)
        r=self.cache[e][i]
        require(r["seed"]==self.seed and r["recipe"]=="A0" and r["catalogue_sha256"]==CATALOGUE
                and r["native_sha256"]==TRAIN and r["source_manifest_sha256"]==REPLAY[self.seed][0],
                "Plan identity")
        return r

    def selection(self,step,level):
        require(level in ("Q0","Q1","Q2"),"Unknown grade")
        plan=self.plan(step)
        selected=plan["selected"]
        local=[]
        if level=="Q2":
            require(self.local is not None,"Need D03 support")
            proof=self.local[step-1]
            require(proof["step"]==step and proof["plan"]==digest(plan),"Different strict overlay")
            expected=[k for k in selected if self.rows[k]["Q2_candidate"]]
            require([v["key"] for v in proof["instances"]]==expected,"Incomplete local evidence")
            local=[v for v in proof["instances"] if v["changed"]]
            keep=[v["roi"] for v in local]
            require(all(selected[i]==v["key"] and self.rows[v["key"]]["cls"]==v["cls"]
                        and self.index.by_polygon[v["key"]]["record_sha256"]==v["record"]
                        and v["changed"]==len(v["pixels"])<=v["geometric"]
                        and 0<=min(v["pixels"])<=max(v["pixels"])<6400
                        and sorted(set(v["pixels"]))==v["pixels"] for i,v in zip(keep,local,strict=True)),
                    "Invalid Q2 row")
        else:
            keep=[i for i,k in enumerate(selected) if self.rows[k][level]]
        keys=[selected[i] for i in keep]
        totals=Counter(self.rows[k]["cls"] for k in keys)
        return dict(step=step,level=level,keep=keep,keys=keys,plan=digest(plan),
                    classes=[totals[c] for c in (0,1,2,3,4,6)],targets=[plan["target_sha256"][i] for i in keep],
                    qualification=PIN,local=local,support=self.support_sha if level=="Q2" else None)

    def bind(self,packet,level):
        import torch
        from tools.exp18.data import tensor_summary
        from tools.pcss_v04.train_packets import DECODER_CLASS
        step=packet["source_step"]
        result=self.selection(step,level)
        plan=self.plan(step)
        old,ev=packet["auxiliary"],packet["evidence"]
        require(old is not None and old["target"].device.type=="cpu" and ev["pair_manifest_sha256"]==CATALOGUE
                and ev["native_identity_sha256"]==TRAIN and ev["selected_pair_count"]==len(plan["selected"])
                and [tensor_summary(t)["bytes_sha256"] for t in old["target"]]==plan["target_sha256"],
                "Use a verified CPU strict PCSS packet")
        if level=="Q2":
            proof=self.local[step-1]
            require(proof["native"]==ev["native_batch_sha256"] and proof["trace"]==ev["replay_trace_sha256"],
                    "Q2 spatial support is stale")
        old_n=[]
        for i,key in enumerate(plan["selected"]):
            a,n=int(old["boxes_a"][i,0]),int(old["boxes_n"][i,0])
            require(self.index.source_for_image(packet["native_batch"]["im_file"][a])==self.rows[key]["source"]
                    and int(old["foreground_class"][i])==DECODER_CLASS[self.rows[key]["cls"]]
                    and torch.equal(old["boxes_a"][i,1:],old["boxes_n"][i,1:]), "Unexpected target owner")
            old_n.append(n)
        keep=result["keep"]
        normal_slots=sorted({old_n[i] for i in keep})
        aux={k:old[k][keep] for k in ("boxes_a","boxes_n","target","foreground_class")}
        aux["normal_images"]=None if not normal_slots else torch.index_select(
            old["normal_images"],0,torch.tensor(normal_slots,dtype=torch.long))
        for dst,i in enumerate(keep):
            n=old_n[i]
            aux["boxes_n"][dst,0]=normal_slots.index(n)
            if level=="Q2":
                item=result["local"][dst]
                a=int(aux["boxes_a"][dst,0])
                require((item["a"],item["n"])==(a,n),"Q2 mapped slot")
                batch=packet["native_batch"]
                pixels=item["pixels"]
                require(bool((batch["masks"][a,::2,::2].flatten()[pixels]==item["ordinal"]+1).all())
                        and bool((batch["sem_masks"][a,::2,::2].flatten()[pixels]==item["cls"]).all()),
                        "Q2 local target no longer maps to original A")
        result.update(n_slots=normal_slots,n_count=len(normal_slots),
                      source_replay=ev["normal_replay_sha256"],trace=ev["replay_trace_sha256"],
                      native=ev["native_batch_sha256"],matching=ev["matching_sha256"])
        result["sha256"]=digest(result)
        return aux,result
