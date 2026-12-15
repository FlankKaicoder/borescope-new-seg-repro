"""One exact, separately reviewed D01 decision. Never impute a nonpositive denominator."""
import csv
import hashlib
import json
from pathlib import Path

from tools.exp18.common import digest, require

HOLD="7d7c47c73cb56d5d2648db464872c989b697521423a8fb7638e173da03d44a48"
BIND="09c6fc6463d41d6066ff073d099e920001b0ffc0e55007c8840dec4dc85afb6b"
PROBES="e8c27c022a02e9ddd1d522c4caadd7338ad9e2aeb689c33f4faecdbbe38b0b84"
QUALITY="7eb9ad2aecbf0b8c4ab43e0df9c75e68f1bfd494f235ecdaa8d4d97f8e15e4ea"
LEDGER="0eaff39af8eaa8f9cae59db384ec7670ba32c225435d6acf3db1ac4d9474f9c1"
SCOPE="d6d5dee5e3d1e7f9fdbed0d0ac039fe1876982ef1344f9665b11e0436ca1a0ab"
DOMAINS=("p3","proto_cv2")
STEPS=(378,932,2060)


def assess(gate):
    require(digest(gate)==BIND and gate["status"]=="HOLD_D01_REVIEW" and gate["window"] is None and
            gate["observations"]==94 and gate["formal_updates"]==0 and gate["quality_gate_required"],
            "This review is restricted to the specific two-seed history")
    votes=[]
    for family in gate["evidence"]:
        for q in family["probes"]:
            pairs=[(d,u,x) for d in DOMAINS for u,x in zip(STEPS,q["losses"][d],strict=True)]
            missing=[[d,u] for d,u,x in pairs if x is None]
            lower=sum(x is not None and x>=.25 for _,_,x in pairs)
            votes.append(dict(parent=q["parent"],phase=q["phase"],lower=lower,upper=lower+len(missing),
                              missing=missing,cells=len(pairs)))
    require([(v["parent"],v["lower"],v["upper"],v["missing"]) for v in votes]==[
        ("T05/E005.pt",0,0,[]),("T05/E050.pt",3,4,[["proto_cv2",932]]),
        ("T04/E005.pt",0,0,[]),("T04/E040.pt",1,1,[])],"Unexpected review evidence")
    # No admissible resolution of the sole missing middle cell can make early harm reach 3/6,
    # nor lower the historical middle damage count to at most one.
    require(all(votes[i]["upper"]<3 for i in (0,2)) and votes[1]["lower"]>1,"Ambiguous timing")
    return dict(schema="P7_D01_REVIEW_V1",status="PASS_D01_SEPARATE_REVIEW",window=[1,80],
                history=gate,source_sha256=HOLD,source_digest=BIND,bounds=votes,probes=PROBES,
                quality_ledger=LEDGER,quality_audit=QUALITY,qualification=SCOPE,formal_updates=0,
                cautions=["POST_DIAGNOSTIC_REVIEW","MISSING_RATIO_UNCHANGED","MID_HARM_INSIDE_FIRST_WINDOW",
                          "STRESS_E005_3_OF_6","FLAGGED_EXPOSURES_745","NO_AP_SELECTION"])


def validate(doc):
    require(doc==assess(doc["history"]),"Altered D01 reviewed window")
    return doc["window"]


def review():
    import os
    from ..preflight import OUT
    from ..stages.reduce import reduce
    from scripts.pcss_phase6b.p00.archive import load_bytes,save_once,encoded
    base=OUT/"a02/history01"
    a3=OUT/"a03"
    def read(path,pin):
        raw=load_bytes(path)
        require(hashlib.sha256(raw).hexdigest()==pin,"Review artifact mismatch")
        return raw
    gate=json.loads(read(base/"D01_GATE.json",HOLD))
    decision=assess(gate)
    private=Path(os.environ["P7_ARCH"])
    require(reduce([private/f"a02/hist{s}_01/A02.json" for s in (42,142)],"history")==gate,
            "Two-seed replay changed")
    rows=list(csv.DictReader(read(base/"probes.csv",PROBES).decode().splitlines()))
    require(len(rows)==282,"Missing observations")
    stress=[]
    for family in gate["evidence"]:
        for q in family["probes"]:
            task,epoch=q["parent"].split("/E")
            group=[x for x in rows if x["seed"]=="42" and x["source"]==task and
                   int(x["epoch"])==int(epoch[:3]) and x["phase"]==q["phase"] and x["domain"] in DOMAINS]
            stress.extend(x for x in group if x["probe_set"]=="stress")
            cells={(x["domain"],int(x["step"])):x for x in group if x["probe_set"]=="common"}
            require(len(cells)==6,"Common-batch support")
            for d in DOMAINS:
                for step,loss in zip(STEPS,q["losses"][d],strict=True):
                    row=cells[d,step]
                    ref,new=map(float,(row["ref_descent"],row["joint_descent"]))
                    require((loss is None and ref<0 and new<ref and not row["descent_loss"]) or
                            (loss is not None and ref>1e-12 and abs((ref-new)/ref-loss)<1e-10),
                            "Incorrect descent or missingness")
    require(len(stress)==6 and sum(float(x["descent_loss"])>=.25 for x in stress)==3,"Pressure evidence")
    quality=json.loads(read(a3/"AUDIT.json",QUALITY))
    paired=json.loads(read(a3/"PAIRED.json",LEDGER))
    w=[r for r in paired["windows"] if r["task"]=="D01" and r["window"]==[1,80]]
    require(quality["identity"]==paired["qualification"]==SCOPE and quality["decision_changes"]==0
            and len(w)==1 and w[0]["level"]=="Q0" and w[0]["flagged_exposures"]==745 and w[0]["rois"]==8890,
            "Review requires the exact 521-pair Q0 roster and its approved risk boundary")
    read(private/"a03/QUALIFICATION.json",SCOPE)
    validate(decision)
    save_once(base/"D01_REVIEW.json",encoded(decision))
    return decision


if __name__=="__main__":
    decision=review()
    print(decision["status"],decision["window"],digest(decision))
