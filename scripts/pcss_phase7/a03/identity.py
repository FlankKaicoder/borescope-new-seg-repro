"""Shared immutable A03 admission checks for the private Windows roster and TRAIN host."""
from collections import Counter
import json

from scripts.pcss_phase7.stages.inputs import REPLAY
from scripts.pcss_phase7.stages.state import check_path
from tools.exp18.common import digest, require

TRAIN = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
CATALOGUE = "fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22"
EXPECTED = ("EXACT_REVIEWED_ALIGNED_REGION","NEW_USER_ACCEPTED_CURRENT_ALIGNED_POLYGON")
PIN = "d6d5dee5e3d1e7f9fdbed0d0ac039fe1876982ef1344f9665b11e0436ca1a0ab"


def validate(value):
    src = value["inputs"]
    rows = value["rows"]
    require(value["schema"]=="P7_A03_Q_V1" and value["decision_changes"]==0
            and src["train"]==TRAIN and src["catalogue"]==CATALOGUE
            and src["plan"]=={str(s):REPLAY[s][1] for s in REPLAY}
            and digest(rows)==value["rows_sha256"] and len(rows)==521
            and Counter(v["tier"] for v in rows.values())=={EXPECTED[0]:459,EXPECTED[1]:62},
            "Invalid A03 chain")
    images = {v["source"] for v in rows.values() if v["risk"]}
    require(len(images)==42 and len({v["source"] for v in rows.values()})==345
            and len({v["group"] for v in rows.values()})==327
            and sum(bool(v["Q1"]) for v in rows.values())==470
            and sum(bool(v["Q2_candidate"]) for v in rows.values())==403,"A03 qualification population")
    for k,v in rows.items():
        require(v["Q0"] is True and v["Q1"]==(not v["risk"]) and v["flagged_frame"]==(v["source"] in images)
                and v["Q2_candidate"]==(v["source"] not in images) and v["review_b03"]=="UNREVIEWED"
                and k==v["source"]+"_"+str(v["ordinal"]).zfill(3) and v["cls"] in (0,1,2,3,4,6)
                and (not v["Q1"] or (v["screen"]["valid_gt"]==1.
                     and v["screen"]["fg_mae"]>v["screen"]["bg_mae"])), "A03 risk identity")
    return rows


def load(path,index):
    rows = validate(json.loads(check_path(path,PIN).read_bytes()))
    require(index.manifest_sha256==CATALOGUE and len(index.train)==668 and rows.keys()==index.by_polygon.keys(),
            "Different immutable TRAIN manifest")
    for key, x in rows.items():
        record = index.by_polygon[key]
        require((x["source"],x["ordinal"],x["group"],x["cls"],x["label"],x["tier"],x["repair"],x["n_sha256"])
                == tuple(record[k] for k in ("source_id","native_label_ordinal","group_id","class_id","class_name",
                                              "evidence_tier","repair_version","n_sha256"))
                and record["split"]=="train" and record["asset_type"]=="ALIGNED" and record["support_complete"]
                and record["mapping_verified"] and record["source_to_n"]==[[1,0,0],[0,1,0],[0,0,1]]
                and record["accepted_region_scope"]["scope"]=="THIS_POLYGON_ONLY", "Pair identity drift")
    return rows
