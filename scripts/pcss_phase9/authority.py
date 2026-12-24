"""P9-ENG-3 authorization, independent of the historical protocol and its original physical ceilings."""
from .policy import (PIN,OPS,OPS_PIN,ROOT,SOURCE,OUT,PLAN,private,read,seal,sha256,digest,require,config)
from .operations import local_root,local_policy,server_policy,resume_binding
from .queue import graph

ENGINEERING=config('engineering_v3')
ENG_PIN=digest(ENGINEERING)
TARGETS=ENGINEERING['targets']
require(ENGINEERING['authority']=='50a4fff00f79d789e80d46d6ca445726c67eeee5a8459559e21b65ee928bc9fa'
        and ENGINEERING['inherited_operations']==OPS['revision'] and not ENGINEERING['engineering_caps']
        and not ENGINEERING['physical_caps'] and not ENGINEERING['scientific_changes'] and
        TARGETS==dict(arms=12,segments=96,formal=50400,val=1920,history_val=3,diagnostics=110),'authorization scope')


def envelope(start,permit):
    plan=graph()
    require(all(plan['nominal'][k]==TARGETS[k] for k in ('formal','diagnostics','val','history_val')) and
            len(plan['nodes'])==130 and len(PLAN['observations'])==11,'scientific design')
    return dict(protocol=PIN,operations=OPS_PIN,queue=digest(plan),engineering=ENG_PIN,authority=ENGINEERING['authority'],
                resume=permit,start=start,hold=ENGINEERING['prior_hold'],targets=TARGETS)


def authority(*,server=False):
    if server:
        start=server_policy()
        base=ROOT
        permit=ROOT/'GOAL_RESUMED.json'
    else:
        start=local_policy()
        base=private()/'ledger/engineering_v3'
        permit=local_root()/'GOAL_RESUMED.json'
        require(sha256(base/'goal-objective.md')==ENGINEERING['authority'],'missing original authority')
    file=base/'ENGINEERING_V3.json'
    require(permit.resolve(strict=True)==permit and read(permit)==resume_binding(start)
            and file.resolve(strict=True)==file and file.stat().st_nlink==1
            and read(file)==envelope(start,sha256(permit)),'unbound engineering policy')
    return sha256(file)


def install(path):
    from .link import upload,readback
    import os
    base=private()/'ledger/engineering_v3'
    require(sha256(OUT/'engineering/HOLD_U1040.json')==ENGINEERING['prior_hold'] and
            sha256(path)==ENGINEERING['authority'],'revision identity')
    base.mkdir(exist_ok=True)
    dest=base/'goal-objective.md'
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(path.read_bytes())
            f.flush()
            os.fsync(f.fileno())
    start=local_policy()
    permit=local_root()/'GOAL_RESUMED.json'
    require(sha256(dest)==ENGINEERING['authority'] and read(permit)==resume_binding(start)
            and readback(ROOT/'GOAL_RESUMED.json')==read(permit),'previous authorization')
    doc=envelope(start,sha256(permit))
    record=base/'ENGINEERING_V3.json'
    key=seal(record,doc)
    require(upload(ROOT/record.name,record.read_bytes())==key==authority()
            and readback(ROOT/record.name)==doc,'dual authority')
    return seal(OUT/'ENGINEERING_V3.json',dict(receipt=key,**doc))
