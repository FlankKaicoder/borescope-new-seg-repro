"""OPS-2. Project lifecycle, counting policy and telemetry. No instance power controls."""
import time
from .policy import (HOST,LIMITS,OPS,OPS_PIN,PIN,PLAN,ROOT,OUT,private,read,seal,digest,sha256,require)
from .queue import graph


def basis():
    return dict(revision=OPS['revision'],protocol=PIN,operations=OPS_PIN,host_hash=HOST,base=PLAN['base'],
                predecessor=OPS['previous_start_sha256'],authorization=OPS['authorization_sha256'],
                queue=digest(graph()),counts=LIMITS,initial_state=OPS['initial_execution_state'])


def local_root():
    return private()/'ledger/ops-v2'


def migrate():
    """Append a successor to the sealed original ledger. Old cutoff fields never enter it."""
    root=local_root()
    prior=root.parent/'START.json'
    old=read(prior)
    require(sha256(prior)==OPS['previous_start_sha256'] and old['host_hash']==HOST and
            old['base']==PLAN['base'] and sha256(root/'AUTHORIZATION.txt')==OPS['authorization_sha256'],
            'original ledger or authorization changed')
    prev=read(root.parent/'queue_v2.json')
    current=graph()
    require(digest(prev)==OPS['previous_queue_digest'] and prev['protocol']==PIN and
            all(prev[k]==current[k] for k in ('nodes','order')) and
            all(prev['nominal'][k]==current['nominal'][k] for k in LIMITS),'scientific workload changed')
    require(read(root/'queue_v3.json')==current and read(OUT/'QUEUE_V3.json')['sha']==sha256(root/'queue_v3.json'),
            'active queue seal')
    return seal(root/'START_V2.json',basis())


def local_policy():
    p=local_root()/'START_V2.json'
    require(read(p)==basis() and sha256(local_root()/'AUTHORIZATION.txt')==OPS['authorization_sha256']
            and read(local_root()/'queue_v3.json')==graph(),'inactive operations revision')
    return sha256(p)


def server_policy():
    path=ROOT/'START_V2.json'
    require(path.resolve(strict=True)==path and path.stat().st_nlink==1 and read(path)==basis(),
            'missing or stale operations revision')
    return sha256(path)


def resume_binding(start_pin):
    return dict(operations=OPS_PIN,protocol=PIN,start=start_pin,host_hash=HOST,queue=digest(graph()),
                condition='USER_RESUMED_GOAL')


def authorize_dispatch(resumed=False):
    """Single Windows operator entry, only when the user has actually resumed Goal Mode."""
    from .link import upload,readback
    pin=local_policy()
    target=local_root()/'GOAL_RESUMED.json'
    if resumed:
        seal(target,resume_binding(pin))
    require(target.is_file() and read(target)==resume_binding(pin),'waiting for user Goal Mode resumption')
    path=ROOT/'GOAL_RESUMED.json'
    upload(path,target.read_bytes())
    require(readback(path)==read(target),'resumption receipt transfer')
    return sha256(target)


def server_dispatch(args):
    pin=server_policy()
    permit=ROOT/'GOAL_RESUMED.json'
    require(args.get('operations')==OPS_PIN and args.get('start')==pin and
            permit.is_file() and permit.resolve(strict=True)==permit and permit.stat().st_nlink==1 and
            read(permit)==resume_binding(pin) and args.get('permit')==sha256(permit),'inactive dispatch identity')


def telemetry(gpu_seconds):
    require(type(gpu_seconds) is int and gpu_seconds>=0,'invalid supervision duration')
    return dict(gpu_seconds=gpu_seconds,investigate_runtime=gpu_seconds>=OPS['gpu_notice_seconds'])


def final_review(evidence):
    """Eligibility for a manual evidence review only. No automatic action on any transition."""
    keys=OPS['final_power_review']
    return len(keys)==9 and set(evidence)==set(keys) and all(evidence[k] is True for k in keys)


if __name__=='__main__':
    print(migrate())
