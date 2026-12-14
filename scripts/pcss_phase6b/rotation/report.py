"""Redact a completed and independently confirmed rotation. No remote operations."""
import argparse
import json
from pathlib import Path

from tools.exp18.common import require, sha256, write_json_exclusive
from .scope import check_permit, inventory_check, weight
from .indexing import expected


def report(batch, task, arm, pin):
    def read(name, token=None):
        path=batch/(name+".json")
        require(path.resolve(strict=True)==path.absolute() and (not token or sha256(path)==token),
                "Receipt identity")
        return json.loads(path.read_bytes())
    permit=read("PERMIT",pin)
    plan=read("REMOTE_INVENTORY",permit["plan_sha256"])
    verified=read("VERIFIED",permit["receipt_sha256"])
    publish=read("INDEX_UPDATE",permit["index_update_sha256"])
    close=read("RETENTION_COMMITTED")
    require(close==read("RETENTION_PREPARED") and close["permit_sha256"]==pin, "Unconfirmed transaction")
    removal=read("REMOVAL",close["proof_sha256"])
    audit=read("AUDITED",close["audit_sha256"])
    inventory_check(plan,task,arm)
    check_permit(permit,plan,task,arm)
    expected(removal,permit,plan,"ROTATED")
    expected(audit,permit,plan,"AUDITED")
    require(verified["sha256"]==permit["package_sha256"] and verified["status"]=="VERIFIED"
            and verified["remote_inventory_sha256"]==permit["plan_sha256"]
            and publish["verified_receipt_sha256"]==permit["receipt_sha256"]
            and publish["status"]=="PUBLISHED" and publish["indexed_source_files"]==verified["member_count"]==607
            and close["removed"]==len(audit["deleted"]) and close["retained"]==len(audit["protected"])
            and close["logical_bytes"]==audit["logical_bytes"],"Counts or archive bindings")
    disk={}
    for key,mount in (("system","/"),("data","/root/autodl-tmp")):
        x,y=[removal["disk_"+phase][mount]["available_bytes"] for phase in ("before","after")]
        disk[key]=dict(before=x,after=y,change=y-x)
    kept=[i for i in range(0,201,5) if weight(i) in audit["protected"]]
    return dict(status="CONFIRMED",task=task,seed=plan["seed"],arm=arm,package=verified["sha256"],
                package_bytes=verified["archive_bytes"],member_bytes=verified["uncompressed_bytes"],
                members=verified["member_count"],restored_cpu=verified["server_torch_cpu_epochs"],
                torch_crc=verified["checkpoint_pt_members"],npz_crc=verified["npz_crc_checked"],
                verified_receipt=permit["receipt_sha256"],protection=plan["protection"],retained_epochs=kept,
                removed_epochs=[i for i in range(0,201,5) if weight(i) in audit["deleted"]],
                retention=close,availability_bytes=disk)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=Path,required=True)
    p.add_argument("--task",required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--pin",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=report(a.batch,a.task,a.arm,a.pin)
    print(data["status"],data["retained_epochs"],data["availability_bytes"],write_json_exclusive(a.out,data)["sha256"])
