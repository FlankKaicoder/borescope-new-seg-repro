"""Synthetic, in-memory B04 closure checks. No SSH, training, archive reads or writes."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

from scripts.pcss_phase6b.p00.archive import digest, encoded
from ..architectures import dual, lineage, estimate
from . import close, member, rotate_closed, scope


def extension():
    return dict(deepcopy(lineage.BASE_FIELDS),bundle="a"*64,code_commit="b"*40,gate_sha256="c"*64,
                reference_sha256="c"*64,implementation_sha256="d"*64)


def update(step, applied=False):
    row=dict(step=step,epoch=(step-1)//21+1,batch_index=(step-1)%21,images=28 if step%21==0 else 32,
             adamw_calls=1,ema_updates=step,amp_skips=0,decoder_updates=0,active_rois=0,normal_images=0,
             selected_class_exposures=[0]*6,class_exposures=[0]*6,native_batch_sha256="0"*64,trace_sha256="1"*64)
    if applied:
        row["semantic_repair"]=dict(step=step,applied=True,bad=3,fp32_min=-70000.,fp32_max=42.,
            outside_fp16_range=2,bn_updates=1,cast_gradients_equal=True,
            gradients=["activated","beta","conv","gamma","input","lifted","output","weight"])
    elif step>=3072:
        row["semantic_repair"]=dict(step=step,applied=False,bad=0,fp32_min=None,fp32_max=None)
    return row


def lines(rows):
    return b"".join(json.dumps(r,sort_keys=True).encode()+b"\n" for r in rows)


def inventory(ext):
    p=dict(initial=0,best=dict(MASTER=85,EMA=160),last=dict(MASTER=200,EMA=200),recovery=[195,200],
           semantic_boundaries=[145,150])
    base=scope.address("B04","j0")
    records=[]
    for i,name in enumerate(scope.names("B04"),1):
        path=dual._physical(base,name)
        sha=ext["journal"].get(name,ext["checkpoint"] if name==scope.weight(145) else "f"*64)
        records.append(dict(relative=name,server_path=path,member=path[1:],mode="0o600",bytes=1,nlink=1,
                            sha256=sha,inode=i,device=2 if name.startswith("checkpoints/") else 1))
    return dict(schema=scope.SCHEMA,task="B04",arm="j0",seed=42,type="complete",base=base,e2e=False,
                protection=p,torch_cpu_epochs=scope.samples(p),members=records,budget=scope.PIN,
                claim_sha256=scope.SMALL_CLAIM,semantic_recovery=ext)


class Recovery(unittest.TestCase):
    def test_repair(self):
        self.assertFalse(scope.check_repair(update(3071)))
        self.assertTrue(scope.check_repair(update(3072,True)))
        self.assertFalse(scope.check_repair(update(3073)))
        self.assertTrue(scope.check_repair(update(4200,True)))
        for row in (update(3071,True),update(3072),{"step":4000},update(4201)):
            with self.assertRaises(ValueError):
                scope.check_repair(row)
        for key,value in (("step",3073),("bad",1),("applied",1),("bn_updates",True),("gradients",[]),
                          ("fp32_max",float("inf")),("outside_fp16_range",0),("cast_gradients_equal",False)):
            row=update(3072,True)
            row["semantic_repair"][key]=value
            with self.assertRaises(ValueError):
                scope.check_repair(row)

    def test_clock(self):
        ext=extension()
        done=dict(semantic_recovery=ext,frozen_class_exposures=[0]*6,actual_class_exposures=[0]*6,
                  normal_slots=0,active=0)
        policy=dict(task="B04",config=dict(frozen_class_exposures=[0]*6,frozen_active_aux_steps=0,
                    frozen_normal_slots=0),native_sha256=scope.semantic([("0"*64,"1"*64)]*4200))
        rows=[update(i,i in (3072,3081)) for i in range(1,4201)]
        epochs=[dict(epoch=e,step=21*e) for e in range(1,201)]
        ext["journal"].update({"steps.jsonl":digest(lines(rows[:3071])),
                               "epochs.jsonl":digest(lines(epochs[:146]))})
        with patch.object(lineage,"BASE_FIELDS",dict(lineage.BASE_FIELDS,journal=ext["journal"])):
            scope.verify_clock(lines(rows),False,policy,done)
            self.assertEqual(len(scope.verify_clock(lines(epochs),True,policy,done)),40)
            for subset,flag,index in ((rows,False,3070),(epochs,True,145)):
                changed=list(subset)
                changed[index]=dict(changed[index],extra=1)
                with self.assertRaises(ValueError):
                    scope.verify_clock(lines(changed),flag,policy,done)
            with self.assertRaises(ValueError):
                scope.verify_clock(lines(rows),False,dict(policy,task="B05"),done)
            del done["semantic_recovery"]
            with self.assertRaises(ValueError):
                scope.verify_clock(lines(rows),False,policy,done)
            with self.assertRaises(ValueError):
                scope.verify_clock(lines(rows),False,dict(policy,task="B05"),done)
            for r in rows:
                r.pop("semantic_repair",None)
            scope.verify_clock(lines(rows),False,dict(policy,task="B05"),done)

    def test_val_and_inventory(self):
        ext=extension()
        parent=dict(execution_id="B04",stage="formal",code_commit=ext["parent_commit"])
        child=dict(parent,semantic_recovery=ext)
        for e,expected,other in ((145,parent,child),(150,child,parent),(200,child,parent)):
            self.assertEqual(scope.epoch_binding(parent,ext,e),expected)
            scope.check_val_binding(parent,ext,e,dict(expected,epoch=e))
            with self.assertRaises(ValueError):
                scope.check_val_binding(parent,ext,e,other)
        with self.assertRaises(ValueError):
            scope.recovery("B04",dict(semantic_recovery=dict(ext,reference_sha256="e"*64)))
        with self.assertRaises(ValueError):
            scope.check_val_binding(parent,ext,150,dict(child,semantic_recovery=dict(ext,version=True)))
        with dual.for_task("B04"),dual.storage():
            plan=inventory(ext)
            self.assertEqual(len(member.expected(plan,"B04","j0")),607)
            self.assertEqual(plan["torch_cpu_epochs"],[0,5,85,145,*range(150,201,5)])
            remove=scope.choices(plan,[])
            for e in (0,85,145,150,160,195,200):
                self.assertNotIn(scope.weight(e),remove)
                for role in scope.ROLES:
                    self.assertNotIn(f"predictions/{e:03d}_{role}.npz",remove)
            for key in ("claim_sha256","semantic_recovery","torch_cpu_epochs","protection","members"):
                wrong=deepcopy(plan)
                if key=="protection":
                    wrong[key]["semantic_boundaries"]=[145]
                elif key=="members":
                    next(m for m in wrong[key] if m["relative"]==scope.weight(145))["sha256"]="f"*64
                elif key=="semantic_recovery":
                    del wrong[key]
                else:
                    wrong[key]="1"*64
                with self.assertRaises(ValueError):
                    member.expected(wrong,"B04","j0")

    def test_sessions(self):
        ext=extension()
        dest,inp=Path("B04/sessions01"),Path("B04/input01")
        root=dest/"B04/formal/j0"
        mock={}
        def write(path,**kw):
            mock[path]=encoded(kw)
            return digest(mock[path])
        claim=write(dest/"B04/CLAIM.json",policy_sha256=scope.SMALL_POLICY,gate="5"*64)
        write(inp/"checkpoints/E115.receipt.json",sha256="7"*64)
        for s,stage,pin,count in (("s01","formal",None,41),("s02","resume","7"*64,17),
                                  ("s03","resume",ext["checkpoint"],11)):
            run=root/"run"/s
            write(run/"ATTEMPT.json",task="B04",arm="j0",stage=stage,resume=pin,gate="5"*64)
            write(run/"MOUNTS.json",stage=stage,checkpoint_count=count,system_dev=1,data_dev=2)
        hold="run/s02/HOLD.json"
        ext["journal"][hold]=write(root/hold,failed=True)
        ext["journal"]["START.json"]=write(inp/"START.json",task="B04")
        ext["journal"]["POLICY.json"]=write(inp/"POLICY.json",manifest="6"*64)
        write(root/scope.EXTENSION,**ext)
        write(inp/"DONE.json",semantic_recovery=ext,policy_sha256=scope.SMALL_POLICY)
        pool=write(run/"in/POOL.json",arm="j0",workers=2,seed=42,recipe="A0",manifest="6"*64,last_epoch=200,
                   cancelled=False,history=[dict(epoch=e,received=21,consumed=21) for e in range(146,201)])
        write(run/"FINISHED.json",pool=pool)
        def remote(cmd):
            if "ls -1" in cmd:
                return b"s01\ns02\ns03\n"
            if "MOUNTS.json" in cmd:
                return b"OK"
            return b"HOLD" if "s02/HOLD.json" in cmd else b""
        def bundle(files,base):
            self.assertEqual(len(files),11)
            self.assertEqual(set(base/n for n in files),{k for k in mock if k.is_relative_to(dest)})
            mock[base/"SHA256SUMS"]="".join(digest(mock[base/n])+"  "+n+"\n" for n in files).encode()
        with (patch.object(lineage,"BASE_FIELDS",dict(lineage.BASE_FIELDS,journal=ext["journal"])),
              patch.object(scope,"SMALL_CLAIM",claim),patch.object(scope,"load_bytes",mock.__getitem__),
              patch.object(close,"load_bytes",mock.__getitem__),patch.object(close,"remote",remote),
              patch.object(close,"bundle",bundle)):
            self.assertEqual(close.sessions("B04","01",dest.parent,inp),digest(mock[dest/"SHA256SUMS"]))
            for path in (root/scope.EXTENSION,root/hold,run/"MOUNTS.json",dest/"SHA256SUMS"):
                mock[path]+=b"x"
                with self.assertRaises(ValueError):
                    close.recovery_session(dest,inp,ext)
                mock[path]=mock[path][:-1]

    def test_server_readback(self):
        stub="scripts.pcss_storage_r3.remote_exact_unlink"
        with patch.dict("sys.modules",{stub:ModuleType(stub)}):
            server=importlib.import_module("scripts.pcss_phase7.storage.server")
        owned,journal=Path("owner/B04/formal/j0"),Path("rotation")
        ext=extension()
        hold="run/s02/HOLD.json"
        ext["journal"][hold]=digest(b"hold")
        plan=inventory(ext)
        plan["claim_sha256"]=digest(b"claim")
        refs={r["relative"]:r for r in plan["members"]}
        def ref(e):
            return dict(file=scope.weight(e),sha256=refs[scope.weight(e)]["sha256"])
        best={r:dict(epoch=e,checkpoint=ref(e)) for r,e in plan["protection"]["best"].items()}
        done=dict(status="TRAIN_COMPLETE",stage="formal",arm="j0",seed=42,effective_updates=4200,val_passes=160,
                  TEST=0,amp_skips=0,endpoint=dict(checkpoint=ref(200),best=best),semantic_recovery=ext)
        refs["DONE.json"]["sha256"]=digest(encoded(done))
        permit=dict(schema=scope.SCHEMA,base=plan["base"],dependencies_closed=True,plan_sha256=digest(encoded(plan)),
                    receipt_sha256="1"*64,package_sha256="2"*64,index_update_sha256="3"*64,
                    keep=[],candidates=scope.choices(plan,[]))
        pin=digest(encoded(permit))
        parent=dict(execution_id="B04",arm_id="j0",code_commit=ext["parent_commit"])
        mock={owned.parents[1]/"CLAIM.json":b"claim",owned/"DONE.json":encoded(done),owned/hold:b"hold",
              owned/scope.EXTENSION:encoded(ext),owned/"START.json":encoded(dict(bindings=parent)),
              journal/"PERMIT.json":encoded(permit),journal/"DISK_BEFORE.json":encoded({})}
        for i,name in enumerate(permit["candidates"]):
            mock[journal/f"{i:02d}.intent.json"]=encoded(refs[name])
            mock[journal/f"{i:02d}.removed.json"]=encoded(dict(permit_sha256=pin,removed=refs[name]))
        expected=sorted(scope.retained(plan["protection"]))
        for e in expected:
            mock[owned/f"checkpoints/E{e:03d}.receipt.json"]=encoded(dict(epoch=e))
        seen=[]
        def sample(root,binding,receipt):
            e=receipt["epoch"]
            self.assertEqual(root,owned)
            self.assertEqual(binding,parent if e<150 else dict(parent,semantic_recovery=ext))
            seen.append(e)
        with (patch.object(lineage,"BASE_FIELDS",dict(lineage.BASE_FIELDS,journal=ext["journal"])),
              dual.for_task("B04"),dual.storage(),patch.object(scope,"SMALL_CLAIM",plan["claim_sha256"]),
              patch.object(scope,"layout"),patch.object(scope,"entry",lambda _,name,base:(refs[name],None)),
              patch.object(scope,"load_bytes",mock.__getitem__),patch.object(server,"load_bytes",mock.__getitem__),
              patch.object(server,"exists",mock.__contains__),patch.object(server.old,"journal",return_value=journal)):
            event=server.logical_action("B04","j0",plan,permit,pin,owned,apply=False,remove=self.fail,
                                        ack=self.fail,disk=dict,sample=sample)
            self.assertEqual(event["status"],"AUDITED")
            self.assertEqual(seen,expected)
            for name in (scope.EXTENSION,hold):
                mock[owned/name]+=b"x"
                with self.assertRaises(ValueError):
                    server.assert_frozen(owned,plan,event["deleted"])
                mock[owned/name]=mock[owned/name][:-1]
            mock[owned/"DONE.json"]=encoded(dict(done,semantic_recovery=dict(ext,bundle="9"*64)))
            refs["DONE.json"]["sha256"]=digest(mock[owned/"DONE.json"])
            with self.assertRaises(ValueError):
                server.assert_frozen(owned,plan,event["deleted"])

    def test_sources(self):
        ext=extension()
        plan=inventory(ext)
        jobs=[dict(job=name,seed="42",bundle=ext["parent_bundle"] if i<2 else ext["bundle"],
                   status="HOLD" if i<2 else "PASS",exit=(-15,1,0)[i],begin="0"*64,receipt="2"*64,
                   elapsed_ns=100,total_ns=100*(i+1)) for i,name in enumerate(estimate.SMALL_JOBS)]
        for row,(begin,receipt) in zip(jobs,estimate.PARENT_ATTEMPTS):
            row.update(begin=begin,receipt=receipt)
        result=dict(source=ext["parent_bundle"],source_commit=ext["parent_commit"],semantic_recovery=ext,
                    policy=scope.SMALL_POLICY,supervision_s=300/1e9,
                    semantic_repair=dict(jobs=estimate.small_history(jobs,ext)))
        self.assertTrue(rotate_closed.sources_match("B04",plan,result,jobs))
        jobs[-1]["bundle"]=ext["parent_bundle"]
        with self.assertRaises(ValueError):
            rotate_closed.sources_match("B04",plan,result,jobs)
        self.assertTrue(rotate_closed.sources_match("B05",{},dict(source=jobs[0]["bundle"]),jobs[:1]))


if __name__=="__main__":
    unittest.main()
