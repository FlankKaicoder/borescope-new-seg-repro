"""Synthetic Windows checks. No SSH, ML package, training corpus or external archive."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import os
import unittest

from scripts.pcss_phase6b.p00 import archive as arc
from tools.exp18.common import digest as semantic
from ..d02 import check_volume
from ..storage import pre
from . import collect as c, review as v


PIN = "a"*64
DECISION = "278e18215d7664bcba0cc8c9a44d4d91abbf46e9fd602a2cbdadc7b7990d3fd3"
KD = [c.PY,"-u","-B","-m","scripts.pcss_phase7.kd.run"]
DECIDE = ["--decision",c.P7+"/b03_diag_01/DONE.json","--decision-sha",DECISION]


def kd_row(n):
    return dict(update=n, lr=pre._lr(n), loss=.5, valid_points=10, backbone_grad=1., projection_grad=1.,
                batch_sha256=semantic(n))


def kd_l1():
    p = dict(task="B03P",seed=42,arm="pre",assignment=pre.TASKS["B03P"],budget=pre.scope.PIN,arch="nano",
             initial=pre.COCO_P3,teacher_size=560,diagnosis=DECISION,teacher_sha256=v.prefix.PIN_TEACHER,
             coco_sha256=v.prefix.PIN_NANO,implementation=dict(bundle=PIN,protocol=pre.scope.PIN),order=pre.ORDER,
             blocks=[0,16],steps=2000,batch=32,betas=[.9,.999],warmup=100,wd=.01,lr=[1e-6,1e-4,1e-6])
    inputs = dict(teacher_buffers=v.BUFFER,teacher_frozen=True,train_images=32,size=560,min_per_image=1,
                  images_sha256=PIN,mask_sha256=PIN,target_sha256=PIN)
    cfg = dict(scope="B03P_FUSED_P3",inputs=inputs,full_initial=PIN,initial=pre.COCO_P3,order=pre.ORDER,
               policy_sha256=semantic(p),teacher_size=560,precision="FP32",transfer="model.0..16")
    doc = dict(status="PASS_L1",task="B03P",VAL=0,TEST=0,enabled_gradients=True,initial=PIN,
               update=kd_row(1),policy_sha256=semantic(p))
    return {"POLICY.json":arc.encoded(p),"L1.json":arc.encoded(doc),"protocol.json":arc.encoded(cfg)}


class Checks(unittest.TestCase):
    def test_identity(self):
        for task in pre.TASKS:
            for stage in ("l1","smoke"):
                folder,names = c.roster(c.parse([task,stage,"job01",PIN]))
                for name in names:
                    c.local_archive.allowed(("b03p" if task=="B03P" else "d02-ap")+"/"+folder+"/"+name)
                self.assertEqual(sum(n.endswith(".pt") for n in names),
                                 0 if stage=="l1" else 2 if task=="B03P" else 4)
        for arg in (["B03P","probe","probe01",PIN],["D02NP","l1","a1",PIN,"--l1","2"],
                    ["D02","probe","../bad",PIN],["D02AP","smoke","a1",PIN,"--source","bad"]):
            with self.assertRaises(ValueError):
                c.parse(arg)
        a = c.parse(["D02","probe","job01",PIN])
        cmd = KD[:-1]+["scripts.pcss_phase7.d02.probe","--out",c.P7+"/d02_probe_03","--a",PIN,"--n","b"*64]
        c.command(a,cmd)
        self.assertEqual(a.tasks,{"D02AP":PIN,"D02NP":"b"*64})
        for wrong in (cmd+["--a",PIN],cmd[:-4],cmd[:6]+[c.P7+"/../d02_probe_03"]+cmd[7:],KD+["smoke"]):
            with self.assertRaises(ValueError):
                c.command(a,wrong)

    def test_kd_closed_job_and_two_index_replay(self):
        files = kd_l1()
        pin = arc.digest(files["L1.json"])
        first = arc.encoded(dict(command=KD+["l1"]+DECIDE,job="kd01",budget=c.account.PIN,source=PIN,
                                 seed="42",used_ns=0,limit_s=420,utc_ns=1000))
        end = dict(job="kd01",status="PASS",exit=0,begin=arc.digest(first),elapsed_ns=100,total_ns=100,utc_ns=1100)
        stats = dict(root_bytes_free=1,data_bytes_free=1,anon_bytes=1)
        logs = [first,arc.encoded(end),("PASS_L1 "+pin+"\n").encode(),(json.dumps(stats)+"\n").encode()]
        def emit(target, values):
            target.mkdir(parents=True,exist_ok=True)
            for name, raw in values.items():
                arc.save_once(target/name,raw)
            return {k:arc.digest(val) for k,val in values.items()}
        def bundle(names, home):
            emit(home/"log_kd01",dict(zip(c.account.LOGS,logs,strict=True)))
            arc.save_once(home/"SHA256SUMS",b"synthetic")
        def receive(folder, home, names, name, expected):
            self.assertEqual((folder,sorted(names),name,expected),("B03P/l1_01",sorted(files),"L1.json",pin))
            result = emit(home,files)
            arc.save_once(home/"SHA256SUMS",b"synthetic")
            return result
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(TemporaryDirectory())).resolve()
            private = tmp/c.local_archive.RUN
            private.mkdir(parents=True)
            (tmp/"files.csv").write_text("server_path,archive,member,kind,"+",".join(arc.COLUMNS)+
                                        ",link_target,server_status\n")
            (tmp/"index.csv").write_text("experiment,package,kind,files,original_bytes,archive_bytes,sha256,"
                                        "verified,removed_files,resident_files,original_roots,status\n")
            stack.enter_context(patch.dict(os.environ,P7_ARCH=str(private)))
            stack.enter_context(patch.object(c,"OUT",tmp/"summary"))
            stack.enter_context(patch.object(c.follow,"query",return_value=end))
            stack.enter_context(patch.object(c.account,"bundle",bundle))
            stack.enter_context(patch.object(c,"receive",receive))
            stack.enter_context(patch.object(c.remote,"run",side_effect=AssertionError("Network not allowed")))
            argv = ["B03P","l1","kd01",pin]
            c.main(argv)
            indexes = [(tmp/key).read_bytes() for key in ("files.csv","index.csv")]
            c.main(argv)
            self.assertEqual(indexes,[(tmp/key).read_bytes() for key in ("files.csv","index.csv")])
            result = json.loads((tmp/"summary/b03p/l1_01.json").read_bytes())
            self.assertEqual(result["formal_updates"],0)
            self.assertEqual(result["archive"]["members"],9)
            with self.assertRaises(ValueError):
                c.main(argv[:-1]+[PIN])
            with self.assertRaises(ValueError):
                c.publish(tmp/"summary/b03p/l1_01.json",dict(collision=1),{})
            for bad in (b"/root/run",b"D:/run",b"PRIVATE_ROI.csv",b"nan\n"):
                with self.assertRaises(ValueError):
                    c.public(bad)

    def test_kd_full_resume_and_gate_rejection(self):
        files = {"l1_01/"+k:v for k,v in kd_l1().items()}
        def put(name, raw):
            files[name] = raw if isinstance(raw,bytes) else arc.encoded(raw)
            return arc.digest(files[name])
        l1 = arc.digest(files["l1_01/L1.json"])
        p = dict(json.loads(files["l1_01/POLICY.json"]),l1_sha256=l1)
        cfg = json.loads(files["l1_01/protocol.json"])
        cfg["inputs"].update(train_images=668,images_sha256=v.IMAGES,target_sha256=v.TARGET)
        cfg["policy_sha256"] = semantic(p)
        gate = None
        boundary = None
        for owner,start,end in (("smoke01",0,3),("formal",0,1200),("resume01",1200,2000)):
            smoke = owner=="smoke01"
            name = owner+"/"
            put(name+"POLICY.json",p)
            put(name+"protocol.json",cfg)
            trace = put(name+"trace.jsonl",b"".join((json.dumps(kd_row(i))+"\n").encode()
                                                    for i in range(start+1,end+1)))
            previous = boundary if start else None
            for step in ([2] if smoke else range(0 if not start else start+100,end+1,100)):
                key = name+f"state_{step:04d}"
                h = put(key+".pt",b"state")
                meta = put(key+".json",dict(update=step,bytes=5,file_sha256=h,content_sha256=semantic(step),
                                           identity_sha256=semantic(cfg)))
            if end == 1200:
                boundary = h
                continue
            export = put(name+("smoke_prefix_only.pt" if smoke else "prefix_final.pt"),b"prefix")
            transfer = dict(transfer_sha256=export,restored_p3_exact=True,smoke_excluded=smoke,transferred_keys=348,
                            retained_other_tensors=True,source_prefix_sha256=pre.COCO_P3,teacher_size=560,prefix_sha256=PIN)
            if smoke:
                recovery = put(name+"resume_check.json",dict(same_update=True,step=3,perturbed_rng=True,
                                                           state_sha256=semantic(3),checkpoint_sha256=h))
            doc = dict(task="B03P",protocol=cfg,policy_sha256=semantic(p),resume_exact=True,final_update=end,
                       TEST=0,VAL=0,status="SMOKE_PASS" if smoke else "FORMAL_COMPLETE",transfer=transfer,gate=gate,
                       resume_sha256=recovery if smoke else None,state_sha256=semantic(end),trace_sha256=trace,
                       start_update=start,resumed_sha256=previous,lease=PIN,checkpoint_receipt_sha256=meta,
                       replayed_updates=int(smoke),seconds=17,update_loop_seconds=12)
            pin = put(name+"DONE.json",doc)
            if smoke:
                gate = pin
            else:
                put("TRANSFER.json",dict(source=owner,receipt_sha256=pin,prefix_sha256=export))
        claim = dict(gate=gate)
        execution = dict(last="resume01",owners=["formal"]*13+["resume01"]*8)
        self.assertEqual(len([k for k in files if k.endswith(".pt")]),24)
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            rows = []
            for key,raw in files.items():
                path = root/key
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                rows.append(dict(relative=key,bytes=len(raw),sha256=arc.digest(raw)))
            reader = v.Restored("B03P",root,rows)
            a = c.parse(["B03P","formal","kd01",pin])
            c.command(a,KD+["resume"]+DECIDE+["--gate",gate,"--l1-sha",l1,"--resume",
                                              c.P7+"/B03P/formal/state_1200.pt","--resume-sha",boundary])
            a.export = export
            a.lease = dict(begin=PIN,bundle=PIN)
            v.check_receipt(a,doc,p)
            report,windows = v.kd_formal(a,reader,execution,claim,p,doc)
            self.assertEqual((report["frames"],len(windows)),(64000,20))
            a.command["--resume-sha"] = PIN
            with self.assertRaises(ValueError):
                v.kd_formal(a,reader,execution,claim,p,doc)
            smoke_rows = [dict(r,relative=r["relative"][8:]) for r in rows if r["relative"].startswith("smoke01/")]
            smoke = v.Restored("B03P",root/"smoke01",smoke_rows)
            a.stage = "smoke"
            prev = dict(initial=PIN,policy=semantic(reader.doc("l1_01/POLICY.json")),first=semantic(kd_row(1)))
            result = v.kd_gate(a,smoke,p,smoke.doc("DONE.json"),prev)
            self.assertEqual(result["replayed"],1)
            with self.assertRaises(ValueError):
                v.kd_gate(a,smoke,p,smoke.doc("DONE.json"),dict(prev,first=PIN))

    def test_kd_recovery_clock(self):
        def trace(lo,hi):
            return b"".join((json.dumps(kd_row(i))+"\n").encode() for i in range(lo,hi+1))
        files = {"formal/trace.jsonl":trace(1,1234)+b'{"incomplete":',"resume01/trace.jsonl":trace(1201,2000)}
        r = pre._Reader.__new__(pre._Reader)
        r.read = files.__getitem__
        exe = dict(last="resume01",owners=["formal"]*13+["resume01"]*8)
        windows = v.kd_history(r,exe)
        self.assertEqual(len(windows),20)
        self.assertEqual(sum(w["valid_points"] for w in windows),20000)
        files["resume01/trace.jsonl"] = trace(1202,2000)
        with self.assertRaises(ValueError):
            v.kd_history(r,exe)

    def test_d02_horizontal_and_resumed(self):
        for task, resumed in (("D02AP",False),("D02NP",True)):
            files = check_volume.inventory(task,resumed)
            with check_volume.in_memory(task,files):
                plan = pre.freeze(task,"smoke01",1)
            self.assertEqual(sum(k.endswith(".pt") for k in pre.expected(plan,task,"pre")),26)
            r = pre._Reader.__new__(pre._Reader)
            r.task = task
            r.rows = {m["relative"]:m for m in plan["members"]}
            r.read = files.__getitem__
            for folder,smoke in (("smoke01/",True),("formal/",False)):
                owners = ["s01"]*3 if smoke else plan["execution"]["owners"]
                doc = r.doc(folder+"DONE.json")
                rows = r.trace(folder+"steps.jsonl")
                r.root = Path(folder)
                step = v.d02_chain(r,folder,rows,doc,owners,smoke)
                self.assertEqual(step["step"],3 if smoke else 2000)
                with self.assertRaises(ValueError):
                    v.d02_chain(r,folder,rows,dict(doc,latest=PIN),owners,smoke)

    def test_d02_probe_requires_matched_inputs(self):
        a = c.parse(["D02","probe","readout01",PIN])
        c.command(a,KD[:-1]+["scripts.pcss_phase7.d02.probe","--out",c.P7+"/d02_probe_01","--a",PIN,"--n","b"*64])
        a.private = Path("private")
        a.lease = dict(begin=PIN)
        relative = Path(v.__file__).resolve().parents[1]
        doc = dict(completed=a.tasks,seed=42,lease=PIN,source=c.sha256(relative/"d02/probe.py"),
                   readout=c.sha256(relative/"a01/probe.py"),peak_allocated=100,peak_reserved=120,
                   teacher=dict(valid_patch_count=731991,teacher_buffers=v.BUFFER,images_sha256=v.IMAGES,
                                target_sha256=v.TARGET))
        def check(private,task,num,pin):
            reader = NS(root=private/task/("input"+num),pin=lambda name:pin)
            return {},reader,"formal",dict(verified=True)
        def received(path):
            if path.name=="DONE.json":
                return arc.encoded(doc)
            task = path.parents[1].name.upper()
            return arc.encoded(dict(status="PASS_UPSTREAM_ARCHIVE",source=a.tasks[task],task=task,
                                    formal_updates=2000,archive=dict(verified=True),prefix=a.tasks[task]))
        def readouts(home,pin,router,population):
            for task in a.tasks:
                self.assertEqual(router/task/"formal",a.private/task/"input01/formal")
            states = [dict(state=PIN,held_cosine=.3,held_group_cosine=.3,all_cosine=.3)]
            return dict(analyses=32,pairs=3,updates=4000),dict(paired=[{}]*144,states=states)
        with patch.multiple(c,evidence=check,load_bytes=received,receive=lambda *args:{},population=lambda x:None,
                            seal=lambda *args:{}),patch.object(c.audit,"readouts",readouts):
            path,result,tables = c.probe(a)
            self.assertEqual(path,c.OUT/"d02/probe01/AUDIT.json")
            self.assertEqual((result["formal_updates"],result["upstream_updates"]),(0,4000))
            doc["completed"] = {"D02AP":PIN}
            with self.assertRaises(ValueError):
                c.probe(a)

    def test_d02_data_only(self):
        a = c.parse(["D02AP","smoke","job01",PIN])
        with TemporaryDirectory() as path:
            root = Path(path).resolve()
            (root/"s01").mkdir()
            (root/"checkpoints").mkdir()
            names = [f"s01/U{n:04d}.pt" for n in (0,2,3)]
            for name in names:
                (root/"checkpoints"/(Path(name).stem+".json")).write_bytes(arc.encoded(dict(
                    file=name,sha256=arc.digest(b"synthetic"),bytes=9)))
            def reply(cmd):
                self.assertIn(c.volume.DATA+"/D02AP/smoke01/s01/",cmd)
                return b"synthetic" if "cat " in cmd else b""
            with patch.object(c.remote,"run",reply):
                refs = c.data_states(a,root,names)
                self.assertEqual(refs,c.data_states(a,root,names))
                with self.assertRaises(ValueError):
                    c.data_states(a,root,names[:-1])
                (root/names[-1]).write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    c.data_states(a,root,names)


if __name__ == "__main__":
    unittest.main()
