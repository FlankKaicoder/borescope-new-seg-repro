"""Synthetic 200 epoch arms only. No SSH, model import, real index, log or checkpoint."""
import copy
import io
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from scripts.pcss_phase6b.p00.archive import RUN, digest, encoded, load_bytes, paths, sums
from scripts.pcss_phase6b.p00.check_archive import HEADERS
from tools.exp18.common import digest as semantic
from . import indexing as ix, scope as s, server as srv, transfer as t

TASK, ARM = "T01", "j0"


def write(path, obj):
    raw = obj if isinstance(obj, bytes) else encoded(obj)
    with path.open("xb") as f:
        f.write(raw)
    return dict(file=path.name, bytes=len(raw), sha256=digest(raw))


def tinyzip(data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for key, raw in data.items():
            z.writestr(key, raw)
    return buffer.getvalue()


def fixture(path):
    for name in ("checkpoints","val","predictions","run"):
        (path/name).mkdir(parents=True)
    write(path/"run"/"restored", b"unmodified")
    fields = ("bindings", "owner", "step", "epoch", "state", "ema", "optimizer", "optimizer_names",
              "scheduler", "criterion", "role_state_sha256", "policy", "scaler", "backend", "rng",
              "training_modes", "ema_modes", "class_names", "model_config", "0", "1")
    pt = tinyzip({"archive/data.pkl":pickle.dumps(dict.fromkeys(fields, "PCSS_PHASE5_FULL_CHECKPOINT_V1"),
                                               protocol=2), "archive/version":b"3\n", "archive/byteorder":b"little",
                  "archive/data/0":b"fake0", "archive/data/1":b"fake1"})
    cap = dict(seed=42, stage="formal", arm=ARM)
    cfg = dict(seed=42, frozen_class_exposures=[0]*6, frozen_normal_slots=0, frozen_active_aux_steps=0)
    policy = dict(config=cfg, task=TASK, arm=ARM, implementation={}, manifest=semantic("manifest"),
                  plan_sha=None,code_commit="a"*40, native_sha256=semantic([("x","y")]*4200))
    write(path/"POLICY.json", policy)
    write(path.parents[1]/"CLAIM.json", dict(seed=42,task=TASK,arm=ARM,formal_ordinal=1,policy_sha256=semantic(policy)))
    binding = dict(seed=42, stage="formal", arm_id=ARM, config_sha256=semantic(cfg),
                   prediction_view="one_to_many", approval_sha256=semantic(policy),execution_id=TASK,
                   source_sha256=semantic({}),replay_summary_sha256=policy["manifest"],
                   plan_sha256=None,code_commit="a"*40)
    epochs, best = [], {}
    for e in range(201):
        row = dict(epoch=e, step=e*21)
        if e%5 == 0:
            ref = write(path/s.weight(e), pt)
            ref.update(row, file=s.weight(e), role_state_sha256={r:semantic(r) for r in s.ROLES},
                       criterion_state_sha256=semantic(e), policy_sha256=semantic("p"), payload_state_sha256=semantic(e))
            write(path/"checkpoints"/f"E{e:03d}.receipt.json", ref)
            if e == 0:
                start = write(path/"START.json", dict(cap, e0_checkpoint=ref, bindings=binding,
                                    config_sha256=binding["config_sha256"],code_commit=policy["code_commit"]))
                continue
            jobs,roles = {},{}
            for job in s.JOBS:
                role, mode = job.split("_")
                bb = dict(binding, epoch=e, step=e*21, split="VAL", role=role, mode=mode, checkpoint_sha256=ref["sha256"],
                          evaluation_state_sha256=ref["role_state_sha256"][role])
                filename = f"{e:03d}_{job}.json"
                write(path/"val"/("begin_"+filename), bb)
                fitness = float(e in ((70,75) if role=="MASTER" else (180,)))
                value = dict(box_map=fitness, mask_map=0.)
                val = write(path/"val"/("validation_"+filename),
                            dict(binding=bb, evaluation=value, evaluation_sha256=semantic(value)))
                val["file"] = "val/"+val["file"]
                jobs[job] = val
                if mode != "STANDARD":
                    continue
                if fitness:
                    best[role] = dict(epoch=e, fitness=fitness, checkpoint=ref, val_receipt=val)
                prefix = f"{e:03d}_{role}"
                images = [dict(image_id=str(i), gt=1+int(i<142)) for i in range(154)]
                npz = write(path/"predictions"/(prefix+".npz"), tinyzip({"receipt.npy":b"fake"}))
                pred = dict(schema="PCSS_PHASE6_DENSE_STANDARD_V1", status="PASS", TEST=0, split="VAL",
                            role=role, mode=mode, arm=ARM, epoch=e, prediction_view="one_to_many",
                            checkpoint_sha256=ref["sha256"], binding_sha256=semantic(bb),
                            evaluation_sha256=semantic(value), image_index_sha256=semantic(images),
                            role_state_sha256=semantic(role), formal_standard_val_receipt_sha256=val["sha256"])
                side = write(path/"predictions"/(prefix+".json"),dict(receipt=pred,archive=npz,images=images))
                roles[role] = dict(receipt=side,npz=npz)
            write(path/"val"/f"epoch_{e:03d}.json", dict(split="VAL", epoch=e, checkpoint_sha256=ref["sha256"], jobs=jobs))
            row.update(checkpoint=ref, val=jobs, predictions=dict(status="PASS",epoch=e,roles=roles,
                       checkpoint_sha256=ref["sha256"],bytes=sum(r["npz"]["bytes"]+r["receipt"]["bytes"]
                                                             for r in roles.values())))
        epochs.append(row)
    steps = [dict(step=i, epoch=(i-1)//21+1, batch_index=(i-1)%21, adamw_calls=1, ema_updates=i, amp_skips=0,
                  images=28 if i%21==0 else 32, normal_images=0, active_rois=0, decoder_updates=0, class_exposures=[0]*6,
                  selected_class_exposures=[0]*6,native_batch_sha256="x",trace_sha256="y")
             for i in range(1,4201)]
    def ledger(key, rows):
        return write(path/(key+".jsonl"), b"".join(json.dumps(r).encode()+b"\n" for r in rows))["sha256"]
    write(path/"DONE.json",dict(cap, status="TRAIN_COMPLETE", effective_updates=4200, val_passes=160, TEST=0,
                                start_sha256=start["sha256"],policy_sha256=semantic(policy), normal_slots=0,
                                frozen_class_exposures=[0]*6, actual_class_exposures=[0]*6,active=0,
                                prediction_bytes=sum(r["predictions"]["bytes"] for r in epochs if r["epoch"]%5==0),
                                amp_skips=0, endpoint=dict(best=best, checkpoint=ref, val=jobs),
                                steps_sha256=ledger("steps",steps), epochs_sha256=ledger("epochs",epochs)))


def fake_probe(*args):
    pass


def fake_remove(owned,row,confirm):
    confirm()
    path = owned/row["relative"]
    if not (owned.name == "j0" and owned.parent.name == "formal" and owned.parents[1].name == "T01"
            and (owned.parents[2]/"isolated.txt").read_bytes() == b"synthetic" and
            row["relative"] in {s.weight(e) for e in range(5,195,5)}):
        raise ValueError("Fixture guard")
    path.unlink()


class Synthetic(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(os.environ["P00_FIXTURE_PARENT"]).resolve(strict=True))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/TASK/"formal"/ARM
        (self.root/RUN).mkdir(parents=True)
        write(self.root/"isolated.txt", b"synthetic")
        for name, header in HEADERS.items():
            write(self.root/name, header.encode("utf-8-sig"))
        _, self.dest = paths(self.root, "arm01", create=True)
        fixture(self.path)

    def freeze(self):
        return s.freeze(self.path, TASK, ARM, fake_probe)

    def stage(self):
        plan = self.freeze()
        self.assertEqual(plan["torch_cpu_epochs"], [0,5,75,180,195,200])
        self.assertEqual(len(plan["members"]), 607)
        write(self.dest/t.PLAN, plan)
        write(self.dest/t.SUMS, sums(plan))
        stream = io.BytesIO()
        t.send(stream, self.path, plan["members"],0)
        with self.assertRaises(EOFError):
            t.receive(io.BytesIO(stream.getvalue()[:20000]), self.dest, plan["members"], 0)
        i = t.progress(self.dest)
        self.assertGreater(i,0)
        self.assertLess(i,607)
        stream = io.BytesIO()
        t.send(stream, self.path, plan["members"],i)
        stream.seek(0)
        tail = t.receive(stream,self.dest,plan["members"],i)
        t.finish(self.dest, plan["members"],tail)
        receipt = t.verify_archive(self.dest,plan,TASK,ARM)
        self.assertEqual(len(receipt["storage_counts"]),41)
        return write(self.dest/t.RECEIPT,receipt)["sha256"]

    def permit(self):
        pin = self.stage()
        with ix.exclusive(self.root,self.dest):
            with self.assertRaises(ValueError):
                ix.authorize(self.root,self.dest,TASK,ARM,pin,[],False)
            auth = ix.authorize(self.root,self.dest,TASK,ARM,pin,[100],True)
            self.assertEqual(auth["count"],35)
            token = auth["permit_sha256"]
            plan, permit, receipt = ix.approved(self.root,self.dest,TASK,ARM,token,True)
        return plan, permit, token, receipt

    def action(self,plan,permit,token,apply=True,ack=lambda msg:None):
        return srv.logical_action(TASK,ARM,plan,permit,token,self.path,apply=apply,remove=fake_remove,ack=ack,
                                  disk=lambda:{"simulated":True},sample=fake_probe)

    def test_complete_resume(self):
        plan,permit,token,receipt = self.permit()
        def interrupted(msg):
            if msg["index"] == 3:
                raise EOFError
        with self.assertRaises(EOFError):
            self.action(plan,permit,token,ack=interrupted)
        with self.assertRaises(ValueError):
            self.action(plan,permit,token,apply=False)
        proof = self.action(plan,permit,token)
        write(self.dest/ix.PROOF,proof)
        audit = self.action(plan,permit,token,False)
        self.assertEqual(proof["deleted"],audit["deleted"])
        self.assertEqual({e for e in s.EPOCHS if (self.path/s.weight(e)).exists()},{0,75,100,180,195,200})
        self.assertEqual(load_bytes(self.path/"run"/"restored"),b"unmodified")
        package = load_bytes(self.root/"index.csv")
        with ix.exclusive(self.root,self.dest):
            with patch.object(ix,"replace_if_stable",side_effect=OSError):
                with self.assertRaises(OSError):
                    ix.confirm(self.root,self.dest,plan,receipt,permit,audit)
            result = ix.confirm(self.root,self.dest,plan,receipt,permit,audit)
            self.assertEqual(result,ix.confirm(self.root,self.dest,plan,receipt,permit,audit))
        self.assertEqual(load_bytes(self.root/"files.csv").count(b",DELETED"),35)
        self.assertEqual(load_bytes(self.root/"index.csv"),package)

    def test_conflicting_evidence(self):
        for task,arm in (("T09",ARM),("T00",ARM),("T01/..",ARM),(TASK,"../j0"),(TASK,"j2")):
            with self.assertRaises(ValueError):
                s.address(task,arm)
        raw = load_bytes(self.path/"steps.jsonl").splitlines(keepends=True)
        raw[8] = raw[7]
        with self.assertRaises(ValueError):
            s.verify_clock(b"".join(raw),False)
        write(self.path/"HOLD.json",{})
        with self.assertRaises(ValueError):
            self.freeze()

    def test_changed_identity(self):
        plan,permit,token,_ = self.permit()
        bad = copy.deepcopy(permit)
        bad["candidates"].append(s.weight(75))
        with self.assertRaises(ValueError):
            self.action(plan,bad,digest(encoded(bad)))
        # Even a fabricated internally consistent plan cannot demote the live MASTER winner.
        forged = copy.deepcopy(plan)
        forged["protection"]["best"]["MASTER"] = 70
        forged["torch_cpu_epochs"] = s.samples(forged["protection"])
        fake = dict(permit,plan_sha256=digest(encoded(forged)),candidates=s.choices(forged,permit["keep"]))
        with self.assertRaisesRegex(ValueError, "Protected role changed"):
            self.action(forged,fake,digest(encoded(fake)))
        os.link(self.path/s.weight(5),self.root/"foreign")
        with self.assertRaises(ValueError):
            self.action(plan,permit,token)
        self.assertTrue(all((self.path/s.weight(e)).exists() for e in s.EPOCHS))

    def test_corrupt_archive(self):
        pin = self.stage()
        with (self.dest/s.ARCHIVE).open("ab") as f:
            f.write(b"bad")
        with self.assertRaises((OSError,ValueError)):
            ix.authorize(self.root,self.dest,TASK,ARM,pin,[],True)
        self.assertEqual(load_bytes(self.root/"files.csv"),HEADERS["files.csv"].encode("utf-8-sig"))
        self.assertFalse((self.dest/ix.PERMIT).exists())


if __name__ == "__main__":
    unittest.main()
