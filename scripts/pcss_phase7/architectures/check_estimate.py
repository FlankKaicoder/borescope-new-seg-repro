"""Synthetic B04 continuation and quota checks. Only public, sealed HOLD metadata is read."""
import csv
import io
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from . import estimate as e, lineage
from ..preflight import PY
from ..storage import scope


def fixture():
    ext = dict(lineage.BASE_FIELDS, bundle="b"*64,code_commit="c"*40,gate_sha256="d"*64,
               reference_sha256="d"*64,implementation_sha256="e"*64)
    jobs = []
    for index in (11,12):
        text = e.load_bytes(e.PUBLIC/f"resources/batch{index:03}.csv").decode("utf-8-sig")
        row, = csv.DictReader(io.StringIO(text))
        jobs.append(dict(row,**{k:int(row[k]) for k in ("elapsed_ns","total_ns","exit")}))
    jobs.append(dict(job="b04_resume02",seed="42",bundle=ext["bundle"],status="PASS",exit=0,
                     elapsed_ns=1_000_000_000,total_ns=jobs[-1]["total_ns"]+2_000_000_000,
                     begin="1"*64,receipt="2"*64))
    return ext,jobs


class Estimate(TestCase):
    def test_interrupted_slot_and_final_lease(self):
        ext, jobs = fixture()
        history = e.small_history(jobs,ext)
        self.assertEqual(len(history),3)
        for changed in (jobs[:2],jobs[::-1],jobs[:2]+[dict(jobs[2],bundle=lineage.PARENT_BUNDLE)],
                        [dict(jobs[0],begin="0"*64),*jobs[1:]],jobs[:2]+[dict(jobs[2],status="HOLD")]):
            with self.assertRaises(ValueError):
                e.small_history(changed,ext)
        smoke,_ = e.read(e.PUBLIC/"b04/smoke_02.json")
        policy = dict(implementation=dict(bundle=lineage.PARENT_BUNDLE),code_commit=lineage.PARENT_COMMIT)
        parent = dict(policy_sha256=scope.SMALL_POLICY,gate=smoke["gate"],trial="smoke02")
        done = dict(semantic_recovery=ext,policy_sha256=scope.SMALL_POLICY,status="TRAIN_COMPLETE",
                    stage="formal",seed=42,arm="j0",start_sha256=lineage.BOUND["START.json"],
                    effective_updates=4200,val_passes=160,amp_skips=0,TEST=0)
        args = [PY,"-u","-B","-m",e.RECOVER,"resume","--task","B04","--trial","smoke02","--l1","2",
                "--commit",ext["code_commit"],"--decision",smoke["decision"],"--gate",smoke["gate"],
                "--resume-pin",ext["checkpoint"],"--repair-gate",ext["gate_sha256"],
                "--repair-reference",ext["reference_sha256"]]
        table = {j["job"]:dict(j,source=j["bundle"],end=j["receipt"]) for j in jobs}
        row = table["b04_resume02"]
        row["argv"] = args
        first = dict(jobs=e.SMALL_JOBS[:2],module=e.ENGINE,bundle=lineage.PARENT_BUNDLE)
        docs = {"DONE.json":(done,None),"smoke_02.json":(smoke,None),
                "POLICY.json":(policy,lineage.BOUND["POLICY.json"]), "CLAIM.json":(parent,scope.SMALL_CLAIM)}
        with (patch.object(e,"read",side_effect=lambda p:docs[p.name]),
              patch.object(scope,"recovery_files"),patch.object(e,"identity",return_value=scope.SMALL_POLICY)):
            self.assertEqual(e.small_lease(Path("."),row,first,table),ext)
            for bad in (args[:-2],args[:-1]+["1"*64],args+["--extra","x"],args[:7]+["B05"]+args[8:]):
                with self.assertRaises(ValueError):
                    e.small_lease(Path("."),dict(row,argv=bad),first,table)

    def test_pending_b04_allows_b05(self):
        ext,jobs = fixture()
        docs,files = {},{}
        clock = 0
        for index,j in enumerate(jobs):
            number = f"batch{index:03}"
            module = e.ENGINE if index < 2 else e.RECOVER
            argv = [PY,"-u","-B","-m",module,"resume" if index else "formal","--task","B04"]
            row = dict(j,total_ns=clock+j["elapsed_ns"])
            buf = io.StringIO()
            writer = csv.DictWriter(buf,fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            files[number+".csv"] = buf.getvalue().encode()
            begin = dict(job=j["job"],source=j["bundle"],command=argv,seed="42",budget=e.PIN,used_ns=clock,utc_ns=1)
            end = {k:row[k] for k in ("job","begin","status","exit","elapsed_ns","total_ns")}
            docs[number] = {"BEGIN.json":(begin,row["begin"]),"END.json":(dict(end,utc_ns=2),row["receipt"])}
            clock = row["total_ns"]
        names = [Path(n) for n in files]
        with (patch.object(Path,"glob",return_value=names[:2]) as listing,
              patch.object(e,"load_bytes",side_effect=lambda p:files[p.name]),
              patch.object(e,"read",side_effect=lambda p:docs[p.parent.parent.name][p.name]),
              patch.object(e,"small_lease",return_value=ext) as verify):
            book = e.ledger(Path("."))
            self.assertEqual(book["pending"],["B04"])
            verify.assert_not_called()
            hours = e.hours(1,.9,1.1)
            result = e.budget("B05",book,dict(projected_h=hours,frozen_h=hours),dict(extra_five_h=hours))
            self.assertEqual(result["unverified_or_interrupted"],["B04"])
            self.assertEqual(result["pending_formal_h"],sum(j["elapsed_ns"] for j in jobs[:2])/1e9/e.HOUR)
            listing.return_value = names
            book = e.ledger(Path("."))
            self.assertFalse(book["pending"])
            verify.assert_called_once()
            self.assertEqual(book["passed"]["B04"]["supervised_ns"],clock)
            self.assertEqual(book["attempts"]["B04"]["jobs"],list(e.SMALL_JOBS))
            docs["batch002"]["BEGIN.json"][0]["command"][-1] = "B05"
            with self.assertRaises(ValueError):
                e.ledger(Path("."))


if __name__=="__main__":
    main()
