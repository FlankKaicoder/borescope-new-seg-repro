"""CPU-only public receipts and in-memory corruption checks. No test directories or output files."""
import csv
import io
from contextlib import redirect_stdout
from unittest import TestCase, main
from unittest.mock import patch

from . import matrix as m


class Matrix(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = m.ct.PUBLIC/"b02/formal01"
        cls.doc = m.c.read(cls.folder/"RESULT.json")
        cls.registry = m.registered()

    def test_budget_and_stdout(self):
        capture = io.StringIO()
        with redirect_stdout(capture):
            m.main([])
        rows = list(csv.DictReader(io.StringIO(capture.getvalue())))
        self.assertEqual(len(set(m.COLUMNS)), len(m.COLUMNS))
        self.assertEqual(list(dict.fromkeys(r["task"] for r in rows)), list(m.slots.X | m.slots.SLOTS))
        self.assertEqual(len(m.slots.X), 16)
        self.assertEqual({r["task"] for r in rows if r["pool"]=="CONDITIONAL"}, set(m.slots.SLOTS))
        for key, spec in m.PLAN.items():
            group = [r for r in rows if r["task"]==key]
            registered = group[0]["status"] == "COMPLETE"
            self.assertEqual(sum(int(r["completed_slot"]) for r in group),int(registered))
            self.assertEqual(sum(int(r["credited_updates"]) for r in group),
                             m.slots.CORE["updates"][spec["kind"]] if registered else 0)
            if not registered:
                continue
            self.assertTrue(all(r["registry"]=="MATCH" for r in group))
            if spec["kind"] != "P2000":
                self.assertEqual(len(group),6*len(spec["control"].split("/")))
        for key,expected in (("B01",-1.247131381950689),("B02",7.7790040142270644)):
            group = [r for r in rows if r["task"]==key]
            self.assertEqual(len(group),6)
            self.assertEqual(group[0]["reference"],"T02")
            self.assertAlmostEqual(float(group[0]["delta_mask_ap50_95_pp"]),expected,places=9)
            self.assertEqual({(r["role"],r["span"]) for r in group},
                             {(role,span) for role in m.c.ROLES for span in ("Best","Last","Tail6")})
            for r in group:
                if r["span"] == "Tail6":
                    self.assertFalse(r["burn_tp"] or r["burn_fp"] or r["mask_group_ci025_pp"])
                    self.assertEqual(int(r["last"])-int(r["first"]),25)
                else:
                    for measure in ("tp","fp"):
                        self.assertEqual(sum(int(r[name+"_"+measure]) for name in m.LABELS.values()),
                                         int(r["mask_"+measure]))
            for r in group:
                for field in m.FIELDS:
                    self.assertAlmostEqual(float(r[field+"_pct"])-float(r["ref_"+field+"_pct"]),
                                           float(r["delta_"+field+"_pp"]),places=8)
        b = next(r for r in rows if r["task"]=="B02")
        self.assertEqual([int(b[key]) for key in ("first","mask_tp","mask_fp","burn_tp","burn_fp",
                         "crack_tp","crack_fp","corrosion_tp","corrosion_fp","exact125_fp")],
                         [170,176,68,31,20,20,4,56,33,17])

    def one(self, rows):
        with patch.object(m,"PLAN",{"B02":m.PLAN["B02"]}), patch.object(m,"registered",return_value={"B02":rows}):
            return list(m.matrix())

    def test_registration_never_auto_credits(self):
        row, = self.registry["B02"]
        cases = [([], "VERIFIED_UNREGISTERED"), ([row,row], "INVALID"),
                 ([dict(row, data_manifest_sha256="0"*64)], "INVALID"),
                 ([dict(row, output_dir="other")], "INVALID"), ([dict(row,status="RUNNING")], "INCOMPLETE")]
        for fixture, expected in cases:
            result = self.one(fixture)
            self.assertEqual(result[0]["status"],expected)
            self.assertEqual(sum(r["completed_slot"]+r["credited_updates"] for r in result),0)

    def test_missing_and_corrupt(self):
        registered = self.registry["B02"]
        read = m.report.read

        def missing(path):
            if path.name == "ARCHIVE.json":
                raise FileNotFoundError("missing")
            return read(path)

        with patch.object(m.report,"read",missing):
            row, = self.one(registered)
            self.assertEqual(row["status"],"INCOMPLETE")
            self.assertNotIn("mask_ap50_95_pct",row)
        for field, value in (("status","RUNNING"), ("assignment",m.PLAN["B01"]), ("amp_skips",1),
                             ("effective_updates",105), ("val_passes",4), ("archive","c"*64)):
            with self.assertRaises(ValueError):
                m.downstream("B02",dict(self.doc,**{field:value}),self.folder)
        original = m.pin
        for name in ("operating.csv","endpoints.csv","CONTRAST.json","paired.csv"):
            with patch.object(m,"pin",lambda path: "a"*64 if path.name==name else original(path)):
                row, = self.one(registered)
                self.assertEqual(row["status"],"INVALID")
                self.assertEqual(row["completed_slot"],0)
                self.assertNotIn("mask_ap50_95_pct",row)

    def test_no_invented_tail_counts_or_unmatched_deltas(self):
        t = "P5J0"
        p5 = m.enrich(m.ct.trajectory(m.ct.PUBLIC,t,m.ct.frozen(m.ct.PUBLIC,t)))
        model = m.enrich(m.downstream("B02",self.doc,self.folder))
        _, short = m.ct.contrasts(p5,model)
        tail = next(r for r in short if r["role"]=="EMA" and r["span"]=="tail6")
        row = m.paired_row(tail,p5,model,{}, {})
        self.assertIn("crack_mask_ap50_95_pct",row)
        self.assertNotIn("ref_crack_mask_ap50_95_pct",row)
        self.assertNotIn("delta_crack_mask_ap50_95_pp",row)
        self.assertNotIn("burn_tp",row)
        self.assertIn("P5_MASTER_BEST_SAMPLES_ONLY",row["comparison"])

    def test_b04_only_repair(self):
        from .architectures import estimate
        from .architectures.check_estimate import fixture
        ext, jobs = fixture()
        detail = dict(applied_steps=[3072,3110],steps_sha256="a"*64,epochs_sha256="b"*64,
                      extension_sha256=m.scope.digest(m.scope.encoded(ext)),
                      claim_sha256=m.scope.SMALL_CLAIM,jobs=estimate.small_history(jobs,ext))
        doc = dict(semantic_recovery=ext,semantic_repair=detail,source=ext["parent_bundle"],
                   source_commit=ext["parent_commit"],policy=m.scope.SMALL_POLICY,jobs=list(estimate.SMALL_JOBS),
                   supervision_s=sum(r["elapsed_ns"] for r in jobs)/1e9)
        archive = dict(protection=dict(semantic_boundaries=[145,150]))
        with (patch.object(type(m.ct.PUBLIC),"glob",return_value=[m.ct.PUBLIC/"resources/batch011.csv"]),
              patch.object(m.report,"rows",return_value=jobs)):
            result = m.recovery_metadata("B04",doc,archive)
            self.assertEqual(result["semantic_repair_count"],2)
            self.assertEqual(result["semantic_recovery_bundle"],ext["bundle"])
            for changed in (dict(doc,source=ext["bundle"]),dict(doc,jobs=doc["jobs"][:2]),
                            dict(doc,supervision_s=1),dict(doc,semantic_repair=dict(detail,applied_steps=[3073])),
                            dict(doc,semantic_recovery=dict(ext,reference_sha256="0"*64))):
                with self.assertRaises(ValueError):
                    m.recovery_metadata("B04",changed,archive)
            with self.assertRaises(ValueError):
                m.recovery_metadata("B05",doc,archive)
            with self.assertRaises(ValueError):
                m.recovery_metadata("B04",{},archive)

    def test_upstream(self):
        sha = "e"*64
        windows = [{"task":"D02AP","start":i-99,"end":i,"loss":0.3} for i in range(100,2001,100)]
        package = dict(bytes=10,members=50,sha256=sha,receipt_sha256=sha)
        doc = dict(task="D02AP", status="PASS_UPSTREAM_ARCHIVE", stage="formal", budget=m.slots.BUDGET,
                   seed=42, formal_updates=2000, VAL=0, TEST=0, sessions=2, checkpoints=21, restored=24,
                   lease=dict(job="d02ap_resume01",exit=0,seed="42",status="PASS",elapsed_ns=100,total_ns=200),
                   archive=dict(package,release_allowed=False,states=26,index=sha,inventory=sha),
                   log_archive=package, tables={"windows.csv":sha},
                   **dict.fromkeys(("source","policy","prefix","gate","decision","claim","final_state"),sha))
        with patch.object(m,"pin",return_value=sha), patch.object(m.ct.run,"csv_rows",return_value=windows):
            row, = m.upstream("D02AP",doc,self.folder)
            self.assertEqual((row["updates"],row["supervision_scope"]),(2000,"FINAL_SESSION"))
            self.assertNotIn("mask_ap50_95_pct",row)
            with self.assertRaises(ValueError):
                m.upstream("D02AP",dict(doc,formal_updates=1999),self.folder)
            windows.pop()
            with self.assertRaises(ValueError):
                m.upstream("D02AP",doc,self.folder)


if __name__=="__main__":
    main()
