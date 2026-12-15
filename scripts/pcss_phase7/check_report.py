"""Validate the report reader against six sealed, mixed-arm historical VAL tables."""
from .a04 import contrast
from .report import endpoints, OUT
from scripts.pcss_phase6b.p00.archive import require
import os
from pathlib import Path
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch


def check(private):
    count=0
    for task in ("T02","T04","T05","T06","T07","T08"):
        z=contrast.trajectory(private,task,contrast.frozen(private,task))
        metrics=endpoints(OUT/"a04/replay01",task,z["best"],200)
        for m in metrics:
            actual=[z["values"][m["role"],e] for e in range(m["first"],m["last"]+1,5)]
            for h,k in (("mask_tp","mask_tp"),("mask_fp","mask_fp"),("mask_ap50_95","ap50_95"),
                        ("box_ap50_95","box"),("no_tip_mask_ap50_95","no_tip"),
                        ("burn_mask_ap50_95","burn"),("corrosion_mask_ap50_95","corrosion")):
                scale=1 if h in ("mask_tp","mask_fp") else 100
                require(abs(m[k]-fmean(i[h] for i in actual)*scale)<1e-9,"Mismatched VAL evidence")
                count+=1
    require(count==252,"Role or metric coverage")
    return count


class Repair(TestCase):
    def test_evidence(self):
        from . import report
        from .architectures import estimate, lineage
        from .architectures.check_estimate import fixture
        from .storage import close, scope
        ext,jobs = fixture()
        policy = dict(code_commit=lineage.PARENT_COMMIT)
        protections = dict(best={"MASTER":170,"EMA":175}, last={"MASTER":200,"EMA":200},
                           recovery=[195,200],semantic_boundaries=[145,150])
        archive = dict(sessions=report.digest(b"sums"),protection=protections,
                       cpu_sample_epochs=scope.samples(protections))
        info = dict(step=3072,applied=True,bad=3,fp32_min=-1.,fp32_max=70000.,outside_fp16_range=3,
                    gradients=["activated","beta","conv","gamma","input","lifted","output","weight"],
                    cast_gradients_equal=True,bn_updates=1)
        def raw():
            steps = [dict(step=3071),dict(step=3072,semantic_repair=info),
                     dict(step=3073,semantic_repair=dict(step=3073,applied=False,bad=0,fp32_min=None,fp32_max=None))]
            return b"".join(report.json.dumps(x).encode()+b"\n" for x in steps)
        files = {"SHA256SUMS":b"sums","steps.jsonl":raw(),"epochs.jsonl":b"epochs"}
        done = dict(semantic_recovery=ext,policy_sha256=scope.SMALL_POLICY,steps_sha256=report.digest(raw()),
                    epochs_sha256=report.digest(b"epochs"))
        last = dict(semantic_recovery=ext,supervised_ns=sum(r["elapsed_ns"] for r in jobs))
        book = dict(passed={"B04":last},jobs={j["job"]:dict(end=j["receipt"]) for j in jobs})
        with (patch.object(report,"load_bytes",side_effect=lambda path:files[path.name]),
              patch.object(close,"recovery_session"),patch.object(scope,"semantic",return_value=scope.SMALL_POLICY),
              patch.object(scope,"verify_clock",return_value={145:{"checkpoint":{"sha256":lineage.PIN}}}),
              patch.object(estimate,"ledger",return_value=book)):
            result = report.repair_evidence(Path("."),archive,policy,done,jobs)
            self.assertEqual(result["semantic_recovery"],ext)
            self.assertEqual(result["semantic_repair"]["applied_steps"],[3072])
            with self.assertRaises(ValueError):
                report.repair_evidence(Path("."),archive,policy,done,jobs[:-1])
            with self.assertRaises(ValueError):
                report.repair_evidence(Path("."),dict(archive,cpu_sample_epochs=[145,150]),policy,done,jobs)
            info["applied"] = False
            files["steps.jsonl"] = raw()
            done["steps_sha256"] = report.digest(raw())
            with self.assertRaises(ValueError):
                report.repair_evidence(Path("."),archive,policy,done,jobs)


if __name__=="__main__":
    print("PASS historical VAL tables",check(Path(os.environ["P7_ARCH"])))
