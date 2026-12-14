"""Exercise only the Windows permit CLI against a disposable synthetic package and two synthetic CSVs."""
from argparse import Namespace
from contextlib import contextmanager
import json
import unittest
from unittest.mock import patch

from scripts.pcss_phase6b.analysis.common import GT_SHA, csv_out, save_json
from scripts.pcss_phase6b.analysis.prepare import prepare
from scripts.pcss_phase6b.engine.evaluation import VAL_FILES_SHA
from scripts.pcss_phase6b.p00.archive import COMMITTED, JOURNAL, encoded, load_bytes
from tools.exp18.common import digest
from . import checks, windows
from .indexing import PERMIT
from .scope import EPOCHS, JOBS, ROLES


def synthetic_reduction(inputs, public, private, recovery):
    """Stand in for the metric computation. The fixture contains no real masks or models."""
    public.mkdir()
    private.mkdir()
    done = json.loads(load_bytes(inputs/"DONE.json"))
    policy = json.loads(load_bytes(inputs/"POLICY.json"))
    proof = dict(stage="formal", arm=checks.ARM, seed=42, reduction="FORMAL_VERIFIED", updates=4200,
                 architecture="yolo26n-seg", orders_sha256="1"*64,
                 pinned=True, policy_checked=True, all_archives_raster_checked=True, jobs=160, archives=80,
                 gt_sha256=GT_SHA, val_sha256=VAL_FILES_SHA, done_sha256=recovery["done_sha256"],
                 native_batches_and_traces=policy["native_sha256"], prediction_bytes=done["prediction_bytes"])
    best = done["endpoint"]["best"]
    spans = [dict(role=r, mode=m, span=choice, epoch=e)
             for r in ROLES for m in ("STANDARD", "FIXED")
             for choice, e in (("BEST", best[r]["epoch"]), ("LAST", 200), ("TAIL6", None))]
    cases = {r+"_"+k:{} for r in ROLES for k in ("BEST", "LAST")}
    payload = dict(proof=proof, cases=cases, spans=spans)
    save_json(private/"summary.json", dict(payload=payload, sha256=digest(payload)))
    save_json(public/"verification.json", dict(proof, private_payload_sha256=digest(payload)))
    rows = []
    epochs = load_bytes(inputs/"epochs.jsonl").splitlines()
    for epoch in EPOCHS[1:]:
        event = json.loads(epochs[epoch-1])
        for job in JOBS:
            role, mode = job.split("_")
            ref = event["val"][job]
            doc = json.loads(load_bytes(inputs/ref["file"]))
            checkpoint = event["checkpoint"]
            rows.append(dict(epoch=epoch, job=job, checkpoint=checkpoint["sha256"],
                             state=checkpoint["role_state_sha256"][role], document=ref["sha256"],
                             metrics=doc["evaluation_sha256"], archive=event["predictions"]["roles"][role]
                             ["npz"]["sha256"] if mode == "STANDARD" else None))
    csv_out(public/"receipts.csv", rows)


class Admission(unittest.TestCase):
    @patch.object(windows, "pipe", side_effect=AssertionError("No remote calls allowed"))
    def test_permit(self, remote):
        # Reuse only the archive producer. No remote action or removal helper runs.
        fixture = checks.Synthetic()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        root, dest = fixture.root, fixture.dest
        pin = fixture.stage()
        args = Namespace(action="permit", task=checks.TASK, arm=checks.ARM, tag=dest.name, index_root=root,
                         receipt_sha256=pin, keep=[100], dependencies_closed=True, recovered_dir=root/"input",
                         summary_dir=root/"private", reduction_dir=root/"public")
        inputs, public, private = args.recovered_dir, args.reduction_dir, args.summary_dir
        recovery = prepare(dest, args.task, args.arm, pin, inputs)
        self.assertEqual(recovery["files"], 525)
        synthetic_reduction(inputs, public, private, recovery)

        @contextmanager
        def alter(path, data):
            self.assertTrue(path.is_relative_to(root) and (root/"isolated.txt").read_bytes() == b"synthetic")
            before = path.read_bytes()
            try:
                path.write_bytes(data)
                yield
            finally:
                path.write_bytes(before)

        def state():
            return [load_bytes(root/name) for name in ("files.csv", "index.csv")]

        original = state()
        with patch.object(windows, "authorize", side_effect=AssertionError("Premature publication")):
            for changes in (dict(dependencies_closed=False), dict(arm="j1"), dict(task="T02"),
                            dict(receipt_sha256="0"*64), dict(summary_dir=inputs), dict(keep=[101])):
                with self.subTest(changes=changes), patch.multiple(args, **changes), self.assertRaises(ValueError):
                    windows.dispatch(args)
            for change in (dict(files=524), dict(archive_sha256="0"*64), dict(task="T02")):
                with self.subTest(change=change), alter(inputs/"RECOVERY.json", encoded(dict(recovery, **change))):
                    with self.assertRaises(ValueError):
                        windows.dispatch(args)

            payload = json.loads(load_bytes(private/"summary.json"))["payload"]
            for change in (dict(all_archives_raster_checked=False), dict(policy_checked=False), dict(pinned=False),
                           dict(jobs=159), dict(seed=142), dict(done_sha256="0"*64), dict(gt_sha256="0"*64),
                           dict(updates=4199), dict(reduction="SMOKE_VERIFIED")):
                bad = dict(payload, proof=dict(payload["proof"], **change))
                pair = dict(payload=bad, sha256=digest(bad))
                verification = dict(bad["proof"], private_payload_sha256=digest(bad))
                with self.subTest(change=change), alter(private/"summary.json", encoded(pair)), \
                        alter(public/"verification.json", encoded(verification)), self.assertRaises(ValueError):
                    windows.dispatch(args)
            for path in (public/"receipts.csv", public/"verification.json", inputs/"predictions/005_MASTER.npz"):
                data = path.read_bytes()
                bad = data.replace(b"MASTER", b"WRONG!", 1) if path.suffix == ".csv" else b"{}" if path.suffix == ".json" else b"x"+data[1:]
                with self.subTest(name=path.name), alter(path, bad), self.assertRaises((ValueError, KeyError)):
                    windows.dispatch(args)
        self.assertEqual(state(), original)
        self.assertFalse(any((dest/name).exists() for name in (JOURNAL, COMMITTED, PERMIT)))
        result = windows.dispatch(args)
        self.assertEqual(result["count"], 35)
        published = state()
        self.assertNotEqual(published, original)
        self.assertEqual(windows.dispatch(args), result)
        with patch.object(args, "keep", []), self.assertRaises(ValueError):
            windows.dispatch(args)
        self.assertEqual(state(), published)
        remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
