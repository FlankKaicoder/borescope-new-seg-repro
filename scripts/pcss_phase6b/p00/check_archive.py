"""Synthetic local archive tests. Require an explicit, isolated fixture parent."""
import csv
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from . import archive as a


HEADERS = {
    "index.csv": ("experiment,package,kind,files,original_bytes,archive_bytes,sha256,verified,removed_files,"
                  "resident_files,original_roots,status\r\n"),
    "files.csv": ("server_path,archive,member,kind,bytes,sha256,mode,uid,gid,mtime_ns,inode,device,nlink,"
                  "link_target,server_status\r\n"),
}


class Synthetic(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(os.environ["P00_FIXTURE_PARENT"]).resolve(strict=True))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / a.RUN
        self.src = self.base / "b01"
        self.src.mkdir(parents=True)
        for k, head in HEADERS.items():
            (self.root / k).write_bytes(head.encode("utf-8-sig"))
        b = BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("array.bin", b"synthetic fixture")
        (self.src / "j0.npz").write_bytes(b.getvalue())
        (self.src / "readme.md").write_bytes(b"closed")
        for name in ("foo.part", "x.tmp", "manual.json", "draft.csv", ".cache"):
            (self.src / name).write_bytes(b"excluded")
        for name in ("returns", "review", "test", "images", "cache"):
            (self.src / name).mkdir()
        self.dest = self.base / a.BATCHES / "batch1"

    def staged(self, tag="batch1", names=("b01",)):
        info = a.plan(self.root, tag, names)
        return a.stage(self.root, tag, info["plan_sha256"])["receipt_sha256"]

    def check_old(self):
        for k, head in HEADERS.items():
            self.assertEqual((self.root / k).read_bytes(), head.encode("utf-8-sig"))

    def test_plan_verify_publish(self):
        pin = self.staged()
        self.check_old()
        self.assertFalse((self.root / ".pcss-index-update.lock").exists())
        receipt, plan = a.verify(self.root, "batch1", pin)
        self.assertEqual(plan["exclusions"], {"protected": 2, "temporary": 4, "unsealed_review": 4})
        self.assertEqual(receipt["member_count"], 2)
        self.assertTrue(receipt["restore_sample"]["zip_crc"])
        self.assertEqual([m["member"] for m in plan["members"]], ["b01/j0.npz", "b01/readme.md"])
        before = a.publish(self.root, "batch1", pin)
        self.assertEqual(before["status"], "PUBLISHED")
        with (self.root / "files.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["server_status"] == "LOCAL_ONLY" and row["server_path"] == "" for row in rows))
        (self.src / "late.log").write_bytes(b"second release")
        pin2 = self.staged("batch2", ["b01/late.log"])
        a.publish(self.root, "batch2", pin2)
        self.assertEqual(a.publish(self.root, "batch1", pin), before)
        with (self.root / "index.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["files"] for r in rows], ["2", "1"])

    def test_exact_file_and_rejection(self):
        for source in ("../other", "b01/../b02", "b01/manual.json", "b01/test", "b03/returns",
                       "b01/old:stream", "b01/foo.part", "b01//j0.npz", "b03/ui-01", "b01/CON"):
            with self.assertRaises(ValueError):
                a.plan(self.root, "batch1", [source])
        with self.assertRaises(ValueError):
            a.plan(self.root, "batch1", ["b01", "b01/j0.npz"])
        os.link(self.src / "readme.md", self.src / "hardlink")
        with self.assertRaises(ValueError):
            a.plan(self.root, "batch1", ["b01/hardlink"])
        pin = self.staged(names=["b01/j0.npz"])
        with self.assertRaises(FileExistsError):
            a.plan(self.root, "batch1", ["b01/j0.npz"])
        with self.assertRaises(ValueError):
            a.verify(self.root, "batch1", "0" * 64)
        receipt, _ = a.verify(self.root, "batch1", pin)
        self.assertEqual(receipt["member_count"], 1)

    def test_pre_stage_drift(self):
        pin = a.plan(self.root, "batch1", ["b01"])["plan_sha256"]
        (self.src / "readme.md").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            a.stage(self.root, "batch1", pin)
        self.check_old()

    def test_tamper_rejected(self):
        pin = self.staged()
        path = self.dest / a.PACKAGE
        raw = path.read_bytes()
        path.write_bytes(raw[:-1])
        with self.assertRaises((ValueError, EOFError, OSError)):
            a.publish(self.root, "batch1", pin)
        path.write_bytes(raw)
        (self.dest / a.SUMS).write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            a.publish(self.root, "batch1", pin)
        self.check_old()

    def test_rollback_and_restart_after_first_replacement(self):
        pin = self.staged()
        replace = a.replace_if_stable

        def crash_on_summary(path, before, after):
            if path.name == "index.csv":
                raise OSError("synthetic interrupted publication")
            replace(path, before, after)

        with patch.object(a, "replace_if_stable", crash_on_summary), self.assertRaises(OSError):
            a.publish(self.root, "batch1", pin)
        self.check_old()
        self.assertTrue((self.dest / a.JOURNAL).is_file())
        self.assertFalse((self.dest / a.COMMITTED).exists())
        # Emulate a power interruption at the exact boundary between table replacements.
        receipt, inventory = a.verify(self.root, "batch1", pin)
        name, items = a.rows(self.root, self.dest, inventory, receipt)
        before, after = a.revisions(self.root, name, items)["files.csv"]
        replace(self.root / "files.csv", before, after)
        pin2 = self.staged("batch2", ["b01/readme.md"])
        with self.assertRaises(ValueError):
            a.publish(self.root, "batch2", pin2)
        a.publish(self.root, "batch1", pin)
        self.assertEqual((self.root / "files.csv").read_bytes(), after)
        self.assertTrue((self.dest / a.COMMITTED).is_file())

    def test_invalid_zip(self):
        (self.src / "fake.npz").write_bytes(b"invalid zip")
        with self.assertRaises(zipfile.BadZipFile):
            self.staged(names=["b01/fake.npz"])
        self.assertFalse((self.dest / a.RECEIPT).exists())
        self.check_old()


if __name__ == "__main__":
    unittest.main()
