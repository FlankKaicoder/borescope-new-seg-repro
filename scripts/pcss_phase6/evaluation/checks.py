"""Synthetic CPU checks. These tests do not load a model, predictions or any source dataset."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired
import replay


class TestOffline(unittest.TestCase):
    def test_plan(self):
        self.assertEqual({k:int(v["epoch"]) for k, v in replay.plan().items()}, {"j0":200, "pcss":200, "j1":195})

    def test_capture_empty_and_duplicate(self):
        summary = SimpleNamespace(labels={"item.jpg":{"areas":np.array([.01])}}, add=lambda *a, **kw: None)
        class Validator:
            iouv = np.linspace(.50,.95,10, dtype=np.float32)
            def _process_batch(self, pred, target):
                n = len(pred["cls"])
                overlap = np.ones((1,n), dtype=np.float32)
                summary.add("item.jpg",pred,target,gt_ordinals=(0,),mask_iou=overlap,box_iou=overlap)
                tp = np.zeros((n,10), dtype=bool)
                if n:
                    tp[0] = True
                return {"tp":tp,"tp_m":tp}
        records = []
        validator = replay.capture_factory(lambda *a, **kw: Validator, records)(None,summary)()
        target = dict(cls=np.asarray([0.]), masks=np.ones((1,3,5)))
        for n in (0,2):
            pred = dict(cls=np.zeros(n),conf=np.ones(n),masks=np.ones((n,3,5)))
            validator._process_batch(pred, target)
            item = records[-1]
            self.assertEqual(item["tp_m"].shape,(n,10))
            self.assertEqual(item["mask_iou"].shape,(1,n))
            self.assertEqual(np.unpackbits(item["pred_mask_bits"],bitorder="little").sum(),15*n)

    def test_repeat_and_missing_classes(self):
        groups = {"a":"g", "b":"h", "c":"g"}
        order = ["a","b","c"]
        buckets = paired.sample_groups(groups, order, "group")
        self.assertEqual(buckets, [["a","c"],["b"]])
        # A typed toy reduction only tests paired indexing and NaN propagation.
        def mock_reduce(items, domain):
            self.assertEqual([r["id"] for r in items], ["a","c","a","c"])
            output = np.zeros((7,10))+items[0]["value"]
            output[5] = np.nan
            return output
        arms = {arm:{key:dict(id=key,value=value) for key in order}
                for arm,value in (("pcss",.40),("j0",.38))}
        with patch.object(paired,"ap_matrix",mock_reduce):
            delta = paired.paired(arms,buckets[0]*2)
        self.assertTrue(np.all(np.isnan(delta[...,0])))
        self.assertTrue(np.allclose(delta[...,1], 2))
        self.assertTrue(np.all(np.isnan(delta[...,7])))


if __name__ == "__main__":
    unittest.main()
