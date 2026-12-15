"""CPU-only, synthetic regression checks for A01. No files or image inputs."""

import unittest
from copy import deepcopy

import numpy as np

from . import rank, reduce


def fixture(value, layer="L2", available=True):
    spectrum = np.ones(rank.CHANNELS[layer])
    spectrum[:-63] = value
    report = rank.spectrum(spectrum, rank.SAMPLES, layer)
    missing = report["readout"] == rank.MISSING
    roster, rows = [], []
    for i in range(248):
        label = reduce.LABELS[i % 7]
        ref = dict(cls=str(i % 7), label=label, band="tiny" if label == "Burn" else "large",
                   under_cell="False", fg="2", bg="2", group=str(i % 126), image=str(i))
        roster.append(ref)
        scores = {k: "" for k in rank.OUTCOMES} if missing else dict(
            guess=ref["cls"], region_correct="1", iou="1", dice="1",
            sensitivity="1", specificity="1", balanced_fg_bg="1")
        rows.append(dict(**ref, layer=layer, **scores))
    hist = np.diag(np.bincount(np.arange(248) % 7))
    cka = dict.fromkeys(("COCO", "B05", "DINO"), 0.2 if available else None)
    note = dict(**report, eigenvalues=spectrum.tolist(), pca_sample=rank.SAMPLES, **dict(
        fit_rois=1016, holdout_rois=248, fit_support=rank.SUPPORT, cka=cka, cka_available=available,
        pca_fraction=None if missing else spectrum[-64:].sum()/spectrum.sum(),
        confusion_true_by_pred=None if missing else hist.tolist(),
        class_f1=None if missing else dict.fromkeys(reduce.LABELS, 1.0),
        region_macro_f1=None if missing else 1.0, iou=None if missing else 1.0, dice=None if missing else 1.0))
    return ("T06_E005", layer, dict(layers={layer: note}), rows, roster, reduce.subsets(roster))


class CheckReadout(unittest.TestCase):
    def test_spectrum(self):
        for layer, dim in rank.CHANNELS.items():
            for value, status, expected in ((0, rank.MISSING, 63), (-1e-16, rank.MISSING, 63),
                                            (1e-18, rank.WEAK, 63), (1, rank.OK, dim)):
                report, stats, scores = reduce.summarize(*fixture(value, layer))
                self.assertEqual((report["readout"], report["effective_rank"]), (status, expected))
                self.assertEqual(report["iou"], None if status == rank.MISSING else 1.0)
                self.assertEqual(stats[0]["scored"], 0 if status == rank.MISSING else 248)
                self.assertEqual(scores is None, status == rank.MISSING)
        self.assertEqual(rank.spectrum(np.zeros(64), 16384, "cv2")["effective_rank"], 0)
        summary = reduce.summarize(*fixture(0, available=False))[0]
        self.assertIsNone(summary["cka_dino"])
        self.assertEqual(reduce.summarize(*fixture(0))[0]["cka_dino"], .2)

    def test_invalid(self):
        for n, spectrum in ((16383, np.ones(64)), (16384, np.ones(65)), (16384, [np.nan]*64),
                            (16384, [-.2]+[1.]*63), (16384, [1.]*63+[0.])):
            with self.assertRaises(ValueError):
                rank.spectrum(spectrum, n, "L2")
        example = fixture(0)
        for key, value in (("guess", "0"), ("image", "other"), ("iou", "0")):
            changed = deepcopy(example)
            changed[3][0][key] = value
            with self.assertRaises(ValueError):
                reduce.summarize(*changed)
        for key, value in (("effective_rank", 64), ("iou", 0.), ("readout", rank.OK),
                           ("cka_available", False), ("pca_sample", 16383)):
            changed = deepcopy(example)
            changed[2]["layers"]["L2"][key] = value
            with self.assertRaises(ValueError):
                reduce.summarize(*changed)

    def test_pairs(self):
        result = {}
        for layer in reduce.LAYERS:
            for name, value in (("a", 0 if layer == "L2" else 1),
                                ("b", 0 if layer == "cv2" else 1e-18)):
                args = fixture(value, layer)
                result[name, layer] = reduce.summarize(*args)[2]
        paired = reduce.paired(result, *args[-2:], [("a", "b", "example")])
        self.assertEqual(len(paired), 48)
        self.assertEqual(sum(r["scored"] == 0 for r in paired), 12)
        for row in paired:
            self.assertEqual(row["iou_pp"], 0 if row["scored"] else None)
            self.assertEqual(row["class_hit_pp"], 0 if row["scored"] else None)
            self.assertEqual(list(row), list(paired[0]))


if __name__ == "__main__":
    unittest.main()
