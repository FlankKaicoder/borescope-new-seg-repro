"""Synthetic checks on fixed-step selection, global exchanges, quality, and disqualification."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.exp18.common import digest
from .adapter import PROJECT, TruePlan, read_plan_epoch, row_from_batch

from .schedule import Allocation, Batch, Cell, stock, validate


def make_batch(step, mapping, original):
    return Batch(step, "a", "trace", "match", {
        key: Cell(slot, 1, 5, 7, 0, key) for key, slot in mapping.items()}, tuple(original))


def case():
    roster = {k: dict(group=k, class_name="Burn", band="tiny", risk="shift" if k == "r" else "")
              for k in ("u", "v", "w", "x", "y", "r")}
    states = {k: "UNREVIEWED" for k in roster}
    return roster, states


class Checks(unittest.TestCase):
    def test_true_only(self):
        from types import SimpleNamespace
        first = SimpleNamespace(a_slot=1, a_row=4)
        second = SimpleNamespace(a_slot=1, a_row=7)
        plan = TruePlan((first, second), "synthetic", 0, 0)
        actual = plan.bind_n_rows({4: 0, 7: 1})
        self.assertEqual(actual.selected_a_slots, (1,))
        self.assertEqual(actual.n_rows, (0, 1))
        with self.assertRaises(ValueError):
            plan.bind_n_rows({4: 0, 7: 0})
        with self.assertRaises(ValueError):
            actual.bind_n_rows({4: 0, 7: 1})

    def test_h200_roundtrip(self):
        from .build_plan import save_plan
        with TemporaryDirectory(dir=Path(os.environ["B04_FIXTURE_PARENT"]).resolve(strict=True)) as folder:
            root = Path(folder)
            md = dict(recipe="S", seed=42, recipe_sha256="a"*64, source_manifest_sha256="b"*64,
                      review_sha256="c"*64, schedule_sha256="d"*64, catalogue_sha256="e"*64,
                      native_sha256="f"*64)
            candidates = [["a", 0, 2, 5, 3, 0, "a"*64], ["b", 1, 3, 5, 7, 0, "b"*64]]
            rows = [dict(schema=PROJECT, seed=42, step=i+1, candidates=candidates,
                         historical=["a"], slots=1) for i in range(4200)]
            roster = {"a": {"class_id": "1"}, "b": {"class_id": "1"}}
            pin = save_plan(root, rows, [{"b"}]*4200, roster, md, {"synthetic": True})
            for i in range(200):
                plan = read_plan_epoch(root, pin, i)
                self.assertTrue(all(q["selected"] == ["b"] and q["classes"] == [0, 1, 0, 0, 0, 0, 0]
                                    and q["b04_sha256"] == digest(rows[q["step"]-1]) for q in plan))
            with self.assertRaises(ValueError):
                read_plan_epoch(root, "0"*64, 0)
            with self.assertRaises(ValueError):
                read_plan_epoch(root, pin, 200)
            with self.assertRaises(ValueError):
                row_from_batch(rows[0], ["a", "b"], md)
            with (root / "epochs/E002.jsonl.gz").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                read_plan_epoch(root, pin, 1)

    def test_hard_stop(self):
        for status in ("HELD", "REJECTED"):
            roster, states = case()
            states["r"] = status
            row = make_batch(1, {"u": 0, "r": 1}, ["r"])
            with self.assertRaisesRegex(ValueError, "BLOCKED_BASELINE"):
                stock(roster, states, [row])

    def test_review_state(self):
        roster, states = case()
        states.update(r="REVIEWED_CANDIDATE", x="REJECTED", w="HELD")
        row = make_batch(1, {"u": 0, "r": 1, "x": 2, "w": 3, "v": 4, "y": 5}, ["u"])
        row.cells["v"] = Cell(4, 1, 0, 256, 0, "v")
        row.cells["y"] = Cell(5, 1, 1, 5, 1, "y")
        _, _, supported, quality, fixed = stock(roster, states, [row])
        self.assertEqual(quality, [{"u"}])
        self.assertEqual(supported, [{"u", "r", "x", "w"}])
        self.assertEqual(fixed, {"r"})

    def test_nontrivial_step(self):
        roster, states = case()
        rows = [make_batch(1, {"u": 0, "x": 1, "r": 2}, ["u", "r"]),
                make_batch(2, {"u": 0}, ["u"]), make_batch(3, {"y": 0}, [])]
        old, _, _, allowed, fixed = stock(roster, states, rows)
        p = Allocation(roster, rows, old, allowed, fixed, 1)
        now = p.strict()
        self.assertEqual(now, [{"x", "r"}, {"u"}, set()])
        self.assertEqual(validate(rows, roster, old, now, allowed, fixed, 1, True)["step_delta"], 0)
        with self.assertRaises(ValueError):
            validate(rows, roster, old, [{"x"}, {"u"}, {"y"}], allowed, fixed, 1, False)

    def test_global_exchange(self):
        roster, states = case()
        roster["v"]["class_name"] = "Dent"
        rows = [make_batch(1, {"v": 0, "x": 1}, ["v"]),
                make_batch(2, {"u": 0, "w": 1}, ["u", "w"]), make_batch(3, {"u": 0}, ["u"])]
        old, _, _, allowed, fixed = stock(roster, states, rows)
        p = Allocation(roster, rows, old, allowed, fixed, 1)
        self.assertEqual(p.strict(), old)
        result = p.global_once()
        self.assertEqual(result, [{"v", "x"}, {"w"}, {"u"}])
        self.assertEqual(validate(rows, roster, old, result, allowed, fixed, 1, False)["step_delta"], 2)
        with self.assertRaises(ValueError):
            validate(rows, roster, old, result, allowed, fixed, 1, True)

    def test_same_source_slot_cost(self):
        roster, states = case()
        rows = [make_batch(1, {"u": 0, "v": 0, "x": 1}, ["u", "v"]),
                make_batch(2, {"u": 0}, ["u"])]
        old, _, _, allowed, fixed = stock(roster, states, rows)
        assessor = Allocation(roster, rows, old, allowed, fixed, 1)
        self.assertEqual(assessor.strict(), old)
        with self.assertRaises(ValueError):
            validate(rows, roster, old, [{"x", "v"}, {"u"}], allowed, fixed, 1, True)


if __name__ == "__main__":
    unittest.main()
