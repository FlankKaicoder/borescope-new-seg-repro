"""CPU contract checks for native V2 wiring using synthetic data."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools.exp18.common import digest, sha256, write_json_exclusive
from tools.exp18 import formal_v2 as runtime
from tools.exp18.formal_v2_cache import V2PreparedCursor, packet_fingerprint
from tools.exp18.formal_v2_outputs import SummaryStats, last_v2, validator_arguments
from tools.exp18.native_adapter import PACKET_SCHEMA
from tools.exp18.checkpoint import state_hash
from tools.exp18.protocol import require_operation
from tools.exp18.storage_assets import EpochPacketCache
from tools.exp18.storage_journal import attempt_id
from tools.exp18.storage_v2 import relative_receipt, verify_validation
from tools.exp18.replay import tensor_summary
from tools.exp17.engineering.augmentation import array_sha

REPO = Path(__file__).resolve().parents[3]


def owned():
    path = REPO / "private_assets" / "exp18_v2_wiring_cpu" / attempt_id()
    path.mkdir(parents=True)
    return path.resolve()


class FakeMatching:
    sha256 = "b" * 64

    def to_dict(self):
        return {"a_rows": [0]}


class FakeTrace:
    def compact_record(self):
        return {"sample": 7}


def fake_authority(root):
    a = object.__new__(runtime.FormalAuthority)
    a.shared, a.arms = runtime.collect_plan(REPO)
    a.validated = True
    a.root = root
    a.sizing = runtime.sizing_for()
    a.workspace_reserve = a.sizing["workspace_reserve"]
    for name in a.arms:
        a.arms[name]["output"] = str(root / name)
    a.document = {"execution_id": "a"*32, "implementation_source_sha256": "b"*64}
    a.sha = "c"*64
    a.origin_document, a.origin_sha = a.document, a.sha
    a.continuation = None
    return a


class FormalWiringTests(unittest.TestCase):
    def test_frozen_config_and_no_authorized_entry(self):
        a = fake_authority(owned())
        self.assertEqual(a.protocol("a1_true")["lambda_state"], 10.198122024536133)
        self.assertIsNone(a.protocol("j1")["lambda_state"])
        require_operation("train", a.protocol("j1"))
        with self.assertRaisesRegex(ValueError, "authority required"):
            require_operation("train", dict(a.protocol("j1")))
        with self.assertRaisesRegex(ValueError, "operation"):
            require_operation("test", a.protocol("j1"))
        p = a.protocol("a1_true")
        p["train"]["batch"] = 16
        with self.assertRaisesRegex(ValueError, "immutable scientific"):
            require_operation("train", p)
        code = """import sys
from tools.exp18.formal_v2 import main
for args in (['train'], ['arm-worker','j1'], ['cache-worker','unused']):
    try:
        main(args)
    except ValueError as exc:
        assert 'execution approval is required' in str(exc)
    else:
        raise AssertionError('Unapproved worker was dispatched')
assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-S", "-c", code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_module_entry_uses_the_imported_authority_type(self):
        import runpy
        import warnings

        authority = fake_authority(owned())

        def inspect_entry():
            require_operation("train", authority.protocol("j1"))
            return 0

        with patch.object(runtime, "main", side_effect=inspect_entry), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="runpy")
            with self.assertRaises(SystemExit) as exit_code:
                runpy.run_module(runtime.__name__, run_name="__main__")
        self.assertEqual(exit_code.exception.code, 0)

    def test_arm_worker_wires_real_v2_components_with_a_toy_adapter(self):
        from tools.exp18.formal_v2_cache import NativePacketProvider
        from tools.exp18.formal_v2_outputs import NativeValidation
        base = owned()
        authority = fake_authority(base)
        runtime.assert_owner(base, authority, create=True)
        setups = []

        class Toy:
            def __init__(self, _cfg, protocol, bindings, output, **options):
                self.protocol, self.bindings, self.output = protocol, bindings, output
                self.arm, self.closed = options["arm"], False
                setups.append(self)
                self.output.mkdir()
                self.v2 = options["v2"]

            def close(self):
                self.closed = True

        def v2_executor(factory, protocol, bindings, root, journal, repository, *, resume):
            bridge = factory()
            self.assertFalse(resume)
            self.assertIsInstance(bridge.packet_provider, NativePacketProvider)
            self.assertIsInstance(bridge.validation, NativeValidation)
            self.assertIs(bridge.last_export.func, last_v2)
            self.assertEqual(bridge.validation.frozen["prediction_dump"], runtime.VAL_OUTPUT)
            self.assertEqual(repository.max_bytes, authority.sizing["checkpoint_bytes"])
            self.assertEqual((journal.final_update, journal.interval), (4200,105))
            self.assertTrue(root.is_relative_to(base))
            self.assertEqual(bindings, authority.bindings("j1"))
            journal.rows.append({"event": "TRAIN_COMPLETE", "fields": {"endpoints": {}}, "sha256": "e"*64})
            journal.best[4200] = {}
            return {"status":"NATIVE_COMPLETE", "updates":4200, "validation_jobs":160,
                    "permanent_checkpoints":[0,2100,4200]}

        with (patch.object(authority, "check_capacity"), patch.object(authority, "native_config", return_value={}),
              patch("tools.exp18.fp32_j1_diagnostic.configure_j1_workspace", new=lambda p: p.mkdir()),
              patch("tools.exp18.guards.configure_tensor_ipc"),
              patch("tools.exp18.native_adapter.NativeAdapter", new=Toy),
              patch("tools.exp18.native_v2_bridge.run_native_v2", new=v2_executor)):
            runtime.run_arm(authority, "j1", resume=False)
        self.assertTrue(setups[0].v2 and setups[0].closed)
        self.assertEqual(json.loads((base / "j1" / "DONE.json").read_bytes())["updates"],4200)

    def test_continuation_keeps_original_run_and_j1_bindings(self):
        a = fake_authority(owned())
        runtime.assert_owner(a.root, a, create=True)
        original_j1 = a.bindings("j1")
        a.document = {**a.document, "implementation_source_sha256": "d"*64}
        a.sha = "e"*64
        a.continuation = {"arm": "j1"}
        runtime.assert_owner(a.root, a, create=False)
        self.assertEqual(a.bindings("j1"), original_j1)
        self.assertNotEqual(a.active_evaluator_sha256, original_j1["evaluator_sha256"])
        self.assertEqual(a.active_evaluator_sha256, a.bindings("a1_true")["evaluator_sha256"])
        self.assertEqual(a.bindings("a1_true")["approval_sha256"], a.sha)

    def test_summary_storage_fits_project_quota(self):
        a = fake_authority(owned())
        s = a.sizing
        self.assertEqual(s["val_summary_bytes"], 480 * 64 * 1024)
        self.assertEqual(s["required_bytes"], s["workspace_payload_bytes"] + s["workspace_reserve"])
        with patch.object(runtime, "available", return_value=44_918_054_912):
            a.check_capacity(fresh=True)
        with patch.object(runtime, "available", return_value=s["required_bytes"] - 1):
            with self.assertRaisesRegex(ValueError, "Project storage capacity"):
                a.check_capacity(fresh=True)

    def test_stage_cache_rotates_and_reopens_verified_bytes(self):
        root = owned()
        bindings = {"arm_id": "a1_shuffled"}
        cache = EpochPacketCache(root, bindings, maximum_epoch_bytes=512)
        old_dir = None
        copies = {}
        for epoch in range(3):
            buffers = [f"epoch={epoch},batch={i}".encode() for i in range(21)]
            expected = [digest(list(wire)) for wire in buffers]
            def stage(folder):
                rows = []
                for i, wire in enumerate(buffers):
                    path = folder / f"batch_{i:03d}.packet"
                    path.write_bytes(wire)
                    rows.append({**relative_receipt(folder, path), "content_sha256": expected[i]})
                return rows
            directory, manifest = cache.open_or_build(epoch, expected, stage=stage)
            copies[epoch] = directory, manifest, expected
            if epoch == 0:
                old_dir = directory
        self.assertTrue((old_dir / "retire_commit.json").is_file())
        self.assertTrue((old_dir / "manifest.json").is_file())
        self.assertFalse(list(old_dir.glob("*.packet")))
        self.assertEqual(sum(1 for _ in root.glob("*/*.packet")), 42)
        reopened = EpochPacketCache(root, bindings, maximum_epoch_bytes=512)
        directory, manifest, expected = copies[1]
        def forbidden(_):
            self.fail("A live cache epoch was needlessly rebuilt")
        self.assertEqual(reopened.open_or_build(1, expected, stage=forbidden), (directory, manifest))
        with self.assertRaisesRegex(ValueError, "content ledger"):
            reopened.open_or_build(1, ["fake"]*21, stage=forbidden)

    def test_cursor_authenticates_frozen_identity_and_normal_tensor(self):
        root = owned()
        authority = fake_authority(root)
        bind = authority.bindings("a1_shuffled")
        model_input = torch.full((1, 3, 4, 4), .5)
        mask = torch.ones((1, 2, 2), dtype=torch.uint8)
        prepared = SimpleNamespace(plan=FakeMatching(), batch={"j2_replay": [FakeTrace()]}, normal_images=model_input,
            normal_masks=mask, replay_records=[{"n_slot": 0, "N_float32_tensor": tensor_summary(model_input[0]),
                                              "mask_sha256": array_sha(mask[0].numpy())}])
        packet = {"schema": PACKET_SCHEMA, "epoch": 0, "batch_index": 0, "bindings": bind,
                  "prepared": prepared, "matching_sha256": prepared.plan.sha256, "native": {"step": 1}}
        path = root / "batch_000.packet"
        torch.save(packet, path)
        row = {**relative_receipt(root, path), "content_sha256": packet_fingerprint(packet)}
        manifest = {"bindings": digest(bind), "epoch": 0, "packets": [row] * 21}
        write_json_exclusive(root / "manifest.json", manifest)
        self.assertEqual(V2PreparedCursor(root, manifest, bind, protocol=authority.protocol("a1_shuffled")).next_batch()["native"],
                         {"step": 1})
        # Keep the semantic metadata and vary only the intact serialized N bytes.
        altered = owned()
        prepared.normal_images.zero_()
        changed = altered / "batch_000.packet"
        torch.save(packet, changed)
        manifest["packets"][0] = {**relative_receipt(altered, changed), "content_sha256": row["content_sha256"]}
        write_json_exclusive(altered / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "N tensor bytes differ"):
            V2PreparedCursor(altered, manifest, bind, protocol=authority.protocol("a1_shuffled")).next_batch()

    def test_same_pass_summary_recomputes_fixed_counts_and_keeps_only_metrics(self):
        root = owned()
        shared, _ = runtime.collect_plan(REPO)
        self.assertEqual([validator_arguments(shared["VAL"], mode)["conf"] for mode in ("STANDARD", "FIXED")], [.001, .25])
        for mode in ("STANDARD", "FIXED"):
            args = validator_arguments(shared["VAL"], mode)
            self.assertEqual((args["split"], args["half"], args["save_json"], args["save_txt"], args["cache"], args["max_det"]),
                             ("val", False, False, False, False, 300))
        labels = {"image": {"areas": np.array([.001, .03])}, "empty": {"areas": np.array([])}}
        results = []
        for mode in ("STANDARD", "FIXED"):
            summary = SummaryStats(labels, .25)
            confidence = np.array([.10, .80, .70])
            cls = np.array([0, 0, 1])
            mask_iou = np.array([[.95, .70, .2], [.1, .1, .2]])
            box_iou = np.array([[.95, .70, .9], [.1, .1, .6]])
            retained = confidence >= validator_arguments(shared["VAL"], mode)["conf"]
            summary.add("image", {"cls": cls[retained], "conf": confidence[retained]}, {"cls": np.array([0, 1])},
                        gt_ordinals=[0, 1], mask_iou=mask_iou[:, retained], box_iou=box_iou[:, retained])
            summary.add("empty", {"cls": np.array([]), "conf": np.array([])}, {"cls": np.array([])},
                        gt_ordinals=[], mask_iou=np.empty((0, 0)), box_iou=np.empty((0, 0)))
            results.append(summary.report())
        self.assertEqual(results[0], results[1])
        result = results[0]
        counts = result["fixed_counts"]["overall"]
        self.assertEqual((counts["mask_tp"], counts["mask_fp"], counts["mask_fn"]), (1, 1, 1))
        self.assertEqual((counts["box_tp"], counts["box_fp"], counts["box_fn"]), (2, 0, 0))
        self.assertEqual(result["size_recall"]["overall"]["tiny"]["mask_recall"], 1.)
        self.assertEqual(result["size_recall"]["overall"]["large"]["mask_recall"], 0.)
        binding = {"step": 105, "epoch": 5, "role": "MASTER", "mode": "STANDARD",
                   "checkpoint_sha256": "c"*64, "evaluator_sha256": "d"*64}
        evaluation = {**result, "schema": "EXP18_VAL_METRICS_V1", "images": 154, "instances": 296, "per_class": [{}]*7}
        report = root / "validation_005_MASTER_STANDARD.json"
        write_json_exclusive(report, {"binding": binding, "evaluation": evaluation})
        record = {"step": 105, "job": "MASTER_STANDARD", "checkpoint_sha256": "c"*64,
                  "evaluator_sha256": "d"*64, "artifact": relative_receipt(root, report)}
        verify_validation(root, record, formal=True)
        self.assertNotIn("prediction_manifest", evaluation)
        self.assertEqual(list(root.iterdir()), [report])
        self.assertLess(report.stat().st_size, 64 * 1024)

    def test_formal_val_calls_one_synthetic_pass_and_keeps_only_summary(self):
        from contextlib import nullcontext
        from importlib.util import find_spec
        from tools.exp18.formal_v2_outputs import NativeValidation

        if find_spec("ultralytics") is None:
            self.skipTest("Pinned validator dependency is covered on Linux")
        root = owned()
        authority = fake_authority(root)
        frozen = authority.shared["VAL"]
        frozen["val_metadata"] = {**frozen["val_metadata"], "images": 1, "expected_instances": 1}
        labels = {"synthetic": {"areas": np.array([.01])}}
        calls = []

        def factory(_protocol, summary, *, expected_labels, cache_directory):
            self.assertEqual(expected_labels, labels)
            self.assertEqual(cache_directory, root)

            class ToyValidator:
                def __init__(self, *, save_dir, args):
                    self.args = args
                    self.seen = 1
                    self.dataloader = None
                    metric = SimpleNamespace(ap_class_index=[0], ap=[.3], map=.3, mp=.5, mr=.7)
                    self.metrics = SimpleNamespace(box=metric, seg=metric, nt_per_class=np.array([1, 0, 0, 0, 0, 0, 0]))

                def __call__(self, *, model):
                    calls.append((model, self.args["conf"]))
                    pred = {"conf": np.array([.8]), "cls": np.array([0])}
                    summary.add("synthetic", pred, {"cls": np.array([0])}, gt_ordinals=[0],
                                mask_iou=np.array([[.9]]), box_iou=np.array([[.9]]))
                    return {"metric": .3}
            return ToyValidator

        with (patch("tools.exp18.validation.make_observed_validator", side_effect=factory),
              patch("tools.exp18.formal_v2_outputs.frozen_val_labels", return_value=labels)):
            evaluator = NativeValidation(authority.protocol("j1"), frozen, root, SimpleNamespace(val_reads=nullcontext))
            clone = object()
            for mode, conf in (("STANDARD", .001), ("FIXED", .25)):
                summary = evaluator(clone, epoch=5, role="MASTER", mode=mode)
                self.assertEqual(summary["configuration"]["conf"], conf)
                self.assertEqual(summary["per_class"][0]["mask_ap50_95"], .3)
                self.assertEqual(summary["mask_precision"], .5)
                self.assertEqual(summary["fixed_counts"]["overall"]["mask_tp"], 1)
        self.assertEqual(calls, [(clone, .001), (clone, .25)])
        self.assertEqual(list(root.iterdir()), [])

    def test_native_val_releases_workers_on_repeated_passes_and_failure(self):
        import os
        from contextlib import nullcontext
        from importlib.util import find_spec
        from tools.exp18.formal_v2_outputs import NativeValidation

        if os.name != "posix" or find_spec("ultralytics") is None:
            self.skipTest("Pinned multiprocessing regression runs on Linux")
        from torch.utils.data import TensorDataset
        from ultralytics.data.build import InfiniteDataLoader

        root = owned()
        authority = fake_authority(root)
        frozen = authority.shared["VAL"]
        frozen["val_metadata"] = {**frozen["val_metadata"], "images": 1, "expected_instances": 1}
        labels = {"synthetic": {"areas": np.array([.01])}}
        pools, loaders = [], []

        def factory(_protocol, summary, **_kwargs):
            class ToyValidator:
                def __init__(self, *, save_dir, args):
                    self.dataloader = None
                    self.worker_count = args["workers"]
                    self.seen = 1
                    metric = SimpleNamespace(ap_class_index=[0], ap=[.3], map=.3, mp=.5, mr=.7)
                    self.metrics = SimpleNamespace(box=metric, seg=metric, nt_per_class=np.array([1, 0, 0, 0, 0, 0, 0]))

                def __call__(self, *, model):
                    data = TensorDataset(torch.arange(2))
                    self.dataloader = InfiniteDataLoader(data, batch_size=1, num_workers=self.worker_count)
                    loaders.append(self.dataloader)
                    pools.append(tuple(self.dataloader.iterator._workers))
                    for _ in self.dataloader:
                        if model == "fail":
                            raise RuntimeError("Synthetic evaluation failed")
                    summary.add("synthetic", {"conf": np.array([.8]), "cls": np.array([0])},
                                {"cls": np.array([0])}, gt_ordinals=[0],
                                mask_iou=np.array([[.9]]), box_iou=np.array([[.9]]))
                    return {"metric": .3}
            return ToyValidator

        def assert_stopped():
            self.assertEqual(len(pools[-1]), 2)
            self.assertTrue(all(not worker.is_alive() and worker.exitcode == 0 for worker in pools[-1]))

        with (patch("tools.exp18.validation.make_observed_validator", side_effect=factory),
              patch("tools.exp18.formal_v2_outputs.frozen_val_labels", return_value=labels)):
            evaluator = NativeValidation(authority.protocol("j1"), frozen, root, SimpleNamespace(val_reads=nullcontext))
            for epoch in (5, 10):
                for role in ("MASTER", "EMA"):
                    for mode in ("STANDARD", "FIXED"):
                        evaluator("ok", epoch=epoch, role=role, mode=mode)
                        assert_stopped()
            with self.assertRaisesRegex(RuntimeError, "Synthetic evaluation failed"):
                evaluator("fail", epoch=15, role="MASTER", mode="STANDARD")
            assert_stopped()
        self.assertEqual(len(pools), 9)

    def test_pinned_observer_scans_labels_without_writing_a_cache(self):
        from importlib.util import find_spec
        from tools.exp18.validation import make_observed_validator

        if find_spec("ultralytics") is None:
            self.skipTest("Pinned validator dependency is covered on Linux")
        import cv2
        from ultralytics.cfg import get_cfg
        from tools.exp14.a11_full_eval import polygon_metadata
        from tools.exp18.data import CLASSES

        root = owned()
        image = root / "images" / "val" / "synthetic.png"
        label = root / "labels" / "val" / "synthetic.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        self.assertTrue(cv2.imwrite(str(image), np.zeros((32, 48, 3), dtype=np.uint8)))
        label.write_text("0 .1 .1 .2 .1 .2 .2 .1 .2\n1 .3 .3 .7 .3 .7 .7 .3 .7\n", encoding="utf-8")
        labels = {str(image): {**polygon_metadata(label, 48, 32), "dimensions": (48, 32)}}
        kind = make_observed_validator(fake_authority(root).protocol("j1"), SummaryStats(labels, .25),
                                       expected_labels=labels, cache_directory=root)
        observer = object.__new__(kind)
        observer.args = get_cfg(overrides={"task": "segment", "imgsz": 64, "cache": False,
                                          "overlap_mask": True, "mask_ratio": 4})
        observer.stride = 32
        observer.data = {"names": dict(enumerate(CLASSES)), "channels": 3}
        dataset = observer.build_dataset(str(image.parent), batch=1)
        self.assertEqual(dataset[0]["exp18_gt_order"], (1, 0))
        self.assertFalse(list(root.rglob("*.cache")))

    def test_pinned_observer_counts_native_empty_prediction(self):
        from importlib.util import find_spec
        from tools.exp18.validation import make_observed_validator

        if find_spec("ultralytics") is None:
            self.skipTest("Pinned validator dependency is covered on Linux")
        root = owned()
        image = root / "synthetic.txt"
        image.touch(exist_ok=False)
        labels = {str(image): {"classes": np.array([0]), "areas": np.array([.01])}}
        stats = SummaryStats(labels, .25)
        cls = make_observed_validator(fake_authority(root).protocol("j1"), stats, expected_labels=labels, cache_directory=root)
        observer = object.__new__(cls)
        observer.args = SimpleNamespace(overlap_mask=True, single_cls=False, plots=False)
        observer.device = torch.device('cpu')
        observer.niou, observer.process, observer.seen = 10, None, 0
        observed = []
        observer.metrics = SimpleNamespace(update_stats=observed.append)
        batch = {"img": torch.empty((1, 3, 8, 8)), "cls": torch.tensor([[0.]]), "batch_idx": torch.tensor([0]),
                 "bboxes": torch.tensor([[.5, .5, .5, .5]]), "masks": torch.ones((1, 2, 2)),
                 "ori_shape": [(8, 8)], "ratio_pad": [((1., 1.), (0., 0.))], "im_file": [str(image)],
                 "exp18_gt_order": [(0,)]}
        empty = {"cls": torch.empty(0), "conf": torch.empty(0),
                 "bboxes": torch.empty((0, 4)), "masks": torch.empty((0, 2, 2))}
        observer.update_metrics([empty], batch)
        self.assertEqual(observer.seen, 1)
        self.assertEqual(observed[0]["tp_m"].shape, (0, 10))
        report = stats.report()
        self.assertEqual(report["fixed_counts"]["overall"]["mask_fn"], 1)
        self.assertEqual(report["size_recall"]["overall"]["medium"]["mask_recall"], 0.)
        self.assertEqual(list(root.iterdir()), [image])

    def test_last_exports_both_roles_and_refuses_conflicting_endpoint(self):
        root = owned()
        (root / "artifacts").mkdir()
        bindings = {"arm_id":"a1_true"}
        master = {"model.0.weight":torch.ones(1),"state_head.weight":torch.ones(1),
                  "region_projection.weight":torch.ones(1)}
        ema = {"model.0.weight": torch.full((1,), 2.)}
        record = {"bindings":bindings,"position":{"global_update":4200},"state":master,
                  "ema":{"state":ema},"model_config":{"nc":7},"class_names":{0:"Burn"}}
        spec = {"step":4200,"receipt":{"state_sha256":state_hash(record), "sha256":"d"*64},
                "role_state_sha256":{"MASTER":state_hash(master),"EMA":state_hash(ema)}}
        receipts = last_v2(root,spec,record,bindings=bindings,max_bytes=64*1024)
        for role in ("MASTER","EMA"):
            path = root / "artifacts" / receipts[role]["file"]
            output = torch.load(path,map_location="cpu",weights_only=True)
            self.assertEqual(list(output["state"]),["model.0.weight"])
            self.assertEqual(receipts[role]["sha256"],sha256(path))
            self.assertEqual(float(output["state"]["model.0.weight"]),1. if role=="MASTER" else 2.)
        self.assertEqual(last_v2(root,spec,record,bindings=bindings,max_bytes=64*1024),receipts)
        with self.assertRaisesRegex(ValueError, "exact E200"):
            last_v2(root,{**spec,"step":2100},record,bindings=bindings,max_bytes=64*1024)
