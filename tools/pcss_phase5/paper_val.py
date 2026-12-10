"""Rerun the authenticated MASTER Best on frozen VAL for aggregate paper curves."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
import os
from pathlib import Path
from unittest.mock import patch

from tools.exp18 import formal_v2_outputs, validation
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.pcss_v04 import pilot_report, pilot_run, pilot_val
from .eval import ARMS, DENSE, END_TO_END, EVALUATOR_SHA256, endpoint_selection, frozen_evaluator, select_prediction_view
from .export import native_role


ROLE = "MASTER"
JOB = "MASTER_STANDARD"
CURVES = ("PR", "F1", "precision", "recall")
CONFUSION_CONF = .001
CONFUSION_IOU = .45


class PaperIO(pilot_run.PilotIO):
    def __init__(self, output, frozen, arm_root):
        super().__init__(output, frozen)
        self.arm_root = arm_root
        self.receipt_path = None

    @contextmanager
    def archived_receipt(self, reference, directory, epoch):
        require(self.receipt_path is None and directory in ("val", "val_e2e") and epoch in range(5, 201, 5),
                "Expected one registered archived Standard receipt")
        relative = f"{directory}/validation_{epoch:03d}_{JOB}.json"
        path = self.arm_root / relative
        require(reference["file"] == relative and path.resolve(strict=True) == path and path.is_file(),
                "Archived Standard receipt must be the exact canonical file")
        self.receipt_path = path
        try:
            yield
        finally:
            self.receipt_path = None

    def _read(self, value):
        if isinstance(value, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(value))
            resolved = path.resolve()
            parts = {part.casefold() for candidate in (path, resolved) for part in candidate.parts}
            require(not parts & {"train", "training", "test", "testing"},
                    "The aggregate paper replay opens frozen VAL only")
            archived = any(candidate.is_relative_to(self.arm_root / directory)
                           for candidate in (path, resolved) for directory in ("val", "val_e2e"))
            if archived:
                require(path == resolved == self.receipt_path, "Read only the selected archived Standard receipt in its scope")
                self.cpu.check_read(path)
                return
        super()._read(value)


def val_plan(protocol):
    frozen = dict(pilot_report.read_json(protocol)["VAL"])
    frozen["prediction_dump"] = "summary_metrics_only"
    frozen.pop("same_pass_writer", None)
    return frozen, frozen_evaluator(frozen)


def select_best(arm_root, formal_exit, view, evaluator, guard=None):
    arm = arm_root.name
    require(arm in ARMS and view in (DENSE, END_TO_END), "Expected a registered Phase 5 arm and prediction view")
    terminal_path = arm_root / "DONE.json"
    terminal = pilot_report.read_json(terminal_path)
    close = pilot_report.read_json(formal_exit)
    require(close["terminal_file"] == "DONE.json" and close["terminal_sha256"] == sha256(terminal_path)
            and close["arm"] == arm and close["returncode"] == 0 and close["status"] == terminal["status"] == "TRAIN_COMPLETE"
            and (terminal["arm"], terminal["stage"], terminal["seed"], terminal["effective_updates"],
                 terminal["val_passes"], terminal["TEST"], terminal["amp_skips"]) == (arm, "formal", 42, 4200, 160, 0, 0),
            "Best selection requires a closed, independently bound formal arm")
    start = pilot_report.read_json(arm_root / "START.json")
    binding = start["bindings"]
    require(start["arm"] == binding["arm_id"] == arm and start["stage"] == binding["stage"] == "formal"
            and binding["prediction_view"] == DENSE and start["evaluator_sha256"] == EVALUATOR_SHA256,
            "Formal arm or its primary evaluator identity differs")
    endpoint = terminal["endpoint"]
    checkpoint, dense_ref = endpoint_selection(endpoint, ROLE, "BEST")
    epoch = checkpoint["epoch"]
    require(epoch in range(5, 201, 5) and endpoint["best"][ROLE]["epoch"] == epoch,
            "Selected formal Best checkpoint is outside the accepted schedule")
    pilot_report.validate_checkpoint(checkpoint, arm_root, epoch=epoch, verify_binary=True)

    def check(reference, expected_binding, directory):
        scoped = guard.archived_receipt(reference, directory, epoch) if guard else nullcontext()
        with scoped:
            path = pilot_report.receipt_path(arm_root, reference)
            require(path.parent == arm_root / directory, "Selected VAL pass escaped its registered output directory")
            document = pilot_report.read_json(path)
        require(document["evaluator"] == evaluator, "Selected VAL evaluator differs from the sealed paper replay")
        metrics = pilot_report.validate_val(document, checkpoint, epoch, JOB, expected_binding)
        return document, metrics

    primary, metrics = check(dense_ref, binding, "val")
    fitness = endpoint["best"][ROLE]["fitness"]
    require(fitness == metrics["box_map"] + metrics["mask_map"], "Selected Best Fitness does not match its receipt")
    reference = dense_ref
    if view == END_TO_END:
        reference = terminal["e2e_endpoints"][ROLE]["BEST"][JOB]
        e2e = {**binding, "prediction_view": END_TO_END, "same_checkpoint_dense_standard_receipt_sha256": dense_ref["sha256"]}
        primary, _ = check(reference, e2e, "val_e2e")
    return checkpoint, dense_ref, reference, primary


def copy_metrics(metrics):
    import numpy as np

    classes = np.asarray(metrics.box.ap_class_index, dtype=np.int64)
    support = np.asarray(metrics.nt_per_class, dtype=np.int64)
    require(np.array_equal(classes, metrics.seg.ap_class_index) and classes.tolist() == list(range(len(pilot_val.CLASSES)))
            and support.shape == classes.shape and int(support.sum()) == 296, "Paper curves lost the frozen class population")
    output = {}
    for domain, metric in (("Box", metrics.box), ("Mask", metrics.seg)):
        require(len(metric.curves_results) == len(CURVES), "The native metric did not produce the four curves")
        for name, (x, y, xlabel, ylabel) in zip(CURVES, metric.curves_results, strict=True):
            x, y = np.array(x, copy=True), np.array(y, copy=True)
            require(x.shape == (1000,) and y.shape == (len(classes), len(x))
                    and np.array_equal(x, np.linspace(0, 1, 1000)) and np.isfinite(y).all()
                    and (y >= 0).all() and (y <= 1 + 1e-12).all(), "Native curve grid or range differs")
            output[domain, name] = (x, y, xlabel, ylabel)
    return output, support.tolist()


def one_pass(graph, frozen, output, guard, epoch, view):
    import numpy as np
    import torch

    token = object()
    original_factory = validation.make_observed_validator
    captured = []
    scratch = output / "runtime"

    def authorize(operation, presented):
        require(operation == "evaluate" and presented is token, "Expected the one exact Best VAL job")

    def observe(*args, **kwargs):
        base = original_factory(*args, **kwargs)

        class PaperValidator(base):
            def init_metrics(self, model):
                super().init_metrics(model)
                require(self.end2end is (view == END_TO_END) and self.confusion_matrix_conf == CONFUSION_CONF
                        and not self.args.plots and not self.args.visualize,
                        "Native validator selected a different view or a raw-image plot mode")

            def update_metrics(self, preds, batch):
                # The native reducer updates the box confusion matrix only when this flag is set.
                self.args.plots = True
                try:
                    return super().update_metrics(preds, batch)
                finally:
                    self.args.plots = False

            def get_stats(self):
                result = super().get_stats()
                matrix = np.array(self.confusion_matrix.matrix, copy=True)
                captured.append((pilot_val._native_metric_details(self.metrics), copy_metrics(self.metrics), matrix))
                return result

        return PaperValidator

    with (patch.object(formal_v2_outputs, "require_operation", authorize),
          patch.object(validation, "require_operation", authorize),
          patch.object(validation, "make_observed_validator", observe),
          torch.no_grad()):
        runner = formal_v2_outputs.NativeValidation(token, frozen, scratch, guard)
        metrics = runner(select_prediction_view(graph, view), epoch=epoch, role=ROLE, mode="STANDARD")
    require(len(captured) == 1, "Expected exactly one frozen VAL reduction")
    details, (curves, support), matrix = captured[0]
    require(matrix.shape == (len(support) + 1, len(support) + 1) and np.isfinite(matrix).all()
            and (matrix >= 0).all() and (matrix == matrix.astype(np.int64)).all()
            and matrix[:, :-1].sum(axis=0).tolist() == support, "Native box confusion population differs")
    return pilot_val._enrich(metrics, details), curves, support, matrix.astype(np.int64)


def write_assets(output, curves, support, matrix):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = pilot_val.CLASSES
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#5D4C35")
    with (output / "val_curves.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("domain", "curve", "iou", "class_id", "class", "gt", "x_label", "x", "y_label", "y"))
        for (domain, name), (x, y, xlabel, ylabel) in curves.items():
            for idx, (label, count, class_curve) in enumerate(zip(classes, support, y, strict=True)):
                writer.writerows((domain, name, .50, idx, label, count, xlabel, a, ylabel, b)
                                 for a, b in zip(x, class_curve, strict=True))
            writer.writerows((domain, name, .50, "", "Macro mean", sum(support), xlabel, a, ylabel, b)
                             for a, b in zip(x, y.mean(axis=0), strict=True))
    labels = (*classes, "Background")
    with (output / "val_box_confusion.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("predicted_class", "true_class", "count", "column_fraction"))
        totals = matrix.sum(axis=0)
        for i, predicted in enumerate(labels):
            for j, actual in enumerate(labels):
                count = int(matrix[i, j])
                writer.writerow((predicted, actual, count, count / int(totals[j]) if totals[j] else ""))

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    def save(figure, name):
        for extension in ("png", "pdf"):
            with (output / f"{name}.{extension}").open("xb") as stream:
                figure.savefig(stream, format=extension, dpi=240)
        plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for row, domain in zip(axes, ("Box", "Mask"), strict=True):
        for axis, curve in zip(row, ("PR", "F1"), strict=True):
            x, y, xlabel, ylabel = curves[domain, curve]
            for color, label, values in zip(palette, classes, y, strict=True):
                axis.plot(x, values, color=color, label=label, linewidth=1.3)
            axis.plot(x, y.mean(axis=0), color="#202124", label="Macro mean", linewidth=2.3, linestyle="--")
            axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=xlabel, ylabel=ylabel, title=f"{domain} {curve} at IoU 0.50")
            axis.grid(alpha=.22)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    save(figure, "val_pr_f1")

    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    totals = matrix.sum(axis=0)
    fractions = np.divide(matrix, totals, out=np.zeros(matrix.shape, dtype=float), where=totals != 0)
    image = axis.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        if value:
            color = "white" if fractions[row, col] >= .55 else "#202124"
            axis.text(col, row, str(value), ha="center", va="center", color=color, fontsize=8)
    axis.set(xlabel="True class", ylabel="Predicted class", title="Native box confusion on VAL")
    axis.set_xticks(range(len(labels)), labels, rotation=38, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    figure.colorbar(image, ax=axis, label="Fraction of true class")
    save(figure, "val_box_confusion")


def produce(args):
    # Load the pinned operator library before opening the VAL-only I/O guard.
    # torchvision imports PyTorch's testing helpers, which are package code.
    import torchvision

    output = args.output.absolute()
    arm = args.arm_root.resolve(strict=True)
    exit_path = (args.formal_exit or arm.parent.parent / f"FORMAL_EXIT_{arm.name}.json").resolve(strict=True)
    protocol = args.frozen_protocol.resolve(strict=True)
    require(output.parent.resolve(strict=True) == output.parent and not output.exists() and not output.is_symlink()
            and not output.is_relative_to(arm.parent.parent)
            and not any(path.is_relative_to(output) for path in (exit_path, protocol)),
            "Use a fresh paper output independent of the formal run and the frozen VAL definition")
    output.mkdir()
    pilot_run.set_scratch(output)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    frozen, evaluator = val_plan(protocol)
    guard = PaperIO(output, frozen, arm)
    with guard.scope():
        from ultralytics.utils.torch_utils import init_seeds

        checkpoint, dense_ref, reference, sealed = select_best(arm, exit_path, args.view, evaluator, guard)
        init_seeds(42, deterministic=True)
        graph, artifact, native_state = native_role(arm, checkpoint, ROLE)
        graph.task = "segment"
        graph.cuda()
        metrics, curves, support, matrix = one_pass(graph, frozen, output, guard, checkpoint["epoch"], args.view)
        observed_sha = digest(metrics)
        original_sha = sealed["evaluation_sha256"]
        if observed_sha != original_sha:
            keys = sorted(key for key in metrics.keys() | sealed["evaluation"].keys()
                          if metrics.get(key) != sealed["evaluation"].get(key))
            write_json_exclusive(output / "PAPER_VAL_HOLD.json", {"status": "HOLD", "reason": "Formal VAL metrics differ",
                "comparison_fields": keys, "observed_sha256": observed_sha, "formal_sha256": original_sha,
                "source_checkpoint_sha256": checkpoint["sha256"], "role": ROLE, "view": args.view})
            raise ValueError(f"Exact Best VAL metrics differ in {', '.join(keys)}")
        for archived, directory in ((dense_ref, "val"), (reference, "val" if args.view == DENSE else "val_e2e")):
            with guard.archived_receipt(archived, directory, checkpoint["epoch"]):
                pilot_report.receipt_path(arm, archived)
        require(sha256(artifact) == checkpoint["sha256"]
                and guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0,
                "Protected checkpoint or VAL identity changed")
        write_assets(output, curves, support, matrix)
        write_json_exclusive(output / "PAPER_VAL.json", {"status": "PASS", "schema": "PCSS_PHASE5_PAPER_VAL_V1",
            "arm": arm.name, "seed": 42, "epoch": checkpoint["epoch"], "role": ROLE, "prediction_view": args.view,
            "split": "VAL", "train_accesses": 0, "TEST": 0, "val_passes": 1, "raw_val_imagery_written": False,
            "checkpoint_sha256": checkpoint["sha256"], "role_state_sha256": checkpoint["role_state_sha256"][ROLE],
            **native_state, "formal_exit_sha256": sha256(exit_path), "formal_standard_val_receipt_sha256": reference["sha256"],
            "dense_best_standard_receipt_sha256": dense_ref["sha256"], "evaluation_sha256": observed_sha,
            "evaluator_sha256": EVALUATOR_SHA256, "val_files_sha256": sealed["binding"]["val_files_sha256"],
            "images": metrics["images"], "instances": metrics["instances"], "box_map": metrics["box_map"],
            "mask_map": metrics["mask_map"], "curve_iou": .50, "class_support": support,
            "confusion": {"domain": "Box", "confidence_strictly_greater_than": CONFUSION_CONF,
                          "match_iou_strictly_greater_than": CONFUSION_IOU, "rows": "predicted", "columns": "true"}})
        with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
            for artifact in sorted(path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS"):
                stream.write(f"{sha256(artifact)}  {artifact.name}\n")
    return output / "PAPER_VAL.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-root", type=Path, required=True, help="Closed formal arm containing DONE and its endpoints")
    parser.add_argument("--formal-exit", type=Path, help="Exact wrapper receipt if restored from an arm archive")
    parser.add_argument("--frozen-protocol", type=Path, required=True, help="Historical formal_h200/protocol.json")
    parser.add_argument("--output", type=Path, required=True, help="Fresh isolated output")
    parser.add_argument("--view", choices=(DENSE, END_TO_END), default=DENSE)
    args = parser.parse_args()
    print(produce(args))


if __name__ == "__main__":
    main()
