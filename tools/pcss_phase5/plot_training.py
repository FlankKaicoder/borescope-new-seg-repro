"""Plot observed Phase 5 TRAIN trajectories from an authenticated report package."""
import argparse
from collections import defaultdict
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean
from textwrap import fill

from tools.exp18.common import require, sha256
from .eval import ARMS


COMPONENTS = ("box", "seg", "cls", "l1", "sem")
BRANCHES = ("o2m", "o2o")
JOINT = ("loss", "yolo_loss", "o2m_loss", "o2o_loss")
SCHEDULE = ("criterion_o2m", "criterion_o2o", *(f"lr_group_{i}" for i in range(3)))
FIELDS = (*JOINT, *SCHEDULE, *(f"{branch}_{kind}_loss" for branch in BRANCHES for kind in COMPONENTS))
STEPS_PER_EPOCH, HORIZON = 21, 4200


def read_archive(report):
    report = report.resolve(strict=True)
    require(report.name == "results" and report.parent.name == "extracted",
            "Use the verified Windows report's extracted/results directory")
    root = report.parent.parent
    receipt, index = (json.loads((root / name).read_bytes()) for name in ("VERIFIED.json", "INDEX_UPDATE.json"))
    inventory_file = root / "REMOTE_INVENTORY.json"
    require(receipt["status"] == "VERIFIED" and receipt["stage"] == "results" and index["status"] == "PUBLISHED"
            and receipt["sha256"] == index["sha256"] and sha256(inventory_file) == receipt["remote_inventory_sha256"],
            "Report archive/index receipt mismatch")
    require(Path(receipt["archive"]).name == receipt["archive"], "Unbound archive path")
    package = root / receipt["archive"]
    require(package.resolve(strict=True) == package and package.stat().st_size == receipt["archive_bytes"]
            and sha256(package) == receipt["sha256"], "Verified report archive bytes changed")
    inventory = json.loads(inventory_file.read_bytes())
    require(inventory["base"] == receipt["server_base"], "Report inventory names another server run")
    members = {row["member"]: row for row in inventory["members"]}
    require(len(members) == len(inventory["members"]) == receipt["member_count"], "Report inventory changed")

    def read(name):
        path = report / name
        record = members["results/" + name]
        require(path.resolve(strict=True) == path, f"Report member escaped: {name}")
        data = path.read_bytes()
        require(len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"],
                f"Report member differs from its verified archive: {name}")
        return data

    checksums = {}
    manifest = read("SHA256SUMS")
    for line in manifest.decode("utf-8-sig").splitlines():
        code, name = line.split("  ", 1)
        require(name not in checksums, f"Duplicated report manifest entry: {name}")
        checksums[name] = code
    summary, step_data = (read(name) for name in ("summary.json", "phase5_training_steps.csv"))
    for name, data in (("summary.json", summary), ("phase5_training_steps.csv", step_data)):
        require(hashlib.sha256(data).hexdigest() == checksums[name], f"Report SHA256SUMS differs: {name}")
    summary = json.loads(summary)
    require(summary["schema"] == "PCSS_PHASE5_ARCHITECTURE_COMPARISON_V1"
            and summary["status"] in ("COMPLETE", "PARTIAL") and set(summary["arms"]) == set(ARMS),
            "Unrecognized Phase 5 report")
    return summary, step_data, checksums["phase5_training_steps.csv"]


def number(value):
    x = float(value)
    require(math.isfinite(x), "Nonfinite TRAIN telemetry")
    return x


def aggregate(summary, raw):
    decision = summary["formal_training_decision"]
    require(decision and decision["status"] == "FROZEN", "No committed Phase 5 TRAIN telemetry")
    groups = defaultdict(list)
    counts = dict.fromkeys(ARMS, 0)
    schedules = {}
    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        arm = row["arm"]
        require(arm in ARMS and row["source_status"] == summary["arms"][arm]["status"],
                "TRAIN row does not belong to its declared arm status")
        counts[arm] += 1
        step, epoch = int(row["step"]), int(row["epoch"])
        epoch0, batch = divmod(step - 1, STEPS_PER_EPOCH)
        require((step, epoch, int(row["batch_index"])) == (counts[arm], epoch0 + 1, batch)
                and 1 <= step <= HORIZON, f"TRAIN chronology differs: {arm}/U{step}")
        metrics = {key: number(row[key]) for key in FIELDS}
        cadence = tuple(metrics[key] for key in SCHEDULE)
        require(schedules.setdefault(step, cadence) == cadence, f"Native weight or LR differs between arms at U{step}")
        active = int(row["active_rois"]) > 0
        require(not active or arm == "pcss" and row["pcss_loss"] != "", "Active PCSS step lacks its loss")
        metrics["supcon_contribution"] = float(decision["supcon"]) * number(row["supcon_loss"]) if row["supcon_loss"] else None
        metrics["pcss_contribution"] = float(decision["pcss"]) * number(row["pcss_loss"]) if active else None
        groups[arm, epoch].append(metrics)

    require(counts == {arm: row["steps"] for arm, row in summary["arms"].items()} and any(counts.values()),
            "TRAIN step table differs from the verified report summary")
    tracks = {arm: [] for arm in ARMS if counts[arm]}
    for (arm, epoch), rows in sorted(groups.items()):
        output = {"epoch": epoch, "updates": len(rows)}
        for key in (*FIELDS, "supcon_contribution", "pcss_contribution"):
            values = [row[key] for row in rows if row[key] is not None]
            output[key] = fmean(values) if values else None
        output["pcss_active_updates"] = sum(row["pcss_contribution"] is not None for row in rows)
        tracks[arm].append(output)
    return tracks


def render(output, summary, tracks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from tools.pcss_phase2.report_figures import style
    from .report_figures import COLORS

    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    states = [f"{arm.upper()} {summary['arms'][arm]['status']} ({summary['arms'][arm]['steps']:,}/{HORIZON:,})"
              for arm in tracks]
    absent = [arm.upper() for arm in ARMS if arm not in tracks]
    if absent:
        states.append("No updates for " + ", ".join(absent))
    status = " | ".join(["Incomplete", *states]) if summary["status"] == "PARTIAL" else "Seed42 | 21 updates per complete epoch"
    partial = [f"{arm.upper()} E{rows[-1]['epoch']}: {rows[-1]['updates']}/21 updates"
               for arm, rows in tracks.items() if rows[-1]["updates"] < STEPS_PER_EPOCH]
    caption = fill(status, width=88)
    if partial:
        caption += "\nPartial epoch: " + ", ".join(partial)
    extent = max(rows[-1]["epoch"] for rows in tracks.values())
    arm_handles = [Line2D([0], [0], color=COLORS[arm], label=arm.upper()) for arm in tracks]

    def panel(ax, key, dash="-"):
        drawn = False
        for arm, rows in tracks.items():
            values = [row[key] if row[key] is not None else math.nan for row in rows]
            if any(math.isfinite(x) for x in values):
                ax.plot([row["epoch"] for row in rows], values, color=COLORS[arm], linestyle=dash,
                        linewidth=1.25, marker="o" if len(rows) == 1 else None, markersize=3)
                drawn = True
        return drawn

    def finish(fig, axes, name, title, *, show_arms=True):
        for ax in axes.flat:
            style(ax)
            ax.set_xlabel("Epoch")
            ax.set_xlim(.75, max(1.25, extent + .25))
        fig.suptitle(title + "\n" + caption, fontsize=12)
        if show_arms:
            fig.legend(handles=arm_handles, loc="outside lower center", ncols=len(arm_handles), frameon=False)
        for extension in ("png", "pdf"):
            metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {"Software": "PCSS Phase 5"}
            with (output / f"{name}.{extension}").open("xb") as stream:
                fig.savefig(stream, format=extension, dpi=240, metadata=metadata)
        plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(13.7, 6.), sharex=True, sharey="col", layout="constrained", squeeze=False)
    names = {"box": "Box", "seg": "Mask", "cls": "Classification", "l1": "L1", "sem": "Semantic"}
    for line, branch in enumerate(BRANCHES):
        for ax, part in zip(axes[line], COMPONENTS, strict=True):
            panel(ax, f"{branch}_{part}_loss")
            if line == 0:
                ax.set_title(names[part])
        axes[line, 0].set_ylabel(f"{'One-to-many' if line == 0 else 'One-to-one'}\nMean loss")
    finish(fig, axes, "phase5_native_loss_components", "Native YOLO26 loss components | Mean of observed TRAIN updates")

    fig, axes = plt.subplots(2, 2, figsize=(10.9, 7.), sharex=True, layout="constrained", squeeze=False)
    panel(axes[0, 0], "loss")
    panel(axes[0, 0], "yolo_loss", "--")
    axes[0, 0].set_title("Joint (solid) and native YOLO (dashed)")
    panel(axes[0, 1], "o2m_loss")
    panel(axes[0, 1], "o2o_loss", "--")
    axes[0, 1].set_title("One-to-many (solid) and one-to-one (dashed)")
    for ax, key, title in ((axes[1, 0], "supcon_contribution", "Weighted SupCon | Recorded updates"),
                           (axes[1, 1], "pcss_contribution", "Weighted PCSS | Active ROI updates only")):
        if not panel(ax, key):
            ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title)
    for ax in axes.flat:
        ax.set_ylabel("Mean loss")
    finish(fig, axes, "phase5_joint_and_aux_losses", "Training objectives | Epoch means without smoothing")

    reference = max(tracks.values(), key=lambda rows: sum(row["updates"] for row in rows))
    epochs = [row["epoch"] for row in reference]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1), sharex=True, layout="constrained", squeeze=False)
    for name, key, color in (("One-to-many", "criterion_o2m", "#0072b2"), ("One-to-one", "criterion_o2o", "#d05c01")):
        axes[0, 0].plot(epochs, [row[key] for row in reference], label=name, color=color, linewidth=1.4)
    for i, (color, dash) in enumerate(zip(("#374151", "#0072b2", "#009663"), ("-", "--", "-."), strict=True)):
        axes[0, 1].plot(epochs, [row[f"lr_group_{i}"] for row in reference],
                        label=f"Group {i}", color=color, linestyle=dash, linewidth=1.3)
    for ax, title in zip(axes[0], ("Native E2E weight", "AdamW learning rate"), strict=True):
        ax.set_ylabel(title)
        ax.legend(frameon=False)
    finish(fig, axes, "phase5_native_weights_and_lr", "Observed schedules | Epoch means", show_arms=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Verified report's extracted/results directory")
    parser.add_argument("--output", type=Path, required=True, help="Fresh local figure directory")
    args = parser.parse_args()
    summary, raw, source_sha = read_archive(args.report)
    tracks = aggregate(summary, raw)
    output = args.output.absolute()
    render(output, summary, tracks)
    print(json.dumps({"status": summary["status"], "training_steps_sha256": source_sha,
                      "observed_epochs": {arm: len(rows) for arm, rows in tracks.items()},
                      "figures": {p.name: sha256(p) for p in sorted(output.iterdir())}}))


if __name__ == "__main__":
    main()
