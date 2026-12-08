"""Read and bind accepted Seed42 VAL tables from the two completed phases."""
import csv
import json
import math

from tools.exp18.common import require, sha256
from tools.pcss_phase2 import report as phase2
from tools.pcss_phase3 import report_final as phase3
from tools.pcss_v04 import pilot_report as pilot


PHASE3_ACCEPTANCE = "bc66a4b462e287e19ad97b66c024906a16975f357b6e308fe9e9ab502c3acabb"
PHASE3_MANIFEST = "35171e4818fe3dac851746a402294cc883013fc3885669b62217499140941fd2"
TABLES = {
    "overall": "val_overall_by_epoch",
    "classes": "val_per_class_by_epoch",
    "sizes": "val_size_recall_by_epoch",
    "endpoints": "val_best_and_last",
    "training": "train_by_epoch",
}


def read_j0_csv(path):
    def parse(key, value):
        if key in phase3.STRING_FIELDS or key.endswith("_sha256"):
            return value
        if value == "":
            return None
        try:
            return int(value)
        except ValueError:
            number = float(value)
            require(math.isfinite(number), f"Nonfinite Seed42 J0 metric: {key}")
            return number

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: parse(key, value) for key, value in row.items()}
                for row in csv.DictReader(stream) if row["arm"] == "j0"]


def verify_historical_endpoints(overall, endpoints):
    by_pass = {(r["arm"], r["epoch"], r["job"]): r for r in overall}
    for arm in ("j0", *phase3.CONTROL_ARMS):
        values = [r for r in endpoints if r["arm"] == arm]
        require(len(values) == 8 and len({(r["endpoint"], r["job"]) for r in values}) == 8,
                f"Historical Seed42 {arm} endpoint coverage differs")
        for row in values:
            role, _ = row["job"].split("_")
            fitnesses = [(by_pass[arm, epoch, f"{role}_STANDARD"]["native_box_ap50_95"]
                          + by_pass[arm, epoch, f"{role}_STANDARD"]["native_mask_ap50_95"], epoch)
                         for epoch in phase2.EVAL_EPOCHS]
            selected = {"BEST_STANDARD_FITNESS": max(fitnesses), "E200_LAST": fitnesses[-1]}
            require(selected.get(row["endpoint"]) == (row["role_standard_fitness"], row["epoch"]),
                f"Historical Seed42 {arm} {role} Best/Last epoch differs")
            expected = by_pass[arm, row["epoch"], row["job"]]
            require(all(row[key] == value for key, value in expected.items()),
                    f"Historical Seed42 {arm} endpoint rows do not point to the same VAL checkpoint")


def read(phase2_root, phase3_root):
    phase2_acceptance, previous, starts = phase3.read_phase2(phase2_root)
    root = phase3_root.resolve(strict=True)
    marker = root / "FINAL_ACCEPTANCE.json"
    manifest = root / "SHA256SUMS"
    require(sha256(marker) == PHASE3_ACCEPTANCE and sha256(manifest) == PHASE3_MANIFEST,
            "Published Phase 3 acceptance or sealed manifest differs")
    acceptance = json.loads(marker.read_bytes())
    terminal = acceptance["j0_terminal"]
    require(terminal["effective_updates"] == phase2.UPDATES and terminal["val_passes"] == phase2.EVAL_COUNT
            and terminal["TEST"] == terminal["amp_skips"] == acceptance["TEST"] == 0,
            "Phase 3 accepted J0 counts differ")
    require(acceptance["historical_scientific_control_acceptance_sha256"] == phase3.P2_ACCEPTANCE_SHA,
            "Published Phase 3 J0 names a different Phase 2 control")
    entries = phase3.file_manifest(manifest)
    name = "results/pcss_phase3/seed42_h200_20261208/comparison/"
    tables = {}
    for kind, leaf in TABLES.items():
        relative = f"{leaf}.csv"
        path = root / "comparison" / relative
        require(sha256(path) == entries[name + relative], f"Sealed Phase 3 member differs: {relative}")
        old_key = "training_by_epoch" if kind == "training" else leaf
        tables[kind] = read_j0_csv(path) + previous[old_key]
    for arm in ("j0", *phase3.CONTROL_ARMS):
        keys = [(r["epoch"], r["job"]) for r in tables["overall"] if r["arm"] == arm]
        require(len(keys) == phase2.EVAL_COUNT and set(keys) == {
            (epoch, job) for epoch in phase2.EVAL_EPOCHS for job in pilot.JOBS
        }, f"Historical Seed42 {arm} VAL coverage differs")
    verify_historical_endpoints(tables["overall"], tables["endpoints"])
    require(all(r["evaluator_sha256"] == phase2_acceptance["evaluator_sha256"]
                and r["val_files_sha256"] == phase2_acceptance["val_files_sha256"] for r in tables["overall"]),
            "Historical Seed42 VAL identities differ between phases")
    starts["j0"] = acceptance["j0_start"]
    return phase2_acceptance, starts, tables
