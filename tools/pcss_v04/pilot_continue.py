"""Continue this serial Pilot after the read-only evaluator receipt parser repair."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory, lease

from . import pilot_report, pilot_run

DEPLOYED = "8b90519ff7f0fc7281bc71ffb21eab8c614fd97d"


def process_active(pid):
    if pid <= 1:
        return False
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[-1].strip()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state.split()[0] not in ("Z", "X")


def await_handoff(root, prior_pid):
    while process_active(prior_pid):
        # This supervisor performs no work on either arm while its predecessor owns the run.
        time.sleep(15)
    require(root.is_dir(), "The original Pilot run is unavailable")


def continue_run(options):
    root = options.root
    await_handoff(root, options.prior_pid)
    with lease(root, create=False):
        initial = pilot_run.json_read(root / "CONFIG.json")
        require(initial["profile"] == pilot_run.FROZEN_PROFILE and initial["code_commit"] == DEPLOYED
                and initial["source_sha256"] == pilot_run.source_identity(options),
                "Original Pilot training package changed")
        require(Path(pilot_report.__file__).resolve().parent != Path(pilot_run.__file__).resolve().parent,
                "The acceptance repair must be loaded from a separate source overlay")
        require(not (root / "pilot_an").exists() and not (root / "PCSS_REPORT_REPAIR.json").exists()
                and not (root / "PILOT_COMPLETE.json").exists(),
                "This repair can only release the unstarted second arm")
        hold = root / "HOLD.json"
        failure = pilot_run.json_read(hold)
        trace = failure["traceback"]
        require(failure["arm"] == "pilot_a" and "in validate_val" in trace and "KeyError: 'half'" in trace
                and (root / "pilot_a" / "DONE.json").is_file(),
                "HOLD was not the observed completed-Pilot-A FP32 metadata parser error")
        prior_sha = sha256(hold)
        acceptance = pilot_report.accept_arm(root, "pilot_a", write=True)
        require(acceptance["status"] == "PASS" and acceptance["VAL"] == 40 and acceptance["effective_updates"] == 1050,
                "The original Pilot-A evidence did not pass corrected acceptance")
        archived = root / f"HOLD_REPORT_{prior_sha[:12]}.json"
        require(not archived.exists(), "Original HOLD archive already exists")
        os.rename(hold, archived)
        require(sha256(archived) == prior_sha, "Original HOLD archive byte identity changed")
        fsync_directory(root)
        recovery = {
            "schema": "PCSS_PILOT_REPORT_REPAIR_V1", "at": pilot_run.now(), "repaired_code_commit": options.repair_commit,
            "training_code_commit": DEPLOYED, "training_sources_sha256": initial["source_sha256"],
            "report_reader_sha256": sha256(Path(pilot_report.__file__)),
            "original_hold": pilot_run.receipt(root, archived),
            "pilot_a_acceptance_sha256": sha256(root / "pilot_a" / "ACCEPTED.json"),
            "pilot_a_reexecuted_steps": 0, "pilot_a_reexecuted_val": 0,
        }
        write_json_exclusive(root / "PCSS_REPORT_REPAIR.json", recovery)
        fsync_directory(root)
        print("pilot_a ACCEPTED", acceptance["accepted_at"], flush=True)
        log = root / "worker_pilot_an.log"
        try:
            args = [sys.executable, "-B", "-u", "-m", "tools.pcss_v04.pilot_run", "arm-worker",
                    "--arm", "pilot_an", "--root", str(root), "--historical", str(options.historical),
                    "--coco", str(options.coco), "--weights", str(options.weights), "--code-commit", DEPLOYED]
            with log.open("xb") as stream:
                worker = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
                stream.flush()
                os.fsync(stream.fileno())
            require(worker.returncode == 0, f"pilot_an worker exited {worker.returncode}")
            pilot_report.accept_arm(root, "pilot_an", write=True)
            pilot_report.compare_report(root, root / "comparison")
            write_json_exclusive(root / "PILOT_COMPLETE.json", {"status": "ACCEPTED_TWO_SERIAL_ARMS",
                "arms": list(pilot_run.ARMS), "effective_updates": 2100, "VAL": 80, "TEST": 0,
                "finished_at": pilot_run.now(), "report_repair_sha256": sha256(root / "PCSS_REPORT_REPAIR.json"),
                "acceptance_sha256": {arm: sha256(root / arm / "ACCEPTED.json") for arm in pilot_run.ARMS}})
            fsync_directory(root)
        except BaseException:
            write_json_exclusive(root / "HOLD.json", {"arm": "pilot_an", "at": pilot_run.now(), "log": log.name,
                                  "traceback": traceback.format_exc()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "historical", "coco", "weights"):
        parser.add_argument("--" + flag, required=True, type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("--prior-pid", type=int, required=True)
    parser.add_argument("--repair-commit", required=True)
    opts = parser.parse_args()
    require(len(opts.repair_commit) == 40 and all(c in "0123456789abcdef" for c in opts.repair_commit),
            "Expected exact acceptance repair commit")
    continue_run(opts)


if __name__ == "__main__":
    main()
