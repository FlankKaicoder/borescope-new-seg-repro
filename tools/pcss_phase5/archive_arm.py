"""Stream one closed Phase 5 arm to Windows and publish verified inventory rows."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from tools.pcss_phase2.archive_arm import checked_name
from tools.pcss_phase3.archive_arm import sha_file, verify_archive, write_json
from tools.pcss_phase3.archive_index import publish


ARMS = ("j0", "j1", "pcss")
OPTIONAL_BASE = "/root/p5h200_y26_seed42_20261210_lambda12"
OPTIONAL_OUTPUT = "run-04-pcss12"
OPTIONAL_ARM = "pcss"
OPTIONAL_SCOPE = "pcss12"


def check_scope(base, output, optional):
    if not re.fullmatch(r"/root/p5h200_y26_seed42_[a-z0-9_]+", base):
        raise ValueError("Expected an independent Seed42 Phase 5 server base")
    optional_root = output.resolve(strict=True).name == OPTIONAL_OUTPUT
    if optional != (base == OPTIONAL_BASE) or optional != optional_root:
        raise ValueError(f"--optional-pcss12 requires {OPTIONAL_BASE} and a separate {OPTIONAL_OUTPUT} archive root")
    return (OPTIONAL_ARM,) if optional else ARMS


SOURCE = r"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

base, stage, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
optional = len(sys.argv) == 5 and sys.argv[4] == "pcss12"
root, owned = base / stage, base / stage / arm
if root.resolve(strict=True) != root or (owned.exists() and owned.resolve(strict=True) != owned):
    raise ValueError("Arm path escaped the independent run")


def read_control(path):
    if not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError(f"Missing independent control {path}")
    return path.read_bytes()


controls = {leaf: read_control(base / leaf).hex() for leaf in (
    "CONFIG.json", "REPLAY_PASS.json", "DEPLOYMENT.json", "FIXTURES.json")}
terminal_files = [leaf for leaf in ("DONE.json", "HOLD.json") if (owned / leaf).is_file()]
if len(terminal_files) > 1:
    raise ValueError("Conflicting terminal records")
terminal = terminal_files[0] if terminal_files else None
complete = terminal == "DONE.json"
raw_terminal = read_control(owned / terminal) if terminal else None
if stage == "formal":
    for leaf in ("SMOKE_PASS.json", "TRAINING_PROFILE.json", f"FORMAL_EXIT_{arm}.json"):
        controls[leaf] = read_control(base / leaf).hex()
    marker = json.loads(bytes.fromhex(controls[f"FORMAL_EXIT_{arm}.json"]))
    terminal_sha = hashlib.sha256(raw_terminal).hexdigest() if raw_terminal else None
    if (marker["arm"] != arm or marker["terminal_file"] != terminal or marker["terminal_sha256"] != terminal_sha
            or type(marker["returncode"]) is not int or (complete and marker["returncode"] != 0)
            or marker["status"] != ("TRAIN_COMPLETE" if complete else "HOLD")):
        raise ValueError("Formal per-arm wrapper and terminal receipts differ")
elif not raw_terminal:
    raise ValueError("Smoke arm has not reached a terminal record")
for leaf in ("LAUNCH_START.txt", "LAUNCH_INPUT_CHECK.txt", "SMOKE_PASS.json", "SMOKE_EXIT.json"):
    if leaf not in controls and (base / leaf).is_file():
        controls[leaf] = read_control(base / leaf).hex()
if optional:
    def control(leaf):
        return json.loads(bytes.fromhex(controls[leaf]))

    controls["OPTIONAL_GATE.json"] = read_control(base / "OPTIONAL_GATE.json").hex()
    gate, config = control("OPTIONAL_GATE.json"), control("CONFIG.json")
    if (arm != "pcss" or config["optional"] != gate
            or (gate["status"], gate["arm"], gate["factor"], gate["from_weight"], gate["to_weight"],
                gate["seed"], gate["test_accesses"]) != ("APPROVED", "pcss", "pcss", 24, 12, 42, 0)
            or set(gate["core_done_sha256"]) != {"j0", "j1", "pcss"}
            or gate["shared_precision"]["proto_fp32"] is not True
            or not gate["shared_precision"]["semantic_precision"]):
        raise ValueError("The optional archive does not bind the registered PCSS 24→12 gate")
    smoke_exit = control("SMOKE_EXIT.json")
    if (set(smoke_exit) != {arm} or type(smoke_exit[arm]) is not int
            or (smoke_exit[arm] == 0) != (stage == "formal" or complete)):
        raise ValueError("The optional Smoke wrapper does not bind its single arm")
    if stage == "formal":
        smoke, decision = control("SMOKE_PASS.json"), control("TRAINING_PROFILE.json")
        smoke_done = read_control(base / "smoke" / arm / "DONE.json")
        if ((smoke["status"], smoke["seed"], smoke["test_accesses"]) != ("PASS", 42, 0)
                or smoke["config_sha256"] != hashlib.sha256(bytes.fromhex(controls["CONFIG.json"])).hexdigest()
                or smoke["source_sha256"] != config["source_sha256"]
                or smoke["arm_done_sha256"] != {arm: hashlib.sha256(smoke_done).hexdigest()}
                or decision["smoke_pass_sha256"] != hashlib.sha256(bytes.fromhex(controls["SMOKE_PASS.json"])).hexdigest()
                or (decision["status"], decision["supcon"], decision["pcss"], decision["changed_factor"])
                    != ("FROZEN", 8, 12, "pcss")
                or any(decision.get(key) != value for key, value in gate["shared_precision"].items())):
            raise ValueError("The optional formal archive lacks its own passing Smoke and frozen PCSS ×12 profile")
if raw_terminal:
    receipt = json.loads(raw_terminal)
    if receipt["arm"] != arm or receipt["stage"] != stage or receipt["status"] != ("TRAIN_COMPLETE" if complete else "HOLD"):
        raise ValueError("Terminal arm identity does not match the requested transfer")
    if complete:
        count, passes = (4200, 160) if stage == "formal" else (105, 4)
        if (receipt["effective_updates"], receipt["val_passes"], receipt["TEST"], receipt["amp_skips"], receipt["seed"]) != (count, passes, 0, 0, 42):
            raise ValueError("Completed Seed42 evidence has unexpected clocks")


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_nlink, info.st_mtime_ns, info.st_ctime_ns


def details(path):
    if path.resolve(strict=True) != path:
        raise ValueError("An evidence file resolves outside its run identity")
    begin = path.stat()
    if not stat.S_ISREG(begin.st_mode):
        raise ValueError("Evidence contains a nonregular file")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        end = os.fstat(stream.fileno())
    # NTFS can expose different ctime semantics through a path and a handle.
    cross_view = slice(None, -1) if os.name == "nt" else slice(None)
    if (stamp(begin)[cross_view] != stamp(opened)[cross_view] or stamp(opened) != stamp(end)
            or stamp(begin) != stamp(path.stat())):
        raise ValueError("An archive member changed during inventory")
    return {"member": path.relative_to(root).as_posix(), "server_path": path.as_posix(), "bytes": begin.st_size,
            "sha256": digest, "mode": oct(stat.S_IMODE(begin.st_mode)), "uid": begin.st_uid, "gid": begin.st_gid,
            "mtime_ns": begin.st_mtime_ns, "inode": begin.st_ino, "device": begin.st_dev, "nlink": begin.st_nlink}


files = [root / f"{arm}.{suffix}.log" for suffix in ("stdout", "stderr")]
for folder, directories, names in os.walk(owned, followlinks=False):
    directories[:] = sorted(d for d in directories if not (
        folder == str(owned) and (d in {"runtime", "val_runtime"} or d.startswith("ipc_"))))
    if any((Path(folder) / name).is_symlink() for name in directories):
        raise ValueError("Archive arm evidence contains a directory symlink")
    files.extend(Path(folder) / name for name in names)
members = [details(path) for path in sorted(files)]
indexed = {row["member"]: row for row in members}
if terminal and indexed[f"{arm}/{terminal}"]["sha256"] != hashlib.sha256(raw_terminal).hexdigest():
    raise ValueError("Terminal bytes changed during archive inventory")
if complete and any(indexed[f"{arm}/{ledger}.jsonl"]["sha256"] != receipt[f"{ledger}_sha256"]
                    for ledger in ("epochs", "steps")):
    raise ValueError("Archive ledger and DONE hashes differ")
if complete and (stage == "formal" or optional):
    final_epoch = 200 if stage == "formal" else 5
    val = {name for name in indexed if name.startswith(f"{arm}/val/validation_")}
    checkpoints = {name for name in indexed if name.startswith(f"{arm}/checkpoints/") and name.endswith(".pt")}
    expected_epochs = range(0, final_epoch + 1, 5) if stage == "formal" else (0, 1, 5)
    if (len(val) != final_epoch // 5 * 4
            or checkpoints != {f"{arm}/checkpoints/E{epoch:03d}.pt" for epoch in expected_epochs}):
        raise ValueError("Completed arm archive lacks its exact checkpoint paths or VAL receipt count")
    if optional and val != {f"{arm}/val/validation_{epoch:03d}_{role}_{mode}.json"
                            for epoch in range(5, final_epoch + 1, 5)
                            for role in ("MASTER", "EMA") for mode in ("STANDARD", "FIXED")}:
        raise ValueError("Completed optional archive lacks its exact VAL paths")
print(json.dumps({"base": base.as_posix(), "stage": stage, "arm": arm, "complete": complete,
                  "terminal": terminal, "run_controls_hex": controls, "members": members,
                  "inventoried_at": datetime.now().astimezone().isoformat()}, ensure_ascii=False))
"""


def run(args):
    arms = check_scope(args.base, args.output, args.optional_pcss12)
    if args.arm not in arms:
        raise ValueError("The optional archive contains only the pcss arm")
    if args.attempt < 1:
        raise ValueError("Attempt number must be positive")
    suffix = "" if args.attempt == 1 else f"-attempt-{args.attempt:02d}"
    dest = args.output.resolve(strict=True) / f"{args.stage}-{args.arm}{suffix}"
    dest.mkdir(exist_ok=False)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", f"HostKeyAlias={args.host_key_alias}", args.host]
    remote = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - "
    remote += " ".join(map(shlex.quote, (args.base, args.stage, args.arm)))
    if args.optional_pcss12:
        remote += " " + OPTIONAL_SCOPE
    raw = subprocess.check_output([*ssh, remote], input=SOURCE.encode(), timeout=600)
    inventory = json.loads(raw)
    if (inventory["base"], inventory["stage"], inventory["arm"]) != (args.base, args.stage, args.arm):
        raise ValueError("Archive inventory belongs to a different arm")
    with (dest / "REMOTE_INVENTORY.json").open("xb") as stream:
        stream.write(raw)
    names = set()
    server_root = f"{args.base}/{args.stage}"
    with (dest / "REMOTE_SHA256SUMS").open("x", encoding="utf-8", newline="\n") as manifest:
        for item in inventory["members"]:
            name = checked_name(item["member"], args.arm)
            if (name in names or "\n" in name or "\0" in name or item["server_path"] != f"{server_root}/{name}"
                    or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
                raise ValueError("Invalid or conflicting archive member metadata")
            names.add(name)
            manifest.write(f"{item['sha256']}  {name}\n")
    control_dir = dest / "run-controls"
    control_dir.mkdir()
    for leaf, encoded in inventory["run_controls_hex"].items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.(json|txt)", leaf):
            raise ValueError("Unexpected run-control leaf")
        with (control_dir / leaf).open("xb") as stream:
            stream.write(bytes.fromhex(encoded))
    package = dest / "evidence.tar.gz"
    command = f"set -euo pipefail; cd {shlex.quote(server_root)}; tar --null --verbatim-files-from -T - -cf - | gzip -1"
    exact_members = "".join(name + "\0" for name in sorted(names)).encode("utf-8")
    with package.open("xb") as stream, (dest / "transfer.stderr.log").open("xb") as errors:
        subprocess.run([*ssh, command], input=exact_members, stdout=stream, stderr=errors, check=True, timeout=3600)
        stream.flush()
        os.fsync(stream.fileno())
    members = verify_archive(package, inventory)
    receipt = {"status": "VERIFIED", "arm": args.arm, "stage": args.stage, "seed": 42, "server_base": args.base,
               "run_status": inventory["terminal"] or "WRAPPER_HOLD", "archive": package.name,
               "sha256": sha_file(package), "archive_bytes": package.stat().st_size, "member_count": len(members),
               "uncompressed_bytes": sum(r["bytes"] for r in members.values()),
               "remote_inventory_sha256": sha_file(dest / "REMOTE_INVENTORY.json"),
               "remote_member_manifest_sha256": sha_file(dest / "REMOTE_SHA256SUMS"),
               "run_control_sha256": {p.name: sha_file(p) for p in sorted(control_dir.iterdir())},
               "checkpoint_pt_members": sum("/checkpoints/" in p and p.endswith(".pt") for p in members),
               "server_files_removed": 0, "server_archive_created": False}
    if args.optional_pcss12:
        receipt["run_scope"] = OPTIONAL_SCOPE
    write_json(dest / "VERIFIED.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    if args.index_root:
        publish(args.index_root, dest, receipt, members.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="borescope7")
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--index-root", type=Path)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--optional-pcss12", action="store_true", help="Collect the independent PCSS weight-12 single arm")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
