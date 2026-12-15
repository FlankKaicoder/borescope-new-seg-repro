"""CPU only. Bind P5/P6 MASTER states and materialize exactly four missing checkpoints."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts.pcss_phase7.stages import inputs as prior
from tools.exp18.common import sha256, require, write_json_exclusive

P5 = Path("/root/p5h200_y26_seed42_20261210_r3")
PINS = {
    "H0": "154d70b99705961d459f1ad1cc134e4faf1a739fa695d25bde40be1e544fbda7",
    "H1": "dd910168925615fd71223b3f7240d0afad5ca857d802d1c035d0c986ccc5821d",
    "H2": "67a9f1840952125f5655809d9b4d4c6df0bbdbb94b3314ad056f4cbd3136cbfe",
    "T02": "257d424e246b2b4e57eb8dc945137f40062e3b4082db46cfcc58df5d6e5d54ef",
    "T04": "8cb2d049629ccf586dd32f7bfb226b7eadd27668b3f4cc3868a784190eeb309f",
    "T05": "d7b743bc932a8539631b13a21d830efc13c34e67f0b98c236fd788832840d0e6",
    "T06": "024c8e4864af7c05943392bfe453f516d31f99b4ca244309596aebbdb95cd25e",
    "T07": "e71865fa7b4c0d25a1cb76d6dbf9187de3342bc74a034cef7913e241deccf29e",
    "T08": "174bd4147e9a5dbec6e56c764cddcb4e1763d7c7ad804a2d792933263703b12d",
}
BEST = {"H0": 200, "H1": 195, "H2": 200, "T02": 175, "T04": 180, "T05": 200,
        "T06": 180, "T07": 190, "T08": 195}
NEW = {"H0/E100.pt", "T02/E100.pt", "T06/E005.pt", "T06/E050.pt"}
SHARED = {"H1/E100.pt", "H2/E100.pt", "T02/E005.pt", "T02/E050.pt"}
PROBE = {
    "split": "c0c3886a9229ba42276ced7b5ac592c85706de5ac78d0e7671072bcd7363630b",
    "coverage": "2f24c9171755ea29b75f7e73628a92d19c02bf636c723f333740be6ea007c1ed",
    "kd_state": "0ad834947dc7382f86d8d2e409f68762f867d1f0a86d486e9197e4cbbbbc75c1",
    "prefix": prior.PREFIX["sha256"],
    "teacher": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "nano": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
}


def tasks():
    result = []
    for task, best in BEST.items():
        epochs = {100, best, 200}
        if task in ("T02", "T06"):
            epochs |= {5, 50}
        if task == "T02":
            epochs.add(0)
        result.extend(f"{task}/E{epoch:03d}.pt" for epoch in sorted(epochs))
    return result


def server_path(key):
    require(key in tasks(), "Unrecognized checkpoint")
    if key in NEW or key in SHARED:
        return prior.BASE/("a01_states" if key in NEW else "a02_states")/key
    task, file = key.split("/")
    base = P5 if task.startswith("H") else prior.P6/task
    return base/"formal"/prior.ARMS[task]/"checkpoints"/file


def safe(path):
    require(not {"test", "testing"}.intersection(k.casefold() for k in path.parts)
            and path.resolve(strict=True) == path, "Unsafe input")
    return path


def inventory(archive):
    import json
    records = {}
    for task, pin in PINS.items():
        arm = prior.ARMS[task]
        legacy = task.startswith("H")
        tag = ("c" if task == "T02" else "d") + task[1:]
        folder = (archive.parent/"pcss-phase5-yolo26-seed42-20261210/run-03"/("formal-"+arm)
                  if legacy else archive/"_packages"/(tag+"-formal-01"))
        receipt = safe(folder/"VERIFIED.json")
        require(sha256(receipt) == pin, "Unpinned receipt")
        meta = json.loads(receipt.read_bytes())
        inv = safe(folder/"REMOTE_INVENTORY.json")
        require(meta["status"] == "VERIFIED" and meta["remote_inventory_sha256"] == sha256(inv),
                "Inventory changed")
        entries = json.loads(inv.read_bytes())["members"]
        base = P5 if legacy else prior.P6/task
        for key in tasks():
            if not key.startswith(task+"/"):
                continue
            file = key.split("/")[1]
            path = base/"formal"/arm/"checkpoints"/file
            name = arm+"/checkpoints/"+file if legacy else path.as_posix().lstrip("/")
            row, = [r for r in entries if r["member"] == name]
            minimum = 20_000_000 if file == "E000.pt" else 40_000_000
            require(row["server_path"] == path.as_posix() and minimum < row["bytes"] < 60_000_000
                    and (key not in SHARED or row["sha256"] == prior.CHECKPOINTS[key]), "Slot mismatch")
            records[key] = dict(sha256=row["sha256"], bytes=row["bytes"],
                                source="A01" if key in NEW else "A02" if key in SHARED else "retained")
        if any(k.startswith(task+"/") for k in NEW):
            source = safe(folder/("evidence.tar.gz" if legacy else "ARM.tar.gz"))
            require(sha256(source) == meta["sha256"] and source.stat().st_size == meta["archive_bytes"],
                    "Archive bytes differ")
    require(list(records) == tasks() and len(records) == 29, "State population")
    return dict(checkpoints=records, inputs=PROBE, best=BEST, archives=PINS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists() and not args.manifest.exists(), "Need fresh destinations")
    archive = safe(args.archive.absolute())
    spec = inventory(archive)
    pins = {k: spec["checkpoints"][k]["sha256"] for k in sorted(NEW)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    # Reuse the phase-7 allowlist extraction routine without changing the shared Python source.
    with patch.object(prior, "CHECKPOINTS", pins):
        prior.extract(archive, args.out, "full")
    for key in pins:
        file = args.out/key
        require(sha256(file) == pins[key] and file.stat().st_size == spec["checkpoints"][key]["bytes"],
                "Restored bytes differ")
    write_json_exclusive(args.manifest, spec)
    print("PASS", len(spec["checkpoints"]), len(NEW), sum((args.out/k).stat().st_size for k in pins),
          sha256(args.manifest))


if __name__ == "__main__":
    main()
