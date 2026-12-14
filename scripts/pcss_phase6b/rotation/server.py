"""Closed-arm exporter and explicit single-file rotation. No general directory argument."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import sys

from scripts.pcss_phase6b.p00.archive import digest, encoded, exists, guarded, load_bytes, regular, require, save_once
from .scope import (ROOT, SCHEMA, address, check_permit, entry, freeze, inventory_check, is_sha, layout,
                    retained, weight)
from .transfer import send


def probe(owned, binding, ref):
    from tools.pcss_phase5.runtime import read_checkpoint
    payload = read_checkpoint(owned, binding, ref)
    require(payload["ema"]["updates"] == ref["step"] and payload["scheduler"]["last_epoch"] == ref["epoch"]-1
            and {"model_config", "optimizer", "optimizer_names", "scaler", "rng", "backend",
                 "training_modes", "ema_modes"} <= payload.keys(), "Cannot replay full state")


def assert_frozen(owned, plan, absent, deep=True):
    refs = {m["relative"]: m for m in plan["members"]}
    layout(owned, refs, absent)
    require(digest(load_bytes(owned.parents[1]/"CLAIM.json")) == plan["claim_sha256"], "Claim changed")
    done_raw = load_bytes(owned/"DONE.json")
    done = json.loads(done_raw)
    keys = ("MASTER", "EMA")
    require(digest(done_raw) == refs["DONE.json"]["sha256"] and done["status"] == "TRAIN_COMPLETE"
            and done["stage"] == "formal" and done["arm"] == owned.name and done["seed"] == plan["seed"]
            and done["effective_updates"] == 4200 and done["val_passes"] == 160 and done["TEST"] == 0
            and done["amp_skips"] == 0 and done["endpoint"]["checkpoint"]["file"] == weight(200)
            and done["endpoint"]["checkpoint"]["sha256"] == refs[weight(200)]["sha256"]
            and set(done["endpoint"]["best"]) == set(keys), "Live terminal receipt differs")
    for role in keys:
        winner = done["endpoint"]["best"][role]
        best_file = weight(plan["protection"]["best"][role])
        require(winner["epoch"] == plan["protection"]["best"][role]
                and winner["checkpoint"]["file"] == best_file
                and winner["checkpoint"]["sha256"] == refs[best_file]["sha256"], "Protected role changed")
    for name, expected in refs.items():
        if name not in absent:
            if deep:
                require(entry(owned, name, plan["base"])[0] == expected, "Archived member changed")
            else:
                stamp = regular(owned/name)  # layout() already checked all ancestors.
                require((stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)
                        == tuple(expected[k] for k in ("device","inode","bytes","mtime_ns","ctime_ns")),
                        "Frozen identity changed")
    return refs


def acknowledge(token):
    import select
    print(json.dumps(token), flush=True)
    require(select.select([sys.stdin], [], [], 45)[0], "Live archive acknowledgement timed out")
    require(json.loads(sys.stdin.buffer.readline(1024)) == {"allow": token}, "Authorization lost")


def remove_one(owned, row, confirm):
    from scripts.pcss_storage_r3 import remote_exact_unlink as r3
    # Fixed Linux scope and a fresh, no-follow parent descriptor at every transition.
    require(os.name == "posix" and row["server_path"] == (owned / row["relative"]).as_posix()
            and row["relative"] in {weight(i) for i in range(5,195,5)}, "Not a removable checkpoint")
    parent, name = r3.parent_fd(row["server_path"])
    try:
        r3.hash_match(parent, name, row)
        r3.clear_uses(row)
        confirm()
        require(not r3.gpu(), "GPU in use")
        r3.clear_uses(row)
        r3.stable_parent(parent, row["server_path"])
        r3.at_stat(parent, name, row)
        os.unlink(name, dir_fd=parent)
        os.fsync(parent)
        require(not exists(owned / row["relative"]), "Deleted name still present")
    finally:
        os.close(parent)


def journal(owned, pin, create):
    require(is_sha(pin), "Missing permit digest")
    parent = owned.parents[1] / ("rotation-"+owned.name)
    for folder in (parent, parent/pin):
        if create:
            folder.mkdir(exist_ok=True, mode=0o700)
        guarded(folder, True)
    return parent/pin


def record(dest, name, body):
    save_once(dest/name, encoded(body))
    if os.name == "posix":
        fd = os.open(dest, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def logical_action(task, arm, plan, permit, pin, owned, *, apply, remove, ack, disk, sample):
    check_permit(permit, plan, task, arm)
    require(pin == digest(encoded(permit)), "Unexpected permit digest")
    approved = permit["candidates"]
    dest = journal(owned, pin, apply)
    if apply:
        record(dest, "PERMIT.json", permit)
    require(load_bytes(dest/"PERMIT.json") == encoded(permit), "Unknown permit")
    refs = {m["relative"]:m for m in plan["members"]}
    absent = []
    for i, name in enumerate(approved):
        row = refs[name]
        path = dest / f"{i:02d}.removed.json"
        if exists(path):
            require(len(absent) == i and not exists(owned/name)
                    and load_bytes(dest/f"{i:02d}.intent.json") == encoded(row)
                    and load_bytes(path) == encoded({"permit_sha256":pin, "removed":row}),
                    "Inconsistent or noncontiguous journal")
            absent.append(name)
    require(apply or absent == approved, "Rotation is not fully committed")
    assert_frozen(owned, plan, absent)
    binding = json.loads(load_bytes(owned/"START.json"))["bindings"]
    for e in sorted(retained(plan["protection"])):
        sample(owned, binding, json.loads(load_bytes(owned/f"checkpoints/E{e:03d}.receipt.json")))
    if apply:
        before = dest/"DISK_BEFORE.json"
        if not exists(before):
            record(dest, before.name, disk())
        for i, name in enumerate(approved):
            if name in absent:
                continue
            row = refs[name]
            require(row["relative"] == name and row["server_path"] == plan["base"]+"/"+name,
                    "Noncanonical member")
            def confirm():
                record(dest, f"{i:02d}.intent.json", row)
                ack(dict(index=i, relative=name, permit_sha256=pin, nonce=secrets.token_hex(16)))
                assert_frozen(owned, plan, absent, deep=False)
            remove(owned, row, confirm)
            require(not exists(owned/name), "Unlink not observed")
            record(dest, f"{i:02d}.removed.json", {"permit_sha256":pin, "removed":row})
            absent.append(name)
        assert_frozen(owned, plan, absent)
    return dict(status="ROTATED" if apply else "AUDITED", schema=SCHEMA, permit_sha256=pin,
                deleted=absent, protected=sorted(set(refs)-set(absent)),
                logical_bytes=sum(refs[n]["bytes"] for n in absent),
                disk_before=json.loads(load_bytes(dest/"DISK_BEFORE.json")), disk_after=disk())


@contextmanager
def lock(owned, applying):
    import fcntl
    fd = os.open(owned, os.O_DIRECTORY | os.O_NOFOLLOW)
    engine = None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if applying:
            path = Path(ROOT)/"engine.lock"
            guarded(path)
            engine = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            fcntl.flock(engine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        if engine is not None:
            os.close(engine)
        os.close(fd)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("task")
    cli.add_argument("arm")
    cli.add_argument("action", choices=("freeze","stream","apply","audit"))
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--permit-sha256")
    args = cli.parse_args()
    task, arm = args.task, args.arm
    owned = Path(address(task, arm))
    require(os.name == "posix" and owned.resolve(strict=True) == owned, "Linux canonical arm required")
    guarded(owned, True)
    with lock(owned, args.action == "apply"):
        if args.action == "freeze":
            result = freeze(owned, task, arm, probe)
        else:
            request = json.loads(sys.stdin.buffer.readline(4*1024*1024))
            plan = request["plan"]
            inventory_check(plan, task, arm)
            if args.action == "stream":
                assert_frozen(owned, plan, (), deep=False)
                send(sys.stdout.buffer, owned, plan["members"], args.start)
                assert_frozen(owned, plan, (), deep=False)
                return
            from scripts.pcss_storage_r3 import remote_exact_unlink as r3
            if args.action == "apply":
                require(not r3.gpu(), "GPU in use")
                r3.clear_uses()
            result = logical_action(task, arm, plan, request["permit"], args.permit_sha256, owned,
                                    apply=args.action == "apply", remove=remove_one, ack=acknowledge,
                                    disk=r3.disk, sample=probe)
        print(json.dumps({"result":result}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
