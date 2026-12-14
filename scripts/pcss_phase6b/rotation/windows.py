"""Archive one finished formal arm; permit, apply and confirm are separate operations."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00.archive import (BATCHES, COMMITTED, RUN, digest, encoded, exists, guarded,
    identity, load_bytes, paths, require, save_once, sums)
from .indexing import (PERMIT, PROOF, approved, authorize, confirm, exclusive, expected, verified)
from .scope import ARCHIVE, ROOT, address, inventory_check
from .transfer import PLAN, RECEIPT, SUMS, finish, progress, receive, verify_archive

PYTHON = "/root/p5env_y26_seed42_20261210/.venv/bin/python"
P5 = "/root/p5h200_y26_seed42_20261210_r3/source"


def command(args, action):
    require(os.environ["P6_REMOTE"] == ROOT and re.fullmatch("[a-z][a-z0-9_-]+", args.source),
            "Unexpected remote root or source")
    address(args.task, args.arm)
    return (f"set -eu; umask 077; cd {ROOT}/{args.source}; export CUDA_VISIBLE_DEVICES='' "
            f"PYTHONPATH={ROOT}/{args.source}:{P5} OMP_NUM_THREADS=1; "
            f"exec {PYTHON} -B -u -m scripts.pcss_phase6b.rotation.server {args.task} {args.arm} {action}")


def line(doc):
    return (json.dumps(doc, separators=(",", ":"))+"\n").encode()


@contextmanager
def pipe(cmd, deadline=900):
    with subprocess.Popen(remote.ssh()+[cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        timer = threading.Timer(deadline, p.kill)
        timer.start()
        try:
            yield p
            p.stdin.close()
            require(p.wait(timeout=60) == 0, "Remote command failed")
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()


def archive(args, dest):
    if not exists(dest/PLAN):
        with pipe(command(args, "freeze")) as p:
            result = json.loads(p.stdout.read())["result"]
        inventory_check(result, args.task, args.arm)
        save_once(dest/PLAN, encoded(result))
    plan = json.loads(load_bytes(dest/PLAN))
    inventory_check(plan, args.task, args.arm)
    members = plan["members"]
    save_once(dest/SUMS, sums(plan))
    if not exists(dest/ARCHIVE):
        for retry in range(5):
            start = progress(dest)
            require(shutil.disk_usage(dest).free >= sum(m["bytes"] for m in members[start:])+1024**3,
                    "Insufficient room on archive drive")
            try:
                with pipe(command(args, "stream")+f" --start {start}", deadline=1800) as p:
                    p.stdin.write(line(dict(plan=plan)))
                    p.stdin.close()
                    trailer = receive(p.stdout, dest, members, start)
                break
            except (EOFError, BrokenPipeError, subprocess.TimeoutExpired):
                if retry == 4:
                    raise
                time.sleep(2**retry)
        finish(dest, members, trailer)
    receipt = verify_archive(dest, plan, args.task, args.arm)
    save_once(dest/RECEIPT, encoded(receipt))
    return dict(receipt_sha256=digest(encoded(receipt)), protection=plan["protection"],
                members=len(members), archived_bytes=receipt["archive_bytes"],
                sha256=receipt["sha256"], seed=plan["seed"])


def stamps(root, dest):
    return [identity(guarded(path)) for path in
            [dest/name for name in (PLAN, ARCHIVE, SUMS, RECEIPT, PERMIT, COMMITTED)] +
            [root/"files.csv", root/"index.csv"]]


def remote_check(args, dest, plan, permit, applying):
    saved = stamps(args.index_root, dest)
    action = "apply" if applying else "audit"
    pin = args.permit_sha256
    with pipe(command(args, action)+f" --permit-sha256 {pin}") as p:
        p.stdin.write(line(dict(plan=plan, permit=permit)))
        p.stdin.flush()
        previous, result = -1, None
        for raw in p.stdout:
            msg = json.loads(raw)
            require(result is None, "Unexpected response after terminal event")
            if "result" in msg:
                result = msg["result"]
                continue
            i = msg["index"]
            require(applying and previous < i < len(permit["candidates"]) and msg["permit_sha256"] == pin
                    and msg["relative"] == permit["candidates"][i] and re.fullmatch("[0-9a-f]{32}", msg["nonce"]),
                    "Invalid item acknowledgement request")
            require(stamps(args.index_root, dest) == saved, "Windows archive or index changed")
            p.stdin.write(line({"allow":msg}))
            p.stdin.flush()
            previous = i
    require(stamps(args.index_root, dest) == saved and result is not None, "Unconfirmed remote operation")
    expected(result, permit, plan, "ROTATED" if applying else "AUDITED")
    return result


def dispatch(args):
    root = args.index_root
    address(args.task, args.arm)
    guarded(root / RUN, True)
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", args.tag) and "test" not in args.tag,
            "Unexpected batch directory")
    if exists(root / RUN / BATCHES):
        guarded(root / RUN / BATCHES, True)
    new = args.action == "archive" and not exists(root / RUN / BATCHES / args.tag)
    _, dest = paths(root, args.tag, create=new)
    if args.action == "archive":
        require(new or exists(dest/PLAN) or not any(dest.iterdir()), "Another package already owns this tag")
        return archive(args, dest)
    if args.action == "verify":
        plan, receipt = verified(dest, args.task, args.arm, args.receipt_sha256)
        return dict(verified=receipt["sha256"], protected=plan["protection"])
    with exclusive(root, dest):
        if args.action == "permit":
            # Keep NumPy and the offline evaluator out of archive/verify/apply/confirm.
            from .admission import admit
            admit(dest, args)
            return authorize(root, dest, args.task, args.arm, args.receipt_sha256, args.keep,
                             args.dependencies_closed)
        applying = args.action == "apply"
        plan, permit, receipt = approved(root, dest, args.task, args.arm, args.permit_sha256, applying)
        event = remote_check(args, dest, plan, permit, applying)
        if applying:
            if not exists(dest/PROOF):
                save_once(dest/PROOF, encoded(event))
            expected(json.loads(load_bytes(dest/PROOF)), permit, plan, "ROTATED")
            return dict(deleted=len(event["deleted"]), logical_bytes=event["logical_bytes"],
                        disk_before=event["disk_before"], disk_after=event["disk_after"])
        return confirm(root, dest, plan, receipt, permit, event)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-root", required=True, type=Path)
    cli.add_argument("--task", required=True)
    cli.add_argument("--arm", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--source", required=True)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("archive")
    sub.add_parser("verify").add_argument("--receipt-sha256", required=True)
    p = sub.add_parser("permit")
    p.add_argument("--receipt-sha256", required=True)
    p.add_argument("--recovered-dir", required=True, type=Path, help="Private analysis.prepare output")
    p.add_argument("--reduction-dir", required=True, type=Path, help="Public analysis.reduce --deep output")
    p.add_argument("--summary-dir", required=True, type=Path, help="Private analysis.reduce --deep output")
    p.add_argument("--keep", type=int, action="append", default=[])
    p.add_argument("--dependencies-closed", action="store_true", required=True)
    for name in ("apply", "confirm"):
        sub.add_parser(name).add_argument("--permit-sha256", required=True)
    args = cli.parse_args()
    print(json.dumps(dispatch(args)))


if __name__ == "__main__":
    main()
