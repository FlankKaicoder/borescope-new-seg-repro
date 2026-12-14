"""Publish one verified strict 200-epoch TRAIN schedule, then compare all remote members."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import io
import json
import os
import re
import tarfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
from scripts.pcss_phase6b.p00.archive import guarded, load_bytes, require, RUN
from scripts.pcss_phase6b.rotation.scope import ROOT


def deploy(index, seed, recipe, seq, pin, source):
    require(os.environ["P6_REMOTE"] == str(ROOT) and re.fullmatch("[0-9]{2}", seq), "Remote scope")
    require(all(re.fullmatch("[0-9a-f]{64}", s) for s in (pin, source)), "Pinned manifests required")
    here = index/RUN/"b04"/f"{recipe.lower()}_seed{seed}_{seq}"
    directory = here/"plan"
    guarded(directory, True)
    doc = json.loads(load_bytes(here/"VERIFIED.json"))
    seal = load_bytes(directory/"SEALED.json")
    meta = json.loads(seal)
    require(hashlib.sha256(seal).hexdigest() == pin == doc["manifest_sha256"]
            and doc["status"] == "PASS_OFFLINE_ONLY" and meta["steps"] == 4200
            and source == meta["source_manifest_sha256"] == doc["source_manifest_sha256"]
            and (seed, recipe) == (meta["seed"], meta["recipe"]) == (doc["seed"], doc["recipe"])
            and meta["schedule_sha256"] == doc["schedule_sha256"], "Unverified offline schedule")
    payload = {"SEALED.json": seal}
    for epoch in range(200):
        name = f"epochs/E{epoch+1:03d}.jsonl.gz"
        payload[name] = load_bytes(directory/name)
        require(len(read_plan_epoch(directory, pin, epoch)) == 21 and
                hashlib.sha256(payload[name]).hexdigest() == meta["epochs"][epoch]["sha256"], "Changed epoch")
    dest = f"{ROOT}/rs_plan_{recipe.lower()}_{seed}_{seq}"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:") as pack:
        for k, body in payload.items():
            entry = tarfile.TarInfo(k)
            entry.mode, entry.size = 0o600, len(body)
            pack.addfile(entry, io.BytesIO(body))
    # Only fixed generated paths are sent. A failed first transfer requires a new sequence.
    cmd = f'set -eu; umask 077; test "$(readlink -f {ROOT})" = {ROOT}; mkdir {dest}; cd {dest}; tar -xkf -'
    remote.remote(cmd, archive.getvalue())
    names = " ".join(payload)
    check = f'cd {dest}; test "$(pwd -P)" = {dest}; '
    check += f'for f in {names}; do test -f "$f"; test "$(readlink -f "$f")" = "$PWD/$f"; done; '
    check += f'stat -c "%s %n" {names}; sha256sum {names}'
    expected = "".join(f"{len(body)} {k}\n" for k, body in payload.items())
    expected += "".join(f"{hashlib.sha256(body).hexdigest()}  {k}\n" for k, body in payload.items())
    require(remote.run(check) == expected.encode(), "Remote member identity mismatch")
    print(json.dumps(dict(status="PASS", seed=seed, recipe=recipe, pin=pin, source=source,
                          files=len(payload), bytes=sum(map(len,payload.values())),
                          index_sha256=hashlib.sha256(expected.encode()).hexdigest())))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(42,142), required=True)
    p.add_argument("--recipe", choices=("S","A0"), required=True)
    for arg in ("seq","pin","source"):
        p.add_argument("--"+arg, required=True)
    deploy(**vars(p.parse_args()))
