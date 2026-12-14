"""Read-only proof checks for the TRAIN ledger and three-arm CPU interface."""
import argparse
from collections import Counter
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

from tools.exp18.common import digest, require
from .ledger import ROW, read_epoch, read_manifest, validate_epoch, verified
from . import stream

PROOFS = {
    ("A0",42): "a452271458a4f32d0c782582f990887957411a90667b6b5998c79c550164eae8",
    ("A0",142): "455d24d6115808cd37dbc3db712e2e3b4d657ce3dd212664c819c96f9ca819a0",
    ("S",42): "77a5d1107060c07693655c9291f5bf582f029d629492a9c3af41cb9360bd4002",
    ("S",142): "95bc1a6c7c009a13e66b2fa8be1cbbf2deef172f4a083b0bd8ac3588b46f332d",
}
PIPES = {
    "j0": "dec652f4282f5a4efc8c69a0261d9c039af56d90f4fe474e7acad4dd391d3662",
    "j1": "4693573bf51d758686045856e565054c7e3601a50471b5700e214b4ea33724aa",
    "pcss": "4196f40a3198994f3047cf1dabed71f29c79e79a3c1cd0ebf69d4a9ed8e0c76c",
}


def rejects(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("A negative control was unexpectedly accepted")


def synthetic():
    # Small stand-ins to check ledger and cursor invariants. No files or ML stack.
    config = dict(seed=42, recipe="S", recipe_sha256=digest("config"))
    rows = []
    for i in range(21):
        n = 28 if i==20 else 32
        native = dict(step=i+1, epoch=1, raw_targets=66 if i==20 else 60, images=n,
                      augmented_tensors_sha256=digest(i))
        slots = [[i*32+j, digest([i,j])] for j in range(n)]
        traces = digest([s[1] for s in slots])
        aux = dict(step=i+1, native=digest(i), trace=traces, seed=42, historical=[], slots=0,
                   count={str(c):0 for c in range(7)}, candidates=[])
        rows.append(dict(schema=ROW, **config, native=native, slots=slots, b04=aux, b04_sha256=digest(aux),
                         trace_sha256=traces, compact_traces_sha256=digest(0), geometry_sha256=digest(1),
                         hsv_sha256=digest(2), candidate_rows=[]))
    validate_epoch(rows, config, 0)
    rejects(validate_epoch, rows[::-1], config, 0)
    rejects(validate_epoch, rows, {**config,"seed":142}, 0)
    for mutate in (lambda r:r["slots"][0].__setitem__(0,1),
                   lambda r:r.update(trace_sha256=digest("bad")),
                   lambda r:r["native"].update(augmented_tensors_sha256=digest("bad")),
                   lambda r:r["b04"].update(historical=["bad"])):
        bad = deepcopy(rows)
        mutate(bad[0])
        rejects(validate_epoch, bad, config, 0)
    rejects(stream._read, BytesIO(b'{"unbound":1}'))

    # Simulated CPU rendezvous. Exercise a complete read, cancellation, and independent U106 read.
    fake = SimpleNamespace(stdout=BytesIO(), stdin=BytesIO())
    for ticket in ([0,21,21],[3,21,1],[5,1,1]):
        stream._send(fake.stdout, ["end", ticket])
    fake.stdout.seek(0)
    with patch.object(stream, "_config", return_value=({},dict(root="mock",probe=False,arm="j0",plan=None))), \
         patch.object(stream, "read_epoch", side_effect=lambda root,pin,e:list(range(21*e+1,21*e+22))), \
         patch.object(stream, "_receive", side_effect=lambda pipe,row,arm,plan:(row,[])):
        probe = stream.ReplayStream("mock", "pin", "unused", "j0")
        probe.child = fake
        require([v for v,_ in probe.epoch(0)] == list(range(1,22)), "Epoch order")
        partial = probe.epoch(3)
        require(next(partial) == (64,[]), "Partial epoch")
        partial.close()
        require(probe.first_batch(5) == (106,[]) and probe.history == [[0,21,21],[3,21,1],[5,1,1]],
                "Independent resume")
        fake.stdin.seek(0)
        require([json.loads(line) for line in fake.stdin] == [[0,21]] + ["next"]*20 + [[3,21],"cancel",[5,1]],
                "Stream control order")
        probe.spec["probe"] = True
        rejects(probe.first_batch, 5)
    print("PASS synthetic ledger, digest mismatches, cursor cancellation and U106 index")


def preview(path):
    for (recipe,seed),pin in PROOFS.items():
        name = f"rs_{recipe.lower()}_{seed}_proof01.json"
        records = json.loads(verified(path, name, pin).read_bytes())
        modes = {r["mode"]:r for r in records}
        require(len(records)==3 and set(modes)=={"native","baseline","identity"}
                and len({r["manifest"] for r in records})==1, "Wrong preview")
        for run in records:
            rows = run["rows"]
            require(run["recipe"] == recipe and run["seed"] == seed and run["epoch"] == 1
                    and run["steps"] == len(rows) == 21 and [r["step"] for r in rows] == list(range(1,22))
                    and not any(run["guard"].values()) and run["roi"] == sum(r["roi"] for r in rows)
                    and run["slots"] == sum(r["slots"] for r in rows)
                    and digest([[r["native"],r["trace"]] for r in rows]) == run["native_digest"]
                    == modes["native"]["native_digest"]
                    and digest([[r["target"],r["n"],r["roi"],r["slots"]] for r in rows]) == run["auxiliary_digest"],
                    "Preview receipt")
        b = modes["baseline"]
        require(not modes["native"]["slots"] and not modes["native"]["roi"] and b["rows"] == modes["identity"]["rows"],
                "Probe altered N or selected ROIs")
        print(json.dumps({key:b[key] for key in ("recipe","seed","roi","slots","manifest","native_digest","auxiliary_digest")}))
        if (recipe, seed) == ("S",42):
            for arm, expected in PIPES.items():
                folder = path / f"pipe_{arm}01"
                with tarfile.open(verified(folder, "run.tar.gz", expected), "r:gz") as archive:
                    require(archive.extractfile("exit").read().strip() == b"0", "Transport return status")
                    for key in ("CHECKED.json","WORKER.json"):
                        require(archive.getmember(key).isfile() and archive.extractfile(key).read() == (folder/key).read_bytes(),
                                "Transport receipt member")
                check, worker = [json.loads((folder/k).read_bytes()) for k in ("CHECKED.json","WORKER.json")]
                ref = b if arm == "pcss" else modes["native"]
                require(worker["history"] == [[0,21,21]] and not any(worker["guard"].values())
                        and check["arm"] == arm and check["parent_rng_unchanged"] is True
                        and all(check[k] == ref[k] for k in (
                            "epoch","manifest","steps","native_digest","auxiliary_digest","roi","slots")),
                        "Process transport drift")
                print("PASS S42 E1", arm, check["seconds"])


def complete(root, pin):
    """Independently stream each member, count exposures and reject ledger or source drift."""
    header = read_manifest(root, pin)
    totals, expected_sources = Counter(), None
    for i,entry in enumerate(header["epochs"]):
        rows = read_epoch(root, pin, i)
        sources = {s[0] for r in rows for s in r["slots"]}
        expected_sources = expected_sources or sources
        require(sources == expected_sources, "TRAIN source membership changed")
        full = dict(augmented=sum(r["native"]["augmented_targets"] for r in rows),
                    candidates=sum(len(r["candidate_rows"]) for r in rows),
                    roi=sum(len(r["b04"]["historical"]) for r in rows), n_images=sum(r["b04"]["slots"] for r in rows))
        require(all(entry[k]==v for k,v in full.items())
                and max(r["b04"]["slots"] for r in rows)==entry["peak_n"]
                and max(len(r["b04"]["historical"]) for r in rows)==entry["peak_roi"], "Aggregate drift")
        totals.update(full)
        totals.update(steps=len(rows), images=len(sources), raw=sum(r["native"]["raw_targets"] for r in rows),
                      active=sum(bool(r["b04"]["slots"]) for r in rows), size=entry["bytes"])
    print(json.dumps(dict(recipe=header["recipe"], seed=header["seed"], manifest=pin, **totals)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proofs", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest")
    opts = parser.parse_args()
    require(bool(opts.root)==bool(opts.manifest), "Pass both root and manifest")
    synthetic()
    if opts.proofs:
        preview(opts.proofs)
    if opts.root:
        complete(opts.root, opts.manifest)
