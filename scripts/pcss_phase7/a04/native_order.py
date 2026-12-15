"""Capture and join native confidence permutations on the evaluation host. Python + NumPy only."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

# Preserve the pinned Phase 6 reducer byte-for-byte, including its precision and sorting algorithm.
NATIVE = """import io,sys,numpy as np
assert np.__version__=='2.3.2'
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as z:
    orders={k:np.argsort(-z[k]).astype('<i4') for k in z.files}
buf=io.BytesIO()
np.savez(buf,**orders)
sys.stdout.buffer.write(buf.getvalue())
"""

CODE = hashlib.sha256(NATIVE.encode()).hexdigest()
ROLES = ("MASTER", "EMA")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe(path):
    path = path.absolute()
    require(not {"test", "testing"}.intersection(k.casefold() for k in path.parts)
            and path.resolve(strict=True) == path, "Unsafe input path")
    return path


def sha(path):
    with safe(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def read(path):
    return json.loads(safe(path).read_bytes())


def scores(root, epoch):
    marker = read(root/"val"/f"epoch_{epoch:03d}.json")
    require(marker["split"] == "VAL" and marker["epoch"] == epoch, "VAL only")
    arrays, records = {}, {}
    for role in ROLES:
        key = f"{epoch:03d}_{role}"
        path = root/"predictions"/(key+".npz")
        side = read(root/"predictions"/(key+".json"))
        receipt = side["receipt"]
        pin = sha(path)
        require(side["archive"] == dict(file=path.name, sha256=pin, bytes=path.stat().st_size)
                and receipt["split"] == "VAL" and receipt["TEST"] == 0 and receipt["role"] == role
                and receipt["epoch"] == epoch and receipt["mode"] == "STANDARD"
                and receipt["prediction_view"] == "one_to_many" and receipt["status"] == "PASS"
                and marker["checkpoint_sha256"] == receipt["checkpoint_sha256"]
                and marker["jobs"][role+"_STANDARD"]["sha256"] == receipt["formal_standard_val_receipt_sha256"],
                "Checkpoint or prediction identity")
        with np.load(path, allow_pickle=False) as z:
            require(json.loads(str(z["receipt"])) == receipt, "NPZ receipt")
            values = np.concatenate([z[f"{i:03d}_conf"] for i in range(154)])
        require(len(values) == side["detections"] <= 46200 and values.dtype in (np.dtype("<f4"), np.dtype("<f8"))
                and values.ndim == 1 and np.isfinite(values).all() and np.all((values >= .001) & (values <= 1.)),
                "Score schema")
        arrays[key] = values
        records[key] = dict(file=pin, scores=array_sha(values), n=len(values))
    return arrays, records


def native(values, records):
    buf = io.BytesIO()
    np.savez(buf, **values)
    result = subprocess.run([sys.executable, "-B", "-c", NATIVE], input=buf.getvalue(),
                            stdout=subprocess.PIPE, check=True)
    with np.load(io.BytesIO(result.stdout), allow_pickle=False) as z:
        require(z.files == list(values), "Native streams")
        orders = {k: z[k] for k in values}
    for k, order in orders.items():
        check_order(order, len(values[k]))
        local = np.argsort(-values[k])
        require(np.array_equal(order, local), "Inconsistent native sort")
        records[k].update(order=array_sha(order), different=0)
    return orders


def check_order(order, n):
    require(order.dtype == np.dtype("<i4") and order.shape == (n,)
            and np.array_equal(np.sort(order), np.arange(n)), "Invalid permutation")


def join(segment_dir, epoch):
    folder = safe(segment_dir/f"E{epoch:03d}")
    metadata = read(folder/"orders.json")
    path = folder/"orders.npz"
    keys = [f"{epoch:03d}_{role}" for role in ROLES]
    require(metadata["epoch"] == epoch and metadata["done"] is None and metadata["code"] == CODE
            and sha(path) == metadata["orders"] and metadata["native"] == "2.3.2"
            and set(metadata["streams"]) == set(keys), "Segment manifest")
    with np.load(path, allow_pickle=False) as z:
        require(z.files == keys, "Segment streams")
        arrays = {k: z[k] for k in keys}
    for key, order in arrays.items():
        row = metadata["streams"][key]
        check_order(order, row["n"])
        require(row["order"] == array_sha(order), "Segment hash")
    return arrays, metadata["streams"]


def seal(out, orders, streams, pin, epoch):
    out = out.absolute()
    require(not {"test", "testing"}.intersection(k.casefold() for k in out.parts)
            and not out.exists() and out.resolve() == out, "Need a new safe output directory")
    out.mkdir(parents=True, exist_ok=False)
    path = out/"orders.npz"
    with path.open("xb") as stream:
        np.savez(stream, **orders)
    with np.load(path, allow_pickle=False) as z:
        require(z.files == list(orders) and all(np.array_equal(z[k], orders[k]) for k in orders), "Write verification")
    rec = dict(done=pin, epoch=epoch, code=CODE, orders=sha(path), streams=streams,
               local=np.__version__, native="2.3.2", collector=sha(Path(__file__)))
    with (out/"orders.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(rec, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    print("PASS", len(orders), sha(out/"orders.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--done-sha")
    mode.add_argument("--epoch", type=int, choices=range(5, 201, 5))
    parser.add_argument("--segments", type=Path)
    args = parser.parse_args()
    require(np.__version__ == "2.3.2" and CODE == "eb120fbf8ff16cc7374deafe0b40016cb882dee4071f468e75ec7e03dfba63fb",
            "Run only in the pinned native NumPy environment")
    root = safe(args.root)
    require(not args.out.resolve().is_relative_to(root) and not args.out.exists(), "No write under training root")
    if args.epoch:
        require(not args.segments and args.out.name == f"E{args.epoch:03d}", "Use separate E### directories")
        values, records = scores(root, args.epoch)
        orders = native(values, records)
    else:
        require(sha(root/"DONE.json") == args.done_sha, "DONE identity")
        done = read(root/"DONE.json")
        require(done["status"] == "TRAIN_COMPLETE" and done["stage"] == "formal" and done["TEST"] == 0
                and done["effective_updates"] in (1050, 4200)
                and done["epochs_sha256"] == sha(root/"epochs.jsonl"), "Completed H200 or F50 required")
        epochs = [json.loads(line) for line in (root/"epochs.jsonl").read_bytes().splitlines()]
        require([e["epoch"] for e in epochs] == list(range(1, done["effective_updates"]//21+1)),
                "Missing epoch")
        values, records, orders = {}, {}, {}
        for event in epochs[4::5]:
            epoch = event["epoch"]
            if args.segments:
                part, rec = join(args.segments, epoch)
                orders.update(part)
            else:
                part, rec = scores(root, epoch)
                values.update(part)
            for role in ROLES:
                key = f"{epoch:03d}_{role}"
                require(event["predictions"]["roles"][role]["npz"]["sha256"] == rec[key]["file"],
                        "Segment belongs to a different role or arm")
            records.update(rec)
        if not args.segments:
            orders = native(values, records)
    seal(args.out, orders, records, args.done_sha, args.epoch)


if __name__ == "__main__":
    main()
