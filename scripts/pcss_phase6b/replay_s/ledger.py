"""Read-only TRAIN exposure ledger, independent of the installed ML framework."""
import gzip
import json
import os
from pathlib import Path

from tools.exp18.common import digest, require, sha256, write_json_exclusive

VERSION = "PHASE6B_TRAIN_LEDGER_V1"
ROW = "PHASE6B_TRAIN_BATCH_V1"
SEEDS = (42, 142)
RECIPES = {"A0": .5, "S": .2}
PROOF = ("native","trace_sha256","compact_traces_sha256","geometry_sha256","hsv_sha256")


def verified(root, relative, pin, size=None):
    root = Path(root).absolute()
    path = root / relative
    require(path.is_relative_to(root) and path.resolve(strict=True) == path and path.is_file()
            and (size is None or path.stat().st_size == size) and sha256(path) == pin, "Unbound ledger file")
    return path


def validate_row(row, header, epoch, index):
    require(row["schema"] == ROW and all(row[k] == header[k] for k in ("recipe","seed","recipe_sha256")),
            "Recipe mismatch")
    native, aux = row["native"], row["b04"]
    require(native["step"] == aux["step"] == epoch*21+index+1 and native["epoch"] == epoch+1
            and native["images"] == (28 if index == 20 else 32) == len(row["slots"])
            and native["augmented_tensors_sha256"] == aux["native"]
            and row["trace_sha256"] == aux["trace"] == digest([s[1] for s in row["slots"]])
            and aux["seed"] == header["seed"] and digest(aux) == row["b04_sha256"]
            and all(len(row[k]) == 64 for k in PROOF[1:]), "TRAIN identity")
    cells = {c[0]:c for c in aux["candidates"]}
    chosen = set(aux["historical"])
    require(len(cells) == len(aux["candidates"]) == sum(aux["count"].values())
            and list(cells) == [c[0] for c in row["candidate_rows"]]
            and len(chosen) == len(aux["historical"]) and chosen <= cells.keys()
            and len({cells[k][1] for k in chosen}) == aux["slots"] and not aux["count"]["5"]
            and all(c[2]>0 and 0 <= c[1] < native["images"] and len(c[-1]) == 64 for c in cells.values()),
            "Candidate or budget membership")


def validate_epoch(rows, header, epoch):
    require(len(rows) == 21 and sum(r["native"]["raw_targets"] for r in rows) == 1266
            and len({k[0] for r in rows for k in r["slots"]}) == 668, "Incomplete TRAIN epoch")
    for i,r in enumerate(rows):
        validate_row(r, header, epoch, i)


def save_epoch(root, header, rows, epoch):
    validate_epoch(rows, header, epoch)
    folder = root / "epochs"
    name = f"E{epoch+1:03d}"
    path = folder / (name + ".jsonl.gz")
    with path.open("xb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=3) as gz:
            for row in rows:
                gz.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")).encode("utf-8") + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    stats = dict(augmented=sum(r["native"]["augmented_targets"] for r in rows),
                 candidates=sum(len(r["b04"]["candidates"]) for r in rows),
                 roi=sum(len(r["b04"]["historical"]) for r in rows),
                 n_images=sum(r["b04"]["slots"] for r in rows),
                 peak_roi=max(len(r["b04"]["historical"]) for r in rows),
                 peak_n=max(r["b04"]["slots"] for r in rows))
    entry = dict(epoch=epoch+1, file=path.name, bytes=path.stat().st_size, sha256=sha256(path),
                 rows_sha256=digest(rows), **stats)
    write_json_exclusive(folder / (name + ".json"), entry)
    read_member(root, header, entry)
    return entry


def read_member(root, header, entry):
    epoch = entry["epoch"] - 1
    require(0 <= epoch < 200 and entry["file"] == f"E{epoch+1:03d}.jsonl.gz", "Unsafe epoch")
    file = verified(root, "epochs/" + entry["file"], entry["sha256"], entry["bytes"])
    rows = [json.loads(s) for s in gzip.decompress(file.read_bytes()).splitlines()]
    require(digest(rows) == entry["rows_sha256"], "Replay content mismatch")
    validate_epoch(rows, header, epoch)
    return rows


def read_manifest(root, manifest_sha256, *, full=True):
    header = json.loads(verified(root, "SEALED.json", manifest_sha256).read_bytes())
    ids = [v["epoch"] for v in header["epochs"]]
    require(header["schema"] == VERSION and header["seed"] in SEEDS and header["recipe"] in RECIPES
            and digest(header["configuration"]) == header["recipe_sha256"]
            and header["configuration"]["seed"] == header["seed"]
            and header["configuration"]["augmentation"]["scale"] == RECIPES[header["recipe"]]
            and header["split"] == "train" and not any(header["guard"].values())
            and ids and sorted(set(ids)) == ids and 1 <= ids[0] <= ids[-1] <= 200, "Ledger scope or recipe")
    complete = ids == list(range(1,201))
    require(header["status"] == ("SEALED_H200" if complete else "PARTIAL")
            and (complete or not full), "A partial replay cannot supply H200")
    return header


def read_epoch(root, manifest_sha256, epoch):
    """One ordered epoch, zero-based. Formal callers must additionally require a complete read_manifest."""
    header = read_manifest(root, manifest_sha256, full=False)
    entry, = [v for v in header["epochs"] if v["epoch"] == epoch+1]
    return read_member(root, header, entry)


def seal(root, header, members, events):
    members = sorted(members, key=lambda x:x["epoch"])
    require(not any(events.values()) and members, "CPU scope")
    status = "SEALED_H200" if [x["epoch"] for x in members] == list(range(1,201)) else "PARTIAL"
    require(len(set(x["epoch"] for x in members)) == len(members), "Repeated epoch")
    marker = {**header, "status":status, "epochs":members, "guard":dict(events)}
    pin = write_json_exclusive(root / "SEALED.json", marker)["sha256"]
    read_manifest(root, pin, full=False)
    return pin
