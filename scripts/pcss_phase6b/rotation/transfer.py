"""Resumable gzip members forming one conventional TAR. No model deserialization on Windows."""
import gzip
import hashlib
from io import BytesIO
import json
import os
import pickletools
import re
import struct
import tarfile
import tempfile
import zipfile

from scripts.pcss_phase6b.p00.archive import (CHUNK, digest, encoded, exists, guarded, load_bytes,
                                              require, stable, sums)
from .scope import ARCHIVE, SCHEMA, address, inventory_check

PLAN = "REMOTE_INVENTORY.json"
SUMS = "REMOTE_SHA256SUMS"
RECEIPT = "VERIFIED.json"
FRAMES = "FRAMES.jsonl"
PARTIAL = "ARM.partial"
LIMIT = 512 * 1024**2


def header(m):
    info = tarfile.TarInfo(m["member"])
    info.uid, info.gid = m["uid"], m["gid"]
    info.mode, info.size = int(m["mode"], 8), m["bytes"]
    info.mtime = m["mtime_ns"] // 10**9
    return info.tobuf(format=tarfile.USTAR_FORMAT)


def padded(n):
    return (-n) % 512


def marker(size):
    return bytes(1024 + (-(size + 1024)) % 10240)


def send(raw, owned, members, start):
    require(0 <= start <= len(members), "Invalid resume frame")
    size = 0
    for i, row in enumerate(members):
        size += 512 + row["bytes"] + padded(row["bytes"])
        if i < start:
            continue
        require(row["bytes"] < LIMIT, "Single member exceeds transfer budget")
        data = BytesIO()
        with stable(owned / row["relative"], row) as (stream, _), gzip.GzipFile(
                filename="", fileobj=data, mode="wb", mtime=0, compresslevel=2) as part:
            h = hashlib.sha256()
            part.write(header(row))
            while block := stream.read(CHUNK):
                h.update(block)
                part.write(block)
            require(h.hexdigest() == row["sha256"], "Source changed during transfer")
            part.write(bytes(padded(row["bytes"])))
        raw.write(struct.pack("!QQ", i, data.tell()))
        raw.write(data.getbuffer())
        raw.flush()
    footer = gzip.compress(marker(size), mtime=0)
    raw.write(struct.pack("!QQ", len(members), len(footer)))
    raw.write(footer)
    raw.flush()


def progress(dest):
    partial, ledger = dest / PARTIAL, dest / FRAMES
    if not exists(partial):
        require(not exists(ledger), "Partial package missing")
        return 0
    with stable(partial) as (stream, _):
        records = load_bytes(ledger).splitlines() if exists(ledger) else []
        for i, line in enumerate(records):
            row = json.loads(line)
            require(row["position"] == i and 0 < row["size"] < LIMIT
                    and row["sha256"] == digest(stream.read(row["size"])), "Unconfirmed frame in partial package")
        require(not stream.read(1), "Unjournaled local write. Preserve and retry with a fresh tag")
        return len(records)


def take(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError("Interrupted transfer")
    return data


def receive(stream, dest, members, start):
    partial, ledger = dest / PARTIAL, dest / FRAMES
    require(not exists(dest/ARCHIVE), "Final package already exists")
    guarded(dest, True)
    for path in (partial, ledger):
        if exists(path):
            guarded(path)
    for i in range(start, len(members)+1):
        index, n = struct.unpack("!QQ", take(stream, 16))
        require(index == i and 0 < n < LIMIT, "Invalid frame")
        part = take(stream, n)
        if i == len(members):
            # Record the trailer only after the SSH process has closed normally.
            require(not stream.read(1), "Unexpected trailing transport bytes")
            return part
        m = members[i]
        with gzip.GzipFile(fileobj=BytesIO(part), mode="rb") as f:
            require(take(f, 512) == header(m), "Transferred header mismatch")
            h = hashlib.sha256()
            left = m["bytes"]
            while left:
                block = take(f, min(left, CHUNK))
                h.update(block)
                left -= len(block)
            require(h.hexdigest() == m["sha256"] and f.read(512) == bytes(padded(m["bytes"])), "Invalid frame")
        record = dict(position=i, size=n, sha256=digest(part))
        for path, content in ((partial, part), (ledger, (json.dumps(record)+"\n").encode())):
            with path.open("ab") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())


def finish(dest, members, trailer):
    n = sum(512 + r["bytes"] + padded(r["bytes"]) for r in members)
    require(gzip.decompress(trailer) == marker(n) and progress(dest) == len(members),
            "Bad trailer or incomplete transfer")
    with (dest/PARTIAL).open("ab") as f:
        f.write(trailer)
        f.flush()
        os.fsync(f.fileno())
    require(not exists(dest/ARCHIVE), "Archive collision")
    # Production Windows rename is exclusive. The source is a new private staging file.
    os.rename(dest/PARTIAL, dest/ARCHIVE)


def pt_zip(z):
    entries = z.infolist()
    paths = [x.filename for x in entries]
    require(len(paths) == len(set(paths)) and "archive/data.pkl" in paths
            and all(re.fullmatch(r"archive/(?:data\.pkl|version|byteorder|\.format_version|"
                                 r"\.storage_alignment|\.data/serialization_id|data/[0-9]+)", p)
                    for p in paths), "Foreign PT payload")
    storage = sorted(int(p.rsplit("/",1)[-1]) for p in paths if p.startswith("archive/data/"))
    require(storage and storage == list(range(len(storage))), "Discontinuous tensor storage")
    require(all(x.compress_type == zipfile.ZIP_STORED for x in entries)
            and z.read("archive/version").strip().isdigit()
            and z.read("archive/byteorder").strip() == b"little", "Invalid Torch container")
    # Opcode inspection only. No reducers, GLOBAL resolution or pickle.load.
    keys = {value for op, value, _ in pickletools.genops(z.read("archive/data.pkl"))
            if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8")}
    require({"PCSS_PHASE5_FULL_CHECKPOINT_V1", "bindings", "owner", "step", "epoch", "state", "ema",
             "optimizer", "optimizer_names", "scheduler", "criterion", "role_state_sha256", "policy",
             "scaler", "backend", "rng", "training_modes", "ema_modes", "class_names", "model_config",
             *(str(i) for i in storage)} <= keys, "Incomplete serialized state")
    return len(storage)


def verify_archive(dest, plan, task, arm):
    inventory_check(plan, task, arm)
    members = plan["members"]
    manifest = load_bytes(dest/SUMS)
    require(manifest == sums(plan) and encoded(plan) == load_bytes(dest/PLAN), "Plan or checksums differ")
    tensors, restored, npz_count = {}, [], 0
    with stable(dest/ARCHIVE) as (file, info):
        pin = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        with gzip.GzipFile(fileobj=file, mode="rb") as raw:
            for row in members:
                require(take(raw, 512) == header(row), "Member path, size, mode, owner or mtime differs")
                h = hashlib.sha256()
                pt, npz = (row["relative"].endswith(ext) for ext in (".pt", ".npz"))
                if pt or npz:
                    with tempfile.TemporaryFile(dir=dest) as copy:
                        left = row["bytes"]
                        while left:
                            block = take(raw, min(left, CHUNK))
                            copy.write(block)
                            h.update(block)
                            left -= len(block)
                        copy.flush()
                        copy.seek(0)
                        require(hashlib.file_digest(copy, "sha256").hexdigest() == row["sha256"],
                                "Restored binary mismatch")
                        with zipfile.ZipFile(copy) as z:
                            if pt:
                                tensors[row["relative"]] = pt_zip(z)
                                restored.append(row["relative"])
                            else:
                                n = z.namelist()
                                require(len(set(n)) == len(n) and "receipt.npy" in n
                                        and all(re.fullmatch("[a-zA-Z0-9_]+[.]npy", p) for p in n), "Invalid NPZ")
                                npz_count += 1
                            require(z.testzip() is None, "ZIP CRC failure")
                else:
                    h.update(take(raw, row["bytes"]))
                require(h.hexdigest() == row["sha256"] and take(raw, padded(row["bytes"])) ==
                        bytes(padded(row["bytes"])), "Member hash or TAR padding differs")
            tail = marker(raw.tell())
            require(raw.read(len(tail)+1) == tail, "Truncated gzip or extra TAR content")
    require(len(restored) == 41 and npz_count == 80, "Unexpected binary population")
    return dict(status="VERIFIED", schema=SCHEMA, stage="formal", server_base=address(task, arm),
                archive=ARCHIVE, sha256=pin, archive_bytes=info["bytes"], member_count=len(members),
                uncompressed_bytes=sum(m["bytes"] for m in members), checkpoint_pt_members=41,
                remote_inventory_sha256=digest(encoded(plan)), remote_member_manifest_sha256=digest(manifest),
                storage_counts=tensors, npz_crc_checked=npz_count, server_torch_cpu_epochs=plan["torch_cpu_epochs"])
