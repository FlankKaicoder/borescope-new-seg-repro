"""Seal, test-restore and optionally publish closed Windows Phase 6 result sets."""
import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import tarfile
import tempfile
from uuid import uuid4
import zipfile

from tools.pcss_phase3.archive_index import digest, index_lock, replace_if_stable, revised_index

RUN = "exp18/pcss-phase6-final-20261214"
BATCHES = "_packages"
PACKAGE = "RESULTS.tar.gz"
INVENTORY = "PLAN.json"
SUMS = "LOCAL_SHA256SUMS"
RECEIPT = "VERIFIED.json"
JOURNAL = "PREPARED.json"
COMMITTED = "INDEX_UPDATE.json"
COLUMNS = ("bytes", "sha256", "mode", "uid", "gid", "mtime_ns", "inode", "device", "nlink")
PRIVATE = re.compile(r"^(?:p00(?:_history)?|[bcde][0-9]{2})(?:[-_][a-z0-9]+)*$", re.I)
HOLD = re.compile(r"(?:^|[_. -])(?:returns?|reviews?|human|manual|draft|pending|unsealed|"
                  r"decisions?|adjudication|annotations?|edits?|autosa[v]e|incomplete|wip)(?:[_. -]|$)", re.I)
TEMP = re.compile(r"(?:^|[_. -])(?:cache|__pycache__|tmp[0-9]*|temp|part[0-9]*|partial|bak|lock|"
                  r"crdownload|pyc|swp)(?:[_. -]|$)", re.I)
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def regular(path, directory=False):
    s = path.lstat()
    want = stat.S_ISDIR if directory else stat.S_ISREG
    require(want(s.st_mode) and (directory or s.st_nlink == 1)
            and not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "Expected ordinary directory or single-link file")
    return s


def guarded(path, directory=False):
    # Validate from the drive down. Never follow a junction in a source or destination ancestor.
    require(path.is_absolute() and ".." not in path.parts, "Absolute canonical path required")
    for parent in reversed(path.parents):
        regular(parent, True)
    return regular(path, directory)


def exists(path):
    return os.path.lexists(path)


def load_bytes(path):
    guarded(path)
    return path.read_bytes()


@contextmanager
def output(path):
    guarded(path.parent, True)
    require(not exists(path), "Would overwrite a previous artifact")
    tmp = path.with_name("." + path.name + "." + uuid4().hex + ".part")
    with tmp.open("xb") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    if os.name == "nt":
        os.rename(tmp, path)  # fails if destination already exists
    else:
        os.link(tmp, path)
        tmp.unlink()


def save_once(path, raw):
    if exists(path):
        require(load_bytes(path) == raw, "Conflicting existing artifact")
    else:
        with output(path) as stream:
            stream.write(raw)


def paths(root, tag, create=False):
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", tag) and "test" not in tag,
            "Choose a new lowercase package tag")
    base = root / RUN
    guarded(base, True)
    folder = base / BATCHES
    if create:
        folder.mkdir(exist_ok=True)
        guarded(folder, True)
        (folder / tag).mkdir()
    dest = folder / tag
    guarded(dest, True)
    return base, dest


def exclusion(name):
    folded = name.casefold()
    if ("test" in folded or folded in {"raw", "original", "data", "dataset", "datasets", "images", "labels"}
            or any(s in name for s in ("原始", "测试", "损伤训练数据集"))):
        return "protected"
    if TEMP.search(name) or name.startswith((".", "~")) or name.endswith("~"):
        return "temporary"
    if HOLD.search(name) or any(s in name for s in ("人审", "审核", "审阅", "草稿", "待定", "裁决")):
        return "unsealed_review"
    return ""


def allowed(s):
    p = PurePosixPath(s)
    require(p.parts and not p.is_absolute() and p.as_posix() == s and PRIVATE.fullmatch(p.parts[0]),
            "Source must be an approved relative result path under the current round")
    for part in p.parts:
        require(part not in {".", ".."} and not re.search(r'[\\:<>"|?*\x00-\x1f]', part)
                and not part.endswith((" ", ".")) and not PureWindowsPath(part).is_reserved()
                and not exclusion(part), "Unsafe or excluded source name")
    if p.parts[0].lower().startswith("b03"):
        require(s == "b03/index.html", "B03 only allows the explicitly selected static station")
    return s


def identity(s):
    return dict(bytes=s.st_size, mode=oct(stat.S_IMODE(s.st_mode)), uid=s.st_uid, gid=s.st_gid,
                mtime_ns=s.st_mtime_ns, inode=s.st_ino, device=s.st_dev, nlink=s.st_nlink)


@contextmanager
def stable(path, previous=None):
    original = identity(guarded(path))
    require(previous is None or all(previous[k] == v for k, v in original.items()), "File identity changed")
    with path.open("rb") as stream:
        require(identity(os.fstat(stream.fileno())) == original, "Unexpected opened file")
        yield stream, original
        require(identity(os.fstat(stream.fileno())) == original, "Open file changed")
    require(identity(guarded(path)) == original, "Closed file changed")


def freeze(base, tag, sources):
    excluded, files = Counter(), {}

    def visit(name):
        path = base / allowed(name)
        guarded(path.parent, True)
        if stat.S_ISDIR(path.lstat().st_mode):
            regular(path, directory=True)
            for child in sorted(path.iterdir()):
                reason = exclusion(child.name)
                if reason:
                    excluded[reason] += 1  # No descent or file access for a protected subtree.
                else:
                    visit(name + "/" + child.name)
            return
        require(name.casefold() not in files, "Overlapping sources or case collision")
        with stable(path) as (stream, info):
            files[name.casefold()] = dict(member=name, server_path="", **info,
                                          sha256=hashlib.file_digest(stream, "sha256").hexdigest())

    for source in sorted(sources):
        before = len(files)
        visit(source)
        require(len(files) > before, "Empty approved source")
    require(files, "No approved members")
    return dict(version=1, scope="WINDOWS_LOCAL_ONLY", experiment=RUN, tag=tag,
                sources=sorted(sources), exclusions=dict(excluded), members=[files[k] for k in sorted(files)])


def plan(root, tag, sources):
    base = root / RUN
    guarded(base, True)
    inventory = freeze(base, tag, sources)
    raw = encoded(inventory)
    _, dest = paths(root, tag, create=True)
    save_once(dest / INVENTORY, raw)
    return dict(plan_sha256=digest(raw), files=len(inventory["members"]), excluded=inventory["exclusions"],
                bytes=sum(m["bytes"] for m in inventory["members"]))


def load_plan(dest, tag, pin):
    raw = load_bytes(dest / INVENTORY)
    require(digest(raw) == pin, "Plan digest mismatch")
    data = json.loads(raw)
    require(data["version"] == 1 and data["scope"] == "WINDOWS_LOCAL_ONLY" and data["experiment"] == RUN
            and data["tag"] == tag and data["members"], "Wrong plan identity")
    names = []
    sources = [allowed(source) for source in data["sources"]]
    for item in data["members"]:
        member = allowed(item["member"])
        require(any(member == s or member.startswith(s + "/") for s in sources), "Unplanned member")
        require(item["server_path"] == "" and item["nlink"] == 1 and item["bytes"] >= 0
                and re.fullmatch("[0-9a-f]{64}", item["sha256"]), "Invalid file metadata")
        names.append(member.casefold())
    require(names == sorted(set(names)), "Member collision")
    return data


def sums(plan_data):
    return "".join(m["sha256"] + "  " + m["member"] + "\n" for m in plan_data["members"]).encode("utf-8")


def pack(base, path, members):
    with output(path) as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3,
                                           mtime=0) as gz, tarfile.open(mode="w|", fileobj=gz) as tar:
        for item in members:
            with stable(base / item["member"], item) as (body, _):
                info = tarfile.TarInfo(item["member"])
                info.size = item["bytes"]
                info.mode = int(item["mode"], 8)
                info.mtime = item["mtime_ns"] // 10**9
                tar.addfile(info, body)


def audit_package(dest, inventory):
    members = inventory["members"]
    sample = max(members, key=lambda m: (Path(m["member"]).suffix.lower() in {".pt", ".npz", ".zip"},
                                         m["bytes"]))
    sample_zip = Path(sample["member"]).suffix.lower() in {".pt", ".npz", ".zip"}
    manifest = load_bytes(dest / SUMS)
    require(manifest == sums(inventory), "Local checksum manifest mismatch")
    with stable(dest / PACKAGE) as (stream, info):
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with gzip.GzipFile(fileobj=stream, mode="rb") as raw, tarfile.open(
                fileobj=raw, mode="r|", bufsize=512) as tar:
            for member, row in zip(tar, members, strict=True):
                require(member.name == row["member"] and member.type == tarfile.REGTYPE
                        and member.size == row["bytes"] and member.mode == int(row["mode"], 8)
                        and member.mtime == row["mtime_ns"] // 10**9 and not member.linkname
                        and not member.sparse, "Archive member identity mismatch")
                with tar.extractfile(member) as body:
                    if row == sample:
                        # Never extract an archive-supplied path. Restore one member into a fresh private file.
                        with tempfile.TemporaryDirectory(dir=dest) as tmp:
                            restored = Path(tmp) / "member.bin"
                            with restored.open("xb") as out:
                                while block := body.read(CHUNK):
                                    out.write(block)
                            with stable(restored) as (copy, meta):
                                require(meta["bytes"] == row["bytes"], "Restored length mismatch")
                                observed = hashlib.file_digest(copy, "sha256").hexdigest()
                                if sample_zip:
                                    with zipfile.ZipFile(copy) as z:
                                        require(z.namelist() and z.testzip() is None, "Restored ZIP CRC error")
                    else:
                        observed = hashlib.file_digest(body, "sha256").hexdigest()
                    require(observed == row["sha256"], "Member digest mismatch")
            # Consume the gzip trailer and validate the TAR end blocks as well as its padding.
            end = tar.offset
            while block := raw.read(CHUNK):
                require(not any(block), "Unexpected data after archive end")
            require(raw.tell() == ((end + 1024 + 10239) // 10240) * 10240, "Truncated or extended TAR")
    return dict(status="VERIFIED", scope="WINDOWS_LOCAL_ONLY", stage=inventory["tag"], archive=PACKAGE,
                sha256=archive_sha, archive_bytes=info["bytes"], member_count=len(members),
                uncompressed_bytes=sum(m["bytes"] for m in members), plan_sha256=digest(encoded(inventory)),
                local_member_manifest_sha256=digest(manifest),
                restore_sample=dict(member=sample["member"], sha256=sample["sha256"],
                                    bytes=sample["bytes"], zip_crc=True if sample_zip else None))


def stage(root, tag, plan_pin):
    base, dest = paths(root, tag)
    inventory = load_plan(dest, tag, plan_pin)
    require(freeze(base, tag, inventory["sources"]) == inventory, "Re-plan changed source set")
    save_once(dest / SUMS, sums(inventory))
    if not exists(dest / PACKAGE):
        pack(base, dest / PACKAGE, inventory["members"])
    result = audit_package(dest, inventory)
    require(freeze(base, tag, inventory["sources"]) == inventory, "Source changed during transfer")
    receipt = encoded(result)
    save_once(dest / RECEIPT, receipt)
    return dict(receipt_sha256=digest(receipt), **result)


def verify(root, tag, receipt_pin):
    _, dest = paths(root, tag)
    raw = load_bytes(dest / RECEIPT)
    require(digest(raw) == receipt_pin, "Receipt digest mismatch")
    receipt = json.loads(raw)
    inventory = load_plan(dest, tag, receipt["plan_sha256"])
    require(audit_package(dest, inventory) == receipt, "Archive verification failed")
    return receipt, inventory


def rows(root, dest, inventory, receipt):
    archive_name = (dest / PACKAGE).relative_to(root).as_posix()
    detail = [{"server_path": "", "archive": archive_name, "member": m["member"], "kind": "file",
               **{k: m[k] for k in COLUMNS}, "link_target": "", "server_status": "LOCAL_ONLY"}
              for m in inventory["members"]]
    summary = dict(experiment=RUN, package=archive_name, kind="LOCAL_RESULTS", files=len(detail),
                   original_bytes=receipt["uncompressed_bytes"], archive_bytes=receipt["archive_bytes"],
                   sha256=receipt["sha256"], verified=True, removed_files=0, resident_files=0,
                   original_roots="", status="VERIFIED_LOCAL_ARCHIVE")
    return archive_name, [("files.csv", "archive", detail), ("index.csv", "package", [summary])]


def revisions(folder, archive_name, items, suffix=""):
    changes = {}
    for name, key, entries in items:
        path = folder / (name + suffix)
        guarded(path)
        changes[name] = revised_index(path, key, archive_name, entries)
    return changes


def transaction(root, dest, archive_name, items, receipt_pin):
    # Both checksummed predecessors must exist before the journal can authorize either replacement.
    journal = dest / JOURNAL
    marker = dest / COMMITTED
    live = revisions(root, archive_name, items)
    if not exists(journal):
        require(not exists(marker) and all(before != after for before, after in live.values()),
                "Unjournaled or conflicting index entry")
        for name, (before, _) in live.items():
            save_once(dest / (name + ".before"), before)
    prior = revisions(dest, archive_name, items, ".before")
    require(all(before != after for before, after in prior.values()), "Invalid transaction predecessors")
    report = dict(archive=archive_name, verified_receipt_sha256=receipt_pin, indexed_source_files=len(items[0][2]),
                  index_files={k: dict(before_sha256=digest(a), after_sha256=digest(b))
                               for k, (a, b) in prior.items()})
    prepared = encoded(dict(status="PREPARED", **report))
    committed = dict(status="PUBLISHED", **report)
    save_once(journal, prepared)
    if exists(marker):
        require(load_bytes(marker) == encoded(committed) and all(a == b for a, b in live.values()),
                "Published rows or transaction marker changed")
        return committed

    # On retry, permit a mix of exact PRE and POST states only, never an unrelated later revision.
    for name, (current, _) in live.items():
        require(current in prior[name], "Unrelated index change since PREPARED")
    try:
        for name, (before, after) in prior.items():
            if live[name][0] == before:
                replace_if_stable(root / name, before, after)
            require(load_bytes(root / name) == after, "Index readback failed")
        require(all(a == b for a, b in revisions(root, archive_name, items).values()), "Row readback failed")
        save_once(marker, encoded(committed))
    except BaseException:
        # Restore only exact POST bytes. A power loss is recoverable by re-running publish with the same pin.
        if not exists(marker):
            for name, (before, after) in reversed(list(prior.items())):
                if load_bytes(root / name) == after:
                    replace_if_stable(root / name, after, before)
        raise
    return committed


def publish(root, tag, receipt_pin):
    base, dest = paths(root, tag)
    lock = root / ".pcss-index-update.lock"
    if exists(lock):
        guarded(lock)
    with index_lock(root):
        for other in (base / BATCHES).iterdir():
            guarded(other, True)
            require(other == dest or not exists(other / JOURNAL) or exists(other / COMMITTED),
                    "Recover the outstanding Phase 6 index transaction first")
            require(not exists(other / "RETENTION_PREPARED.json") or exists(other / "RETENTION_COMMITTED.json"),
                    "Recover the pending formal arm retention transition first")
        receipt, inventory = verify(root, tag, receipt_pin)
        name, items = rows(root, dest, inventory, receipt)
        return transaction(root, dest, name, items, receipt_pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-root", type=Path, required=True, help="Absolute Windows archive root")
    parser.add_argument("--tag", required=True, help="Unique lowercase package identifier")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan").add_argument("--source", action="append", required=True,
                                        help="Exact relative result file or closed subtree. May repeat.")
    sub.add_parser("stage").add_argument("--plan-sha256", required=True)
    for action in ("verify", "publish"):
        sub.add_parser(action).add_argument("--receipt-sha256", required=True)
    a = parser.parse_args()
    root = a.index_root
    if a.action == "plan":
        result = plan(root, a.tag, a.source)
    elif a.action == "stage":
        result = stage(root, a.tag, a.plan_sha256)
    elif a.action == "verify":
        result, _ = verify(root, a.tag, a.receipt_sha256)
    else:
        result = publish(root, a.tag, a.receipt_sha256)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
