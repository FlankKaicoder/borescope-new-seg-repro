"""List Pilot-AN Update3571 snapshot candidates on the original Linux host."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import zipfile


BASE = Path("/root/autodl-tmp")
RUN = BASE / "pcss_v04_continue_h200_seed42_20261130"
AN = RUN / "pilot_an"
CONTROL = BASE / "pcssc_h200_control_20261130"
PRIOR = BASE / "pcss_v04_pilot_seed42_20261130"
TARGET = re.compile(r"(?<!\d)0*357[12](?!\d)|(?<![a-z0-9])e0*171(?!\d)", re.I)
RECOVERY = re.compile(r"pcss|backup|recover|snapshot|archive|coredump|checkpoint|crash", re.I)
STATE = re.compile(r"\.(?:pt|pth|ckpt|pkl|pickle|state|safetensors|snapshot|dump|core|dmp|bin|npz|npy|backup|bak|tmp)(?:\.(?:gz|zst|lz4))?$", re.I)
CORE = re.compile(r"^(?:core(?:\.|$)|.*\.crash$)", re.I)
ARCHIVE = re.compile(r"\.(?:tar(?:\.gz|\.xz|\.bz2)?|tgz|zip|7z|rar|zst)$", re.I)
PROTECTED = {"test", "tests", "testing", "val", "validation", "images", "labels",
             "dataset", "datasets", "__pycache__", ".git", ".venv", "site-packages",
             ".ssh", ".gnupg", "损伤训练数据集"}
MAX_ARCHIVE = 128 * 1024**2
TEST_SEGMENT = re.compile(r"(?:^|[/_.-])(?:test|tests|testing)(?:[/_.-]|$)", re.I)


def forbidden(name):
    return name.lower() in PROTECTED or bool(
        re.search(r"(?:^|[_.-])(?:test|tests|testing|val|validation)(?:[_.-]|$)", name, re.I)
    )


def sha(path):
    handle = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            handle.update(block)
    return handle.hexdigest()


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def inventory():
    protected_roots = [BASE, Path("/tmp"), Path("/var/tmp"), Path("/var/crash"),
                       Path("/var/lib/systemd/coredump"), Path("/run/systemd/coredump"),
                       Path("/root/.cache/apport")]
    anchors = [AN / "checkpoints/E170.pt", AN / "checkpoints/E170.receipt.json",
               AN / "steps.jsonl", AN / "epochs.jsonl", AN / "HOLD_E171_RECEIPT.json",
               RUN / "RECOVERY_HOLD.json", CONTROL / "worker_pilot_an_recovery.log"]
    exact_paths = [AN / "checkpoints/E171.pt", AN / "checkpoints/E171.receipt.json",
                   AN / "checkpoints/update_003571.pt", AN / "checkpoints/update_003571_r0.pt",
                   AN / "checkpoints/Update3571.pt", Path("/root/backup"), Path("/root/backups")]
    official = {str(path): file_receipt(path) for path in anchors if path.is_file() and not path.is_symlink()}
    first = anchors[0].stat().st_mtime if str(anchors[0]) in official else 0
    last = anchors[5].stat().st_mtime if str(anchors[5]) in official else 0
    recent_window = (first - 300, last + 300) if first and last else None
    roots, stats, hits, archive_names, skipped_archives, skipped_links, errors = [], [], [], [], [], [], []

    for entry in sorted(os.scandir("/root"), key=lambda row: row.name):
        if not forbidden(entry.name) and RECOVERY.search(entry.name):
            if entry.is_dir(follow_symlinks=False):
                protected_roots.append(Path(entry.path))
            elif entry.is_symlink():
                skipped_links.append(entry.path)

    for root in dict.fromkeys(protected_roots):
        counts = Counter()
        if not root.is_dir() or root.is_symlink():
            roots.append({"path": str(root), "status": "missing_or_symlink"})
            continue
        roots.append({"path": str(root), "status": "scanned"})
        device = root.stat().st_dev
        remaining = [root]
        while remaining:
            directory = remaining.pop()
            counts["directories"] += 1
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if forbidden(entry.name):
                            counts["protected_paths_pruned_without_access"] += 1
                            continue
                        path = Path(entry.path)
                        if entry.is_symlink():
                            counts["symlinks_ignored"] += 1
                            if TARGET.search(entry.name) or (CORE.search(entry.name) and not path.is_relative_to(BASE)):
                                skipped_links.append(entry.path)
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.stat(follow_symlinks=False).st_dev == device:
                                remaining.append(path)
                            else:
                                counts["other_filesystems_pruned"] += 1
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        counts["regular_files"] += 1
                        scoped = path.is_relative_to(RUN) or path.is_relative_to(CONTROL) or path.is_relative_to(PRIOR)
                        owner = bool(RECOVERY.search(str(path.parent)) or scoped)
                        if ARCHIVE.search(entry.name) and (TARGET.search(entry.name) or "pcss" in str(path).lower()):
                            archive_names.append(path)
                        hint = bool(TARGET.search(entry.name))
                        binary = bool(STATE.search(entry.name) or CORE.search(entry.name))
                        stamp = entry.stat(follow_symlinks=False)
                        in_window = recent_window is not None and recent_window[0] <= stamp.st_mtime <= recent_window[1]
                        if hint or (binary and (scoped or in_window or
                                               (owner and "pcss" in str(path).lower()) or root.name == "coredump")):
                            hits.append({"path": entry.path, "bytes": stamp.st_size, "mtime_utc": utc(stamp.st_mtime),
                                         "explicit_step_or_epoch_name": hint, "state_or_dump_extension": binary})
            except OSError as exc:
                errors.append({"path": str(directory), "error": str(exc)})
        stats.append({"root": str(root), **counts})

    archives = []
    for path in sorted(set(archive_names)):
        size = path.stat().st_size
        if size > MAX_ARCHIVE:
            skipped_archives.append({"path": str(path), "bytes": size, "reason": "outside bounded archive header scan"})
            continue
        try:
            if path.name.lower().endswith(".zip"):
                with zipfile.ZipFile(path) as stream:
                    names = [item.filename for item in stream.infolist() if not item.is_dir()]
            elif path.name.lower().endswith((".tar", ".tgz", ".tar.gz", ".tar.xz", ".tar.bz2")):
                with tarfile.open(path, "r:*") as stream:
                    names = [item.name for item in stream if item.isfile()]
            else:
                skipped_archives.append({"path": str(path), "bytes": size, "reason": "unsupported archive for header scan"})
                continue
            eligible = [name for name in names if not any(forbidden(part) for part in Path(name).parts)]
            matches = [name for name in eligible if TARGET.search(Path(name).name) or
                       STATE.search(Path(name).name) or CORE.search(Path(name).name) or ARCHIVE.search(Path(name).name)]
            contains_test_names = any(TEST_SEGMENT.search(name) for name in names)
            archives.append({"path": str(path), "sha256": None if contains_test_names else sha(path),
                             "regular_members": len(names), "matching_member_names": matches,
                             "test_named_members_excluded": contains_test_names})
        except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
            errors.append({"path": str(path), "error": str(exc)})

    stage_root = AN / "epoch_cache"
    packet_candidates = []
    for stage in sorted(stage_root.glob("000120_*")):
        if stage.is_symlink() or not stage.is_dir():
            continue
        for part in ("manifest.json", "train_identity.json", "batch_000.packet", "batch_001.packet"):
            path = stage / part
            if path.is_file() and not path.is_symlink():
                packet_candidates.append(file_receipt(path))

    return {
        "schema": "PCSS_AN_3571_REMOTE_READ_ONLY_INVENTORY_V1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_roots": roots, "scope_counts": stats, "exact_paths": {str(path): path.exists() for path in exact_paths},
        "symlink_candidates_not_followed": sorted(set(skipped_links)),
        "archived_headers_only": archives, "skipped_archives": skipped_archives,
        "errors": errors, "official_receipts": official, "e171_input_packets": packet_candidates,
        "metadata_hits": sorted(hits, key=lambda row: row["path"]),
        "mtime_window_utc": [utc(value) for value in recent_window] if recent_window else None,
        "core_pattern": Path("/proc/sys/kernel/core_pattern").read_text().strip(),
    }


def file_receipt(path):
    stamp = path.stat()
    return {"path": str(path), "sha256": sha(path), "bytes": stamp.st_size,
            "mtime_utc": utc(stamp.st_mtime), "mtime_ns": stamp.st_mtime_ns}


if __name__ == "__main__":
    json.dump(inventory(), sys.stdout, ensure_ascii=True, indent=2, sort_keys=True)
    print()
