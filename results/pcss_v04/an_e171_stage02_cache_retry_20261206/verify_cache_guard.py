"""Exercise the cache policy with disposable synthetic files only."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from isolated_cache_guard import SENTINEL, activate


def main():
    work = Path(sys.argv[1])
    top = work / "runtime" / "triton"
    top.mkdir(parents=True)
    outside = work / "dummy_outside_cache"
    outside.mkdir()
    protected = outside / "synthetic.txt"
    protected.write_bytes(b"outside must survive")
    original = protected.stat()
    digest = hashlib.sha256(protected.read_bytes()).hexdigest()
    link = top / "synthetic_alias"
    link.symlink_to(outside, target_is_directory=True)
    protected_fd = os.open(protected, os.O_WRONLY)
    parent_fd = os.open(outside, os.O_RDONLY | os.O_DIRECTORY)
    activate(work)
    root_id = top.stat().st_ino
    sentinel = top / SENTINEL
    sentinel_id = sentinel.stat().st_ino

    key = top / "key"
    temp = key / "tmp.pid_fixture"
    temp.mkdir(parents=True)
    original_cache = temp / "compiled.so"
    final_cache = key / "compiled.so"
    original_cache.write_bytes(b"synthetic binary")
    os.replace(original_cache, final_cache)
    os.removedirs(temp)
    assert final_cache.read_bytes() == b"synthetic binary" and not temp.exists()
    empty = top / "empty_parent" / "empty_child"
    empty.mkdir(parents=True)
    os.removedirs(empty)
    assert not empty.parent.exists() and top.stat().st_ino == root_id
    with tempfile.TemporaryDirectory() as tempdir:
        (Path(tempdir) / "scratch").write_bytes(b"tempfile cleanup")
    assert not Path(tempdir).exists()

    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".ptx") as ptx:
        ptx.write("synthetic PTX placeholder")
    ptx_path = Path(ptx.name)
    assert ptx_path.read_text() == "synthetic PTX placeholder"
    ptx_path.unlink()
    assert not ptx_path.exists()

    checks = {
        "outside_file_delete": lambda: protected.unlink(),
        "outside_directory_delete": lambda: outside.rmdir(),
        "outside_file_write": lambda: protected.write_bytes(b"blocked"),
        "outside_dir_fd_delete": lambda: os.unlink(protected.name, dir_fd=parent_fd),
        "outside_dir_fd_open": lambda: os.open(protected.name, os.O_WRONLY | os.O_TRUNC, dir_fd=parent_fd),
        "outside_path_truncate": lambda: os.truncate(protected, 0),
        "outside_fd_truncate": lambda: os.ftruncate(protected_fd, 0),
        "cross_root_replace": lambda: os.replace(final_cache, protected),
        "cache_root_delete": lambda: top.rmdir(),
        "sentinel_delete": lambda: sentinel.unlink(),
        "symlink_traversal_delete": lambda: (link / protected.name).unlink(),
    }
    results = {}
    for name, operation in checks.items():
        try:
            operation()
        except PermissionError as exc:
            if "Stage 0.2 Python cache guard" not in str(exc):
                raise
            results[name] = {"denied": True, "errno": exc.errno}
        else:
            raise AssertionError(f"Guard did not block {name}")

    child = """
import sys
from pathlib import Path
try:
    Path(sys.argv[1]).unlink()
except PermissionError as exc:
    if "Stage 0.2 Python cache guard" not in str(exc):
        raise
else:
    raise SystemExit("compiler-style Python exec escaped the guard")
"""
    subprocess.run([sys.executable, "-B", "-c", child, str(protected)], check=True)
    os.close(parent_fd)
    os.close(protected_fd)
    final = protected.stat()
    assert (original.st_ino, original.st_mtime_ns) == (final.st_ino, final.st_mtime_ns)
    assert digest == hashlib.sha256(protected.read_bytes()).hexdigest()
    assert top.stat().st_ino == root_id and sentinel.stat().st_ino == sentinel_id
    print(json.dumps({
        "status": "PASS_PYTHON_CACHE_GUARD",
        "synthetic_cache_publish": True, "temporary_leaf_removed": True,
        "empty_parent_pruned": True, "stock_temporary_directory_removed": True,
        "roots_and_sentinels_preserved": True, "stock_named_ptx_tempfile_removed": True, "synthetic_outside_sha256": digest,
        "synthetic_outside_inode": final.st_ino,
        "checks": results, "python_exec_child_deny": True,
    }, indent=2))


if __name__ == "__main__":
    main()
