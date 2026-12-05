"""Scope Python filesystem mutations to one real E171 forensic run.

Like the previous isolated runner, this uses the Python audit hook. Native
toolchains and extensions run under the trust boundary of the approved code.
"""
import errno
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

DATA = Path("/root/autodl-tmp")
SENTINEL = ".cache_root_keep"
WORK_ENV = "PCSS_E171_REAL_GUARD_WORK"
ENV_DIRS = {
    "TMPDIR": "tmp",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "CUDA_CACHE_PATH": "cuda",
    "XDG_CACHE_HOME": "cache",
    "TORCH_HOME": "torch",
    "MPLCONFIGDIR": "matplotlib",
    "YOLO_CONFIG_DIR": "ultralytics",
    "HOME": "home",
}
CLEANUP_ROOTS = {"tmp", "inductor", "triton", "cuda"}
_active_work = None
_train_guard = None


def absolute(value, dir_fd=-1):
    path = Path(os.fsdecode(value))
    if ".." in path.parts:
        raise ValueError("parent traversal")
    if path.is_absolute():
        return path
    if dir_fd in (-1, None):
        return Path.cwd() / path
    if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
        raise ValueError("dir_fd must be a directory")
    return fd_path(dir_fd) / path


def fd_path(fd):
    name = os.readlink(f"/proc/self/fd/{fd}")
    if not name.startswith("/") or name.endswith(" (deleted)"):
        raise ValueError("non-path or detached file descriptor")
    path = Path(name)
    current = os.stat(path, follow_symlinks=False)
    held = os.fstat(fd)
    if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
        raise ValueError("descriptor path identity changed")
    return path


def mutating(flags):
    tmpfile = getattr(os, "O_TMPFILE", 0)
    return bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
                or tmpfile and flags & tmpfile == tmpfile)


def activate(work):
    global _active_work, _train_guard
    work = Path(work)
    run_root = work.parent
    if (run_root.parent != DATA or not run_root.name.startswith("pcss171r_")
            or work.resolve(strict=True) != work or work.name != "run"):
        raise ValueError("unexpected real E171 work directory")
    historical = DATA / "borescope-exp18-formal-41e09fe"
    historical_paths = [str(work / "modules" / name)
                        for name in ("recovery", "continuation", "report_repair", "legacy")]
    historical_paths.append(str(historical))
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    sys.path[:0] = [item for item in historical_paths if item not in sys.path]
    from tools.exp18.guards import TrainOnlyGuard
    train_guard = TrainOnlyGuard((work,), raw_roots=(DATA / "损伤训练数据集",))
    if _active_work is not None:
        if _active_work != work:
            raise ValueError("process already bound to another case")
        return _train_guard

    os.umask(0o077)
    sys.dont_write_bytecode = True
    roots = {}
    for name in set(ENV_DIRS.values()):
        path = work / "runtime" / name
        path.mkdir(parents=True, exist_ok=True)
        if path.resolve(strict=True) != path:
            raise ValueError("cache root path is aliased")
        marker = path / SENTINEL
        if not marker.exists():
            with marker.open("x") as stream:
                stream.write(f"{work.name}:{name}\n")
        marker_stat = marker.lstat()
        if not stat.S_ISREG(marker_stat.st_mode) or marker_stat.st_nlink != 1:
            raise ValueError("invalid sentinel")
        root_stat = path.lstat()
        roots[path] = (root_stat.st_dev, root_stat.st_ino)
    evidence = work / "evidence"
    evidence.mkdir(exist_ok=True)
    if evidence.resolve(strict=True) != evidence:
        raise ValueError("unexpected evidence directory")
    fd = os.open(evidence / "python_fs_audit.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    original_open = os.open

    def record(event, decision, args, reason=""):
        row = {"pid": os.getpid(), "event": event, "decision": decision,
               "args": [str(value) for value in args], "reason": reason}
        os.write(fd, (json.dumps(row, ensure_ascii=True) + "\n").encode())

    def cache_path(path, event, cleanup=False):
        for root, expected in roots.items():
            if not path.is_relative_to(root):
                continue
            current = root.lstat()
            if (current.st_dev, current.st_ino) != expected or not stat.S_ISDIR(current.st_mode):
                raise ValueError("cache root identity changed")
            if path == root and event == "os.mkdir":
                return root  # os.makedirs(exist_ok=True) attempts mkdir on a live root.
            if path == root and root.name == "tmp" and event == "open":
                # CPython NamedTemporaryFile audits its directory argument before
                # calling the opener. The actual file open is audited separately.
                return root
            if path == root or SENTINEL in path.relative_to(root).parts:
                raise ValueError("cache root or sentinel")
            if cleanup and root.name not in CLEANUP_ROOTS:
                raise ValueError("root is not approved for cleanup")
            parent = root
            for part in path.relative_to(root).parts:
                parent = parent / part
                try:
                    item_stat = parent.lstat()
                except FileNotFoundError:
                    break
                if not (stat.S_ISDIR(item_stat.st_mode)
                        or stat.S_ISREG(item_stat.st_mode) and item_stat.st_nlink == 1):
                    raise ValueError("symlink, hardlink or special file")
            return root
        raise ValueError("path outside the case cache roots")

    output = work / "deliverables"
    if output.resolve(strict=True) != output or not output.is_dir():
        raise ValueError("unexpected forensic output root")

    def check_read(path):
        candidates = (path, path.resolve())
        parts = {part.casefold() for item in candidates for part in item.parts}
        if parts & {"val", "validation", "val_runtime", "val_split", "val_restored",
                    "test", "test_split", "testing_split"}:
            raise ValueError("held-out path")
        train_guard.check_read(path)

    def output_write(path, flags=None):
        if not path.is_relative_to(output):
            return False
        if path.resolve() != path or path == output:
            raise ValueError("forensic output root or aliased path")
        exclusive = os.O_CREAT | os.O_EXCL
        if flags is not None and flags & exclusive != exclusive:
            raise ValueError("forensic outputs must be created exclusively")
        return True


    def audit(event, args):
        try:
            if event == "open":
                target, _, flags = args
                if not mutating(flags):
                    if not isinstance(target, int):
                        check_read(absolute(target))
                    return
                if isinstance(target, int):
                    mode = os.fstat(target).st_mode
                    if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
                        return
                    path = fd_path(target)
                else:
                    path = absolute(target)
                if path != Path("/dev/null") and not output_write(path, flags):
                    cache_path(path, event)
                return
            if event in {"os.listdir", "os.scandir"}:
                target = args[0]
                if not isinstance(target, int):
                    check_read(absolute(target if target is not None else "."))
                return
            if event in {"os.link", "os.symlink", "os.chown", "os.setxattr", "os.removexattr"}:
                raise ValueError("linking or ownership/ACL mutation is not part of this case")
            if event in {"os.remove", "os.rmdir"}:
                cache_path(absolute(args[0], args[1]), event, cleanup=True)
            elif event == "os.rename":
                source = cache_path(absolute(args[0], args[2]), event, cleanup=True)
                dest = cache_path(absolute(args[1], args[3]), event, cleanup=True)
                if source != dest:
                    raise ValueError("cross-cache rename")
            elif event == "os.mkdir":
                path = absolute(args[0], args[2])
                if not output_write(path):
                    cache_path(path, event)
                return
            elif event in {"os.chmod", "os.utime", "os.truncate"}:
                target = args[0]
                target_fd = args[2] if event == "os.chmod" else args[3] if event == "os.utime" else -1
                path = fd_path(target) if isinstance(target, int) else absolute(target, target_fd)
                cache_path(path, event, cleanup=(event == "os.truncate"))
            else:
                return
        except (OSError, ValueError, TypeError) as exc:
            record(event, "deny", args, str(exc))
            raise PermissionError(errno.EPERM, "E171 Python cache guard: " + str(exc)) from exc
        record(event, "allow_attempt", args)

    def open_with_dir_fd(path, flags, mode=0o777, *, dir_fd=None):
        # The 'open' audit event does not include os.open's dir_fd.
        if dir_fd is not None and not Path(path if isinstance(path, str) else os.fsdecode(path)).is_absolute():
            path = absolute(path, dir_fd)
            dir_fd = None
        return original_open(path, flags, mode, dir_fd=dir_fd)

    for key, name in ENV_DIRS.items():
        os.environ[key] = str(work / "runtime" / name)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"]
    tempfile.tempdir = os.environ["TMPDIR"]
    os.chdir(tempfile.tempdir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ[WORK_ENV] = str(work)
    os.environ["PYTHONPATH"] = os.environ["TORCH_CUSTOM_PYTHONPATH"] = os.pathsep.join(
        (str(Path(__file__).parent), *historical_paths))
    _active_work = work
    _train_guard = train_guard
    sys.addaudithook(audit)
    os.open = open_with_dir_fd
    record("guard.activate", "active", [work])
    return train_guard
