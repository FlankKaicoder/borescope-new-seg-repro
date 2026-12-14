"""Authenticated project SSH transfer. Binary safe, exclusive remote source trees."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def ssh():
    # Use a verified historical host key, including after an instance port change.
    pin = os.environ["P6_HOST_KEY_ALIAS"]
    target = os.environ.get("P6_RESOLVED_HOST")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no", "-o", "HostKeyAlias=" + pin,
            "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", *(["-o", "HostName=" + target] if target else []),
            os.environ["P6_ALIAS"]]


def remote(cmd, data=b""):
    proc = subprocess.run(ssh() + [cmd], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError((proc.stderr + proc.stdout[-2000:]).decode(errors="replace"))
    return proc.stdout


def run(cmd):
    return remote("bash --noprofile --norc -se", ("set -euo pipefail\numask 077\n" + cmd + "\n").encode())


def publish(folder, files):
    if not re.fullmatch(r"[a-z][a-z0-9_-]+", folder):
        raise ValueError("Use a fresh source version")
    tree = os.environ["P6_REMOTE"] + "/" + folder
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name in files:
            src = (ROOT / name).resolve(strict=True)
            if (src.relative_to(ROOT).as_posix() != name or src.suffix not in (".py", ".sh", ".csv", ".json")
                    or (not name.startswith(("scripts/pcss_phase6", "results/pcss_phase6", "configs/pcss_phase6"))
                        and name not in {"tools/pcss_phase5/paper_val.py", "tools/pcss_phase5/export.py",
                                         "scripts/pcss_storage_r3/remote_exact_unlink.py",
                                         "scripts/pcss_storage_r3/supplement_pch.py"})):
                raise ValueError(name)
            data = src.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            archive.addfile(info, io.BytesIO(data))
    payload = out.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    cmd = ("set -eu; umask 077; mkdir -p " + shlex.quote(os.environ["P6_REMOTE"]) +
           "; mkdir " + shlex.quote(tree) + "; cd " + shlex.quote(tree) +
           f"; cat > source.tgz; echo '{sha}  source.tgz' | sha256sum --check; tar -xzf source.tgz")
    print(remote(cmd, payload).decode(), sha)


def fetch(source, dest):
    """Resume one immutable file and publish only after an independent SHA check."""
    path = Path(dest)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() or not source.startswith(os.environ["P6_REMOTE"] + "/") or ".." in source.split("/"):
        raise ValueError("Unexpected transfer endpoint")
    quoted = shlex.quote(source)
    expected = run(f"test -f {quoted} && ! test -L {quoted} || exit 2; sha256sum {quoted}; stat -c %s {quoted}")
    sha, length = expected.splitlines()
    length = int(length)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= length:
            break
        with part.open("ab") as handle:
            result = subprocess.run(ssh() + [f"tail -c +{offset+1} -- {quoted}"], stdout=handle,
                                    stdin=subprocess.DEVNULL, check=False)
        if result.returncode == 0:
            break
        time.sleep(2 ** attempt)
    with part.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != sha.split()[0].decode() or part.stat().st_size != length:
        raise ValueError("Digest or length mismatch")
    os.link(part, path)
    part.unlink()
    print(path.name, length, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("publish", "fetch"))
    parser.add_argument("params", nargs="+")
    args = parser.parse_args()
    if args.action == "publish":
        publish(args.params[0], args.params[1:])
    else:
        fetch(*args.params)
