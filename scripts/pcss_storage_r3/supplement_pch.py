"""Adapt the 2026-12-10 PCH and launcher workflow for closed Phase 5 private caches. Stages rows only."""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile

import gzip


STEM = "cylmy3yysf67n6jehyxeyrjk723cprcekhspzm54t5oiduzm5ejy"
BASE = "/root/p5h200_y26_seed42_20261210"
ROOTS = [BASE + suffix for suffix in ("", "_r2", "_r3", "_lambda12")]
LAYOUT = ([(root, "smoke", "pcss") for root in ROOTS]
          + [(root, "formal", "pcss") for root in ROOTS[2:]]
          + [(root, "resume_probe", "") for root in ROOTS[:3]])
TAIL = f"runtime/tmp/torchinductor_root/precompiled_headers/{STEM}.h.gch"
TARGETS = {str(PurePosixPath(base) / stage / arm / TAIL) for base, stage, arm in LAYOUT}
REMOTE_PYTHON = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python"
METHOD = "TorchInductor default-cache GCC C++ precompiled header for cpp_prefix.h"


REMOTE_ASSERTIONS = r'''
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def stamp(info):
    return {'bytes': info.st_size, 'allocated_bytes': info.st_blocks * 512, 'device': info.st_dev,
            'inode': info.st_ino, 'nlink': info.st_nlink, 'mtime_ns': info.st_mtime_ns, 'ctime_ns': info.st_ctime_ns,
            'mode': oct(stat.S_IMODE(info.st_mode)), 'uid': info.st_uid, 'gid': info.st_gid}


def regular(path):
    info = path.lstat()
    check(stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path, 'nonregular or aliased path ' + str(path))
    return info


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact_open(path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), 'rb')


def fiemap(stream, expected):
    header, extent = '=QQIIII', '=QQQQQIIII'
    hs, es = struct.calcsize(header), struct.calcsize(extent)
    data = bytearray(hs + 1024 * es)
    struct.pack_into(header, data, 0, 0, 2**64 - 1, 0, 0, 1024, 0)
    fcntl.ioctl(stream.fileno(), 0xC020660B, data, True)
    count = struct.unpack_from(header, data)[3]
    rows = [struct.unpack_from(extent, data, hs + i * es) for i in range(count)]
    check(bool(rows and rows[-1][5] & 1), 'incomplete extent listing')
    covered = 0
    for logical, physical, length, _, _, flags, _, _, _ in rows:
        check(logical == covered and physical > 0 and not flags & 0x2f8e,
              'shared, delayed, unstable or discontinuous extent')
        covered += length
    check(covered == expected, 'file blocks and FIEMAP allocation differ')
    return {'count': count, 'complete': True, 'shared_bytes': 0, 'unstable_bytes': 0, 'mapped_bytes': covered}
'''


AUDIT = REMOTE_ASSERTIONS + r'''
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import re
import subprocess

args = json.loads(sys.argv[1])
stem = args['stem']
compiled = stem + '.h.gch'
layout = args['layout']
targets = {str(Path(base) / stage / arm / args['tail']) for base, stage, arm in layout}
directories = {str(Path(p).parent) for p in targets}


def scopes(path):
    return any(path == root or path.startswith(root + '/') for root in directories)


open_paths, mapped, process_hits, access_errors = [], [], [], []
for proc in Path('/proc').iterdir():
    if not proc.name.isdecimal():
        continue
    try:
        words = (proc / 'cmdline').read_bytes().split(b'\0')
        commands = ' '.join(os.fsdecode(x) for x in words[:5]).casefold()
        if ('tools.pcss_phase' in commands and re.search(r'\b(worker|supervise|train)\b', commands)) or re.search(r'\b(c6|p5h200|p6h200)\b', commands):
            process_hits.append(proc.name)
        for leaf in (proc / 'fd').iterdir():
            try:
                resolved = os.readlink(leaf).removesuffix(' (deleted)')
                if scopes(resolved):
                    open_paths.append({'pid': proc.name, 'path': resolved})
            except FileNotFoundError:
                pass
        for row in (proc / 'maps').read_text(errors='replace').splitlines():
            parts = row.split(maxsplit=5)
            if len(parts) == 6 and scopes(parts[5].removesuffix(' (deleted)')):
                mapped.append({'pid': proc.name, 'path': parts[5]})
    except (FileNotFoundError, ProcessLookupError):
        pass
    except PermissionError:
        access_errors.append(proc.name)

lock_keys = set()
for line in Path('/proc/locks').read_text().splitlines():
    for token in line.split():
        if re.fullmatch(r'[0-9a-fA-F]+:[0-9a-fA-F]+:[0-9]+', token):
            major, minor, inode = token.split(':')
            lock_keys.add((int(major, 16), int(minor, 16), int(inode)))
gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
system = {'observed_at': datetime.now(timezone.utc).isoformat(), 'open_paths': open_paths, 'mapped_paths': mapped,
          'process_hits': process_hits, 'proc_permission_errors': access_errors, 'gpu_compute': gpu,
          'mounts': subprocess.check_output(['df', '-B1', '-T', '/root', '/root/autodl-tmp'], text=True).splitlines(),
          'active_locks': []}
system_clear = not (open_paths or mapped or process_hits or access_errors or gpu)

torch = Path(importlib.util.find_spec('torch').origin).resolve(strict=True).parent
source_names = ('_inductor/codecache.py', '_inductor/cpp_builder.py', '_inductor/runtime/cache_dir_utils.py',
                'include/torch/csrc/inductor/cpp_prefix.h')
texts = [(torch / name).read_bytes() for name in source_names]
check(all(needle in texts[0] for needle in (b'def _precompile_header(', b'def _get_cpp_prefix_header(',
      b'os.path.join(default_cache_dir(), "precompiled_headers")', b'preprocessor_hash', b'get_compiler_version_info',
      b'CppTorchDeviceOptions(**compile_command, precompiling=True)', b'_worker_compile_cpp(')), 'Torch PCH producer differs')
check(all(needle in texts[1] for needle in (b'not is_gcc() else ".gch"', b'-x c++-header')), 'GCC PCH extension or compile mode differs')
check(b'tempfile.gettempdir()' in texts[2] and b'"torchinductor_" + sanitized_username' in texts[2], 'PCH default cache directory differs')
cc = Path('/usr/bin/g++').resolve(strict=True)
compiler = {'torch_version': importlib.metadata.version('torch'), 'torch_package': str(torch), 'cpp_prefix': 'torch/csrc/inductor/cpp_prefix.h',
            'cache_key': stem, 'generator_hashes': {str(torch / name): hashlib.sha256(data).hexdigest()
                    for name, data in zip(source_names, texts, strict=True)},
            'gcc_path': str(cc), 'gcc_sha256': digest(cc),
            'gcc_version': subprocess.check_output([str(cc), '-dumpfullversion'], text=True).strip(),
            'cache_key_inputs': ['include text', 'compile command', 'preprocessed header', 'compiler version'],
            'historical_argv_directly_logged': False}

items = []
for base_text, stage, name in layout:
    base = Path(base_text)
    run = base / stage / name
    path = run / args['tail']
    row = {'server_path': str(path), 'phase': 5, 'stage': stage, 'arm': name}
    try:
        check(system_clear, 'active project process, GPU, scoped FD/map, or unreadable proc status')
        exit_path = base / 'SMOKE_PASS.json'
        gate = json.loads(exit_path.read_bytes())
        check(gate['status'] == 'PASS' and gate['test_accesses'] == 0, 'smoke gate differs')
        profile = json.loads((base / 'TRAINING_PROFILE.json').read_bytes())
        check(profile['status'] == 'FROZEN' and profile['smoke_pass_sha256'] == digest(exit_path), 'profile mismatch')
        check(not (run / 'HOLD.json').exists(), 'arm HOLD exists')
        if stage == 'resume_probe':
            done = run / 'RESUME_PROOF.json'
            body = json.loads(done.read_bytes())
            a,b = body['reloaded_twice']
            check(body['status']=='PASS' and body['TEST']==0 and a==b and a['step']==106
                  and a['source_state']['checkpoint_sha256']==digest(base/'smoke/pcss/checkpoints/E005.pt'),
                  'resume probe closure mismatch')
            finished = datetime.fromtimestamp(regular(done).st_mtime,timezone.utc)
        else:
            done = run / 'DONE.json'
            body = json.loads(done.read_bytes())
            goal = (4200, 160) if stage == 'formal' else (105, 4)
            check((body['arm'],body['stage'],body['status'],body['effective_updates'],body['val_passes'],
                   body['TEST'],body['amp_skips']) == (name,stage,'TRAIN_COMPLETE',*goal,0,0), 'arm terminal counters differ')
            finished = datetime.fromisoformat(body['finished_at'])
            if stage == 'formal':
                exit_path = base / f'FORMAL_EXIT_{name}.json'
                terminal = json.loads(exit_path.read_bytes())
                check((terminal['returncode'],terminal['status'],terminal['terminal_sha256']) ==
                      (0, 'TRAIN_COMPLETE', digest(done)), 'formal wrapper receipt differs')
            else:
                exit_path = base / 'SMOKE_EXIT.json'
                check(json.loads(exit_path.read_bytes())[name]==0 and gate['arm_done_sha256'][name]==digest(done),
                      'smoke arm does not bind PASS')
        regular(done)
        done_hash = digest(done)
        launcher = base / 'source/tools/pcss_v04/pilot_run.py'
        launch_text = launcher.read_bytes()
        check(b'"TMPDIR": "tmp"' in launch_text and b'tempfile.tempdir = str(scratch / "tmp")' in launch_text,
              'run does not bind its own temporary compiler cache')
        sibling = path.with_suffix('')
        lock = path.parent / 'locks' / (stem + '.lock')
        sibling_stat = regular(sibling)
        lock_stat = regular(lock)
        compiler_items = sorted(p.name for p in path.parent.iterdir())
        check(compiler_items == sorted([stem + '.h', compiled, 'locks']) and lock_stat.st_size == 0
              and [p.name for p in lock.parent.iterdir()] == [lock.name], 'scope contains a different PCH header or lock layout')
        for item, label in ((sibling_stat, str(sibling)), (lock_stat, str(lock))):
            if (os.major(item.st_dev), os.minor(item.st_dev), item.st_ino) in lock_keys:
                system['active_locks'].append(label)
                raise ValueError('active header lock ' + label)
        header = sibling.read_bytes()
        check(header == b'#include <torch/csrc/inductor/cpp_prefix.h>\n', 'PCH source header bytes differ')
        initial = regular(path)
        recorded = stamp(initial)
        check(recorded['device'] == Path('/').stat().st_dev and recorded['nlink'] == 1 and recorded['bytes'] == 115198612
              and recorded['allocated_bytes'] == 115200000 and recorded['mode'] == '0o600' and recorded['uid'] == 0,
              'PCH inode, bytes, block accounting or retention identity differs')
        check(initial.st_mtime <= finished.timestamp(), 'PCH newer than closed arm')
        with exact_open(path) as f:
            check(stamp(os.fstat(f.fileno())) == recorded, 'PCH descriptor differs')
            prefix = f.read(24)
            check(prefix[:8] == b'gpch+014', 'not an expected GCC C++ PCH binary')
            f.seek(0)
            hash_value = hashlib.file_digest(f, 'sha256').hexdigest()
            extents = fiemap(f, recorded['allocated_bytes'])
            check(stamp(os.fstat(f.fileno())) == recorded, 'PCH source changed while hashing')
        check(stamp(regular(path)) == recorded and stamp(regular(sibling)) == stamp(sibling_stat)
              and stamp(regular(lock)) == stamp(lock_stat), 'PCH/source/lock changed after qualification')
        for field, noun in ((path, initial), (sibling, sibling_stat), (lock, lock_stat)):
            if (os.major(noun.st_dev), os.minor(noun.st_dev), noun.st_ino) in lock_keys:
                system['active_locks'].append(str(field))
                raise ValueError('candidate is locked')
        row.update(recorded, status='ELIGIBLE', member=path.as_posix().lstrip('/'), sha256=hash_value,
                   gcc_prefix_hex=prefix.hex(), fiemap=extents, done_sha256=done_hash, wrapper_sha256=digest(exit_path),
                   launcher_sha256=hashlib.sha256(launch_text).hexdigest(), sibling_header_sha256=hashlib.sha256(header).hexdigest(),
                   sibling_header_path=str(sibling), lock_path=str(lock), arm_finished_at=finished.isoformat())
    except (OSError, ValueError, KeyError) as exc:
        row.update(status='HOLD', reason=str(exc))
    items.append(row)

eligible = [row for row in items if row['status'] == 'ELIGIBLE']
if len({(r['device'], r['inode']) for r in eligible}) != len(eligible) or len({r['gcc_prefix_hex'] for r in eligible}) > 1:
    for row in eligible:
        row.update(status='HOLD', reason='candidate inode is shared or compiler validation prefix disagrees')
print(json.dumps({'system': system, 'producer': compiler, 'items': items}, ensure_ascii=False))
'''


STREAM = REMOTE_ASSERTIONS + r'''
import base64

plan = json.loads(base64.b64decode(sys.argv[1], validate=True))
for row in plan:
    p = Path(row['server_path'])
    expected = {key: row[key] for key in ('bytes','allocated_bytes','device','inode','nlink', 'mtime_ns', 'ctime_ns', 'mode','uid','gid')}
    check(p.as_posix().lstrip('/') == row['member'] and stamp(regular(p)) == expected, 'stream source path or inode changed')
    checksum = hashlib.sha256()
    with exact_open(p) as source:
        check(stamp(os.fstat(source.fileno())) == expected, 'stream descriptor identity changed')
        count = 0
        while chunk := source.read(1024 * 1024):
            count += len(chunk)
            check(count <= row['bytes'], 'stream member grew')
            checksum.update(chunk)
            sys.stdout.buffer.write(chunk)
        check(count == row['bytes'] and checksum.hexdigest() == row['sha256'] and stamp(os.fstat(source.fileno())) == expected,
              'stream member bytes changed')
    check(stamp(regular(p)) == expected, 'stream source changed after streaming')
sys.stdout.buffer.flush()
'''


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_bytes(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def save_json(path, value):
    save_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def run_remote(ssh, command, source, argument):
    remote = f"PYTHONDONTWRITEBYTECODE=1 {REMOTE_PYTHON} -B {command} - {shlex.quote(argument)}"
    return subprocess.run([*ssh, remote], input=source.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=300).stdout


def audit(ssh):
    args = json.dumps({"stem": STEM, "layout": LAYOUT, "tail": TAIL}, separators=(",", ":"))
    raw = run_remote(ssh, "", AUDIT, args)
    result = json.loads(raw)
    if len(result["items"]) != len(LAYOUT) or {row["server_path"] for row in result["items"]} != TARGETS:
        raise ValueError("PCH receipt does not match the exact 9-source allowlist")
    return result, raw


class HashReader:
    def __init__(self, buf):
        self.buf = buf
        self.hash = hashlib.sha256()
        self.read_bytes = 0

    def read(self, size):
        raw = self.buf.read(size)
        self.read_bytes += len(raw)
        self.hash.update(raw)
        return raw


def stream(ssh, output, archive, members):
    fields = ("server_path", "member", "bytes", "allocated_bytes", "sha256", "device", "inode", "nlink", "mtime_ns", "ctime_ns", "mode", "uid", "gid")
    plan = [{k: row[k] for k in fields} for row in members]
    token = base64.b64encode(json.dumps(plan, separators=(",", ":")).encode()).decode()
    cmd = f"PYTHONDONTWRITEBYTECODE=1 {REMOTE_PYTHON} -B -u -"
    with (output / "transfer.stderr.log").open("xb") as err, archive.open("xb") as out:
        with subprocess.Popen([*ssh, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as process:
            try:
                process.stdin.write(STREAM.replace("sys.argv[1]", repr(token)).encode())
                process.stdin.close()
                with tarfile.open(fileobj=out, mode="w|gz", compresslevel=1) as bundle:
                    for row in members:
                        info = tarfile.TarInfo(row["member"])
                        info.size, info.mode, info.uid, info.gid = row["bytes"], int(row["mode"], 8), row["uid"], row["gid"]
                        info.mtime = row["mtime_ns"] // 10**9
                        reader = HashReader(process.stdout)
                        bundle.addfile(info, reader)
                        if (reader.read_bytes, reader.hash.hexdigest()) != (row["bytes"], row["sha256"]):
                            raise ValueError(f"Windows received a different PCH payload {row['member']}")
                        print(f"Received {row['member']} at {row['bytes']} bytes and verified SHA256", flush=True)
                if process.stdout.read(1) or process.wait(timeout=30) != 0:
                    raise ValueError("Remote stream emitted unexpected bytes or failed its source verification")
            finally:
                if process.poll() is None:
                    process.kill()
        out.flush()
        os.fsync(out.fileno())


def verify_bundle(archive, members):
    expected = {row["member"]: row for row in members}
    observed = set()
    with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as bundle:
        for item in bundle:
            path = PurePosixPath(item.name)
            row = expected.get(item.name)
            if not item.isfile() or row is None or item.name in observed or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unexpected PCH bundle member {item.name}")
            with bundle.extractfile(item) as payload:
                actual = hashlib.file_digest(payload, "sha256").hexdigest()
            if (item.size, actual, item.mode, item.uid, item.gid) != (row["bytes"], row["sha256"], int(row["mode"], 8), row["uid"], row["gid"]):
                raise ValueError(f"Archived PCH payload or restore metadata differs {item.name}")
            observed.add(item.name)
    if observed != set(expected):
        raise ValueError("PCH archive membership differs")


def stage_rows(root, output, receipt, members, kind="private-pch-supplement"):
    archive_name = (output / receipt["archive"]).relative_to(root).as_posix()
    file_rows = [{"server_path": row["server_path"], "archive": archive_name, "member": row["member"], "kind": "file",
                  **{key: row[key] for key in ("bytes", "sha256", "mode", "uid", "gid", "mtime_ns", "inode", "device", "nlink")},
                  "link_target": "", "server_status": "RESIDENT"} for row in members]
    index_row = {"experiment": output.parent.parent.relative_to(root).as_posix(), "package": archive_name,
                 "kind": kind, "files": len(file_rows), "original_bytes": receipt["uncompressed_bytes"],
                 "archive_bytes": receipt["archive_bytes"], "sha256": receipt["sha256"], "verified": True,
                 "removed_files": 0, "resident_files": len(file_rows), "original_roots": " | ".join(receipt["server_roots"]),
                 "status": "VERIFIED_ARCHIVE_ONLY"}
    for name, records in (("files.csv", file_rows), ("index.csv", [index_row])):
        with (output / name).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def verify_integrity(archive, members):
    with gzip.open(archive, "rb") as f:
        while f.read(1024 * 1024):
            pass
    verify_bundle(archive, members)
    with tarfile.open(archive, "r:gz") as bundle:
        first = members[0]
        restored = archive.parent / "restore_sample.bin"
        with bundle.extractfile(first["member"]) as inp, restored.open("xb") as out:
            while data := inp.read(1024*1024):
                out.write(data)
        if restored.stat().st_size != first["bytes"] or sha_file(restored) != first["sha256"]:
            raise ValueError("Restoration failed")
        save_json(archive.parent / "RESTORE.json", {"member": first["member"], "sha256": first["sha256"],
                                                   "bytes": first["bytes"], "status": "PASS"})


def run(args):
    archive_root = args.root.resolve(strict=True)
    output = args.output.resolve()
    output.relative_to(archive_root)
    output.mkdir(exist_ok=False)
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=16",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    try:
        before, raw = audit(ssh)
        save_bytes(output / "REMOTE_QUALIFICATION_PRE.json", raw)
        held = [row for row in before["items"] if row["status"] != "ELIGIBLE"]
        if held:
            save_json(output / "HELD_ITEMS.json", held)
        members = sorted((r for r in before["items"] if r["status"] == "ELIGIBLE"), key=lambda r: r["server_path"])
        print(f"Eligible exact PCH files: {len(members)}, held: {len(held)}", flush=True)
        if not members:
            raise ValueError("No PCH qualified for supplemental archive")
        archive = output / "pch-artifacts.tar.gz"
        stream(ssh, output, archive, members)
        verify_integrity(archive, members)
        after, raw = audit(ssh)
        save_bytes(output / "REMOTE_QUALIFICATION_POST.json", raw)
        later = {row["server_path"]: row for row in after["items"]}
        mismatches = [row["server_path"] for row in members if row != later[row["server_path"]]]
        if mismatches or before["producer"] != after["producer"]:
            save_json(output / "POST_TRANSFER_HOLD.json", {"changed_members": mismatches, "producer_changed": before["producer"] != after["producer"]})
            raise ValueError("Source qualification changed during the stream")
        inventory = {"members": members, "archive_kind": "private GCC PCH only", "method": METHOD}
        save_json(output / "REMOTE_INVENTORY.json", inventory)
        save_bytes(output / "REMOTE_SHA256SUMS", "".join(f"{r['sha256']}  {r['member']}\n" for r in members).encode())
        receipt = {"status": "VERIFIED", "archive": archive.name, "archive_bytes": archive.stat().st_size, "sha256": sha_file(archive),
                   "member_count": len(members), "uncompressed_bytes": sum(row["bytes"] for row in members),
                   "allocated_bytes": sum(row["allocated_bytes"] for row in members), "held_members": len(held), "server_files_removed": 0,
                   "server_archive_created": False, "server_roots": ROOTS, "remote_inventory_sha256": sha_file(output / "REMOTE_INVENTORY.json"),
                   "sha_manifest_sha256": sha_file(output / "REMOTE_SHA256SUMS"),
                   "qualification_sha256": {part: sha_file(output / f"REMOTE_QUALIFICATION_{part}.json") for part in ("PRE", "POST")}}
        save_json(output / "VERIFIED.json", receipt)
        stage_rows(archive_root, output, receipt, members)
        checks = "".join(f"{sha_file(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file())
        save_bytes(output / "SHA256SUMS", checks.encode())
        print(json.dumps(receipt), flush=True)
    except Exception as exc:
        save_json(output / "HOLD.json", {"status": "HOLD", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
