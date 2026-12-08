"""Deploy immutable Phase 4 training or reporting sources to an isolated base."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

from tools.pcss_phase3.archive_arm import sha_file, write_json
from tools.pcss_phase3.archive_index import publish

SOURCE = Path(__file__).resolve().parents[2]
PRECISION = "results/pcss_v04/an_proto_cv2_fp32_e200_20261206/src/precision_patch.py"
REPLAY = "/root/p4replay_seed142_20261208/REPLAY_PASS.json"
INIT = "/root/p4init_seed142_20261208/INITIALIZATION_RECEIPT.json"
# Both legacy modules were sealed from the Phase 1 runtime's CRLF checkout.
# Git contains the exact same Python text with LF. Restore only these two pinned
# byte streams in the training package so the runtime keeps its exact SHA gate.
REPLAY_SOURCE_LINE_ENDINGS = {
    "tools/exp14/audit_admission.py": (
        "7d2024dd61997f77d7f5f8dff84fd96b8171c4e526c5769442d23f49aad52bb8",
        "eeff09efe03af04152e34a8c880073d98a4873d8484e22d75eb3376f96cfe167",
    ),
    "tools/exp15/regions.py": (
        "a3c9f78e855348327b8a707afc879056f2d9ae89666481b59f5b72af865b687e",
        "683f467f817dcf41ce50036c640ed3b45548abde867667dc1066222d1cafd65a",
    ),
}
SOURCE_STAT = """
import hashlib,json,os,stat,sys
path = sys.argv[1]
with open(path,'rb') as f:
    s=os.fstat(f.fileno())
    print(json.dumps(dict(server_path=path,member='',bytes=s.st_size,
        sha256=hashlib.file_digest(f,'sha256').hexdigest(),mode=oct(stat.S_IMODE(s.st_mode)),
        uid=s.st_uid,gid=s.st_gid,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev,nlink=s.st_nlink)))
"""


def restore_replay_source_bytes(bundle):
    output = io.BytesIO()
    restored = {}
    with (tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as source,
          gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
          tarfile.open(fileobj=compressed, mode="w", pax_headers=source.pax_headers) as target):
        for member in source:
            stream = source.extractfile(member) if member.isfile() else None
            if member.name in REPLAY_SOURCE_LINE_ENDINGS:
                if stream is None or member.name in restored:
                    raise ValueError(f"Unexpected replay source member: {member.name}")
                git_sha, sealed_sha = REPLAY_SOURCE_LINE_ENDINGS[member.name]
                git_bytes = stream.read()
                sealed_bytes = git_bytes.replace(b"\n", b"\r\n")
                if (hashlib.sha256(git_bytes).hexdigest() != git_sha
                        or hashlib.sha256(sealed_bytes).hexdigest() != sealed_sha):
                    raise ValueError(f"Unexpected Git or replay-sealed source bytes: {member.name}")
                stream = io.BytesIO(sealed_bytes)
                member.size = len(sealed_bytes)
                restored[member.name] = {"git_sha256": git_sha, "sealed_sha256": sealed_sha}
            target.addfile(member, stream)
    if restored.keys() != REPLAY_SOURCE_LINE_ENDINGS.keys():
        raise ValueError("Missing replay-sealed source in the training package")
    return output.getvalue(), restored


def deploy(args):
    training = args.role == "training"
    regex = r"/root/p4h200_[a-z0-9_]+" if training else r"/root/p4report_[a-z0-9_]+"
    if not re.fullmatch(regex, args.base) or not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        raise ValueError("Expected the owned Phase 4 base and exact Git revision")
    if training and (args.replay_summary is None or args.initialization is None):
        raise ValueError("Training requires frozen replay and initialization receipts on Windows")
    if not training and (not args.train_base or not re.fullmatch(r"/root/p4h200_[a-z0-9_]+", args.train_base)):
        raise ValueError("Reporting requires an exact isolated Phase 4 training base")
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o",
           f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    paths = ["tools", "configs", PRECISION] if training else ["tools",
              "results/pcss_phase2/seed42_h200_20261207", "results/pcss_phase3/seed42_h200_20261208"]
    archive_bytes = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz",
                                             args.commit, *paths], cwd=SOURCE)
    if training:
        archive_bytes, restored = restore_replay_source_bytes(archive_bytes)
    bundle_sha = hashlib.sha256(archive_bytes).hexdigest()
    launcher = "launch.sh" if training else "report_closeout.sh"
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as package:
        if b"\r\n" in package.extractfile("tools/pcss_phase4/" + launcher).read():
            raise ValueError("Linux launcher has noncanonical line endings")
    marker = {"role": args.role, "base": args.base, "commit": args.commit, "source_bundle_sha256": bundle_sha,
              "source_bundle_bytes": len(archive_bytes)}
    if training:
        files = [args.replay_summary, args.initialization]
        replay, initial = (json.loads(path.read_bytes()) for path in files)
        if (replay["status"], replay["seed"], replay["steps"], initial["status"]) != ("PASS", 142, 4200, "PASS"):
            raise ValueError("Both Seed142 reports must be complete PASS receipts")
        replay_sha, init_sha = (sha_file(path) for path in files)
        marker.update(replay_summary_sha256=replay_sha, initialization_sha256=init_sha,
                      restored_replay_source=restored)
    else:
        marker["training_base"] = args.train_base
    out = args.output.resolve(strict=True) / ("execution" if training else "execution-report")
    if args.attempt != 1:
        out = out.with_name(f"{out.name}-attempt-{args.attempt:02d}")
    out.mkdir(exist_ok=False)
    with (out / "source.tar.gz").open("xb") as stream:
        stream.write(archive_bytes)
    write_json(out / "DEPLOYMENT.json", marker)
    base = shlex.quote(args.base)
    body = f"""set -euo pipefail
set -o noclobber
umask 077
mkdir {base}
cd {base}
cat > source.tar.gz
printf '%s  source.tar.gz\\n' {bundle_sha} | sha256sum --check --strict
mkdir source
tar --no-same-owner -xzf source.tar.gz -C source
printf '%s\\n' {shlex.quote(json.dumps(marker, sort_keys=True))} > DEPLOYMENT.json
"""
    if training:
        body += f"""cp {shlex.quote(REPLAY)} REPLAY_PASS.json
cp {shlex.quote(INIT)} INITIALIZATION_RECEIPT.json
printf '%s  REPLAY_PASS.json\\n%s  INITIALIZATION_RECEIPT.json\\n' {replay_sha} {init_sha} | sha256sum --check --strict
df -B1 / /root/autodl-tmp > PRELAUNCH_DISK.txt
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nohup bash source/tools/pcss_phase4/launch.sh {base} {args.commit} {bundle_sha} {replay_sha} {init_sha} </dev/null > SUPERVISOR.log 2>&1 &
"""
    else:
        body += f"""nohup bash source/tools/pcss_phase4/report_closeout.sh {base} {shlex.quote(args.train_base)} </dev/null > SUPERVISOR.log 2>&1 &
"""
    body += """printf '%s\\n' "$!" > SUPERVISOR.pid
cat SUPERVISOR.pid
"""
    result = subprocess.run(ssh + ["bash -c " + shlex.quote(body)], input=archive_bytes,
                            capture_output=True, timeout=150, check=False)
    (out / "DEPLOY_CHECK.txt").write_bytes(result.stdout)
    (out / "DEPLOY.stderr.log").write_bytes(result.stderr)
    result.check_returncode()
    command = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - " + shlex.quote(args.base + "/source.tar.gz")
    live = json.loads(subprocess.check_output(ssh + [command], input=SOURCE_STAT.encode(), timeout=60))
    if live["sha256"] != bundle_sha or live["bytes"] != len(archive_bytes):
        raise ValueError("Deployed bundle hash or size changed")
    if training:
        data = subprocess.check_output(ssh+["cat "+shlex.quote(args.base+"/PRELAUNCH_DISK.txt")], timeout=30)
        (out / "PRELAUNCH_DISK.txt").write_bytes(data)
    bound = {"status": "VERIFIED", "stage": "source", "server_base": args.base,
             "archive": "source.tar.gz", "member_count": 1, "sha256": bundle_sha,
             "archive_bytes": len(archive_bytes), "uncompressed_bytes": len(archive_bytes)}
    write_json(out / "VERIFIED.json", bound)
    publish(args.index_root, out, bound, [live])
    print(json.dumps({**marker, "pid": int(result.stdout.decode().splitlines()[-1])}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("training", "report"), required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--train-base")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--replay-summary", type=Path)
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    deploy(parser.parse_args())
