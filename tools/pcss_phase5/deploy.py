"""Deploy reviewed Phase 5 source as an immutable fresh run."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

from tools.pcss_phase3.archive_arm import write_json
from tools.pcss_phase3.archive_index import publish
from tools.pcss_phase4.deploy import SOURCE_STAT, restore_replay_source_bytes

SOURCE = Path(__file__).resolve().parents[2]
PRECISION = "results/pcss_v04/an_proto_cv2_fp32_e200_20261206/src/precision_patch.py"


def deploy(args):
    if not re.fullmatch(r"/root/p5h200_y26_seed42_[a-z0-9_]+", args.base):
        raise ValueError("Expected the independent Phase 5 seed42 base")
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        raise ValueError("Expected a full Phase 5 source commit")
    if args.optional_pcss12 != (args.base == "/root/p5h200_y26_seed42_20261210_lambda12"):
        raise ValueError("The optional supervisor has one registered run directory")
    archive0 = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz",
                                        args.commit, "tools", "configs", PRECISION], cwd=SOURCE)
    bundle, dependencies = restore_replay_source_bytes(archive0)
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(bundle)) as source:
        if b"\r\n" in source.extractfile("tools/pcss_phase5/launch.sh").read():
            raise ValueError("Phase 5 Linux launcher was not committed as LF")
    marker = {"base": args.base, "commit": args.commit, "source_bundle_sha256": bundle_sha,
              "source_bundle_bytes": len(bundle), "restored_replay_source": dependencies}
    local = args.output.resolve(strict=True) / "execution"
    local.mkdir(exist_ok=False)
    (local / "source.tar.gz").write_bytes(bundle)
    write_json(local / "DEPLOYMENT.json", marker)
    base = shlex.quote(args.base)
    mode = "optional" if args.optional_pcss12 else "supervise"
    body = f"""set -euC
umask 077
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir {base}
cd {base}
cat > source.tar.gz
printf '%s  source.tar.gz\\n' {bundle_sha} | sha256sum --check --strict
mkdir source
tar --no-same-owner -xzf source.tar.gz -C source
printf '%s\\n' {shlex.quote(json.dumps(marker, sort_keys=True))} > DEPLOYMENT.json
df -B1 / /root/autodl-tmp > PRELAUNCH_DISK.txt
nohup bash source/tools/pcss_phase5/launch.sh {base} {args.commit} {bundle_sha} {mode} </dev/null > SUPERVISOR.log 2>&1 &
printf '%s\\n' "$!" > SUPERVISOR.pid
cat SUPERVISOR.pid
"""
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=12",
           "-oServerAliveInterval=15", "-oServerAliveCountMax=3", f"-oHostKeyAlias={args.host_key_alias}", "borescope7"]
    result = subprocess.run(ssh + ["bash -c "+shlex.quote(body)], input=bundle, capture_output=True, timeout=120)
    (local / "DEPLOY_CHECK.txt").write_bytes(result.stdout)
    (local / "DEPLOY.stderr.log").write_bytes(result.stderr)
    result.check_returncode()
    live = json.loads(subprocess.check_output(ssh+["/root/miniconda3/bin/python3.12 -B - " +
                      shlex.quote(args.base+"/source.tar.gz")], input=SOURCE_STAT.encode(), timeout=25))
    if live["sha256"] != bundle_sha or live["bytes"] != len(bundle):
        raise ValueError("Server deployment is not the reviewed bundle")
    (local / "PRELAUNCH_DISK.txt").write_bytes(subprocess.check_output(
        ssh+["cat "+shlex.quote(args.base+"/PRELAUNCH_DISK.txt")], timeout=25))
    seal = {"status": "VERIFIED", "stage": "source", "server_base": args.base, "archive": "source.tar.gz",
            "member_count": 1, "sha256": bundle_sha, "archive_bytes": len(bundle), "uncompressed_bytes": len(bundle)}
    write_json(local / "VERIFIED.json", seal)
    publish(args.index_root, local, seal, [live])
    print(json.dumps({**marker, "pid": int(result.stdout.decode().splitlines()[-1])}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--index-root", required=True, type=Path)
    parser.add_argument("--optional-pcss12", action="store_true")
    deploy(parser.parse_args())
