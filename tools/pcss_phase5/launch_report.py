"""Launch CPU-only report from one sealed Phase 5 experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

from tools.pcss_phase3.archive_arm import write_json
from tools.pcss_phase3.archive_index import publish
from tools.pcss_phase4.deploy import SOURCE_STAT

SOURCE = Path(__file__).resolve().parents[2]
PYTHON = "/root/p5env_y26_seed42_20261210/.venv/bin/python"


def launch(args):
    if not re.fullmatch(r"/root/p5h200_y26_seed42_[a-z0-9_]+", args.run) or not re.fullmatch(
            r"/root/p5report_[a-z0-9_]+", args.base) or not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        raise ValueError("Invalid Phase 5 report or training path")
    name = "report-deployment" if args.attempt == 1 else f"report-deployment-attempt-{args.attempt:02d}"
    output = args.output.resolve(strict=True) / name
    output.mkdir(exist_ok=False)
    paths = ["tools", "results/pcss_phase2/seed42_h200_20261207", "results/pcss_phase3/seed42_h200_20261208"]
    bundle = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz",
                                      args.commit, *paths], cwd=SOURCE)
    h = hashlib.sha256(bundle).hexdigest()
    terminal = "admission_recovery/EXIT_CODE" if args.admission_recovery else "LAUNCH_EXIT.txt"
    metadata = {"base": args.base, "training_base": args.run, "commit": args.commit, "source_bundle_sha256": h,
                "training_terminal": terminal}
    write_json(output / "DEPLOYMENT.json", metadata)
    (output / "source.tar.gz").write_bytes(bundle)
    b, r = map(shlex.quote, (args.base, args.run))
    command = f"{PYTHON} -B -u -m tools.pcss_phase5.report --phase5-run {r} --verify-checkpoints"
    if args.optional_pcss12:
        if args.run != "/root/p5h200_y26_seed42_20261210_lambda12" or args.admission_recovery:
            raise ValueError("Expected the separate optional comparison and its original supervisor")
        from tools.pcss_phase5.run import OPTIONAL_GATE
        gate = json.loads(OPTIONAL_GATE.read_bytes())
        core, report = (shlex.quote(gate[key]) for key in ("core_run", "core_report"))
        command = (f"{PYTHON} -B -u -m tools.pcss_phase5.optional_report --optional-run {r} "
                   f"--core-run {core} --core-report {report}")
    child = f"""set -euC
cd {b}
trap 'code=$?; date --iso-8601=seconds > {b}/END_TIME; printf "%s\\n" "$code" > {b}/EXIT_CODE; exit "$code"' EXIT
while [[ ! -f {r}/{terminal} ]]; do sleep 30; done
date --iso-8601=seconds > START_TIME
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export XDG_CACHE_HOME={b}/runtime/cache MPLCONFIGDIR={b}/runtime/matplotlib
export YOLO_CONFIG_DIR={b}/runtime/yolo YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
mkdir runtime
cd source
{command} \\
    --phase2-results results/pcss_phase2/seed42_h200_20261207 \\
    --phase3-results results/pcss_phase3/seed42_h200_20261208 \\
    --output {b}/results > {b}/stdout.log 2> {b}/stderr.log
"""
    body = f"""set -euC
umask 077
mkdir {b}
cd {b}
cat > source.tar.gz
printf '%s  source.tar.gz\\n' {h} | sha256sum --check --strict
mkdir source
tar --no-same-owner -xzf source.tar.gz -C source
printf '%s\\n' {shlex.quote(json.dumps(metadata, sort_keys=True))} > DEPLOYMENT.json
nohup bash -c {shlex.quote(child)} </dev/null > SUPERVISOR.log 2>&1 &
printf '%s\\n' "$!" > SUPERVISOR.pid
cat SUPERVISOR.pid
"""
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=12",
           "-oServerAliveInterval=15", "-oServerAliveCountMax=3", f"-oHostKeyAlias={args.host_key_alias}", "borescope7"]
    reply = subprocess.run(ssh+["bash -c "+shlex.quote(body)], input=bundle, capture_output=True, timeout=120)
    (output / "DEPLOY_CHECK.txt").write_bytes(reply.stdout)
    (output / "DEPLOY.stderr.log").write_bytes(reply.stderr)
    reply.check_returncode()
    stat = json.loads(subprocess.check_output(ssh+[PYTHON+" -B - "+shlex.quote(args.base+"/source.tar.gz")],
                                              input=SOURCE_STAT.encode(), timeout=30))
    if stat["sha256"] != h or stat["bytes"] != len(bundle):
        raise ValueError("Phase 5 report deployment SHA differs")
    seal = {"status": "VERIFIED", "stage": "source", "server_base": args.base, "archive": "source.tar.gz",
            "member_count": 1, "sha256": h, "archive_bytes": len(bundle), "uncompressed_bytes": len(bundle)}
    write_json(output / "VERIFIED.json", seal)
    publish(args.index_root, output, seal, [stat])
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True)
    cli.add_argument("--base", required=True)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--host-key-alias", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--index-root", type=Path, required=True)
    cli.add_argument("--attempt", type=int, default=1)
    cli.add_argument("--admission-recovery", action="store_true")
    cli.add_argument("--optional-pcss12", action="store_true")
    launch(cli.parse_args())
