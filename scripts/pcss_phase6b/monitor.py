"""Record resource occupancy while the specified independent jobs are running."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


def sample(root):
    memory = Path("/sys/fs/cgroup")
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,power.draw",
        "--format=csv,noheader,nounits"], timeout=10, text=True).strip()
    fields = dict(re.findall(r"^(anon|file) (\d+)$", (memory / "memory.stat").read_text(), re.M))
    return dict(utc=datetime.now(timezone.utc).isoformat(), gpu_pct_used_mib_free_mib_power_w=gpu,
                memory_bytes=int((memory / "memory.current").read_text()), anon_bytes=int(fields["anon"]),
                root_bytes_free=shutil.disk_usage("/").free,
                data_bytes_free=shutil.disk_usage("/root/autodl-tmp").free,
                run_allocated_kib=int(subprocess.check_output(["du","-sk","--",str(root)]).split()[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    if not (args.root.is_absolute() and args.root.resolve(strict=True) == args.root
            and args.root.name.startswith("p6final_") and
            all(re.fullmatch("(?:[bcde]|rs_)[a-z0-9_]+", n) for n in args.jobs)):
        raise ValueError("Unexpected scope")
    jobs = {n: args.root/("log_"+n) for n in args.jobs}
    if not all((d/"pid").is_file() for d in jobs.values()):
        raise ValueError("Missing supervisor")
    while True:
        t = time.monotonic()
        status = {}
        for name, d in jobs.items():
            if (d/"exit").is_file() and (d/"exit").stat().st_size:
                status[name] = int((d/"exit").read_text().strip())
            elif Path("/proc", str(int((d/"pid").read_text()))).is_dir():
                status[name] = "RUNNING"
            else:
                status[name] = "MISSING"
        print(json.dumps(dict(**sample(args.root), jobs=status)), flush=True)
        if "RUNNING" not in status.values():
            return
        time.sleep(max(1, 60-(time.monotonic()-t)))


if __name__ == "__main__":
    main()
