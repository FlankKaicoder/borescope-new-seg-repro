"""Inspect the draft, or run a separately approved engineering phase."""
import argparse
import json
from pathlib import Path
import subprocess

from .amp_gate import BASE_V2, Permit, case_profile
from .common import digest, require
from .storage_policy import load_storage_profile


def checked_commit(repository):
    repository = Path(repository).resolve(strict=True)
    status = subprocess.check_output(["git", "--no-optional-locks", "-C", str(repository),
                                     "status", "--porcelain", "--untracked-files=all"], text=True).strip()
    require(not status, "Engineering checkout must be clean")
    subprocess.run(["git", "-C", str(repository), "merge-base", "--is-ancestor", BASE_V2, "HEAD"], check=True)
    return subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "prepare-train", "amp-smoke"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--historical-dir", type=Path)
    args = parser.parse_args(argv)
    repository = Path(__file__).resolve().parents[2]
    profile = case_profile(repository)
    if args.operation == "describe":
        print(json.dumps({**profile, "profile_sha256": digest(profile)}, indent=2))
        return 0
    require(args.approval is not None and args.approval_sha256 and args.output is not None,
            "Independent engineering approval is required before imports, inputs or output creation")
    stage = args.operation.replace("-", "_")
    permit = Permit(args.approval, args.approval_sha256, stage=stage, profile=profile,
                    code=checked_commit(repository), output=args.output)
    _, protocol = load_storage_profile(repository / "configs/exp18/runtime_storage_v2_h200.json", repository)
    if stage == "prepare_train":
        require(args.historical_dir is not None, "Three verified R5 A packet files are required")
        from .amp_packets import prepare_train
        report = prepare_train(permit, profile, protocol, args.historical_dir)
    else:
        require(args.historical_dir is None, "AMP may only use the approved sealed manifest")
        from .amp_smoke import run_smoke
        report = run_smoke(permit, profile, protocol)
    print(json.dumps({"status": report["status"], "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
