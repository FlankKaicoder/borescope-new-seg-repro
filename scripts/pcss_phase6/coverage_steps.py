"""Extract only pinned, formal TRAIN step ledgers to a new private directory."""
import argparse
import hashlib
import tarfile
from pathlib import Path


LEDGERS = {
    "y11_42": ("c2", "0698b04674278e1b98a872eb949681e1ba2f237934e8354e8f0c722cc9ab123e"),
    "y11_142": ("c2", "1c89eb7b951ad7f2ebbbeedd44fafaa49ad438ea84abb8e308530158a3e08597"),
    "y26_42": ("pcss", "61c9b730b917ef14e6141eb12ec31a93e650b261240b4783733d3e29bd7e7b2b"),
    "y26_42_l12": ("pcss", "5e736d33fc3fb0c447483529e6509a772b51865d7113547f66ffa32d0795743b"),
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("private", type=Path)
    for name in LEDGERS:
        cli.add_argument("--" + name, required=True, type=Path, help="Formal arm archive directory")
    args = cli.parse_args()
    check(not args.private.resolve().is_relative_to(Path(__file__).resolve().parents[2]), "Outside Git only")
    args.private.mkdir(exist_ok=False)
    for name, (arm, expected) in LEDGERS.items():
        root = getattr(args, name)
        member = arm + "/steps.jsonl"
        check(expected + "  " + member in (root / "REMOTE_SHA256SUMS").read_text().splitlines(), name)
        with tarfile.open(root / "evidence.tar.gz", "r|gz", bufsize=2**20) as archive:
            for file in archive:
                if file.name == member and file.isfile():
                    data = archive.extractfile(file).read()
                    check(sha(data) == expected and len(data.splitlines()) == 4200, name)
                    with (args.private / (name + ".jsonl")).open("xb") as handle:
                        handle.write(data)
                    print(name, 4200, expected, flush=True)
                    break
            else:
                raise ValueError("Missing pinned TRAIN ledger for " + name)
