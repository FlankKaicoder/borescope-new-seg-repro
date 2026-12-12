"""Read-only, no inference. Pipe this file to the server Python -B - via SSH.

Pass five named run roots in protocol order: P2, P3, P4, P5 primary, P5 lambda12.
Output is a private compressed snapshot of aggregate receipts only. No dataset access.
"""
import gzip
import json
import re
import sys
from pathlib import Path

RUNS = (("p2", "c0 c1 c2 c3 c4"), ("p3", "j0"), ("p4", "j0 c0 c1 c2"),
        ("p5", "j0 j1 pcss"), ("p5lambda12", "pcss"))
NAME = re.compile(r"validation_\d{3}_(EMA|MASTER)_(STANDARD|FIXED)\.json")


def snapshot(roots):
    runs = {}
    for (tag, names), raw_root in zip(RUNS, roots, strict=True):
        root = Path(raw_root)
        if not re.fullmatch(f"{tag[:2]}h200_[a-z0-9_]+", root.name) or root.resolve(strict=True) != root:
            raise ValueError("Expected one canonical formal run per phase")
        for name in names.split():
            base = root / "formal" / name
            if base.resolve(strict=True) != base:
                raise ValueError("Unexpected arm path")
            receipts = {}
            listings = {}
            for directory in ("val", "val_e2e", "val_runtime"):
                path = base / directory
                if not path.exists():
                    continue
                if path.resolve(strict=True) != path:
                    raise ValueError("No links in formal VAL directories")
                listings[directory] = sorted(p.name for p in path.iterdir())
                for item in listings[directory]:
                    if directory == "val_runtime" or not NAME.fullmatch(item):
                        continue
                    file = path / item
                    if file.resolve(strict=True) != file or not file.is_file():
                        raise ValueError("Expected regular VAL receipt")
                    receipts[directory + "/" + item] = file.read_bytes().decode("utf-8")
            runs[tag + "/" + name] = dict(receipts=receipts, listings=listings)
    return runs


if __name__ == "__main__":
    payload = json.dumps(snapshot(sys.argv[1:]), separators=(",", ":")).encode()
    sys.stdout.buffer.write(gzip.compress(payload, mtime=0))
