"""Stream only authenticated TRAIN and VAL members. Run this file on Windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

TRAIN = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
VAL = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
ROOT = Path(__file__).resolve().parent.parent.parent


def require(ok, what):
    if not ok:
        raise ValueError(what)


def members(bodies):
    for data, pin in zip(bodies, (TRAIN, VAL), strict=True):
        require(sha256(data).hexdigest() == pin, "Unexpected manifest")
    t, v = map(json.loads, bodies)
    rows = []
    for s in t["sources"]:
        i = str(s["source_id"])
        ext = Path(s["native_image_relative"]).suffix
        require(ext in (".jpg", ".png") and s["split"] == "train" and s["native_image_relative"] == f"images/base/{i}{ext}"
                and s["native_label_relative"] == f"labels/base/{i}.txt", "TRAIN path")
        rows.append(("train", i, s["source_size"], s["a_sha256"], s["label_sha256"],
                     s["annotation_sha256"], s["group_id"], ext))
    require(len(rows) == 668, "TRAIN population")
    for s in v["entries"]:
        i = Path(s["image"]["path"]).stem
        ext = Path(s["image"]["path"]).suffix
        require(ext in (".jpg", ".png") and s["image"]["path"] == f"images/val/{i}{ext}" and
                s["label"]["path"] == f"labels/val/{i}.txt", "VAL path")
        rows.append(("val", i, s["dimensions"], s["image"]["sha256"], s["label"]["sha256"], "", "", ext))
    require(len(rows) == len({r[1] for r in rows}) == len({r[3] for r in rows}) == 822
            and all(re.fullmatch("[0-9]+", r[1]) for r in rows), "Identity or leakage")
    return rows


def send():
    base = Path("/root/autodl-tmp")
    raw = base / "损伤训练数据集"
    train = base / "exp14_a11_0_a10_6c899ab76fab/release/dataset"
    val = base / "exp15_jd_val_seed42_20261115/evaluation"
    bodies = [(base / "exp17_j2_engineering_20261122/data/native_train_identity.json").read_bytes(),
              (val / "val_files.json").read_bytes()]
    rows = members(bodies)

    def emit(data):
        sys.stdout.buffer.write(len(data).to_bytes(8, "big") + data)

    for body in bodies:
        emit(body)
    for split, i, _, image_hash, label_hash, json_hash, _, ext in rows:
        root, part = (train, "base") if split == "train" else (val / "frozen_val", "val")

        def read(path, pin):
            require(path.resolve(strict=True) == path, "Path is not canonical")
            data = path.read_bytes()
            require(not pin or sha256(data).hexdigest() == pin, f"Hash mismatch {split} {i}")
            return data

        image = read(raw / (i + ext), image_hash)
        read(root / "images" / part / (i + ext), image_hash)
        read(base / "borescope-new-seg-data/v1/labels" / split / (i + ".txt"), label_hash)
        emit(read(root / "labels" / part / (i + ".txt"), label_hash))
        annotation = read(raw / (i + ".json"), json_hash)
        emit(sha256(annotation).digest() + annotation)
        if split == "val" or "--all" in sys.argv:
            emit(image)


def archive_path(path):
    path = Path(path).resolve()
    require(ROOT != path and ROOT not in path.parents, "Private output must be outside Git")
    return path


def receive():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=archive_path)
    parser.add_argument("--train-cache", type=Path, help="Optional existing TRAIN image folder")
    parser.add_argument("--host", default="borescope7")
    parser.add_argument("--host-key-alias")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for s in ("train", "val"):
        (out / s).mkdir()
    cmd = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes"]
    if args.host_key_alias:
        cmd.append("-oHostKeyAlias=" + args.host_key_alias)
    cmd += [args.host, "/root/miniconda3/bin/python -B - --send" + ("" if args.train_cache else " --all")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(Path(__file__).read_bytes())
        proc.stdin.close()

        def recv():
            n = int.from_bytes(proc.stdout.read(8), "big")
            require(0 < n < 128 * 1024 * 1024, "Invalid or incomplete frame")
            data = proc.stdout.read(n)
            require(len(data) == n, "Interrupted stream")
            return data

        bodies = [recv(), recv()]
        rows = members(bodies)
        for name, body in zip(("train", "val"), bodies):
            (out / (name + ".json")).write_bytes(body)
        for j, (s, i, _, ih, lh, ah, _, ext) in enumerate(rows, 1):
            lab, ann = recv(), recv()
            im = (args.train_cache / (i + ext)).read_bytes() if s == "train" and args.train_cache else recv()
            require(sha256(im).hexdigest() == ih and sha256(lab).hexdigest() == lh
                    and sha256(ann[32:]).digest() == ann[:32]
                    and (not ah or ah == ann[:32].hex()), "Transfer mismatch")
            for ext, data in ((ext, im), (".json", ann[32:]), (".txt", lab)):
                (out / s / (i + ext)).write_bytes(data)
            if j % 50 == 0 or j in (668, 822):
                print(f"Verified {j}/822", flush=True)
        require(proc.stdout.read(1) == b"" and proc.wait() == 0, "Server did not close cleanly")
    (out / "verified").write_text("822\n", encoding="ascii")


if __name__ == "__main__":
    send() if "--send" in sys.argv else receive()
