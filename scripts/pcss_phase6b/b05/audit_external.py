"""B05. Audit only the two isolated external release folders. No model, probe, training or V1 input."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import io
import json
import stat
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import zlib

from PIL import Image, ImageChops

AE = "03_AeBAD"
CA = "05_CA2_Aero-engine_Blade"
PINS = {
    AE: ("AeBAD.zip", "AeBAD", "c643b5e956acdf5949cceab0b495b86be846cda198c01c05666207b81b450080"),
    CA: ("data.zip", "data", "0152acd6f6ac2dcbb297248487f1dc65f676e4c0f104164cd31788e2813e03dd"),
}
TRAIN_REVIEW = "937dec7a83eee16556b7fc0bea754de11429fb753288666fb064a29e87bd62c8"
CLASSES = {"good", "fracture", "ablation", "groove", "breakdown"}


def check(flag, what):
    if not flag:
        raise ValueError(what)


def verify_root(path):
    check(path.absolute() == path.resolve(strict=True) and not path.is_symlink()
          and not (hasattr(path, "is_junction") and path.is_junction()), "Use a canonical release folder")
    return path


def external_files(root):
    """Do not follow symlinks, junctions, or leave the verified release tree."""
    stack = [verify_root(root)]
    while stack:
        directory = stack.pop()
        for f in directory.iterdir():
            status = f.lstat()
            check(not (getattr(status, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                  and not stat.S_ISLNK(status.st_mode), "No redirected release entries")
            if stat.S_ISREG(status.st_mode):
                yield f
            elif stat.S_ISDIR(status.st_mode):
                stack.append(f)
            else:
                raise ValueError("Unexpected release member")


def read_ca_review(path):
    data = verify_root(path / "ca2_train_audit.csv").read_bytes()
    check(hashlib.sha256(data).hexdigest() == TRAIN_REVIEW, "CA training audit digest")
    # Never use paths from a prior CSV to open a local file.
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    hashes = {(r["engine"], r["image"]): r["sha256"] for r in rows}
    check(len(hashes) == len(rows) == 468, "Prior TRAIN identity")
    return hashes


def describe(data, mask=False):
    with Image.open(io.BytesIO(data)) as im:
        check(im.format in {"PNG", "JPEG"}, "Unexpected image signature")
        im.load()
        result = {"dimensions": im.size, "mode": im.mode, "format": im.format}
        if mask:
            hist = im.convert("L").histogram()
            result["levels"] = tuple(i for i, n in enumerate(hist) if n)
            result["nonempty"] = sum(hist[1:]) > 0
            result["chromatic"] = False
            if im.mode != "L":
                r, g, b = im.convert("RGB").split()
                result["chromatic"] = bool(ImageChops.difference(r, g).getbbox() or ImageChops.difference(g, b).getbbox())
        return result


def release(root, package, prior):
    directory = verify_root(root / package)
    filename, folder, pin = PINS[package]
    archive = verify_root(directory / "archives" / filename)
    with archive.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == pin, "Release archive changed")
    with ZipFile(archive) as z:
        infos = [entry for entry in z.infolist() if not entry.is_dir() and entry.filename.startswith(folder + "/")]
        expected = {x.filename: (x.CRC, x.file_size) for x in infos if PurePosixPath(x.filename).name != ".DS_Store"}
        check(len(set(x.filename for x in infos)) == len(infos), "Repeated archive member")
    decoded, sidecars, mask_modes, mask_values = Counter(), Counter(), Counter(), Counter()
    prefixes, images, masks, digests, pixels = Counter(), {}, {}, defaultdict(set), Counter()
    counts, sizes, formats = Counter(), Counter(), Counter()
    used, n_prior, n_files, n_bytes = set(), 0, 0, 0
    for p in external_files(directory / "data" / folder):
        key = p.relative_to(directory / "data").as_posix()
        check(key in expected and key not in used, "Unexpected extracted member")
        used.add(key)
        n_files += 1
        if n_files % 1000 == 0:
            print(package, "checked members", n_files - 1, flush=True)
        data = p.read_bytes()
        n_bytes += len(data)
        check((zlib.crc32(data), len(data)) == expected[key], "Member CRC or length")
        if p.suffix.lower() not in {".jpg", ".png"}:
            check((package == AE and p.name == "._.DS_Store") or (package == CA and p.name == "readme.rtf"),
                  "Unexpected non-image extension")
            continue
        _, subset, split, category, *tail = key.split("/")
        if p.name.startswith("._"):
            check(data.startswith(b"\x00\x05\x16\x07"), "Unknown hidden image")
            sidecars[subset + "/" + split] += 1
            continue
        check(not p.name.startswith("."), "Unexpected hidden image")
        digest = hashlib.sha256(data).hexdigest()
        role = "training_good" if split == "train" else "mask" if split == "ground_truth" else "evaluation"
        if package == CA:
            check(subset in {"PT6", "RB211", "V2500"} and len(tail) == 1 and p.suffix == ".jpg" and
                  (split, category) in {("train", "good"), ("test", "anomaly")}, "External CA layout")
            if split == "train":
                check(prior[(subset, p.stem)] == digest, "Prior CA training evidence differs")
                n_prior += 1
        elif subset == "AeBAD_S":
            check(len(tail) == 2 and p.suffix == ".png" and
                  ((split == "train" and category == "good") or
                   (split == "test" and category in CLASSES) or
                   (split == "ground_truth" and category in CLASSES - {"good"})), "AeBAD-S layout")
        else:
            check(subset == "AeBAD_V" and len(tail) == 2 and p.suffix == ".jpg" and
                  ((split == "train" and category == "good") or
                   (split == "test" and tail[0] in {"good", "anomaly"})), "AeBAD-V layout")
            if split == "test":
                category = tail[0]
        info = describe(data, role == "mask")
        formats[subset + "/" + role + "/" + p.suffix + "/" + info["format"]] += 1
        label = subset + "/" + role + "/" + category
        counts[label] += 1
        decoded[subset + "/" + role] += 1
        sizes[label + "/" + "x".join(map(str, info["dimensions"]))] += 1
        if role == "mask":
            mask_modes[info["mode"]] += 1
            mask_values[",".join(map(str, info["levels"]))] += 1
            pixels["chromatic_masks"] += int(info["chromatic"])
            pixels["nonempty_masks"] += int(info["nonempty"])
            masks[key.replace("/ground_truth/", "/test/")] = info["dimensions"]
        else:
            digests[role].add(digest)
            if subset == "AeBAD_S" and split == "test" and category != "good":
                images[key] = info["dimensions"]
    check(set(expected) == used, "Extracted inventory mismatch")
    check(set(masks) == set(images), "Missing or orphan external mask")
    check((package == AE and len(masks) == 1149) or (package == CA and n_prior == 468), "Release audit totals")
    return dict(sha256=pin, files=n_files, extracted_bytes=n_bytes, images_and_masks=decoded,
                AppleDouble_image_files=sidecars, by_role=counts, mask_image_pairs=len(masks),
                paired_dimensions_equal=sum(images[k] == v for k, v in masks.items()), mask_modes=mask_modes,
                mask_gray_level_sets=mask_values, mask_checks=pixels, image_shapes=sizes, prior_matches=n_prior,
                unique_hashes_by_role={k: len(v) for k, v in digests.items()},
                exact_image_hash_intersection=len(digests["training_good"] & digests["evaluation"]),
                training_spatial_labels=0, admitted=0, actual_encodings=formats)

def run():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("releases", "ca-review", "out", "public"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    root = verify_root(args.releases)
    check(root.name == "opensource_scopedata" and args.ca_review.name == "ca2-pretraining-review-20261214",
          "Only isolated releases and the closed CA audit")
    prior = read_ca_review(verify_root(args.ca_review))
    results = dict(boundary="ISOLATED_EXTERNAL_RELEASE_AUDIT_ONLY", v1_assets=False,
                   model_or_probe_use=False, training_exports=False, admission="HOLD")
    for package in (CA, AE):
        report = release(root, package, prior)
        results[package] = report
        print(package, report["images_and_masks"], "external mask pairs", report["mask_image_pairs"], flush=True)
    for folder in (args.out, args.public):
        check(not folder.resolve().is_relative_to(root), "Do not write in external archive")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "external_audit.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(results, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    run()
