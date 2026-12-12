"""Validate the segregated Phase 6A release. No model loads or network I/O."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
from html.parser import HTMLParser

from PIL import Image

from collect import ROOT, archive_path, require

REPORTS = ROOT / "docs/pcss_phase6"
RESULTS = ROOT / "results/pcss_phase6"
CODE = ROOT / "scripts/pcss_phase6"
DIGESTS = RESULTS / "SHA256SUMS"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) and not any(None in r or None in r.values() for r in rows), "Invalid CSV " + path.name)
    return rows


def files(base):
    for path in sorted(base.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            require(path == path.resolve(), "Unexpected link")
            yield path


def seal(base, paths, manifest, create):
    lines = [f"{digest(p)}  {p.relative_to(base).as_posix()}" for p in paths if p != manifest]
    text = "\n".join(lines) + "\n"
    if create:
        with manifest.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(text)
    require(manifest.read_text(encoding="utf8") == text, f"Digest mismatch in {manifest.name}")
    print(manifest.name, len(lines), "entries", digest(manifest))


def verify_public():
    paths = [p for root in (CODE, REPORTS, RESULTS) for p in files(root)]
    require(len(list(REPORTS.glob("*.md"))) == 9, "Nine reports required")
    require(len(list(RESULTS.rglob("*.png"))) == len(list(RESULTS.rglob("*.pdf"))) == 8, "Figure count")
    for p in paths:
        if p == DIGESTS:
            continue
        require(p.suffix in (".md", ".py", ".csv", ".json", ".html", ".pdf", ".png"), "Unexpected file type")
        if p.suffix == ".png":
            with Image.open(p) as im:
                im.verify()
            require(p.with_suffix(".pdf").read_bytes().startswith(b"%PDF"), "Vector counterpart")
        if p.suffix == ".py":
            ast.parse(p.read_text(encoding="utf-8-sig"))
        if p.suffix == ".json":
            json.loads(p.read_bytes())
        if p.suffix == ".csv":
            header = set(read_csv(p)[0])
            require(not header.intersection({"image_id", "stem", "source_id", "image_path", "polygon_id",
                                            "annotation_path", "label_path", "group_id"}), "Individual identifier")
        if p.suffix in (".json", ".csv", ".md", ".html", ".py"):
            text = p.read_text(encoding="utf-8-sig")
            require(not re.search(r"(?i)[a-z]:[\\/]users[\\/]|[a-z]:[\\/]autodlwenjian|"
                                  r"[\w.-]+\.seetacloud\.com|near_\d{4}|(?:val|train)_\d+_\d+\.jpg", text),
                    f"Review potentially private information in {p.name}")
        if p.suffix == ".md":
            for item in re.findall(r"\]\(([^)#]+)", text):
                target = (p.parent / item).resolve()
                require(target.is_relative_to(ROOT) and (target.exists() or target == DIGESTS), "Broken reference " + item)
    identity = json.loads((RESULTS / "quality/identity.json").read_bytes())
    for s, n, count in (("train", 668, 1266), ("val", 154, 296)):
        require(identity[s]["images"] == n and identity[s]["instances"] == count, "Population")
    receipts = read_csv(RESULTS / "evaluation/inventory.csv")
    require(sum(int(x["primary_receipts"]) + int(x["e2e_receipts"]) for x in receipts) == 2262, "VAL receipts")
    coverage = json.loads((RESULTS / "coverage/receipt.json").read_bytes())
    require(coverage["verified_updates"] == 16800 and coverage["trusted"] == 521 and
            coverage["seed42"] == 497 and coverage["seed142"] == 495, "PCSS evidence")
    print("Checked public report links, scripts, figures, tables and evidence counts.")
    return paths


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs)["href"])


def verify_archive(a):
    require((a / "inputs04/verified").is_file(), "Unexpected private archive")
    for rel, count in (("identity/images.csv", 822), ("identity/geometry.csv", 1562),
                       ("distribution/instances.csv", 1562), ("quality/objects.csv", 1562),
                       ("review/expert_queue.csv", 1562), ("review/group_review.csv", 155)):
        require(len(read_csv(a / rel)) == count, rel)
    for folder, count in (("review/cases", 1147), ("review/groups", 22), ("coverage/pairs-r2", 497)):
        images = list((a / folder).glob("*.jpg"))
        require(len(images) == count, folder)
        for p in images:
            with Image.open(p) as image:
                image.verify()
    parser = Links()
    parser.feed((a / "review/index.html").read_text(encoding="utf8"))
    for item in set(parser.links):
        path = (a / "review" / item).resolve()
        require(path.is_relative_to(a) and path.is_file(), "Private evidence link")
    print("Checked", len(parser.links), "review links and 1,666 private panels.")
    for folder, source in (("quality", "replication/summary"), ("coverage", "coverage/public-r3"),
                           ("evaluation", "evaluation/reproduced")):
        for p in files(RESULTS / folder):
            require(digest(a / source / p.name) == digest(p), "Replication " + p.name)
    for folder in ("identity", "quality", "context", "review"):
        for f in files(a / "replication" / folder):
            original = a / f.relative_to(a / "replication")
            if f.name == "index.html":
                nested = f.read_text(encoding="utf8").replace("../../inputs04/", "../inputs04/")
                require(nested == original.read_text(encoding="utf8"), "Review links")
            elif f.name == "objects.csv":
                # The OpenCV float32 gradient reductions varied slightly between Windows processes.
                changes = []
                for old, new in zip(read_csv(original), read_csv(f), strict=True):
                    require(old.keys() == new.keys(), "Quality field list")
                    for k in old:
                        if old[k] == new[k]:
                            continue
                        require(k in {"ring_grad", "ring_grad_640", "edge_grad", "edge_grad_640"},
                                "Unexpected field difference " + k)
                        error = abs(float(old[k]) - float(new[k]))
                        require(error <= 1e-6, "Gradient discrepancy")
                        changes.append(error)
                print("Private gradient means differing within 1e-6", len(changes), "maximum", max(changes, default=0))
            else:
                require(digest(f) == digest(original), "Private replication " + f.name)
    print("Matched replicated aggregates and private records, including images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=archive_path)
    parser.add_argument("--seal", action="store_true", help="Create a new manifest, never replace an old one")
    parser.add_argument("--check-only", action="store_true", help="Check data before sealing")
    args = parser.parse_args()
    paths = verify_public()
    if args.archive:
        verify_archive(args.archive)
    if not args.check_only:
        seal(ROOT, paths, DIGESTS, args.seal)
        if args.archive:
            seal(args.archive, files(args.archive), args.archive / "SHA256SUMS", args.seal)


if __name__ == "__main__":
    main()
