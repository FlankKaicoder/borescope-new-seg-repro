"""Produce the private A/N triage queue and contrast panels from the pinned audit."""
import argparse
import csv
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw, ImageFont

from coverage_steps import check, sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "analysis", "private"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    check(not args.private.resolve().is_relative_to(Path(__file__).resolve().parents[2]), "Outside Git only")
    args.private.mkdir(exist_ok=False)
    with (args.analysis / "train_geometry_exposures.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["exposure42"]) > 0]
    check(len(rows) == 497, "Unexpected review population")
    risks, tiny, centers = [], [], []
    for r in rows:
        flags = []
        if float(r["valid_gt"]) < 1:
            flags.append("partial_valid")
        if r["shift_screen"] == "True":
            flags.append("shift_screen")
        if float(r["delta_mae"]) <= 0:
            flags.append("weak_fg_vs_context")
        if flags:
            risks.append((r, "+".join(flags)))
        if r["class_name"] == "Burn" and float(r["area640"]) <= 447.53922024304046:
            tiny.append((r, "Burn_train_P10"))
    for c in (0, 1, 2, 3, 4, 6):
        items = [r for r in rows if int(r["class_id"]) == c]
        mid = median(float(r["delta_mae"]) for r in items)
        centers.append((min(items, key=lambda r: abs(float(r["delta_mae"])-mid)), "median_delta"))
    large = sorted([r for r in rows if r["class_name"] == "corrosion" and r["band"] == "large"],
                   key=lambda r: float(r["area640"]), reverse=True)
    queue = []
    for section, examples in [("flags", risks), ("burn_p10", tiny), ("central", centers),
                              ("largest_corrosion", [(r, "largest_corrosion") for r in large[:6]])]:
        for start in range(0, len(examples), 6):
            subset = examples[start:start+6]
            page = f"{section}_{start//6+1:02}.png"
            board = Image.new("RGB", (832, 236*len(subset)+22), (240, 244, 248))
            draw = ImageDraw.Draw(board)
            font = ImageFont.load_default(size=15)
            for i, text in enumerate(["TRAIN A", "Polygon", "Archived N", "Mean |A-N| x4"]):
                draw.text((5+208*i,1), text, fill="#234453", font=font)
            for i, (r, reason) in enumerate(subset):
                view = r["view"]
                check(Path(view).name == view and view.startswith("P") and view.endswith(".jpg"), "Review panel")
                panel = args.pairs/view
                caption = (f"{r['class_name']}   {view}   {reason}   Area {float(r['area640']):.1f}   "
                           f"Exposures {r['exposure42']}   FG-BG {float(r['delta_mae']):+.2f}")
                draw.text((5, 24+236*i), caption, fill="#173444", font=font)
                with Image.open(panel) as im:
                    board.paste(im, (0, 48+236*i))
                queue.append(dict(page=page, view=view, reason=reason, polygon=r["polygon_id"], group=r["group"],
                                  label=r["class_name"], repair=r["repair"], exposures42=r["exposure42"],
                                  panel_sha256=sha(panel.read_bytes()), expert_decision="", comments=""))
            board.save(args.private / page)
    with (args.private / "review.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=queue[0].keys())
        writer.writeheader()
        writer.writerows(queue)
    print(len(risks), "screened polygons", len({r["image_id"] for r, _ in risks}), "images",
          sum(int(r["exposure42"]) for r, _ in risks), "exposures", len(queue), "review entries incl. contrasts")


if __name__ == "__main__":
    main()
