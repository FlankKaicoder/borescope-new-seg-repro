"""Frozen TRAIN replay and local pair-quality evidence for B04, without any network or evaluator."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import tarfile

from PIL import Image

from scripts.pcss_phase6.coverage_pairs import TRAIN, CATALOGUE, ANCHOR
from scripts.pcss_phase6.coverage_steps import LEDGERS
from scripts.pcss_phase6b.b04.screen import FOCUS, KEYS
from tools.exp18.common import digest, require, sha256 as file_sha, write_json_exclusive
from tools.exp18.pairing import CandidateExposure, legal_pair, p3_bucket

ROOT = Path(__file__).resolve().parents[3]
ROUND = "pcss-phase6-final-20261214"
COVERAGE = "pcss-phase6a-audit-20261213/coverage"
GEOM = "8675d052a66ac6ca817fa5f35357abdef690358bf9b7f724605ad7c4b0b187e4"
SCREEN = "b390e9ac9bfc1e57aeec46a8875012fa73f2ef8f10e7fb2b0ed72f602ccce510"
PAIRS = "d7ca1b9a1edf7f5a2e83c51a6ac72caf381ebf6857e892400ed0468bb12e1e51"
REVIEW = "d80aa230cf930ee0acd0a71f47c590c9b4e7521d1e0e78ed3fde58d8806c3072"
WEIGHTS = "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe"
PACK = {42: ("formal-h200-seed42/formal_inputs_h200_seed42/core.tar.gz",
             "804981f7d388b12316a1d6b42d1551c9bfc674f75b711663a3ec73cf08a0b4c8"),
        142: ("pcss-phase4-seed142-20261208/replay/verified-01/seed142-replay.tar.gz",
              "5e841d4515bab0d7e3bb223cba0b31f45b7e1a7d687843ad1185f1ad363bb536")}
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
AUX = (0, 1, 2, 3, 4, 6)
SIZES = ("tiny", "small", "medium", "large")
SEEDS = {42: (100867, 22437, 20470, 3901, 497), 142: (100960, 22618, 20681, 3930, 495)}


def checked(path, pin):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and not any("test" in part.lower() or "损伤训练数据集" in part for part in path.parts), "Unsafe path")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, f"Digest changed for {path.name}")
    return data


def table(path, pin):
    return list(csv.DictReader(StringIO(checked(path, pin).decode("utf-8-sig"))))


def output(path, rows):
    require(rows, "Empty export")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def serial(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pin_set(items):
    return sha256("\n".join(sorted(items)).encode()).hexdigest()


def reasons(x):
    flags = []
    if float(x["valid_gt"]) < 1:
        flags.append("partial_valid")
    gain = float(x["mae_zero"]) - float(x["mae_best"])
    if gain >= max(1, .10 * float(x["mae_zero"])):
        flags.append("shift_screen")
    if float(x["fg_mae"]) <= float(x["bg_mae"]):
        flags.append("weak_fg_vs_context")
    return flags


def metadata(root):
    source = root / COVERAGE
    geo = table(source / "analysis-r3/train_geometry_exposures.csv", GEOM)
    roster = {r["polygon_id"]: r for r in geo if r["trusted"] == "True"}
    require(len(geo) == 1266 and len(roster) == 521 and pin_set(roster) == KEYS, "TRAIN cohort")
    anchor = table(ROOT / "results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv", ANCHOR)
    require(len(anchor) == len(roster) and {r["polygon_id"] for r in anchor} == set(roster), "Anchor key drift")
    for row in anchor:
        x = roster[row["polygon_id"]]
        require((row["source_id"], row["group_id"], row["class_id"], row["K_exposures"], row["aux_exposures"]) ==
                (x["image_id"], x["group"], x["class_id"], x["eligible42"], x["exposure42"]), "Anchor metadata")
    review = table(source / "review/review.csv", SCREEN)
    old = {r["polygon"]: r for r in review if r["page"].startswith("flags_")}
    unused = {k for k, x in roster.items() if not x["view"]}
    require(len(old) == 49 and len(unused) == 24 and pin_set(old.keys() | unused) == FOCUS,
            "Unexpected review population")
    records = json.loads(checked(root / ROUND / "b04/pairs.json", PAIRS))
    require((records["catalogue"], records["train"], records["focus"]) == (CATALOGUE, TRAIN, FOCUS), "Pair pins")
    panels = {v["polygon_id"]: v for v in records["rows"]}
    require(len(records["rows"]) == len(panels) == 73 and set(panels) == old.keys() | unused, "Panel identity")
    for k, x in roster.items():
        require(x["class_name"] == CLASSES[int(x["class_id"])]
                and x["band"] in SIZES and x["evidence"] in {
                    "EXACT_REVIEWED_ALIGNED_REGION", "NEW_USER_ACCEPTED_CURRENT_ALIGNED_POLYGON"}, "TRAIN pairing")
        if x["view"]:
            require((k in old) == bool(reasons(x)), "Original quality flag mismatch")
        if k in panels:
            r = panels[k]
            require(all(str(r[v]) == x[v] for v in ("image_id", "group", "class_id", "n_sha256", "repair", "ordinal"))
                    and min(r["fg_n"], r["bg_n"]) > 0 and r["n_shift"] >= 1024, "Screen support or ID differs")
            raw = base64.b64decode(r["panel"], validate=True)
            require(sha256(raw).hexdigest() == r["panel_sha256"], "Panel digest mismatch")
            with Image.open(BytesIO(raw)) as panel:
                require(panel.format == "JPEG" and panel.size == (832, 208), "Panel format")
                panel.load()
            if k in old:
                require(old[k]["panel_sha256"] == r["panel_sha256"] and reasons(r) == [old[k]["reason"]]
                        and all(float(x[v]) == r[v] for v in ("fg_mae", "bg_mae", "mae_zero", "mae_best", "valid_gt")),
                        "Historical diagnostic drift")
            for v in ("fg_n", "bg_n", "mae_zero", "mae_best", "fg_mae", "bg_mae", "valid_gt"):
                x[v] = r[v]
        x["risk"] = "+".join(reasons(x))
        x["origin"] = "original" if x["view"] else "supplement"
        x["tiny_burn"] = x["class_name"] == "Burn" and x["band"] == "tiny"
    require(sum(bool(r["risk"]) for r in roster.values()) == 51, "Quality union")
    return geo, roster, panels


def display(roster, panels, out):
    # The self-contained private page can be read without browser permissions or local file links.
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1"><title>PCSS 同源配对补查</title>'
            '<style>body{max-width:900px;margin:2em auto;font:16px/1.6 sans-serif;padding:0 1em}'
            'img{width:100%}article{border-top:1px solid #bbb;padding:1em 0}p{margin:.4em 0}</style>'
            '<h1>PCSS 同源配对补查</h1><p>仅限项目内部复核。左至右依次为 A、当前标注、同源 N、四倍绝对差。'
            '首列为 5 个同图 tiny Burn，随后为其余补查配对与 49 个既有风险提示。自动信号不能代替人工裁决。'
            '记录意见时请引用 B03 编号，未核实的配对保留未审状态。</p>']
    records = []
    for k in sorted(panels, key=lambda key: (roster[key]["origin"] != "supplement",
                                             not roster[key]["tiny_burn"], key)):
        r, p = roster[k], panels[k]
        signal = r["risk"] or "未触发"
        case = f'train_{r["image_id"]}_{int(r["ordinal"])}'
        title = f'{case} · {r["band"]} {r["class_name"]} · {r["repair"]} · {signal}'
        html.append(f'<article id="{escape(case)}"><strong>{escape(title)}</strong>'
                    f'<p>前景 MAE {p["fg_mae"]:.2f}，邻域 MAE {p["bg_mae"]:.2f}，共同有效 {p["valid_gt"]:.2%}</p>'
                    f'<img loading="lazy" alt="同源修复对照" src="data:image/jpeg;base64,{p["panel"]}"></article>')
        records.append(dict(case=case, polygon=k, origin=r["origin"], risk=r["risk"], panel_sha256=p["panel_sha256"],
                            n_sha256=r["n_sha256"], **{v: p[v] for v in (
                                "fg_n", "bg_n", "mae_zero", "mae_best", "fg_mae", "bg_mae", "valid_gt")}))
    with (out / "panels.html").open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(html) + "</html>\n")
    output(out / "screen.csv", records)


def opinion(roster, source, pin):
    rows = table(source, pin)
    require(source.name == "pcss_review.csv" and len(rows) == len(roster), "B03 review roster changed")
    result = {}
    for row in rows:
        case = re.fullmatch(r"train_(\d+)_(\d+)", row["case"])
        require(row["split"] == "train" and case and row["pcss"] in {"", "ACCEPT", "UNREVIEWED", "HOLD", "REJECT"},
                "Unexpected review decision")
        k = f"{case[1]}_{int(case[2]):03d}"
        x = roster[k]
        require(k not in result and (row["group"], row["label"], row["size"]) == (
                x["group"], x["class_name"], x["band"]), "B03 case mismatch")
        if row["pcss"] == "REJECT":
            state = "REJECTED"
        elif row["pcss"] == "HOLD" or row["decision"] not in {"KEEP_OPINION", "UNREVIEWED"}:
            state = "HELD"
        elif row["pcss"] == "ACCEPT" and row["decision"] == "KEEP_OPINION":
            state = "REVIEWED_CANDIDATE"
        else:
            state = "UNREVIEWED"
        result[k] = state
    return result


def frozen(root, seed):
    rel, pin = PACK[seed]
    prefix = ("root/autodl-tmp/exp18_gpu_engineering_v2/formal_inputs_h200_seed42/epochs/epoch_"
              if seed == 42 else "p4replay_seed142_20261208/epochs/epoch_")
    # Only replay archives and matching TRAIN epoch members enter the parser.
    epochs = {}
    with tarfile.open(fileobj=BytesIO(checked(root / rel, pin)), mode="r|gz") as tar:
        for member in tar:
            if not member.name.startswith(prefix) or not member.name.endswith(".jsonl.gz"):
                continue
            require(member.isfile() and ".." not in Path(member.name).parts and "test" not in member.name.lower(),
                    "Unexpected epoch member")
            e = int(Path(member.name).name[6:9]) + 1
            require(1 <= e <= 200 and e not in epochs, "Epoch collision")
            epochs[e] = tar.extractfile(member).read()
    require(len(epochs) == 200, "Missing replay epochs")
    for e in range(1, 201):
        raw = gzip.decompress(epochs.pop(e)).splitlines()
        require(len(raw) == 21, "Unexpected step count")
        for j, line in enumerate(raw):
            row = json.loads(line)
            require(row["native"]["step"] == (e-1)*21 + j + 1 and row["native"]["epoch"] == e,
                    "Step order mismatch")
            yield row


def old42(row, roster, blockers):
    m = row["matching"]
    require(m["sha256"] == digest({k: v for k, v in m.items() if k != "sha256"})
            and row["candidates"]["candidates"] == m["candidates"], "Matching digest")
    candidates = [CandidateExposure.from_mapping(x) for x in m["candidates"]]
    selected = [CandidateExposure.from_mapping(x) for x in m["selected_candidates"]]
    old = {c.polygon_id for c in selected}
    require(set(m["permutation"]) == set(range(len(selected))) and len(old) == len(selected)
            and all(legal_pair(c, selected[j]) and c.n_sha256 != selected[j].n_sha256 for c, j in
                    zip(selected, m["permutation"], strict=True)), "Historical closure")
    for c in candidates:
        k = c.polygon_id
        x = roster[k]
        require((c.group_id, c.source_id, c.class_id, c.n_sha256, c.repair_version, c.augmentation_sha256) ==
                (x["group"], x["image_id"], int(x["class_id"]), x["n_sha256"], x["repair"],
                 row["traces"][c.a_slot]["trace_sha256"]), "Candidate identity")
        domain = [v for v in candidates if v.class_id == c.class_id and v.group_id != c.group_id]
        reason = "no_same_class_cross_group"
        if domain:
            domain = [v for v in domain if v.repair_version == c.repair_version]
            reason = "repair_version"
        if domain:
            domain = [v for v in domain if max(v.source_area_fraction, c.source_area_fraction)
                      <= 2 * min(v.source_area_fraction, c.source_area_fraction)]
            reason = "area"
        if domain:
            domain = [v for v in domain if p3_bucket(v.p3_cells) == p3_bucket(c.p3_cells)
                      and max(v.p3_cells, c.p3_cells) <= 2 * min(v.p3_cells, c.p3_cells)]
            reason = "p3"
        if domain:
            reason = "selected" if k in old else "assignment"
        require((reason == "selected") == (k in old), "Historical constraint mismatch")
        blockers[k][reason] += 1
    return dict(historical=[c.polygon_id for c in selected], trace=digest([t["trace_sha256"] for t in row["traces"]]),
                n_digest=digest(row["N_replay"]), matching=m["sha256"], slots=len(row["N_replay"]),
                candidate_digest=digest(m["candidates"]), count=Counter(c.class_id for c in candidates))


def old142(row, roster):
    aux = row["auxiliary"]
    old = aux["true_pairs"]
    for pair in old:
        x = roster[pair["polygon_id"]]
        require(pair["has_supervision"] and (pair["class_id"], pair["source_group_id"], pair["n_sha256"])
                == (int(x["class_id"]), x["group"], x["n_sha256"]), "Seed142 historical identity")
    return dict(historical=[c["polygon_id"] for c in old], trace=row["trace_sha256"], n_digest=aux["n_replay_sha256"],
                matching=aux["matching_sha256"], slots=aux["normal_images"], candidate_digest=None,
                count={int(k): v for k, v in aux["candidate_by_class"].items() if v}, target=aux["roi_target_sha256"])


def evidence(root, seed, roster, out):
    names = ["y11_142"] if seed == 142 else ["y11_42", "y26_42", "y26_42_l12"]
    ledgers = [checked(root / COVERAGE / f"steps/{name}.jsonl", LEDGERS[name][1]).splitlines() for name in names]
    blockers, counts, population = defaultdict(Counter), Counter(), Counter()
    name = out / f"frozen{seed}.jsonl.gz"
    with name.open("xb") as fp, gzip.GzipFile(filename="", fileobj=fp, mode="wb", mtime=0) as gz:
        for j, (row, *lines) in enumerate(zip(frozen(root, seed), *ledgers, strict=True), 1):
            summary = old42(row, roster, blockers) if seed == 42 else old142(row, roster)
            selected = summary["historical"]
            population.update(selected)
            classes = Counter(int(roster[k]["class_id"]) for k in selected)
            counts.update(candidates=sum(summary["count"].values()), active=int(bool(selected)),
                          slots=summary["slots"], selected=len(selected))
            for line in lines:
                x = json.loads(line)
                require((x["step"], x["native_batch_sha256"], x["trace_sha256"], x["matching_sha256"],
                         x["n_replay_sha256"], x["normal_images"], x["selected_rois"], x["active_rois"]) ==
                        (j, row["native"]["augmented_tensors_sha256"], summary["trace"], summary["matching"],
                         summary["n_digest"], summary["slots"], len(selected), len(selected)), "Formal step binding")
                require(x["class_exposures"] == x["selected_class_exposures"] == x["eligible_class_exposures"]
                        == [classes[c] for c in AUX] and x["ema_updates"] == j and x["adamw_calls"] == 1
                        and x["amp_skips"] == 0 and x["decoder_updates"] == counts["active"], "Formal exposure clock")
                require(summary.setdefault("target", x["roi_target_sha256"]) == x["roi_target_sha256"],
                        "Historical target binding")
            summary.update(step=j, native=row["native"]["augmented_tensors_sha256"])
            gz.write(serial(summary))
    require(j == 4200 and (counts["candidates"], counts["selected"], counts["slots"], counts["active"],
                           len(population)) == SEEDS[seed], "Frozen budget")
    require(all(int(x[f"exposure{seed}"]) == population[k] for k, x in roster.items()), "Historical per-ROI total")
    if seed == 42:
        require(all(sum(blockers[k].values()) == int(x["eligible42"]) for k, x in roster.items()), "K denominator")
        output(out / "constraints42.csv", [dict(polygon=k, **dict(b)) for k, b in sorted(blockers.items())])
    return dict(seed=seed, steps=j, arms=names, polygons=len(population), compressed_sha256=file_sha(name), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp18", type=Path, required=True)
    parser.add_argument("--name", default="source02")
    args = parser.parse_args()
    root = args.exp18.absolute()
    require(root.resolve(strict=True) == root and root.name == "exp18" and re.fullmatch(r"source[0-9]+", args.name),
            "Expected independent local archive")
    out = root / ROUND / "b04" / args.name
    require(out.parent.resolve(strict=True) == out.parent, "Output location")
    out.mkdir()
    _, roster, panels = metadata(root)
    display(roster, panels, out)
    runs = [evidence(root, seed, roster, out) for seed in SEEDS]
    result = dict(status="PASS", scope="TRAIN_A0_HISTORY", runs=runs, pair_sha256=PAIRS,
                  flags=sum(bool(x["risk"]) for x in roster.values()), panel_page_sha256=file_sha(out / "panels.html"),
                  constraints_sha256=file_sha(out / "constraints42.csv"))
    write_json_exclusive(out / "PASS.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
