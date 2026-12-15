"""V1 VAL mask diagnostics. Numpy only, no inference. All boundary distances are stride-4 grid cells."""

import numpy as np

from scripts.pcss_phase6b.analysis import common as c

POINTS = ("fixed", "nearest_125", "max_tp_fp_le_93", "max_tp_fp_le_70")
LABELS = ("macro7", "macro6_without_tip", *c.LABELS)
DOMAINS = ("mask", "box")


def edge(mask):
    """8-neighbour internal boundary with outside-of-image treated as background."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    padded = np.pad(mask, 1)
    inner = mask.copy()
    for dy in range(3):
        for dx in range(3):
            inner &= padded[dy:dy+h, dx:dx+w]
    return mask & ~inner


def expand(boundary, radius):
    """Closed Euclidean grid ball, centred on every foreground boundary pixel."""
    h, w = boundary.shape
    padded = np.pad(boundary, radius)
    out = np.zeros_like(boundary)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dx*dx+dy*dy <= radius*radius:
                y, x = dy+radius, dx+radius
                out |= padded[y:y+h, x:x+w]
    return out


def f1(gt, pred):
    a, b = edge(gt), edge(pred)
    na, nb = int(a.sum()), int(b.sum())
    c.require(min(na, nb) > 0, "Matched instances must have nonempty contours")
    result = []
    for radius in (1, 2):
        recall = int((a & expand(b, radius)).sum()) / na
        precision = int((b & expand(a, radius)).sum()) / nb
        result.append(2*recall*precision/(recall+precision) if recall+precision else 0.)
    c.require(0 <= result[0] <= result[1] <= 1, "Contour tolerance invariant")
    return result


def summaries(ap):
    """Class AP at 10 thresholds. Preserve missing values in fixed-denominator macros."""
    return np.vstack((ap.mean(0), np.delete(ap, 5, axis=0).mean(0), ap))


def ap_rows(head, matrices):
    rows = []
    for domain in DOMAINS:
        matrix = matrices[domain]
        c.require(matrix.shape == (7, 10) and np.isfinite(matrix).all(), "Expected a full native AP matrix")
        for label, values in zip(LABELS, summaries(matrix), strict=True):
            rows.append(dict(**head, domain=domain, label=label, ap50_95=values.mean(),
                             **{f"ap{50+5*k}": x for k, x in enumerate(values)}))
    return rows


def operating(head, records, table):
    """Recompute four attainable operating points, matched and zero-filled boundary metrics."""
    report = c.point_rows(records, table)
    points = [dict(**head, **p) for p in report["points"] if p["point"] in POINTS]
    strata = [dict(**head, **p) for p in report["subsets"] if p["point"] in POINTS]
    gt, groups, _, keys = table
    key_id = {key: j for j, key in enumerate(keys)}
    group_id = {g: j for j, g in enumerate(sorted(set(groups.values())))}
    hits = np.zeros((len(POINTS), len(keys)), dtype=np.uint8)
    finger = np.full((len(keys), 3), np.nan)
    fp = np.zeros((len(POINTS), len(group_id), 7), dtype=np.int32)
    for image, data in records.items():
        group = group_id[groups[image]]
        for point in points:
            position = POINTS.index(point["point"])
            ids = np.flatnonzero(data["conf"] >= point["conf_ge"])
            pairs = c.b01.match(data, ids)
            for pred in set(ids) - set(pairs.values()):
                fp[position, group, int(data["pred_cls"][pred])] += 1
            if point["point"] == "fixed" and pairs:
                truth, masks = (c.b01.unpack(data, side) for side in ("gt", "pred"))
            for g, pred in pairs.items():
                j = key_id[image, int(data["gt_ordinals"][g])]
                hits[position, j] = 1
                if point["point"] == "fixed":
                    finger[j] = (float(data["mask_iou"][g, pred]), *f1(truth[g], masks[pred]))
    for point in points:
        i = POINTS.index(point["point"])
        c.require("".join(map(str, hits[i])) == report["flags"][point["point"]]
                  and int(fp[i].sum()) == point["mask_fp"], "Operating point mismatch")
    table_out = []
    c.require(np.array_equal(np.isfinite(finger).all(1), hits[0].astype(bool)), "Boundary denominator")
    for label, size in c.SUBSETS:
        members = c.membership(table, label, size)
        hit = [j for j in members if hits[0, j]]
        row = dict(**head, point="fixed", label=label, size=size, gt=len(members), tp=len(hit))
        for col, name in enumerate(("mask_iou", "bf1_r1", "bf1_r2")):
            row[name+"_matched"] = float(finger[hit, col].mean()) if hit else None
            row[name+"_zero_miss"] = float(finger[hit, col].sum()/len(members))
        table_out.append(row)
    return dict(points=points, strata=strata, contours=table_out), dict(hits=hits, contours=finger, fp=fp)


def paired(head, a, b, table):
    """GT- and proxy-group-paired changes. Only compare the same matched GT for conditional BF1."""
    _, groups, _, keys = table
    group_id = {g: j for j, g in enumerate(sorted(set(groups.values())))}
    ids = np.array([group_id[groups[image]] for image, _ in keys])
    out = []
    for i, point in enumerate(POINTS):
        for label, size in c.SUBSETS:
            members = c.membership(table, label, size)
            old, new = (r["hits"][i, members].astype(bool) for r in (a, b))
            active_groups = ids[members]
            old_groups, new_groups = (np.bincount(active_groups[x], minlength=len(group_id)) for x in (old, new))
            delta = new_groups-old_groups
            common = np.array(members)[old & new]
            row = dict(**head, point=point, label=label, size=size, gt=len(members),
                       shared=int((old & new).sum()), won=int((new & ~old).sum()), lost=int((old & ~new).sum()),
                       groups=len(set(active_groups)), groups_won=int(((new_groups > 0) & (old_groups == 0)).sum()),
                       groups_lost=int(((old_groups > 0) & (new_groups == 0)).sum()),
                       groups_tp_up=int((delta > 0).sum()), groups_tp_down=int((delta < 0).sum()),
                       groups_fp_up=None, groups_fp_down=None)
            if size == "all":
                col = slice(None) if label == "all" else [c.LABELS.index(label)]
                gap = (b["fp"][i][:, col] - a["fp"][i][:, col]).sum(axis=1)
                row.update(groups_fp_up=int((gap > 0).sum()), groups_fp_down=int((gap < 0).sum()))
            for col, name in enumerate(("mask_iou", "bf1_r1", "bf1_r2")):
                value = None
                if point == "fixed" and len(common):
                    value = float(100*(b["contours"][common, col]-a["contours"][common, col]).mean())
                row[name+"_shared_pp"] = value
            out.append(row)
    return out
