"""Read-only inventory of the two P7 diagnostic replica directories.

roster() is self-contained for the Linux verifier. inventory(base) additionally
verifies local receipts and full PT contents. select() binds the public readouts
and retains every outstanding consumer. No function issues a release permit.
Only the coordinator can bind the independent archive/restore/index proof,
fresh remote identities, live dependency checks, and protected-root audit.
"""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = "/root/p7_20261215"
SCHEMA = "P7_DIAGNOSTIC_REPLICAS_V1"
A01_MANIFEST = "4ea218c04e9c1648561e0229d478133ab8791cef9fc21a21a59ac23d3265ec28"
A03_QUALIFICATION = "d6d5dee5e3d1e7f9fdbed0d0ac039fe1876982ef1344f9665b11e0436ca1a0ab"
# Pinned byte counts from the independently materialized Windows source, with
# hashes also bound by input_transfer.INPUTS and the corresponding sent receipts.
SPECS = {
    "a01_states": ("a01/states01", "de59635bb7389374fc27f8b8f3752ccf148a2949cc60f31cf0c32ff39bb9d58f",
                   "b045ae5b8e822d1636de39fc31564d4677067afd20a89712579978fa4f51fdf8"),
    "a02_states": ("a02_full", "a4e61894c98c3cf4d952ec0f0d5ee53c6c0b155cdf365eedd810d5e89bd7fd6b",
                   "948260943b8970717937fb3f70f46d1c85f6e2a7f204f1897793136325c68171"),
}
STATES = {
    "a01_states": {
        "H0/E100.pt": (50000654, "fa289ca53851c7f5b26118b1f381e708e39a780661f586eb47d85768dc895947"),
        "T02/E100.pt": (50000590, "de567b410d2f060c8ae8260b43b1e15ad9b0a34d223fd2efcb9713f6c9ceb29a"),
        "T06/E005.pt": (50000654, "d2e09f0e639d240ee071422437515d4e8201907ca06af596054a21a463ec62bb"),
        "T06/E050.pt": (50000654, "eb1b47b43622a24556af504215d4702328620035fb97bcf107a9ca3bdaef3367"),
    },
    "a02_states": {
        "H0/E005.pt": (50000654, "8368238e005c8943c888472efb3929ec9ac13dc800b5495076707b7ce8c046c0"),
        "H0/E050.pt": (50000654, "43b86b97fdf71d4f6ef135c15d2ff98cc0f780bd66bc7bd62c285745cfd877f2"),
        "H1/E005.pt": (50403962, "fe8b7d77f11f0c379d7a3f55d2642b352dbbacadb628a5f43f6e66781cb698d9"),
        "H1/E050.pt": (50403962, "c6d40b3824ca7f54df9a22047829fbeb48f158b213bb848fb37a8b3f0e7d7ec0"),
        "H1/E100.pt": (50403962, "77e252cdcda88e65d7124f5ee1fb98bef179bb8d6079d4fc55d6555c0d4a654e"),
        "H1/E175.pt": (50403962, "61ae95258bfa49d2dc9c4be0c0780850941c250ba5896ffedd9ffb665fb9cdb8"),
        "H2/E005.pt": (50708966, "69edf057a1dad12c53383244ea983b9a2f3cc31f72337d86928973de6a61672a"),
        "H2/E050.pt": (50708966, "9d534995a45a541c2755b6abf260a6a213792fede9f1849e3468fd95e8bfab96"),
        "H2/E100.pt": (50708966, "07f418a15f1189061e25840449a219a991f7b825b7645fde76416dca39a64376"),
        "H2/E175.pt": (50708966, "d14948a5a8cd2cdfc108acf06d8089bac388aee8f498cf7515a9eed0e42adbe8"),
        "T02/E005.pt": (50000590, "05d8d1cc72914318ee6452b5bfad017655d930c6e5363c0ea87c27e91d42a1bc"),
        "T02/E050.pt": (50000590, "940ad6aee28457367fdf097440547d24ce4dcf4f8dadaaa35cb7f836a25bd416"),
        "T02/E175.pt": (50000590, "e0515af261312a974e078a4a04f5324890098313a5c02a53feae470a25927fbb"),
        "T04/E005.pt": (50403898, "c98a6285d3bdf5ab391e6717e94bb85b0799ebdc0d94dd80a8caf90d975fb424"),
        "T04/E040.pt": (50403962, "a76212e06db1c511d100a7fbec686b4ced50c631a11c1c6f9132f7e7f1a68fd2"),
        "T04/E050.pt": (50403962, "60dd2c7bd40d5cee400bf724c58a3cc32d888d7db4a04a04761e1fd9f720b312"),
        "T04/E100.pt": (50403898, "01d566eb93991194f6377bdeecb89a58887849c3356fb1ad4c97ebc2d0ca9da2"),
        "T04/E175.pt": (50403962, "9d75b488ad0dbfa13be6cce825ddf8662c9b9c2a34b484d85ea6d31597b7f551"),
        "T05/E005.pt": (50709030, "47e0453e3cce8cb9e05c530b6c90c59d39fed94c19d752dce5d6488bbf590918"),
        "T05/E050.pt": (50709030, "a779089b4788c41c2b3e54c909b11cc0fec44ff70d6617892714a3a9977165be"),
        "T05/E100.pt": (50709030, "52a3d12d1e7ea954788da276fbceb312c90ae7028e3655c532935bcbb5187e5b"),
        "T05/E175.pt": (50709030, "db2f7863b7c8809176bce9e9b3853ed694c28c68021345cc8cbc474dfcda8017"),
        "T06/E180.pt": (50000654, "4f35083ac5e4e8e9029959fb18dae8936f03c79934e00a25008b1291e596c6fb"),
        "T07/E050.pt": (50403962, "35a2a2c4e95cbbb6045743bf5f34ad9e35278e38ab81bd9287a33442e7628ba3"),
        "T07/E175.pt": (50403962, "83dd14cb5fa8fd11501ba127b6b62d20705db19dc2062e689fe86a06f6eab6a2"),
        "T08/E050.pt": (50709030, "589d49ccdd0ca2e228d16a1d8c82db42e82c6d594b80e5a853f9275c5eb866c8"),
        "T08/E175.pt": (50709030, "0c869140b9d0c2e1fc3a7113c05da200ea8320ac3c1d561bfdc5d9ecf2445767"),
    },
}
# a01.inputs.server_path routes all other A01 states to historical formal arms.
SHARED = {"H1/E100.pt", "H2/E100.pt", "T02/E005.pt", "T02/E050.pt"}
SPATIAL = {"T02/E175.pt", "T04/E175.pt", "T05/E175.pt"}
WINDOW_REVIEW = {"T05/E005.pt", "T05/E050.pt", "T04/E005.pt", "T04/E040.pt"}
PARENTS = {"T02/E175.pt": "S01/S02 Seed42 MASTER and AdamW",
           "T06/E180.pt": "S03/S04 Seed142 MASTER and AdamW"}
# These paths are outside the replica roots. paired.install reads the derived
# gates, not the PTs used to measure them. d02.objective binds T02 E000 directly.
DEPENDENCIES = {
    "D01": ("D01_GATE.json", "Q0 qualification", "T05 A0 replay", "B05 prefix"),
    "D03": ("D03_GATE.json", "Q2 qualification and SUPPORT.json", "T05 A0 replay", "B05 prefix"),
    "D02": ("T02 formal E000", "B05 prefix"),
}
PREREQUISITES = (
    "Verify all relevant diagnostic source receipts, summaries, archive hashes and published indexes.",
    "Verify per-member archived bytes, ZIP CRC, recovery and index binding of the Windows replicas.",
    "Preserve both spec.json files, transfer receipts, S parents and original P5/P6 assets.",
    "Recheck pending jobs, retry inputs, live processes, exact remote file identities and mount before release.",
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _pin(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)+"\n").encode()


def _bindings(group):
    _, spec, sent = SPECS[group]
    states = {name: sha for name, (_, sha) in STATES[group].items()}
    a = _encode(dict(scope="full", states=states))
    b = _encode({**states, "spec.json": spec})
    _require((_digest(a), _digest(b)) == (spec, sent), "Replica or receipt pin changed")
    return a, b


def roster():
    """Static PT identities. relative starts beneath ROOT. protect denotes a permanent hold.

    consumers are additional mandatory holds until closed through select().
    member is the Windows source relative to P7_ARCH, never an input for unlink.
    """
    rows = []
    for group, (folder, _, _) in SPECS.items():
        _bindings(group)
        for key, (size, pin) in sorted(STATES[group].items()):
            relative = f"{group}/{key}"
            consumers = []
            if group == "a01_states" or key in SHARED:
                consumers.append("A01")
            if group == "a02_states" and key not in PARENTS:
                consumers.append("A02_HISTORY")
            if key in SPATIAL:
                consumers.append("A03_SPATIAL")
            hold = PARENTS.get(key)
            _require((hold or consumers) and _pin(pin) and type(size) is int and size > 0,
                     "Undeclared replica consumer or invalid identity")
            rows.append(dict(relative=relative, server_path=ROOT+"/"+relative,
                             member=f"{folder}/{key}", bytes=size, sha256=pin,
                             protect=bool(hold), reasons=[hold] if hold else [], consumers=consumers))
    _require(len(rows) == len({r["relative"] for r in rows}) == 31 and
             sum(r["protect"] for r in rows) == 2 and sum(r["bytes"] for r in rows) == 1561539782,
             "Unexpected diagnostic population")
    return rows


def _manifest(rows):
    return dict(schema=SCHEMA, root=ROOT, members=rows, inventory_sha256=_digest(_encode(rows)),
                sources={g: dict(folder=folder, spec_sha256=spec, sent_sha256=sent)
                         for g, (folder, spec, sent) in SPECS.items()})


def inventory(base):
    """Re-read only the allowlisted Windows sources. No torch, pickle loads or model execution."""
    from scripts.pcss_phase6b.p00.archive import guarded, load_bytes, stable
    from scripts.pcss_phase6b.rotation.transfer import pt_zip
    from scripts.pcss_phase7.a01 import inputs as a01
    from scripts.pcss_phase7.stages import inputs as a02

    base = Path(base)
    _require(base.is_absolute() and base.parts[-2:] == ("exp18", "pcss-phase7-20261215")
             and guarded(base, True) and base.resolve(strict=True) == base, "Unexpected private archive root")
    rows = roster()
    for group, (folder, _, _) in SPECS.items():
        _require((load_bytes(base/folder/"spec.json"), load_bytes(base/(group+"_sent.json"))) ==
                 _bindings(group), "Original specification or sent receipt differs")
    _require(set(STATES["a01_states"]) == a01.NEW and SHARED == a01.SHARED and
             {k: v[1] for k, v in STATES["a02_states"].items()} == a02.CHECKPOINTS and
             set(a02.state_keys("calibration")) == set(PARENTS) and
             set(a02.state_keys("history")) == set(STATES["a02_states"])-set(PARENTS),
             "A01 or A02 dependency scope changed")
    seen = set()
    for row in rows:
        path = base/row["member"]
        with stable(path) as (f, meta):
            identity = meta["device"], meta["inode"]
            _require(identity not in seen and meta["nlink"] == 1 and meta["bytes"] == row["bytes"]
                     and hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], "Replica mismatch")
            seen.add(identity)
            f.seek(0)
            with zipfile.ZipFile(f) as z:
                _require(z.testzip() is None and pt_zip(z) > 0, "Invalid full-state ZIP")
    return _manifest(rows)


def _closed(name, doc):
    """Accept only the public TRAIN readouts produced by the P7 reducers."""
    _require(isinstance(doc, dict), "Pass a verified public readout, not a flag")
    if name == "A01":
        _require(doc["status"] == "PASS_A01_FROZEN_TRAIN" and doc["manifest"] == A01_MANIFEST
                 and doc["states"] == 30 and doc["updates"] == 0 and _pin(doc["gpu_lease"])
                 and _pin(doc["source"]) and _pin(doc["server_code"])
                 and set(doc["tables"]) == {"states", "probes", "subsets", "paired"}
                 and all(_pin(p) for p in doc["tables"].values()), "Missing A01 frozen-state evidence")
    elif name == "A02_HISTORY":
        _require(doc["schema"] == "P7_A02_READOUT_V1" and doc["status"] == "PASS_A02_READOUT"
                 and doc["kind"] == "history" and doc["TRAIN_only"] is True and doc["observations"] == 94
                 and doc["gate_status"] in ("D01_WINDOW", "HOLD_D01_REVIEW") and _pin(doc["gate_digest"])
                 and set(doc["inputs"]) == {"42", "142"} and doc["formal_updates"] == doc["VAL"] == doc["TEST"] == 0
                 and set(doc["tables"]) == {"probes", "domain_summary", "same_batch",
                                           "same_batch_summary", "u2060_classes"}
                 and doc["tables"]["probes"]["rows"] == 282 and doc["tables"]["u2060_classes"]["rows"] == 144
                 and all(_pin(t["sha256"]) and t["rows"] > 0 for t in doc["tables"].values())
                 and (doc["gate_status"] != "D01_WINDOW" or doc["decision"]["window"] in ([1, 80], [41, 120]))
                 and all(r["spec"] == SPECS["a02_states"][1] and _pin(r["receipt"]) and _pin(r["probes"])
                         for r in doc["inputs"].values()), "Incomplete two-seed A02 history")
    elif name == "A03_SPATIAL":
        _require(doc["status"] == "PASS_A03_SPATIAL" and doc["qualification"] == A03_QUALIFICATION
                 and doc["roster"] == 521 and doc["formal_updates"] == doc["VAL"] == doc["TEST"] == 0
                 and set(doc["models"]) == {"COCO", "B05", "T02", "T04", "T05"}
                 and all(_pin(p) for p in doc["models"].values()) and _pin(doc["proof"])
                 and _pin(doc["measurements"]) and _pin(doc["csv"]), "Missing A03 frozen-model evidence")
    else:
        raise ValueError("Unknown diagnostic closure")


def select(inv, closed, *, pins=None, keep=()):
    """Plan only. closed maps A01, A02_HISTORY and A03_SPATIAL to available public JSON objects.

    Use the verified AUDIT.json, history SUMMARY.json and public SPATIAL.json
    respectively. Omit unconfirmed diagnostics. pins maps any pending consumer
    (including D01/D03 rechecks) to exact P7-relative paths. keep is an extra
    list of P7-relative paths. Neither option can relax an existing hold.
    """
    rows = roster()
    _require(_encode(inv) == _encode(_manifest(rows)), "Replica manifest differs from the sealed roster")
    _require(isinstance(closed, dict), "Closures must be named receipts")
    for name, doc in closed.items():
        _closed(name, doc)
    names = {row["relative"] for row in rows}
    holds = {name: [] for name in names}
    if closed.get("A02_HISTORY", {}).get("gate_status") == "HOLD_D01_REVIEW":
        for key in WINDOW_REVIEW:
            holds["a02_states/"+key].append("D01 window review")
    pins = {} if pins is None else pins
    _require(isinstance(pins, dict) and "EXTRA" not in pins, "Invalid dependent jobs")
    for task, paths in {**pins, "EXTRA": keep}.items():
        _require(isinstance(task, str) and re.fullmatch("[A-Za-z0-9_-]+", task)
                 and isinstance(paths, (list, tuple, set, frozenset)) and len(paths) == len(set(paths))
                 and set(paths) <= names, "Unknown or duplicate dependency path")
        for path in paths:
            holds[path].append(task)
    candidates, protected = [], []
    total = 0
    for row in rows:
        name = row["relative"]
        row["reasons"].extend("awaiting "+job for job in row["consumers"] if job not in closed)
        row["reasons"].extend("retained by "+job for job in sorted(holds[name]))
        row["protect"] = bool(row["reasons"])
        if row["protect"]:
            protected.append(name)
        else:
            candidates.append(name)
            total += row["bytes"]
    return dict(schema=SCHEMA, root=ROOT, members=rows, inventory_sha256=inv["inventory_sha256"],
                closed={k: _digest(_encode(v)) for k, v in closed.items()}, candidates=candidates,
                protected=protected, candidate_bytes=total, dependencies=DEPENDENCIES,
                prerequisites=PREREQUISITES, release_authorized=False)
