"""Materialize only predeclared MASTER training states from immutable P5/P6 archives.

No ML imports, no unpickling. Runtime uses the same independent member pins.
"""
import argparse
import json
import hashlib
import gzip
from pathlib import Path
import tarfile

from tools.exp18.common import require, sha256, write_json_exclusive

BASE = Path("/root/p7_20261215")
P6 = Path("/root/p6final_20261214")
SEEDS = {42: ("T02", 175), 142: ("T06", 180)}
ARMS = {"H0": "j0", "H1": "j1", "H2": "pcss", "T02": "j0", "T04": "j1",
        "T05": "pcss", "T06": "j0", "T07": "j1", "T08": "pcss"}
# From independently verified VERIFIED -> REMOTE_INVENTORY -> exact members.
CHECKPOINTS = {
    "H0/E005.pt": "8368238e005c8943c888472efb3929ec9ac13dc800b5495076707b7ce8c046c0",
    "H0/E050.pt": "43b86b97fdf71d4f6ef135c15d2ff98cc0f780bd66bc7bd62c285745cfd877f2",
    "H1/E005.pt": "fe8b7d77f11f0c379d7a3f55d2642b352dbbacadb628a5f43f6e66781cb698d9",
    "H1/E050.pt": "c6d40b3824ca7f54df9a22047829fbeb48f158b213bb848fb37a8b3f0e7d7ec0",
    "H1/E100.pt": "77e252cdcda88e65d7124f5ee1fb98bef179bb8d6079d4fc55d6555c0d4a654e",
    "H1/E175.pt": "61ae95258bfa49d2dc9c4be0c0780850941c250ba5896ffedd9ffb665fb9cdb8",
    "H2/E005.pt": "69edf057a1dad12c53383244ea983b9a2f3cc31f72337d86928973de6a61672a",
    "H2/E050.pt": "9d534995a45a541c2755b6abf260a6a213792fede9f1849e3468fd95e8bfab96",
    "H2/E100.pt": "07f418a15f1189061e25840449a219a991f7b825b7645fde76416dca39a64376",
    "H2/E175.pt": "d14948a5a8cd2cdfc108acf06d8089bac388aee8f498cf7515a9eed0e42adbe8",
    "T02/E005.pt": "05d8d1cc72914318ee6452b5bfad017655d930c6e5363c0ea87c27e91d42a1bc",
    "T02/E050.pt": "940ad6aee28457367fdf097440547d24ce4dcf4f8dadaaa35cb7f836a25bd416",
    "T02/E175.pt": "e0515af261312a974e078a4a04f5324890098313a5c02a53feae470a25927fbb",
    "T04/E005.pt": "c98a6285d3bdf5ab391e6717e94bb85b0799ebdc0d94dd80a8caf90d975fb424",
    "T04/E040.pt": "a76212e06db1c511d100a7fbec686b4ced50c631a11c1c6f9132f7e7f1a68fd2",
    "T04/E050.pt": "60dd2c7bd40d5cee400bf724c58a3cc32d888d7db4a04a04761e1fd9f720b312",
    "T04/E100.pt": "01d566eb93991194f6377bdeecb89a58887849c3356fb1ad4c97ebc2d0ca9da2",
    "T04/E175.pt": "9d75b488ad0dbfa13be6cce825ddf8662c9b9c2a34b484d85ea6d31597b7f551",
    "T05/E005.pt": "47e0453e3cce8cb9e05c530b6c90c59d39fed94c19d752dce5d6488bbf590918",
    "T05/E050.pt": "a779089b4788c41c2b3e54c909b11cc0fec44ff70d6617892714a3a9977165be",
    "T05/E100.pt": "52a3d12d1e7ea954788da276fbceb312c90ae7028e3655c532935bcbb5187e5b",
    "T05/E175.pt": "db2f7863b7c8809176bce9e9b3853ed694c28c68021345cc8cbc474dfcda8017",
    "T06/E180.pt": "4f35083ac5e4e8e9029959fb18dae8936f03c79934e00a25008b1291e596c6fb",
    "T07/E050.pt": "35a2a2c4e95cbbb6045743bf5f34ad9e35278e38ab81bd9287a33442e7628ba3",
    "T07/E175.pt": "83dd14cb5fa8fd11501ba127b6b62d20705db19dc2062e689fe86a06f6eab6a2",
    "T08/E050.pt": "589d49ccdd0ca2e228d16a1d8c82db42e82c6d594b80e5a853f9275c5eb866c8",
    "T08/E175.pt": "0c869140b9d0c2e1fc3a7113c05da200ea8320ac3c1d561bfdc5d9ecf2445767",
}
# SHA256 of the tuple [native batch, trace, sparse N, ROI target] from the sealed T05/T08 journals.
PACKETS = {
    21: "6b8c65bdbece5a21254c45f3d2eab2512c52b736567501263945980d87440043",
    26: "f506bb73ed02629594de514962a1a78d532457482208221aaa32f58d2d9caa72",
    67: "a577582d550610083c182d6509315a749adc76ac25207b3f943ddc3e0a91f12a",
    355: "9b1d89835ec1f0cb46433a569f3bd607d676742f3f4f1f7fd13ab70beb99900c",
    378: "9bd308633fec2f1b00c42ab6ca41f8e3fe436e099a324544fe08654be0e4ece3",
    901: "d22afda1fd05a6d0a1fb52998b36fac3934369cfc3381702b2be76dd2c2af9c1",
    932: "b664b997ae71bf650e9fd122853f4d219bd8ffad7bd96f5558df8251b15c84c0",
    1157: "8c6451f63457c41ff733b5072370ebf1c0b406b93a9378feb8f5fbdd814068b5",
    2060: "56e7f0639a74651d98333e081a5f33c69602927437c9c245a62db2bf22b3c8cf",
    2129: "da0b52f13dd0ff1ad94feff85e269ed925cf33eb3efe5bbe8b62920a036cd762",
}
REPLAY = {
    42: ("65f44b4939fd73293764f6887c32923ebfa2c6753d5b9215ecd350e05d47d4fc",
         "2e0230544cc6e958606a73f315af5fa39acf5be0ef7e72717ced207585c3d433"),
    142: ("f2bf99c503f213045d4acc0e1109d5357bba40e72ea35d7d1c2b1f8ac4ccc6a2",
          "532bacb5e78b1bfd2f68707d484775eda88c200cbd46cae22b3ecdaaa4475c56"),
}
PREFIX = {"path": str(P6/"b05_distill_formal_01/prefix_final.pt"),
          "sha256": "e485da55701013052c6a8c248e216355d73a5e4c7e1178510deb944eeb4baad6"}


def key_for(seed):
    task, epoch = SEEDS[seed]
    return f"{task}/E{epoch:03d}.pt"


def state_keys(mode, seed=None):
    require(mode in ("calibration", "history", "full"), "A02 scope")
    cal = {key_for(s) for s in SEEDS}
    return [k for k in CHECKPOINTS if (mode == "full" or (k in cal) == (mode == "calibration"))
            and (seed is None or seed == (142 if k.startswith(("T06/", "T07/", "T08/")) else 42))]


def extract(archive, out, mode):
    out = Path(out).absolute()
    require(out.resolve() == out and not out.exists(), "Use a new isolated state directory")
    out.mkdir()
    for task, arm in ARMS.items():
        keys = [k for k in state_keys(mode) if k.split("/")[0] == task]
        if not keys:
            continue
        (out/task).mkdir()
        if all(k in (key_for(42), key_for(142)) for k in keys):
            for key in keys:
                source = archive/"selected_01"/f"{task}_seed{42 if task == 'T02' else 142}_MASTER_BEST_{key.split('/')[1]}"
                require(sha256(source) == CHECKPOINTS[key], "Selected state changed")
                with (out/key).open("xb") as fp:
                    fp.write(source.read_bytes())
                require(sha256(out/key) == CHECKPOINTS[key], key)
            continue
        legacy = task.startswith("H")
        if legacy:
            src = archive.parent/"pcss-phase5-yolo26-seed42-20261210/run-03"/("formal-"+arm)/"evidence.tar.gz"
            prefix = arm
        else:
            tag = ("c" if task == "T02" else "d") + task[1:]
            src = archive/"_packages"/(tag+"-formal-01")/"ARM.tar.gz"
            prefix = f"root/p6final_20261214/{task}/formal/{arm}"
        allowed = {prefix+"/checkpoints/"+k.split("/")[1]:k for k in keys}
        if not legacy:
            # ARM.tar.gz comprises independently compressed member frames.
            frames = [json.loads(line) for line in (src.parent/"FRAMES.jsonl").read_bytes().splitlines()]
            inv = json.loads((src.parent/"REMOTE_INVENTORY.json").read_bytes())["members"]
            with src.open("rb") as fp:
                for index, (row, part) in enumerate(zip(inv, frames, strict=True)):
                    require(part["position"] == index and 0 < part["size"] < 512*1024**2, "Frame position")
                    if row["member"] not in allowed:
                        fp.seek(part["size"], 1)
                        continue
                    block = fp.read(part["size"])
                    require(hashlib.sha256(block).hexdigest() == part["sha256"], "Compressed frame changed")
                    content = gzip.decompress(block)
                    meta = tarfile.TarInfo.frombuf(content[:512], "utf-8", "strict")
                    require(meta.name == row["member"] and meta.isfile() and meta.size == row["bytes"]
                            and 40_000_000 < meta.size < 60_000_000, "Unexpected frame")
                    key = allowed.pop(meta.name)
                    with (out/key).open("xb") as wf:
                        wf.write(content[512:512+meta.size])
                    require(sha256(out/key) == CHECKPOINTS[key], key)
                    del content, block
            require(not allowed, f"Missing frames {sorted(allowed)}")
            print(task, len(keys), "verified frames", flush=True)
            continue
        with tarfile.open(src, "r:gz") as tar:
            for member in tar:
                if member.name not in allowed:
                    continue
                key = allowed.pop(member.name)
                require(member.isfile() and 40_000_000 < member.size < 60_000_000, "Checkpoint member")
                with tar.extractfile(member) as rf, (out/key).open("xb") as wf:
                    wf.write(rf.read())
                require((out/key).stat().st_size == member.size and sha256(out/key) == CHECKPOINTS[key], key)
                if not allowed:
                    break
        require(not allowed, f"Missing checkpoints {sorted(allowed)}")
        print(task, len(keys), "members verified", flush=True)
    return write_json_exclusive(out/"spec.json", {"scope": mode, "states": {k:CHECKPOINTS[k] for k in state_keys(mode)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="Phase 6B-6E Windows archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("calibration", "history", "full"), default="full")
    opt = parser.parse_args()
    print(json.dumps(extract(opt.archive, opt.out, opt.mode)))
