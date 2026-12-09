"""Continue the sealed r3 controller after its missing disk-constants import."""
import argparse
import ast
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_v04 import pilot_packets, pilot_run
from tools.pcss_phase5 import run


BASE = Path("/root/p5h200_y26_seed42_20261210_r3")
PINS = {
    "source/tools/pcss_phase5/run.py": "4c3e739eea041773a4b5bee936fa52636039311e035ef386f2f6550aa2261ff2",
    "CONFIG.json": "0dd04c8bb635be1df0b204144513d669b1b881a6a6da2596a2386e1459a422ea",
    "LAUNCH_EXIT.txt": "4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865",
    "SUPERVISOR.log": "9b68829b2d42a3095569bb1552ccee706331506eb9963d81319370359018b31a",
    "SMOKE_EXIT.json": "51f305d0a30ff647bdecda41414f82123bb3b8f2250a71ec7d81bd64f130fc41",
    "resume_probe/RESUME_PROOF.json": "491be3df4132d11fba096308a07f5fee406f51d54e5bcad724e8e5582c94b785",
}


def resume_admission(base):
    require(base == BASE == base.resolve(strict=True) and run.SOURCE == base / "source",
            "Use the untouched r3 training source")
    require(all((base / leaf).resolve(strict=True) == base / leaf and sha256(base / leaf) == expected
                for leaf, expected in PINS.items()), "R3 admission interruption identity differs")
    require(not any((base / leaf).exists() or (base / leaf).is_symlink()
                    for leaf in ("SMOKE_PASS.json", "TRAINING_PROFILE.json", "recheck", "formal", "FORMAL_EXIT.json")),
            "R3 recovery must start before any formal admission or training")
    require(pilot_run.json_read(base / "SMOKE_EXIT.json") == {a: 0 for a in run.ARMS}
            and (base / "SUPERVISOR.log").read_text().endswith("NameError: name 'pilot_packets' is not defined\n"),
            "Recovery requires the exact post-Smoke missing-import failure")
    proof = pilot_run.json_read(base / "resume_probe/RESUME_PROOF.json")
    first, second = proof["reloaded_twice"]
    require(proof["status"] == "PASS" and proof["TEST"] == 0 and first == second
            and (first["step"], first["adamw_calls"], first["amp_skips"]) == (106, 1, 0),
            "Recovery requires the exact successful two-reload proof")
    marker, profile = run.read_config(base, formal=False)
    require(profile["proto_fp32"] is True and profile["semantic_precision"] and not hasattr(run, "pilot_packets"),
            "Unexpected model precision or original controller version")

    # Resume the existing supervisor at its first unexecuted statement, without changing its source or workers.
    original = Path(run.__file__)
    tree = ast.parse(original.read_bytes(), filename=str(original))
    supervisor, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "supervise")
    tail = supervisor.body[4:]
    require(ast.unparse(tail[0]) == "candidates = trials(base, marker)"
            and ast.unparse(tail[-1]) == "sequential(base, 'formal')",
            "R3 controller continuation boundary differs")
    code = compile(ast.Module(body=tail, type_ignores=[]), str(original), "exec")
    write_json_exclusive(base / "admission_recovery/CONTINUE.json", {
        "pending_step": "trials(base, marker)", "original_controls_sha256": PINS,
        "recovery_source_sha256": sha256(Path(__file__)), "source_sha256": marker["source_sha256"],
        "worker_commit": marker["code_commit"], "execution_id": marker["execution_id"],
        "completed_smoke_sha256": {a: sha256(base / "smoke" / a / "DONE.json") for a in run.ARMS},
        "resume_proof_sha256": PINS["resume_probe/RESUME_PROOF.json"], "TEST": 0,
    })
    with patch.object(run, "pilot_packets", pilot_packets, create=True):
        namespace = {**vars(run), "base": base, "marker": marker}
        exec(code, namespace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    resume_admission(parser.parse_args().base)
