"""Use the original fixed-shape ONNX procedure on an authorized dense checkpoint only."""
import argparse
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import require, sha256
from tools.pcss_phase5 import export as original, runtime
from tools.pcss_v04.pilot_run import json_read
from .adapter import ARCH, OBJECTIVE, installed, select


def export(owned, role, endpoint, output):
    owned, output = Path(owned).absolute(), Path(output).absolute()
    require(owned.resolve(strict=True) == owned and owned.name in ("j0","j1","pcss")
            and owned.parent.name == "formal" and not output.exists() and not output.is_relative_to(owned)
            and not any("test" in p.casefold() for p in (*owned.parts, *output.parts))
            and output.parent.resolve(strict=True) == output.parent and role in ("MASTER","EMA")
            and endpoint in ("BEST","LAST"), "Expected a closed formal dense role and fresh export directory")
    done, start = json_read(owned/"DONE.json"), json_read(owned/"START.json")
    bindings = start["bindings"]
    require(done["status"] == "TRAIN_COMPLETE" and done["stage"] == "formal" and done["effective_updates"] == 4200
            and done["TEST"] == 0 and done["start_sha256"] == sha256(owned/"START.json")
            and bindings["objective"] == OBJECTIVE and bindings["architecture"] == ARCH
            and bindings["approval_sha256"] == done["policy_sha256"], "Unsealed export input")
    ref = (done["endpoint"] if endpoint == "LAST" else done["endpoint"]["best"][role])["checkpoint"]
    with installed(), patch.object(original, "select_prediction_view", select):
        runtime.read_checkpoint(owned,bindings,ref)
        return original.export_role(owned, ref, role, output, view=original.DENSE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--arm-root", type=Path, required=True)
    cli.add_argument("--role", choices=["MASTER","EMA"], required=True)
    cli.add_argument("--endpoint", choices=["BEST","LAST"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    receipt = export(args.arm_root,args.role,args.endpoint,args.out)
    print(receipt["status"], receipt["onnx"]["sha256"])
    raise SystemExit(0 if receipt["status"] == "PASS" else 2)
