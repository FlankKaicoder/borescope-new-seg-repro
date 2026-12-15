"""Restrict new ReplayStream/ReplayPool scratch, receipts and CPU subprocesses to Phase 7."""
from pathlib import Path
import sys

from tools.exp18.common import require
from scripts.pcss_phase6b.replay_s import stream

BASE = Path("/root/p7_20261215")
MODULE = "scripts.pcss_phase7.stages.stream"


def install():
    """Call once in each P7 process before constructing a ReplayStream or ReplayPool.

    Only the pipe launcher, its output sandbox and worker entrypoint change. The P6
    ledger/recipe/plan, CPU decoder code and their byte pins stay untouched.
    """
    require(stream.BASE in (BASE, Path("/root/p6final_20261214"))
            and stream.MODULE in (MODULE, "scripts.pcss_phase6b.replay_s.stream"),
            "Unexpected replay service")
    stream.BASE = BASE
    stream.MODULE = MODULE


if __name__ == "__main__":
    require(len(sys.argv) == 4 and sys.argv[1] == "--worker", "Private CPU producer only")
    install()
    out = Path(sys.argv[2])
    require(out.is_relative_to(BASE) and out.resolve(strict=True) == out and out != BASE, "P7 CPU output")
    stream.main()
