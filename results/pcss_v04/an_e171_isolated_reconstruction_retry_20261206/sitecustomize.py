"""Reinstall the case guard for Python compiler subprocesses."""
import os
import sys
from pathlib import Path

if "PCSS_E171_REAL_GUARD_WORK" in os.environ:
    try:
        from isolated_cache_guard import activate
        activate(Path(os.environ["PCSS_E171_REAL_GUARD_WORK"]))
    except Exception as exc:
        print(f"E171 real retry compiler subprocess failed to install the guard: {exc}", file=sys.stderr, flush=True)
        os._exit(71)
