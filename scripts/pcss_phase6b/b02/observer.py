"""Retain the native TRAIN-only audit hook and identify even caught probe exceptions."""
import os
import sys

from tools.exp18.guards import TrainOnlyGuard


class ObservedGuard(TrainOnlyGuard):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed = []

    def _audit(self, event, args):
        try:
            return super()._audit(event, args)
        except Exception as exc:
            path = os.fsdecode(args[0]) if args and isinstance(args[0], (str, bytes, os.PathLike)) else None
            frame = sys._getframe(1)
            stack = []
            for _ in range(8):
                if frame is None:
                    break
                stack.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
                frame = frame.f_back
            record = dict(pid=os.getpid(), operation=event, path=path, reason=str(exc), stack=stack)
            self.observed.append(record)
            print("TRAIN_SCOPE_REJECTION", record, flush=True)
            raise

    def report(self):
        print("TRAIN_SCOPE_EVENTS", dict(self.events), "rejections", len(self.observed), flush=True)


def prepare_font_cache(local):
    """Only initialize the library font index in this run's fresh MPLCONFIGDIR."""
    from pathlib import Path
    from tools.exp18.common import require
    path = (local / "runtime/matplotlib").resolve()
    require(Path(os.environ["MPLCONFIGDIR"]).resolve() == path and not path.exists(), "New MPLCONFIGDIR")
    import matplotlib
    require(Path(matplotlib.get_cachedir()).resolve() == path, "Unexpected matplotlib cache")
    import matplotlib.font_manager as fonts
    cache = path / f"fontlist-v{fonts.FontManager.__version__}.json"
    require(cache.is_file() and cache.resolve(strict=True) == cache and not Path(str(cache)+".matplotlib-lock").exists(),
            "Font cache did not complete")
    print("TRAIN_LOCAL_FONT_CACHE", cache.name, cache.stat().st_size, flush=True)
