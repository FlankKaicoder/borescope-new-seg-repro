"""Release unreachable P2 validation clones after a complete, isolated four-pass boundary."""
import gc
import json

from tools.exp18.common import require


def evaluate(run, adapter, *, epoch, checkpoint_path, role_state_sha256):
    import torch
    from tools.exp17.formal.rng import capture_rng, rng_equal
    from tools.exp18.data import release_cpu_memory

    require(type(epoch) is int and epoch in range(5,201,5), "Unexpected validation boundary")
    enabled = gc.isenabled()
    try:
        result = run(adapter,epoch=epoch,checkpoint_path=checkpoint_path,role_state_sha256=role_state_sha256)
        after_val = gc.isenabled()
        # Sample before re-enabling automatic GC, which can collect as soon as we allocate.
        allocated = torch.cuda.memory_allocated
        before = allocated() if torch.cuda.is_initialized() else None
        state = capture_rng()
        info = release_cpu_memory()
        after = allocated() if torch.cuda.is_initialized() else None
    finally:
        # A cache miss may leave collection disabled on this Ultralytics version.
        (gc.enable if enabled else gc.disable)()
    require(enabled == gc.isenabled() and rng_equal(state,capture_rng()), "Cleanup altered RNG or GC policy")
    print("VAL_RECLAIM",json.dumps(dict(epoch=epoch,gc_entry=enabled,gc_after_val=after_val,
          gc_exit=gc.isenabled(),cuda_before=before,cuda_after=after,**info),sort_keys=True),flush=True)
    return result
