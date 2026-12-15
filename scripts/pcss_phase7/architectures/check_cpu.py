"""CPU-only topology and recovery fixtures. No stride-discovery forward and no optimization."""
from copy import deepcopy
from pathlib import Path


def fixture(task, path):
    import torch
    from torch import nn
    from ultralytics.nn.tasks import load_checkpoint
    from tools.exp18.common import sha256
    from tools.pcss_phase5.model import COCO_SHA256, CLASSES
    from ..baselines.hp80 import TOWERS, INPUTS, transfer_manifest
    from . import SMALL

    assert sha256(path) == (SMALL if task == "B04" else COCO_SHA256)
    model, _ = load_checkpoint(str(path), device="cpu")
    head = model.model[-1]
    source = model.state_dict()
    head.nc, head.no = 7, 11
    c0 = 128 if task == "B04" else 64
    head.proto.semseg[2] = nn.Conv2d(c0, 7, 1)
    for name in TOWERS:
        for block, c in zip(getattr(head, name), INPUTS):
            if task == "B05":
                for mod, inputs, k, groups in ((block[0][1], c, 1, 1), (block[1][0], 64, 3, 64),
                                              (block[1][1], 64, 1, 1)):
                    mod.conv = nn.Conv2d(inputs, c0, k, padding=k//2, groups=groups, bias=False)
                    mod.bn = nn.BatchNorm2d(c0, eps=mod.bn.eps, momentum=mod.bn.momentum)
            block[2] = nn.Conv2d(c0, 7, 1)
    model.names = dict(enumerate(CLASSES))
    target = model.state_dict()
    misses = {k for k in source if source[k].shape != target[k].shape}
    assert misses == set(transfer_manifest("small" if task == "B04" else "nano"))
    assert all(torch.equal(v, source[k]) for k, v in target.items() if k not in misses and
               not k.endswith("num_batches_tracked"))
    model.requires_grad_(True)
    return model


def run(task, path, prefix_path):
    import torch
    from tools.exp18.checkpoint import state_hash
    from tools.pcss_phase5.eval import DENSE, END_TO_END
    from scripts.pcss_phase6b.distill.prefix import install_prefix
    from scripts.pcss_phase7.stages.inputs import PREFIX
    from . import graph
    from .offload import Capture

    model = fixture(task, path)
    fresh = deepcopy(model)
    if task == "B05":
        install_prefix(model, prefix_path, PREFIX["sha256"], "nano")
        prior = state_hash(model.state_dict())
        graph.variants.extend(model)
        assert state_hash(graph.t02_state(model)) == prior
    graph.topology(model, task)
    original = state_hash(model.state_dict())
    rng = torch.get_rng_state().clone()
    restored = graph.restore_into(fresh, task, model.state_dict(), original)
    assert state_hash(restored.state_dict()) == original
    assert torch.equal(torch.get_rng_state(), rng)
    graph.semantic(restored)
    with graph.precision_wrapper(restored) as precision:
        precision.begin_step(1)
    if task == "B05":
        for view in (DENSE, END_TO_END):
            graph.select_p2_view(restored.eval(), view)
    try:
        Capture(restored, 1).receipt()
    except ValueError:
        pass
    else:
        raise AssertionError("An empty CPU offload receipt was accepted")
    print("PASS", task, len(model.state_dict()), sum(p.numel() for p in model.parameters()),
          "strict recovery, precision hooks, no forward")


if __name__ == "__main__":
    import argparse
    import os
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", CUDA_VISIBLE_DEVICES="-1")
    import torch
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    for flag in ("small", "nano", "prefix"):
        parser.add_argument("--"+flag, type=Path, required=True)
    paths = parser.parse_args()
    assert not torch.cuda.is_initialized()
    run("B04", paths.small, None)
    run("B05", paths.nano, paths.prefix)
    assert not torch.cuda.is_initialized()
