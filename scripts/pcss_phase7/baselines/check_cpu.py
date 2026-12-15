"""Local CPU checks for native transforms and schedule. No image files, forward or update."""
from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path


def verify_train_order():
    import sys
    from .u32_data import train_order
    idx=SimpleNamespace(train={str(i):{} for i in range(668)},source_for_image=str)
    ctx=SimpleNamespace(index=idx,dataset=SimpleNamespace(im_files=list(range(668))))
    assert train_order(ctx)==list(idx.train)
    import tempfile
    from unittest.mock import patch
    from . import u32_data
    class Probe:
        cache = None
        def __len__(self):
            return 668
    stub=SimpleNamespace(install_native_replay=lambda *_:None)
    with tempfile.TemporaryDirectory() as root:
        folder=Path(root)
        ds=Probe()
        ds.im_files=ctx.dataset.im_files
        ds.npy_files=[folder/f"{i}.npy" for i in ds.im_files]
        fake=SimpleNamespace(index=idx,dataset=ds)
        with patch.dict(sys.modules,{"tools.exp17.engineering.augmentation":stub}),patch.object(
                u32_data.data,"load_runtime_config",return_value={}),patch.object(
                u32_data.data,"build_dataset",return_value=fake):
            assert u32_data.build(folder) is fake and (folder/"POOL.json").exists()
    for replacement in (0,700):
        ctx.dataset.im_files[-1]=replacement
        try:
            train_order(ctx)
        except ValueError:
            continue
        raise AssertionError("Invalid TRAIN identity accepted")


def check_u32():
    verify_train_order()
    import torch
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.engine.trainer import BaseTrainer
    from . import u32

    class Synthetic(YOLODataset):
        def __init__(self):
            self.imgsz, self.cache, self.buffer = 64, None, []
            self.use_segments, self.use_keypoints, self.use_obb = True, False, False
            self.rect, self.augment = False, True
            self.data = {"names": dict(enumerate("abcdefg"))}
            self.im_files = [f"{i:04d}.png" for i in range(668)]
            self.labels = [dict(im_file=p, cls=np.array([[0]], np.float32),
                                bboxes=np.array([[.5, .5, .4, .4]], np.float32),
                                segments=[np.array([[.3, .3], [.7, .3], [.7, .7], [.3, .7]], np.float32)],
                                bbox_format="xywh", normalized=True) for p in self.im_files]

        def load_image(self, index):
            self.buffer.append(index)
            if len(self.buffer) >= 256:
                self.buffer.pop(0)
            return np.full((64, 64, 3), index % 256, np.uint8), (64, 64), (64, 64)

    assert not torch.cuda.is_initialized()
    cls = u32.trainer_type(None)
    assert cls._do_train is BaseTrainer._do_train
    trainer = cls.__new__(cls)
    trainer.data = {"nc": 7}
    trainer.args = get_cfg(overrides={**u32.OPTIONS, "task": "segment"})
    trainer.epochs, trainer.accumulate = 200, 1
    toy = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
    trainer.optimizer = trainer.build_optimizer(toy, name="auto", iterations=4200, decay=.0005)
    trainer._setup_scheduler()
    u32.check_optimizer(trainer)
    assert all(getattr(trainer.args, k) == v for k, v in u32.OPTIONS.items())
    for ni in range(4200):
        expected = np.interp(ni, [0, 63], [0, trainer.lf(ni//21)*u32.LR0])
        assert abs(u32.lr(ni+1)-expected) < 1e-16
    ctx = SimpleNamespace(dataset=Synthetic())

    def samples(epoch0):
        trainer.epoch = epoch0
        loader = u32.supply.Loader(trainer, ctx)
        if epoch0 == 190:
            loader.reset()
        return [dict(**row["_u32"], epoch=epoch0+1) for row in loader]

    rows = samples(0)
    assert rows == samples(0)
    assert u32.supply.audit(rows + [row for i in range(1, 5) for row in samples(i)], 5)["mosaic_donors"] == 10020
    assert rows[0]["mosaic_donors"] == 96 and rows[-1]["mosaic_donors"] == 84
    assert all(r["mosaic_donors"] == 0 for r in samples(190) + samples(199))
    try:
        u32.supply.verify_order([0], [0, 3, 4, 668], 1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid donor index accepted")
    assert not torch.cuda.is_initialized()
    print("PASS U32 CPU optimizer configuration, schedule and synthetic TRAIN stream")


def check_hp80(path):
    import torch
    from torch import nn
    from ultralytics.nn.tasks import load_checkpoint
    from . import hp80
    from tools.pcss_phase5.model import COCO_SHA256
    from tools.exp18.common import sha256

    for kind, (count, params) in {"nano": (104, 90865), "hp80": (14, 3857), "small": (14, 6321)}.items():
        rows = hp80.transfer_manifest(kind)
        assert len(rows) == count and sum(v["parameters"] for v in rows.values()) == params
    a = Path(path)
    assert sha256(a) == COCO_SHA256
    torch.manual_seed(120)
    model, _ = load_checkpoint(str(a), device="cpu")
    # Shape-only fixture. Avoid the constructor's stride-discovery forward.
    h = model.model[-1]
    h.nc, h.no = 7, 11
    h.proto.semseg[2] = nn.Conv2d(64, 7, 1)
    for tower in hp80.TOWERS:
        for block, c in zip(getattr(h, tower), hp80.INPUTS):
            for mod, inputs, k, groups in ((block[0][1], c, 1, 1), (block[1][0], 64, 3, 64),
                                          (block[1][1], 64, 1, 1)):
                mod.conv = nn.Conv2d(inputs, 64, k, padding=k//2, groups=groups, bias=False)
                mod.bn = nn.BatchNorm2d(64, eps=mod.bn.eps, momentum=mod.bn.momentum)
            block[2] = nn.Conv2d(64, 7, 1)
    model.requires_grad_(True)
    cpu0 = torch.get_rng_state().clone()
    preserved = deepcopy(model)
    reset = deepcopy(model)
    res = hp80.apply(preserved, a)
    res2 = hp80.apply(reset, a, reset=True)
    assert res["output_sha256"] == res2["output_sha256"]
    assert res["middle_sha256"] != res2["middle_sha256"]
    assert res["protected_sha256"] == res2["protected_sha256"]
    rebuilt = hp80.restore_structure(deepcopy(model))
    rebuilt.load_state_dict(preserved.state_dict(), strict=True)
    assert torch.equal(cpu0, torch.get_rng_state())
    assert all(p.requires_grad for p in preserved.parameters())
    loaded = rebuilt.state_dict()
    assert all(torch.equal(v, loaded[k]) for k, v in preserved.state_dict().items())
    assert not torch.cuda.is_initialized()
    print("PASS HP80 CPU shape, protected state, RESET and strict reload")


if __name__ == "__main__":
    import argparse
    import os
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1",
                      CUDA_VISIBLE_DEVICES="-1")
    import torch
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=Path, required=True)
    args = parser.parse_args()
    check_hp80(args.coco)
    check_u32()
