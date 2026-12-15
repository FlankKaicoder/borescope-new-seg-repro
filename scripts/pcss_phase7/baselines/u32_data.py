"""Frozen TRAIN scanner and deterministic native Ultralytics Mosaic epoch streams."""
from copy import copy
from pathlib import Path
import random
from unittest.mock import patch

from tools.exp18 import data
from tools.exp18.common import digest, require, write_json_exclusive

AUG = {**data.AUGMENTATION, "mosaic": 1., "close_mosaic": 10}


def train_order(ctx):
    order = [ctx.index.source_for_image(p) for p in ctx.dataset.im_files]
    require(len(order) == len(set(order)) == 668 and set(order) == set(ctx.index.train), "Incomplete TRAIN index")
    return order


def build(out):
    """Run before CUDA initialization. Only the pinned TRAIN list enters YOLODataset."""
    from tools.exp17.engineering import augmentation

    config = data.load_runtime_config()
    # The A0 replay recorder assumes one image per sample. Keep the same TRAIN
    # and polygon scanner and trace all actual Mosaic inputs in Loader instead.
    with patch.object(augmentation, "install_native_replay", lambda *_: None):
        ctx = data.build_dataset(config, out)
    ds = ctx.dataset
    require(len(ds) == len(ds.npy_files) == 668 and
            not any(p.exists() or p.is_symlink() for p in ds.npy_files), "Unexpected TRAIN .npy substitutes")
    ds.max_buffer_length = min(len(ds), 32 * 8, 1000)
    require(ds.max_buffer_length == 256 and not ds.cache, "U32 image buffer")
    order = train_order(ctx)
    write_json_exclusive(out / "POOL.json", dict(train_list_sha256=data.TRAIN_LIST_SHA256,
                         native_identity_sha256=data.NATIVE_IDENTITY_SHA256,
                         order_sha256=digest(order), workers=0, epoch_seed="exp14-a11-full:v1",
                         images=668, labels=1266, mosaic_buffer=256, augment=AUG))
    return ctx


def verify_order(primary, sources, count, epoch0):
    width = 4 if epoch0 < 190 else 1
    require(len(sources) == width * count and sources[::width] == primary and
            all(type(i) is int and 0 <= i < 668 for i in sources), "Untracked Mosaic input or main identity")
    return len(sources) - count


class Loader:
    """One sequential host loader. No uncheckpointed worker or cross-epoch image buffer."""
    num_workers = 0
    batch_size = 32
    drop_last = False
    sampler = range(668)

    def __init__(self, trainer, ctx):
        self.trainer = trainer
        self.dataset = ctx.dataset
        self.paths = {str(Path(p)): i for i, p in enumerate(self.dataset.im_files)}
        self.reset_at = None

    def __len__(self):
        return 21

    def reset(self):
        require(self.trainer.epoch == 190 and self.reset_at is None, "Unexpected Mosaic reset")
        self.reset_at = 190

    def __iter__(self):
        import numpy as np
        import torch
        from torch.utils.data import DataLoader
        ds, epoch0 = self.dataset, self.trainer.epoch
        if epoch0 == 190:
            require(self.reset_at == 190, "Official close_mosaic hook missing")
        hyp = copy(self.trainer.args)
        if epoch0 >= 190:
            hyp.mosaic = 0.
        seed = data.epoch_seed(42, epoch0)
        # A separate generator controls the permutation. Seed Python, NumPy,
        # Albumentations and Torch CPU at the epoch boundary, leaving CUDA alone.
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.default_generator.manual_seed(seed)
        ds.buffer.clear()
        ds.ims, ds.im_hw0, ds.im_hw = ([None] * len(ds) for _ in range(3))
        ds.transforms = ds.build_transforms(hyp)
        original, sources, seen = ds.get_image_and_label, [], []

        def fetch(i):
            sources.append(int(i))
            return original(i)

        loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0, drop_last=False,
                            collate_fn=ds.collate_fn, generator=torch.Generator().manual_seed(seed))
        with patch.object(ds, "get_image_and_label", fetch):
            for i, batch in enumerate(loader):
                primary = [self.paths[str(Path(p))] for p in batch["im_file"]]
                count = 28 if i == 20 else 32
                donors = verify_order(primary, sources, count, epoch0)
                seen.extend(primary)
                batch["_u32"] = dict(batch_index=i, native_batch_sha256=data.native_batch_digest(batch),
                                     trace_sha256=digest([data.TRAIN_LIST_SHA256, seed, i, sources]),
                                     primary=primary, sources=sources.copy(), mosaic_donors=donors)
                sources.clear()
                yield batch
        require(sorted(seen) == list(self.sampler), "TRAIN coverage is incomplete")


def audit(rows, horizon):
    """Reconcile ordered raw inputs independently of transformed tensor fingerprints."""
    require(len(rows) == 21 * horizon and horizon in (5, 200), "Incomplete U32 stream")
    donors = 0
    for epoch0 in range(horizon):
        seen = []
        seed = data.epoch_seed(42, epoch0)
        for i, row in enumerate(rows[21*epoch0:21*(epoch0+1)]):
            primary, sources = row["primary"], row["sources"]
            used = verify_order(primary, sources, 28 if i == 20 else 32, epoch0)
            require(row["batch_index"] == i and row["epoch"] == epoch0+1 and row["mosaic_donors"] == used
                    and row["trace_sha256"] == digest([data.TRAIN_LIST_SHA256, seed, i, sources])
                    and len(row["native_batch_sha256"]) == 64, "Invalid U32 journal entry")
            donors += used
            seen.extend(primary)
        require(sorted(seen) == list(range(668)), "TRAIN primary coverage")
    return dict(primary_images=horizon*668, mosaic_donors=donors,
                observed_native_sha256=digest([(r["native_batch_sha256"], r["trace_sha256"]) for r in rows]))
