"""One isolated native CPU worker. No CUDA, optimizers, trainers or historical writes."""
from contextlib import contextmanager
import json
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

from tools.exp18 import data
from tools.exp18.common import digest, require, sha256
from .ledger import PROOF, RECIPES, ROW, SEEDS, VERSION, verified

P4_ROOT = Path("/root/p4replay_seed142_20261208")
REP_ROOT = Path("/root/p6final_20261214/b02_rep02")
REP_PIN = "2a16e2807499c6ab01828548d1f6b79565ed80e1ed7052967058abe964591176"


def header(seed, recipe):
    from tools.exp18.replay import replay_source_manifest
    from tools.exp18.protocol import make_protocol
    from tools.pcss_phase4 import replay_common
    from scripts.pcss_phase6b.b04 import adapter, bridge
    from scripts.pcss_phase6b.b02 import observer
    from . import ledger

    require(seed in SEEDS and recipe in RECIPES, "Unsupported scope")
    cfg = dict(seed=seed, horizon=200, batch=32, workers=2, nbs=32, imgsz=640, mask_ratio=4, overlap_mask=True,
        augmentation={**data.AUGMENTATION, "scale":RECIPES[recipe]},
        matching={**make_protocol(200)["matching"], "seed":seed, "expected_scipy_version":"1.18.0"},
        native_sha256=data.NATIVE_IDENTITY_SHA256, catalogue_sha256=data.MANIFEST_SHA256,
        runtime_config_sha256=data.RUNTIME_CONFIG_SHA256, train_list_sha256=data.TRAIN_LIST_SHA256)
    files = {"runtime.py":sha256(__file__), "ledger.py":sha256(ledger.__file__),
             "produce.py":sha256(Path(__file__).with_name("produce.py")),
             "observer.py":sha256(observer.__file__), "adapter.py":sha256(adapter.__file__),
             "bridge.py":sha256(bridge.__file__)}
    repo = Path(replay_common.__file__).resolve().parents[2]
    for name in ("pcss_phase4/replay_common.py", "pcss_phase3/shuffled_audit.py",
                 "pcss_phase5/packets.py", "pcss_v04/train_packets.py"):
        files[name] = sha256(repo / "tools" / name)
    return dict(schema=VERSION, split="train", seed=seed, recipe=recipe, recipe_sha256=digest(cfg),
                configuration=cfg, code=files, dependencies=replay_source_manifest())


@contextmanager
def worker(out, seed, recipe, *, auxiliary):
    from tools.exp18.guards import configure_cpu_environment
    from scripts.pcss_phase6b.b02.observer import prepare_font_cache, ObservedGuard

    local, ipc = out / "scratch", out / "ipc"
    configure_cpu_environment(local, ipc=ipc)
    prepare_font_cache(local)
    guard = ObservedGuard((local, ipc, out), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    with guard:
        import cv2
        import numpy as np
        import scipy
        import torch
        import ultralytics.cfg
        from tools.pcss_phase4.replay_common import matching_geometry, forbid_n_image_reads
        from tools.exp18.replay import DecodedAssets
        require(not torch.cuda.is_initialized() and scipy.__version__ == "1.18.0" and np.__version__ == "2.3.2",
                "Solver or CPU environment")
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        identity = header(seed,recipe)
        original = ultralytics.cfg.get_cfg
        calls = []

        def override(*args, **kwargs):
            config = kwargs.get("overrides", {})
            if config.get("task") == "segment" and config.get("workers") == 2 and config.get("epochs") == 200:
                require(not calls and config["seed"] == 42 and config["scale"] == .5
                        and all(config[k] == v for k,v in data.AUGMENTATION.items()), "Historic defaults")
                calls.append(True)
                kwargs["overrides"] = {**config, "seed":seed, "scale":RECIPES[recipe]}
            return original(*args, **kwargs)

        with patch.object(ultralytics.cfg,"get_cfg",override):
            context = data.build_dataset(data.load_runtime_config(), local / "dataset", horizon=200)
        require(calls == [True] and len(context.index.by_polygon) == 521
                and not any(t["class_id"] == 5 for t in context.index.records), "Unexpected PCSS catalogue")
        if not auxiliary:
            forbid_n_image_reads(context)
        state = SimpleNamespace(context=context, seed=seed, recipe=recipe, header=identity, guard=guard,
                matching=identity["configuration"]["matching"], assets=DecodedAssets(max_bytes=32*1024**2),
                geometry=matching_geometry(context) if auxiliary else None)
        data.prepare_fork_memory()
        yield state
        context.postcheck()
        state.assets.postcheck()
        guard.report()
        require(not any(guard.events.values()) and not guard.observed, "TRAIN scope violations")


def references(state, epoch):
    """Project only the historical assertions appropriate for this seed and recipe."""
    from tools.pcss_phase3 import shuffled_audit as geo
    from tools.pcss_phase4.replay_packets import read_marker, load_epoch
    from scripts.pcss_phase6b.b04.bridge import P4

    if state.recipe == "S":
        if state.seed == 42 and epoch in (0,50,100,150,199):
            doc = json.loads(verified(REP_ROOT, "DONE.json", REP_PIN).read_bytes())
            name = f"S_E{epoch+1:03d}.json"
            rows = json.loads(verified(REP_ROOT, name, doc["files"][name]).read_bytes())
            require(len(rows) == 21, "B02 count")
            return rows
        return [None]*21
    if state.seed == 142:
        return load_epoch(*read_marker(P4_ROOT, P4), epoch)
    return geo._replay_reference(geo.REPLAY, geo.REFERENCE, epoch)


def native_batches(state, epoch):
    from tools.pcss_phase4.replay_common import native_part
    context = state.context
    state.assets.items.clear()
    state.assets.bytes = 0
    data.release_cpu_memory()
    seen = set()
    loader = data.new_epoch_loader(context.dataset, epoch, seed=state.seed, horizon=200, numpy_transport=True)
    for i, transported in enumerate(loader):
        batch = data.restore_native_batch(transported)
        proof, traces, _ = native_part(context, batch, epoch, i)
        require(i < 21 and proof["native"]["step"] == 21*epoch+i+1, "Clock")
        slots = []
        for t in traces:
            affine, = [op for op in t["steps"] if op["operation"] == "RandomPerspective"]
            require(affine["config"]["scale"] == RECIPES[state.recipe] and affine["config"]["translate"] == .1,
                    "Native recipe drift")
            sid = context.index.source_for_image(t["im_file"])
            require(sid not in seen, "TRAIN source repetition")
            seen.add(sid)
            slots.append([sid, t["trace_sha256"]])
        yield i, batch, dict(**proof, slots=slots)
        del batch, transported, traces
        data.release_cpu_memory()
    require(i == 20 and seen == context.index.train.keys(), "Incomplete TRAIN image membership")


def prepare(state, batch, epoch, i, decode):
    from tools.exp18.replay import prepare_exposure
    return prepare_exposure(batch, state.context, state.matching, epoch=epoch, batch_index=i, decode_n=decode,
                            asset_cache=state.assets, native_geometry=state.geometry, materialize_n=decode)


def projected(state, proof, prep):
    from scripts.pcss_phase6b.b04.adapter import project_batch
    projected = project_batch(prep, state.context.index, proof["native"]["step"], state.seed)
    pairs = [[r.polygon_id,r.a_row,r.a_slot,r.native_post_format_ordinal,r.mask_sha256,r.identity_sha256]
             for r in prep.collection.candidates]
    return dict(schema=ROW, seed=state.seed, recipe=state.recipe, recipe_sha256=state.header["recipe_sha256"],
                **proof, b04=projected, b04_sha256=digest(projected), candidate_rows=pairs)


def check_original(row, ref, seed, recipe, *, decoded=None):
    """A0 has historical CPU seals. S42 has five matched B02 observations."""
    if ref is None:
        return
    b04 = row["b04"]
    if recipe == "S":
        require(all(ref[k] == v for k,v in row["native"].items()) and ref["replay_trace_sha256"] == row["trace_sha256"]
                and b04["matching"] == ref["matching_sha256"] and b04["target"] == ref["target_bytes_sha256"]
                and b04["slots"] == ref["normal_image_count"], "B02-S mismatch")
        if decoded:
            require(decoded["n_replay_sha256"] == ref["normal_replay_sha256"], "B02 N mismatch")
    elif seed == 42:
        require(row["native"] == ref["native"] and row["trace_sha256"] == digest([t["trace_sha256"] for t in ref["traces"]])
                and row["compact_traces_sha256"] == digest(ref["traces"])
                and b04["matching"] == ref["matching"]["sha256"]
                and b04["candidate_digest"] == digest(ref["matching"]["candidates"]), "Seed42 A0 mismatch")
        if decoded:
            require(decoded["n_replay_sha256"] == digest(ref["N_replay"]), "Seed42 N mismatch")
    else:
        aux = ref["auxiliary"]
        require(all(row[k] == ref[k] for k in PROOF) and b04["matching"] == aux["matching_sha256"]
                and b04["target"] == aux["roi_target_sha256"]
                and b04["historical"] == [p["polygon_id"] for p in aux["true_pairs"]]
                and b04["count"] == aux["candidate_by_class"], "Seed142 A0 mismatch")
        if decoded:
            require(decoded == aux, "Seed142 N mismatch")
