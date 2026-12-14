"""CPU TRAIN geometry bridge. Reuse sealed Seed42 traces and recompute missing Seed142 candidates."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import shutil
import sys
import time

from tools.exp18.common import digest, require, write_json_exclusive
from tools.exp18.guards import TrainOnlyGuard, configure_cpu_environment

P4 = "d6dd6f8048307787485af95731578e5c6a8f5b94063c1097762318e2af51b887"
SCOPE = "B04_PCSS_TRAIN_GEOMETRY_V1"


class RecordedGuard(TrainOnlyGuard):
    """Preserve the original enforcement even when a library swallows a rejected filesystem call."""
    def _audit(self, event, args):
        try:
            return super()._audit(event, args)
        except PermissionError as error:
            stack = []
            frame = sys._getframe(1)
            while frame is not None and len(stack) < 10:
                stack.append([frame.f_code.co_filename, frame.f_code.co_name, frame.f_lineno])
                frame = frame.f_back
            print(json.dumps(dict(blocked=event, path=str(args[0]), reason=str(error),
                                  caller=stack, events=self.events)), flush=True)
            raise


def grid(index, candidates, historical, slot_trace):
    import numpy as np
    from tools.pcss_phase3 import shuffled_audit as geo
    from tools.pcss_v04 import train_packets as native

    contexts, labels, rows = {}, {}, []
    for c in candidates:
        key, slot, ordinal = c.polygon_id, c.a_slot, c.native_post_format_ordinal
        trusted = index.by_polygon[key]
        require(key not in labels and c.p3_cells > 0 and c.class_id in native.DECODER_CLASS
                and trusted["asset_type"] == "ALIGNED" and trusted["split"] == "train"
                and (c.class_id, c.group_id, c.source_id, c.repair_version, c.n_sha256, c.source_sha256,
                     c.matrix_sha256, c.source_valid_mask_sha256, c.n_valid_mask_sha256, c.manifest_record_sha256)
                == tuple(trusted[k] for k in ("class_id", "group_id", "source_id", "repair_version", "n_sha256",
                                              "a_sha256", "matrix_identity_sha256", "source_valid_mask_sha256",
                                              "n_valid_mask_sha256", "record_sha256")), "Unbound A/N candidate")
        if slot not in contexts:
            trace, trace_id = slot_trace(c)
            valid = geo.valid_replay(geo.original_common(c.source_id, key), trace)
            polygons = native._full_polygons(trace, index.train[c.source_id], (640, 640))
            retained = {r["polygon_id"] for r in trace.native_target_rows}
            contexts[slot] = trace, trace_id, valid, polygons, retained, c.source_id, c.n_sha256
        trace, trace_id, valid, polygons, retained, src, normal = contexts[slot]
        require((src, normal, trace_id) == (c.source_id, c.n_sha256, c.augmentation_sha256)
                and trace.native_target_rows[ordinal]["polygon_id"] == key, "Candidate trace differs")
        box, _ = native._expanded_roi(trace.native_boxes[ordinal], (640, 640))
        target, counts = native._roi_labels(box, valid, polygons, key, native.DECODER_CLASS[c.class_id], retained)
        labels[key] = target
        rows.append([key, slot, c.p3_cells, counts["foreground_centers"], counts["background_centers"],
                     counts["target_centers_invalid"], sha256(target.tobytes()).hexdigest()])
    old = np.asarray([labels[k] for k in historical], dtype=np.int64).reshape(-1, 16, 16)
    return rows, sha256(old.tobytes()).hexdigest()


def project(index, native, trace, matching, candidates, historical, slot_trace):
    rows, target = grid(index, candidates, historical, slot_trace)
    return dict(step=native["step"], native=native["augmented_tensors_sha256"], trace=trace, matching=matching,
                historical=historical, target=target, candidate_digest=digest([c.to_dict() for c in candidates]),
                candidates=rows)


def frozen42(index, epoch):
    from tools.pcss_phase3 import shuffled_audit as geo

    for row in geo._replay_reference(geo.REPLAY, geo.REFERENCE, epoch):
        matching = row["matching"]
        require(row["candidates"]["candidates"] == matching["candidates"], "Candidate catalogue differs")
        candidates = [geo.CandidateExposure.from_mapping(c) for c in matching["candidates"]]
        old = [c["polygon_id"] for c in matching["selected_candidates"]]

        def slot_trace(c):
            compact = row["traces"][c.a_slot]
            return geo.native_geometry(compact, c.source_id), compact["trace_sha256"]

        yield project(index, row["native"], digest([t["trace_sha256"] for t in row["traces"]]),
                      matching["sha256"], candidates, old, slot_trace)


def rebuild142(context, assets, geometry, epoch, frozen):
    from tools.exp18 import data
    from tools.exp18.replay import prepare_exposure
    from tools.pcss_phase4.replay_common import MATCHING, native_part
    from tools.pcss_phase4.replay_packets import epoch_file

    source, _ = epoch_file(*frozen, epoch)
    refs = [json.loads(v) for v in gzip.decompress(source.read_bytes()).splitlines()]
    loader = data.new_epoch_loader(context.dataset, epoch, seed=142, horizon=200, numpy_transport=True)
    for j, (transport, ref) in enumerate(zip(loader, refs, strict=True)):
        batch = data.restore_native_batch(transport)
        proof, _, _ = native_part(context, batch, epoch, j)
        require(all(proof[name] == ref[name] for name in proof), "Native replay fingerprint changed")
        prepared = prepare_exposure(batch, context, MATCHING, epoch=epoch, batch_index=j, decode_n=False,
                                    asset_cache=assets, native_geometry=geometry, materialize_n=False)
        aux = ref["auxiliary"]
        candidates = prepared.collection.candidates
        old = [c.polygon_id for c in prepared.plan.selected_candidates]
        require(prepared.plan.sha256 == aux["matching_sha256"]
                and old == [p["polygon_id"] for p in aux["true_pairs"]]
                and Counter(str(c.class_id) for c in candidates) == Counter(aux["candidate_by_class"]),
                "Seed142 candidate or matching drift")

        def slot_trace(c):
            t = batch["j2_replay"][c.a_slot]
            return t, t.sha256

        out = project(context.index, proof["native"], proof["trace_sha256"], prepared.plan.sha256,
                      candidates, old, slot_trace)
        require(out["target"] == aux["roi_target_sha256"], "Historical ROI target bytes differ")
        yield out
        del transport, prepared, batch
        data.release_cpu_memory()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 142), required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--start", type=int, default=1)
    cli.add_argument("--end", type=int, default=200)
    cli.add_argument("--stride", type=int, default=1)
    cli.add_argument("--replay142", type=Path)
    args = cli.parse_args()
    require(1 <= args.start <= args.end <= 200 and 1 <= args.stride <= 8, "TRAIN epoch bounds")
    require(args.seed == 42 or args.replay142 is not None, "Missing pinned Seed142 replay")
    out = args.out.absolute()
    require(out.resolve() == out and out.parent.is_dir() and not out.exists(), "Fresh output required")
    out.mkdir()
    configure_cpu_environment(out, ipc=out / "ipc")
    # Matplotlib retires its own font-cache lock on first import. Warm the new private cache only.
    import matplotlib
    require(Path(matplotlib.get_cachedir()).resolve(strict=True) == out / "runtime/matplotlib",
            "Matplotlib cache escaped this shard")
    import matplotlib.font_manager  # noqa: F401

    guard = RecordedGuard((out,), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    with guard:
        from tools.exp18 import data
        from tools.exp18.replay import DecodedAssets
        from tools.pcss_phase3 import shuffled_audit as geo
        from tools.pcss_phase4.replay_common import initialize_data, matching_geometry
        from tools.pcss_phase4.replay_packets import read_marker
        from tools.pcss_v04 import train_packets as native

        geo.cv2.setNumThreads(1)
        geo.torch.set_num_threads(1)
        if args.seed == 142:
            frozen = read_marker(args.replay142, P4)
            context, _ = initialize_data(out / "dataset", auxiliary=True)
            geo.INDEX = context.index
            geometry = matching_geometry(context)
            assets = DecodedAssets(max_bytes=32 * 1024**2)
            data.prepare_fork_memory()
        else:
            geo.INDEX = native._train_index()
        require(len(geo.INDEX.train) == 668 and len(geo.INDEX.by_polygon) == 521, "TRAIN scope")
        summary = []
        with (out / "geometry.jsonl.gz").open("xb") as raw, gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as fp:
            for e in range(args.start, args.end + 1, args.stride):
                require(shutil.disk_usage(out).free > 2 * 1024**3, "Insufficient disk")
                start = time.monotonic()
                rows = list(frozen42(geo.INDEX, e - 1) if args.seed == 42
                            else rebuild142(context, assets, geometry, e - 1, frozen))
                require([r["step"] for r in rows] == list(range(21 * e - 20, 21 * e + 1)), "Missing batch")
                for row in rows:
                    fp.write((json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode())
                fp.flush()
                event = dict(seed=args.seed, epoch=e, candidates=sum(len(r["candidates"]) for r in rows),
                             historical=sum(len(r["historical"]) for r in rows), seconds=round(time.monotonic()-start, 3),
                             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                             free_bytes=shutil.disk_usage(out).free, digest=digest(rows))
                print(json.dumps(event), flush=True)
                summary.append(event)
        if args.seed == 142:
            context.postcheck()
            assets.postcheck()
        print(json.dumps(dict(events=guard.events, cuda=geo.torch.cuda.is_initialized())), flush=True)
        require(not any(guard.events.values()) and not geo.torch.cuda.is_initialized(), "CPU scope violation")
        write_json_exclusive(out / "PASS.json", dict(schema=SCOPE, status="PASS", seed=args.seed, epochs=summary,
                             archive_sha256=data.sha256(out / "geometry.jsonl.gz"),
                             guard=guard.events, native_identity=data.NATIVE_IDENTITY_SHA256,
                             paired_identity=data.MANIFEST_SHA256, model_updates=0))


if __name__ == "__main__":
    main()
