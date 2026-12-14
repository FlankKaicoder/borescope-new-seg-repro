"""CPU-only true-pair adapter for independently frozen native TRAIN schedules."""
from collections import Counter
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import digest, require

PROJECT = "B04_NATIVE_CANDIDATES_V1"
STRICT = "B04_STRICT_TRUE_ONLY_V1"
MANIFEST = "B04_STRICT_TRUE_H200_V1"


def project_batch(prepared, index, step, seed):
    """Capture the geometry for all support-complete TRAIN candidates before N decode."""
    from tools.exp18 import data
    from tools.pcss_phase3 import shuffled_audit as geo
    from .bridge import project

    batch = prepared.batch
    require(len(index.train) == 668 and len(index.by_polygon) == 521 and seed in {42, 142}
            and prepared.plan.config.matching_seed == seed
            and (prepared.plan.epoch, prepared.plan.batch_index) == divmod(step-1, 21)
            and not prepared.replay_records and prepared.normal_images is None, "Unexpected native baseline")
    if geo.INDEX is not index:
        geo.initial_instances.cache_clear()
        geo.original_common.cache_clear()
        geo.INDEX = index
    native = dict(step=step, augmented_tensors_sha256=data.native_batch_digest(batch))
    trace = digest([t.sha256 for t in batch["j2_replay"]])
    candidates = prepared.collection.candidates
    historical = [c.polygon_id for c in prepared.plan.selected_candidates]

    def slot_trace(c):
        t = batch["j2_replay"][c.a_slot]
        return t, t.sha256

    result = project(index, native, trace, prepared.plan.sha256, candidates, historical, slot_trace)
    counts = Counter(c.class_id for c in candidates)
    result.update(schema=PROJECT, seed=seed, slots=len(prepared.plan.selected_a_slots),
                  count={str(c): counts[c] for c in range(7)})
    return result


def _read(path, pin):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
            "Unsafe plan file")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "Plan digest mismatch")
    return raw


def row_from_batch(projected, selected, metadata):
    """Serialize in original A pool order, using target hashes from the current native geometry."""
    rows = [r for r in projected["candidates"] if r[0] in selected]
    require(len(rows) == len(selected) == len(set(selected)) and
            len({r[1] for r in rows}) == projected["slots"]
            and len(rows) == len(projected["historical"]) and projected["seed"] == metadata["seed"]
            and projected["schema"] == PROJECT, "Selection does not match a strict batch")
    return dict(**metadata, schema=STRICT, step=projected["step"], b04_sha256=digest(projected),
                selected=[r[0] for r in rows], target_sha256=[r[-1] for r in rows])


def identity_row(projected, recipe, recipe_sha256, source_manifest_sha256, *, prepared):
    """Non-training identity probe before the full horizon is sealed."""
    from tools.exp18 import data
    require(projected["step"] <= 21, "Identity probe is E1 only")
    meta = dict(seed=projected["seed"], recipe=recipe, recipe_sha256=recipe_sha256,
                source_manifest_sha256=source_manifest_sha256, review_sha256="PROBE_ONLY",
                schedule_sha256="PROBE_ONLY", catalogue_sha256=data.MANIFEST_SHA256,
                native_sha256=data.NATIVE_IDENTITY_SHA256,
                classes=[sum(c.class_id == i for c in prepared.plan.selected_candidates) for i in range(7)])
    return row_from_batch(projected, projected["historical"], meta)


def read_plan_epoch(root: Path, manifest_sha256: str, epoch: int) -> list[dict]:
    """Return one ordered TRAIN epoch from the independently pinned strict plan, zero-based."""
    root = Path(root).absolute()
    header = json.loads(_read(root / "SEALED.json", manifest_sha256))
    require(header["schema"] == MANIFEST and header["status"] == "SEALED_OFFLINE"
            and len(header["epochs"]) == 200 and header["seed"] in (42, 142)
            and all(len(header[k]) == 64 and all(c in "0123456789abcdef" for c in header[k])
                    for k in ("recipe_sha256", "source_manifest_sha256", "review_sha256", "schedule_sha256",
                              "catalogue_sha256", "native_sha256"))
            and 0 <= epoch < 200 and header["strict_step_mismatches"] == 0, "Invalid strict plan")
    entry = header["epochs"][epoch]
    name = f"E{epoch+1:03d}.jsonl.gz"
    require(entry["epoch"] == epoch+1 and entry["file"] == name, "Unsafe or wrong epoch name")
    raw = _read(root / "epochs" / name, entry["sha256"])
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    require(len(raw) == entry["bytes"] and len(rows) == 21 and digest(rows) == entry["rows_sha256"],
            "Reordered or damaged plan")
    for i, r in enumerate(rows):
        require(r["schema"] == STRICT and r["step"] == 21*epoch+i+1 and all(
            r[k] == header[k] for k in ("seed", "recipe", "recipe_sha256", "source_manifest_sha256",
                                        "review_sha256", "schedule_sha256", "catalogue_sha256", "native_sha256")),
            "Plan row metadata mismatch")
    return rows


@dataclass(frozen=True)
class TruePlan:
    """No donor permutation or surrogate closed-assignment weights."""
    selected_candidates: tuple
    row_sha256: str
    epoch: int
    batch_index: int
    n_rows: tuple | None = None

    @property
    def selected_a_slots(self):
        return tuple(sorted({c.a_slot for c in self.selected_candidates}))

    @property
    def a_rows(self):
        return tuple(c.a_row for c in self.selected_candidates)

    def bind_n_rows(self, mapping):
        result = tuple(mapping[i] for i in self.a_rows)
        require(self.n_rows is None and len(result) == len(set(result))
                and all(isinstance(i, int) and i >= 0 for i in result), "Invalid same-source N rows")
        return replace(self, n_rows=result)

    def _payload(self):
        return dict(schema=STRICT, row_sha256=self.row_sha256, epoch=self.epoch, batch_index=self.batch_index,
                    selected_candidates=[c.to_dict() for c in self.selected_candidates],
                    selected_a_slots=list(self.selected_a_slots), a_rows=list(self.a_rows),
                    n_rows=None if self.n_rows is None else list(self.n_rows))

    @property
    def sha256(self):
        return digest(self._payload())

    def to_dict(self):
        return {**self._payload(), "sha256": self.sha256}


def rebind_batch(context, prepared, plan_row, *, seed, epoch, batch_index, assets, geometry):
    """Use the existing materializer, target builder and native transformations with a pinned selection."""
    from tools.exp18 import data, pairing
    from tools.exp18.replay import prepare_exposure
    from tools.pcss_v04.train_packets import adapt_prepared

    step = epoch*21 + batch_index + 1
    require(0 <= epoch < 200 and 0 <= batch_index < 21 and plan_row["schema"] == STRICT
            and plan_row["step"] == step and plan_row["seed"] == seed
            and plan_row["native_sha256"] == data.NATIVE_IDENTITY_SHA256
            and plan_row["catalogue_sha256"] == data.MANIFEST_SHA256, "Plan identity mismatch")
    original = project_batch(prepared, context.index, step, seed)
    require(plan_row["b04_sha256"] == digest(original), "Plan bound to a different recipe or native batch")
    requested = plan_row["selected"]
    if plan_row["schedule_sha256"] == "PROBE_ONLY":
        require(epoch == 0 and requested == original["historical"], "Probe changed the original selection")
    chosen = set(requested)
    selection = tuple(c for c in prepared.collection.candidates if c.polygon_id in chosen)
    require([c.polygon_id for c in selection] == requested and len(chosen) == len(requested)
            and Counter(c.class_id for c in selection) == Counter(c.class_id for c in prepared.plan.selected_candidates)
            and len({c.a_slot for c in selection}) == original["slots"]
            and [sum(c.class_id == i for c in selection) for i in range(7)] == plan_row["classes"]
            and plan_row["classes"][5] == 0, "Class, ROI or N-slot budget changed")
    cell = {v[0]: v for v in original["candidates"]}
    require(all(cell[k][3] > 0 and cell[k][4] > 0 and cell[k][5] == 0 for k in chosen)
            and [cell[k][-1] for k in requested] == plan_row["target_sha256"], "Unsupported row")
    batch = prepared.batch
    rng = data.cpu_rng_snapshot()
    plan = TruePlan(selection, digest(plan_row), epoch, batch_index)

    def frozen(candidates, config, *, epoch, batch_index):
        require((epoch, batch_index) == (plan.epoch, plan.batch_index) and config == prepared.plan.config
                and tuple(candidates) == tuple(prepared.collection.candidates), "Native candidate recomputation drift")
        return plan

    # One isolated CPU worker, identical to pilot_packets' scoped solver substitution.
    with patch.object(pairing, "build_matching", frozen):
        output = prepare_exposure(batch, context, prepared.plan.config, epoch=epoch, batch_index=batch_index,
                                  decode_n=True, asset_cache=assets, native_geometry=geometry, materialize_n=True)
    packet = adapt_prepared(output, index=context.index)
    actual = [data.tensor_summary(t)["bytes_sha256"] for t in packet["auxiliary"]["target"]]
    record = packet["evidence"]
    require(output.batch is batch and record["native_batch_sha256"] == original["native"]
            and record["replay_trace_sha256"] == original["trace"]
            and record["normal_image_count"] == original["slots"] == len(output.replay_records)
            and record["valid_pair_count"] == record["foreground_survival_count"] == len(chosen)
            and actual == plan_row["target_sha256"] and data.cpu_rng_equal(rng, data.cpu_rng_snapshot()),
            "Rebound native tensors, targets, or RNG changed")
    output.coverage["selection"] = STRICT
    output.coverage["strict_plan_row_sha256"] = digest(plan_row)
    return output
