"""Native callback bindings for storage V2, with formal authority checked first."""
import json

from .common import digest, require
from .protocol import require_operation
from .storage_v2 import (StorageExecutor, relative_receipt, verify_receipt)

CORE = ("model", "optimizer", "scheduler", "scaler", "ema", "start_epoch", "before_batch",
        "forward_batch", "after_batch", "capture", "restore")


class NativeV2Bridge:
    """Bind a real native adapter to a sealed packet provider and isolated VAL.

    Packet publication, the holdout evaluator and formal resource limits need
    independent approval. This bridge cannot turn the CPU/draft profile into it.
    """

    def __init__(self, native, *, protocol, packet_provider, validation, last_export, resources, evaluator_sha256,
                 weight_max_bytes=None, retirement=None):
        require_operation("train", protocol)
        require(native.protocol == protocol and callable(packet_provider) and callable(validation)
                and callable(last_export) and callable(resources), "Native V2 stage bindings differ")
        self.native, self.protocol = native, protocol
        self.packet_provider, self.validation = packet_provider, validation
        self.last_export, self.resources_v2 = last_export, resources
        self.evaluator_sha256 = evaluator_sha256
        self.weight_max_bytes, self.retirement = weight_max_bytes, retirement

    def __getattr__(self, name):
        if name in CORE:
            return getattr(self.native, name)
        raise AttributeError(name)

    def verify_storage_v2(self, root, journal):
        from .storage_assets import BestWeights
        self.artifacts = root / "artifacts"
        self.best = BestWeights(self.artifacts, max_bytes=self.weight_max_bytes, retirement=self.retirement)
        self.best.active()

    def build_cache(self, epoch):
        cursor = self.packet_provider(epoch)
        require(cursor.next_index == 0, "V2 restart is from a committed epoch boundary")
        return cursor

    def packet_evidence_v2(self, packet):
        prepared = packet["prepared"]
        native = packet["native"]
        return {"images_sha256": native["ordered_sources_sha256"],
                "A_sha256": native["augmented_tensors_sha256"],
                "augmentation_sha256": digest([t.compact_record() for t in prepared.batch["j2_replay"]]),
                "N_sha256": digest(list(prepared.replay_records)), "matching_sha256": prepared.plan.sha256}

    def evaluate_v2(self, epoch, role, mode, bindings):
        require_operation("evaluate", self.protocol)
        from .validation import run_isolated_native
        def callback(clone, *, epoch, role):
            return self.validation(clone, epoch=epoch, role=role, mode=mode)
        return run_isolated_native(callback, self.native, epoch=epoch, role=role)

    def observe_best_v2(self, epoch, checkpoint, artifact_refs):
        from .checkpoint import _tree
        from .model import native_state_dict
        selected = {}
        horizon = self.protocol["train"]["epochs"]
        for role, model in (("MASTER", self.model), ("EMA", self.ema.ema)):
            evaluation = artifact_refs[f"{role}_STANDARD"]
            value = json.loads(verify_receipt(self.artifacts, evaluation).read_text(encoding="utf-8"))
            result = value["evaluation"]
            best = self.best.observe(epoch=epoch, role=role, metrics={k: result[k] for k in ("mask_map", "box_map")},
                state=_tree(native_state_dict(model), native=True), checkpoint=checkpoint,
                permanent=epoch in (horizon//2, horizon), evaluation=evaluation,
                metadata={"evaluation_state_sha256": value["binding"]["evaluation_state_sha256"],
                          "model_config": getattr(model, "yaml", None), "class_names": getattr(model, "names", None)})
            selected[role] = relative_receipt(self.artifacts, self.artifacts / best["record"])
        return selected

    def export_last_v2(self, root, repository, spec):
        require_operation("export", self.protocol)
        record = repository.load(spec)
        return self.last_export(root, spec, record)


def run_native_v2(bridge_factory, protocol, bindings, root, journal, repository, *, resume=False):
    require_operation("train", protocol)
    adapter = bridge_factory()
    try:
        return StorageExecutor(adapter, protocol, bindings, root, journal, repository,
                               native=True).run(resume=resume)
    finally:
        adapter.native.close()
