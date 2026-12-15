"""P7 B04/B05 J0 integration. Each task has its own worker process."""
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256
from scripts.pcss_phase7.stages.inputs import BASE, P6, PREFIX
from tools.pcss_phase5 import model as p5


SMALL = "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"
SPEC = {
    "B04": dict(variant="small", reference="P5_J0", channels=128, levels=[8, 16, 32],
                parameters=11439881, optimizer_tensors=442, grid=8400, transfer_misses=14),
    "B05": dict(variant="p2", reference="T02", channels=64, levels=[4, 8, 16, 32],
                parameters=3198591, optimizer_tensors=508, grid=34000, transfer_misses=104),
}
OFFLOAD = dict(scope="native_A_predict_only", pin_memory=True, batch=32, tail=28, steps_per_epoch=21,
               implementation="torch.autograd.graph.save_on_cpu", tal="cuda")
_INSTALLED = {}


def configure(cfg):
    require(cfg["p7_task"] in SPEC and cfg["recipe"] == "A0" and cfg["schedule_epochs"] == 200 and
            cfg["seed"] == cfg["decoder_seed"] == 42 and cfg["proto_fp32"] is True and
            cfg["semantic_precision"] == p5.SEMANTIC_FP32_POLICY and cfg["amp_initial_scale"] == 1. and
            cfg["clip_global_norm"] == 10 and cfg["test_authorized"] is False,
            "Approved J0 Seed42 A0 configuration required")
    task = cfg["p7_task"]
    if task == "B04":
        require(cfg["prefix"] is None, "B04 excludes the Nano prefix")
        options = tuple(root/"model_inputs01"/"yolo26s-seg.pt" for root in (P6, BASE))
        path = next((p for p in options if p.is_file() and p.resolve() == p and sha256(p) == SMALL), None)
        require(path is not None, "No pinned Small COCO checkpoint")
        cfg.update(coco_path=str(path), coco_sha256=SMALL)
    else:
        require(cfg["prefix"] == PREFIX and cfg["coco_sha256"] == p5.COCO_SHA256, "B05 requires the T02 prefix")
    cfg.update(architecture_spec=SPEC[task].copy(), activation_offload=OFFLOAD.copy())


def initialize(arm, cfg):
    from tools.pcss_phase2 import runtime as precision
    from .graph import build, precision_wrapper, semantic
    require(arm == "j0" and digest(cfg) == _INSTALLED["config"], "Architecture branch differs from admission")
    evidence = {}

    def builder(branch, config):
        require(branch == arm and config is cfg, "Unexpected builder context")
        return build(config, evidence)

    with patch.object(p5, "_build_model", builder), patch.object(precision, "precision_wrapper", precision_wrapper), \
            patch.object(p5, "install_native_semantic_fp32", semantic):
        adapter, ident = p5.initialize("j0", cfg)
    require(sum(ident["adamw_group_parameter_tensors"].values()) == cfg["architecture_spec"]["optimizer_tensors"]
            and ident["native_adamw_signature_sha256"] == ident["adamw_signature_sha256"] and
            ident["coco_sha256"] == cfg["coco_sha256"] and ident["proto_fp32"] and
            ident["semantic_precision"] == p5.SEMANTIC_FP32_POLICY, "Architecture or precision mismatch")
    return adapter, dict(**ident, recipe="A0", decoder_seed=42, prefix=evidence.pop("prefix"),
                         architecture=evidence, activation_offload=OFFLOAD)


def update(adapter, packet, arm, config, step, selected, **kwargs):
    from .offload import Capture
    require(arm == "j0" and not kwargs.get("diagnostic") and config["activation_offload"] == OFFLOAD,
            "Only the native J0 update is allowed")
    capture = Capture(adapter.model, step)
    # BaseModel.forward(dict) -> loss -> self.forward(img) -> self.predict(img).
    # The context ends before criterion/TAL and leaves the native loss untouched.
    with patch.object(adapter.model, "predict", capture):
        row = _INSTALLED["update"](adapter, packet, arm, config, step, selected, **kwargs)
    row["activation_offload"] = capture.receipt()
    return row


def install(cfg):
    """Call in the existing run admission before importing the P6 execute() factory."""
    from scripts.pcss_phase6b.engine import initialize as factory
    from tools.pcss_phase5 import runtime as rt
    configure(cfg)
    if _INSTALLED:
        require(_INSTALLED["config"] == digest(cfg) and rt.update is update and factory.initialize is initialize,
                "A process may only host one sealed architecture")
        return
    _INSTALLED.update(config=digest(cfg), update=rt.update)
    if cfg["p7_task"] == "B04":
        from scripts.pcss_phase6b.engine import worker
        from .dual import wrap_execute
        worker.execute = wrap_execute(worker.execute)
    if cfg["p7_task"] == "B05":
        from tools.pcss_phase5 import eval as evaluator

        def select(model, view):
            from .graph import select_p2_view
            return select_p2_view(model, view)

        evaluator.select_prediction_view = select
    factory.initialize = initialize
    rt.update = update
