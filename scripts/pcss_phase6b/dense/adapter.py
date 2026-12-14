"""Explicit dense-only TRAIN route for one isolated Nano worker. No run on import."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import hashlib
from unittest.mock import patch

from scripts.pcss_phase6b.engine import initialize as engine
from tools.exp18.common import digest, require
from tools.pcss_phase5 import model as p5, runtime as rt

OBJECTIVE = "P6_DENSE_V8SEG_V1"
ARCH = "yolo26n-seg-dense"
ONE = ("model.23.one2one_cv2.", "model.23.one2one_cv3.", "model.23.one2one_cv4.")
NATIVE_INIT = engine.initialize
ORIGINAL_POLICY = rt._policy
ORIGINAL_READ = rt._read_checkpoint
ORIGINAL_DIAGNOSE = rt.diagnose
ORIGINAL_TOPOLOGY = p5._validate_topology


def clock(epoch):
    require(type(epoch) is int and 0 <= epoch <= rt.HORIZON, "Invalid dense boundary")
    return dict(updates=epoch, objective=OBJECTIVE, dense_gain=1., tal_topk=10, tal_topk2=10)


def verify_clock(criterion, epoch):
    expected = clock(epoch)
    require(all(type(getattr(criterion, k, None)) is type(v) and getattr(criterion,k) == v
                for k,v in expected.items())
            and (criterion.assigner.topk, criterion.assigner.topk2) == (10,10)
            and criterion.hyp.epochs == rt.HORIZON
            and not any(hasattr(criterion, k) for k in ("one2many","one2one","o2m","o2o")),
            "Dense clock, assigner or objective mismatch")
    return expected


def criterion_state(model, closed_epochs):
    from ultralytics.utils.loss import v8SegmentationLoss
    require(type(model.criterion) is v8SegmentationLoss and model.end2end is False
            and model.model[-1].end2end is False and model.yaml["end2end"] is False
            and model._dense_objective == OBJECTIVE, "Not a native dense loss")
    return verify_clock(model.criterion, closed_epochs)


def close_epoch(adapter, epoch):
    require(type(epoch) is int and 1 <= epoch <= rt.HORIZON and adapter.ema.updates == epoch*rt.STEPS
            and adapter.scheduler.last_epoch == epoch-1, "Uncredited dense boundary")
    criterion_state(adapter.model, epoch-1)
    # Bookkeeping only. The native single loss has no O2M/O2O schedule.
    adapter.model.criterion.updates = epoch
    return criterion_state(adapter.model, epoch)


def own_keys(keys):
    require(keys and not any("one2one" in k for k in keys), "One-to-one tensor in a dense role")


def dense_state(reference, target):
    """Load every shared tensor, including class-specific initializations, exactly once."""
    removed = sorted(set(reference)-set(target))
    require(set(target) <= set(reference) and all(k.startswith(ONE) for k in removed)
            and all(any(k.startswith(prefix) for k in removed) for prefix in ONE),
            "Reference mapping removed an unexpected component")
    own_keys(target)
    return {k: reference[k] for k in target}, removed


def topology(model):
    from ultralytics.nn.modules.head import Segment26
    from ultralytics.nn.modules.block import Proto26
    head = model.model[-1]
    require(type(head) is Segment26 and type(head.proto) is Proto26 and len(model.model) == 24
            and head.i == 23 and tuple(head.f) == p5.PARENTS and head.nc == len(p5.CLASSES)
            and (head.nm, head.npr, head.reg_max) == (32,64,1)
            and tuple(head.stride.tolist()) == (8,16,32)
            and not model.end2end and not head.end2end and model.yaml["end2end"] is False
            and all(getattr(head,key,None) is None for key in ("one2one_cv2","one2one_cv3","one2one_cv4"))
            and all(getattr(head,key,None) is not None for key in ("cv2","cv3","cv4"))
            and head.proto.semseg[-1].out_channels == len(p5.CLASSES), "Expected only dense Segment26")
    own_keys(model.state_dict())


def native_forward(model, batch):
    c = model.criterion
    criterion_state(model, c.updates)
    outputs = model(batch["img"])
    require(isinstance(outputs, dict) and "proto" in outputs and "feats" in outputs
            and not {"one2many","one2one"}.intersection(outputs), "Dual-head predictions not allowed")
    loss, parts = c(outputs, batch)
    require(tuple(parts) == p5.NATIVE_LOSS_NAMES, "Unexpected native dense loss components")
    return loss.sum(), parts


def policy(model):
    criterion_state(model, model.criterion.updates)
    return dict(ORIGINAL_POLICY(model), objective=OBJECTIVE, end2end=False)


def validate_payload(payload, bindings, epoch):
    require(bindings.get("objective") == payload["policy"].get("objective") == OBJECTIVE
            and bindings.get("prediction_view") == "one_to_many" and payload["policy"].get("end2end") is False
            and payload["model_config"].get("end2end") is False
            and payload["criterion"] == clock(epoch)
            and digest(payload["criterion"]) == digest(clock(epoch))
            and payload["scheduler"]["last_epoch"] == epoch-1 and payload["ema"]["updates"] == epoch*rt.STEPS,
            "Unrecognized dense policy or committed clock")
    for state in (payload["state"], payload["ema"]["state"]):
        own_keys(state)
    own_keys([k for group in payload["optimizer_names"] for k in group])
    return payload


def read_checkpoint(owned, bindings, saved, *, committed):
    payload = ORIGINAL_READ(owned, bindings, saved, committed=committed)
    return validate_payload(payload, bindings, saved["epoch"])


def diagnose(adapter, packet, arm, config, *, names=None):
    """P5 diagnostic preserves live state and computes component VJPs. E000 only."""
    model = adapter.model
    criterion_state(model, 0)
    require(adapter.ema.updates == 0 and not adapter.optimizer.state, "Diagnostic is initial-state only")
    original = model.init_criterion
    def fresh():
        objective = original()
        for k,v in clock(0).items():
            setattr(objective,k,v)
        return objective
    with patch.object(model, "init_criterion", fresh):
        return ORIGINAL_DIAGNOSE(adapter, packet, arm, config, names=names)


def select(graph, view):
    from scripts.pcss_phase6b.b06.export import select as dense_view
    require(view == "one_to_many" and not graph.training, "Only the dense inference clone is supported")
    topology(graph)
    return dense_view(graph, view)


def _aligned(arm, cfg):
    import torch
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.loss import v8SegmentationLoss
    from tools.exp15.regions import add_projection
    from tools.pcss_v04.train_model import attach_pcss
    from tools.exp18.checkpoint import _rng_for_safe_pickle, _tree, state_hash, _restore_rng
    from tools.exp18.native_adapter import _legacy_state_hash

    engine._check(arm, cfg)
    require(cfg["objective"] == OBJECTIVE, "Missing independent dense configuration")
    transfer = {}
    # Always use this seed's actual reference after COCO, optional prefix and training-only initialization.
    reference, rng_pin = engine._build(arm, cfg, transfer)
    initial = _rng_for_safe_pickle(native=True)
    cpu_state = torch.get_rng_state()
    require(hashlib.sha256(cpu_state.numpy().tobytes()).hexdigest() == rng_pin, "Reference RNG drift")
    try:
        spec = deepcopy(reference.yaml)
        spec["end2end"] = False
        model = SegmentationModel(spec, ch=3, nc=len(p5.CLASSES), verbose=False)
        model.names, model.args = deepcopy(reference.names), deepcopy(reference.args)
        model.task = "segment"
        torch.set_rng_state(cpu_state)
        if arm != "j0":
            add_projection(model)
        model.cuda().train()
        if arm == "pcss":
            attach_pcss(model, decoder_seed=cfg["decoder_seed"])
        require(torch.equal(torch.get_rng_state(),cpu_state), "Auxiliary initialization advanced CPU RNG")
        topology(model)
        src, dst = reference.state_dict(), model.state_dict()
        shared, removed = dense_state(src, dst)
        extra = {k:v for k,v in dst.items() if not k.startswith("model.")}
        require(len(extra) == {"j0":0, "j1":4, "pcss":8}[arm]
                and all(torch.equal(src[k],v) for k,v in extra.items()),
                "Projection or Decoder initialization differs before weight transfer")
        # Strict load includes every common buffer and parameter. No shape-only or partial fallback.
        model.load_state_dict(shared, strict=True)
        require(all(torch.equal(src[k],v) and src[k].dtype == v.dtype for k,v in model.state_dict().items()),
                "Common E000 state differs")
        model._phase5_arm = arm
        model._phase5_supcon = cfg["supcon"]
        model._dense_objective = OBJECTIVE
        model.criterion = model.init_criterion()
        require(type(model.criterion) is v8SegmentationLoss, "Unexpected dense training objective")
        for key, value in clock(0).items():
            setattr(model.criterion, key, value)
        criterion_state(model, 0)
        projection = {k:v for k,v in src.items() if k.startswith("region_projection.")}
        info = dict(shared_sha256=state_hash(_tree(shared,native=True)),
                    removed_keys_sha256=digest(removed), removed_tensors=len(removed),
                    reference_projection_sha256=_legacy_state_hash(projection) if projection else None,
                    reference_e0_sha256=state_hash(_tree(src,native=True)), post_seed_rng_sha256=rng_pin,
                    recipe=cfg["recipe"], decoder_seed=cfg["decoder_seed"], prefix=transfer or None,
                    objective=OBJECTIVE, end2end=False)
    finally:
        _restore_rng(initial)
    require(state_hash(_rng_for_safe_pickle(native=True)) == state_hash(initial), "Additional build consumed RNG")
    return model, rng_pin, info


def initialize(arm, config):
    from tools.exp18.checkpoint import optimizer_names
    origin = {}
    def builder(branch, cfg):
        require(branch == arm and cfg is config and not origin, "Cross-arm initialization")
        # The reference still uses the original topology validator. P5 checks hardware before this callback.
        with patch.object(p5, "_validate_topology", ORIGINAL_TOPOLOGY):
            model, rng, proof = _aligned(arm, config)
        origin.update(proof)
        return model, rng
    # Keep P5 AdamW groups, EMA, precision wrappers, scaler, class weights and environment checks.
    # The legacy FP32 installer calls the dual-only topology assertion on its argument.
    with patch.multiple(p5, _build_model=builder, _validate_topology=topology):
        adapter, identity = p5.initialize(arm, config)
    topology(adapter.model)
    topology(adapter.ema.ema)
    own_keys([k for group in optimizer_names(adapter.model, adapter.optimizer) for k in group])
    require(identity["initial_model_state_sha256"] == origin["shared_sha256"]
            and identity["initial_projection_sha256"] == origin["reference_projection_sha256"]
            and identity["post_native_cpu_rng_sha256"] == origin["post_seed_rng_sha256"]
            and bool(origin["prefix"]) == bool(config.get("prefix")), "Optimizer/EMA E000 mismatch")
    if config["seed"] == 42:
        require(identity["initial_projection_sha256"] == (None if arm=="j0" else engine.PROJECTION_42)
                and identity["initial_decoder_sha256"] == (engine.DECODER_42 if arm=="pcss" else None)
                and origin["post_seed_rng_sha256"] == engine.POST_NATIVE_42, "Seed42 E000 training auxiliaries drifted")
    return adapter, {**identity, **origin}


def prepare(policy):
    require(policy["architecture"] == "yolo26n-seg" and policy["schedule"] == "H200"
            and "objective" not in policy["config"], "Candidate policy collision")
    return dict(policy, architecture=ARCH, config=dict(policy["config"], objective=OBJECTIVE))


def bind(policy, base):
    require(policy["architecture"] == ARCH and policy["config"]["objective"] == OBJECTIVE
            and base["approval_sha256"] == digest(policy) and base["prediction_view"] == "one_to_many",
            "Dense binding must be a separate policy")
    return dict(base, architecture=ARCH, objective=OBJECTIVE)


@contextmanager
def installed(*, worker=None):
    """Use only in one private process. No TRAIN or VAL operation is performed by entering this scope."""
    from tools.pcss_phase5 import eval as evaluation
    require(rt._policy is ORIGINAL_POLICY and rt._read_checkpoint is ORIGINAL_READ
            and engine.initialize is NATIVE_INIT, "Nested adapter or competing policy")
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine,"initialize",initialize))
        stack.enter_context(patch.object(p5,"_native_forward",native_forward))
        stack.enter_context(patch.object(evaluation,"select_prediction_view",select))
        stack.enter_context(patch.multiple(rt, criterion_state=criterion_state, close_epoch=close_epoch, diagnose=diagnose,
                                           _policy=policy, _read_checkpoint=read_checkpoint))
        if worker is not None:
            original_prepare, original_bind = worker.prepare, worker.binding
            stack.enter_context(patch.object(worker,"prepare", lambda args: prepare(original_prepare(args))))
            stack.enter_context(patch.object(worker,"binding", lambda rule,stage: bind(rule,original_bind(rule,stage))))
        yield
