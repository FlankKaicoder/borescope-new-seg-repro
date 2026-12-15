"""Seed142 confirmation of the B02 U32 treatment against T06. No launch or slot allocation here."""
from contextlib import contextmanager
from hashlib import sha256 as hash_bytes
import json
import math
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from tools.exp18 import data
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from ..baselines import u32, u32_data as supply
from ..stages.inputs import BASE, P6, PREFIX, REPLAY
from . import slots


TASK, SEED = "R01", 142
T06 = "8326460c96ff8b0c73e0f8a1df6dd6fa77db0135de4d9faeb58651f1f26707a7"
T06_START = "6f753ef5f30bd0dfff9c61b779214130280632cb15b166a7b24fa9e3aa31e66c"
T06_RNG = "58e432ab9ac84ef7ea6012ca83739ef2cd4541952500c980bf344a58137f92d0"
T06_CONFIG = "9cb250e1589b12bb863a7c1155224e578b9f5063f3163b54a70247ebb759ca18"
T06_RECIPE = "c9582798bd2f593519d14f2f78c551a439b1f382f1475f01bd71f88967b9e60c"
T06_STREAM = "609c4312261fcd692424e3c973d4c591c72a72ade720245a7c6ef0d5c68c033c"
TRANSFER = "bfd8600b4c8f7dec51f6bd73ae89c5de02920247ebf37f0b233695d499d4e71f"
EVALUATOR = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"
B02_ADAMW = "acd5b5487401c62d3a299376c69afbc9a7d9b370b54c1295b74b3887dd5166f8"
B02_IMPL = {
    "scripts/pcss_phase7/baselines/u32.py": "6c71d0c7a375ac3158feb094eae74317e40ee6e0c6b9e3f036c3c386d221a4f7",
    "scripts/pcss_phase7/baselines/u32_data.py": "fc19872ad77b237e81c64b7a5a8350244e5b07bb7b5efdf396b077adaff507f2",
}
OPTIONS = dict(u32.OPTIONS, seed=SEED)
SETUP = "242aeee8ae95ec42c3247dffc3948c0e4bc21b219d629ed4c6ff71363a6d80ff"
EPOCHS = "234d35ee98db677bf016551da219f8a3bb8fc4d012d62c35495e896bc08b1036"
# Torch 2.8 CPU DataLoader over range(668), independent of image loading and augmentation.
PRIMARY = {
    1: "25f49bbc8d62809500b1fc8daeb8f299c6979743eb0a74195190eb7ab52529ef",
    105: "a4283a6b18c991f8f84b7a830e70e41d1134c9cf723350a322aab6cec0a12695",
    4200: "ca1d5806b6fc60379efd8f64132692a3cc83f8ec7646882ed172d80c2d95bd41",
}
EVIDENCE = slots.EVIDENCE[TASK]["controls"]
GROUPS = dict(weight=154, bn=134, bias=154)


def specification():
    return dict(task=TASK, seed=SEED, control="T06", initial=T06, post_native_rng=T06_RNG,
                reference_start=T06_START, control_done=EVIDENCE["T06"], recipe_done=EVIDENCE["B02"],
                a0_reference=T06_STREAM, treatment="U32", setup=SETUP, supplier_seeds=EPOCHS,
                primary_order=PRIMARY[4200], train_images=668, val_images=154)


def _base(cfg):
    # PREFIX contains a Linux filename in a sealed policy and a Windows Path in local fixtures.
    source = {k: v for k, v in cfg.items() if k not in ("p7_task", "r01")}
    source["prefix"] = dict(source["prefix"], path=Path(source["prefix"]["path"]).as_posix())
    require(digest(source) == T06_CONFIG, "Seed142 A0 comparator, B05 prefix or model configuration changed")


def _check_policy(policy):
    _base(policy["config"])
    require(policy["schedule"] == "H200" and policy["arm"] == "j0" and policy["task"] == TASK
            and policy["workers"] == 0 and policy["plan"] is policy["plan_sha"] is None
            and policy["replication_sha256"] == slots.PINS[TASK]
            and policy["manifest"] == REPLAY[SEED][0] and policy["native_sha256"] == T06_STREAM
            and policy["recipe_sha256"] == T06_RECIPE
            and Path(policy["root"]).as_posix() == (P6/"rs_a0_142_merged01").as_posix()
            and all(policy["implementation"]["modules"].get(k) == v for k,v in B02_IMPL.items()),
            "R01 must retain T06 comparator evidence and B02 implementation")


def prepare_options(args, policy):
    """Called after P6 admission, before the P7 architecture, assignment and p7_task are added."""
    require(args.task == TASK and args.arm == "j0" and args.workers == 0 and args.trial == "smoke01"
            and args.stage in ("smoke", "formal", "resume") and args.root == P6/"rs_a0_142_merged01"
            and args.manifest == REPLAY[SEED][0] and args.prefix == Path(PREFIX["path"])
            and args.prefix_sha == PREFIX["sha256"] and args.plan is args.plan_sha is None,
            "Unexpected R01 arguments")
    _check_policy(policy)
    return policy


def install(cfg):
    """Seal a single arm. Never install persistent patches or modify B02's source."""
    require(cfg["p7_task"] == TASK and cfg["seed"] == cfg["decoder_seed"] == SEED, "R01 Seed142 required")
    # L1 receives profile() with old auxiliary counts, before admission replaces them for J0.
    if "frozen_normal_slots" not in cfg:
        cfg.update(frozen_class_exposures=[0]*6, frozen_active_aux_steps=0, frozen_normal_slots=0)
    _base(cfg)
    for module in (u32, supply):
        path = Path(module.__file__)
        pin = hash_bytes(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        require(pin == B02_IMPL["scripts/pcss_phase7/baselines/"+path.name], "U32 source drift")
    require(digest([data.epoch_seed(SEED, e) for e in range(200)]) == EPOCHS and
            cfg.setdefault("r01", specification()) == specification(), "R01 supplier or identity changed")
    return cfg


class _SeededData:
    """Rebind the two literal epoch_seed(42, ...) calls only in the pinned U32 supplier."""
    def __getattr__(self, key):
        return getattr(data, key)

    @staticmethod
    def epoch_seed(original, epoch):
        require(original == 42, "Unexpected B02 seed call")
        return data.epoch_seed(SEED, epoch)


def _build(out):
    # The EXP18 scanner locally imports get_cfg and supplies historical seed=42, workers=2.
    # Scope the override to that one construction. Loader rebuilds transforms at every epoch.
    import ultralytics.cfg as cfg
    original, calls = cfg.get_cfg, []

    def scan(*args, **kwargs):
        opts = kwargs.get("overrides")
        if isinstance(opts, dict) and opts.get("task") == "segment" and opts.get("epochs") == 200:
            require(not calls and opts["seed"] == 42 and opts["workers"] == 2 and
                    opts["batch"] == opts["nbs"] == 32 and not opts["cache"], "Unexpected scanner options")
            kwargs["overrides"] = dict(opts, seed=SEED, workers=0)
            calls.append(True)
        return original(*args, **kwargs)

    def pool(path, fields):
        require(path == out/"POOL.json" and calls == [True] and fields["workers"] == 0 and
                (fields["images"], fields["labels"]) == (668, 1266), "Unbound R01 TRAIN scan")
        return write_json_exclusive(path, dict(fields, seed=SEED, epoch_seeds_sha256=EPOCHS,
                                               primary_order_sha256=PRIMARY[4200]))

    with patch.object(cfg, "get_cfg", scan), patch.object(supply, "write_json_exclusive", pool):
        ctx = supply.build(out)
    require(ctx.dataset.data.get("test") is None and ctx.dataset.data.get("val") is None and
            ctx.dataset.data["train"] == ctx.config["train_list"], "Mixed-split U32 dataset")
    return ctx


def _record_order(rows):
    require(digest([r["primary"] for r in rows]) == PRIMARY[len(rows)], "Seed142 primary order differs")


def audit(rows, horizon):
    """Independent readback of primary order, every donor, trace and the actual tensor stream."""
    require(horizon in (5, 200) and len(rows) == 21*horizon, "Incomplete R01 journal")
    _record_order(rows)
    with patch.object(supply, "data", _SeededData()):
        observed = supply.audit(rows, horizon)
    require(observed["primary_images"] == 668*horizon and observed["mosaic_donors"] == 2004*min(horizon, 190)
            and observed["observed_native_sha256"] != T06_STREAM, "Invalid U32 exposure")
    for i,row in enumerate(rows, 1):
        require(row["step"] == row["ema_updates"] == i and row["images"] == (28 if i%21 == 0 else 32)
                and row["accumulate"] == row["adamw_calls"] == 1 and row["amp_skips"] == 0
                and row["criterion"]["updates"] == (i-1)//21 and row["betas"] == [.9, .999]
                and row["weight_decay"] == [.0005, 0., 0.] and len(row["lr"]) == 3
                and all(math.isclose(x, u32.lr(i), abs_tol=1e-13, rel_tol=1e-12) for x in row["lr"]),
                "U32 update clock or optimizer drift")
    return observed


def _initial(identity):
    require(identity["initial_native_state_sha256"] == identity["initial_model_state_sha256"] == T06
            and identity["post_native_cpu_rng_sha256"] == T06_RNG and digest(identity["prefix"]) == TRANSFER
            and identity["seed"] == identity["decoder_seed"] == SEED and identity["proto_fp32"] is True
            and identity["semantic_precision"] and identity["adamw_group_parameter_tensors"] == GROUPS
            and identity["pcss_weight"] == identity["supcon_weight"] == 0, "T06 initialization differs")


def _setup(identity):
    _initial(identity)
    require(identity["recipe"] == "U32" and digest(identity["u32"]) == SETUP
            and identity["adamw_signature_sha256"] == identity["native_adamw_signature_sha256"] == B02_ADAMW,
            "B02 trainer setup changed beyond its seed")


@contextmanager
def _treatment():
    # One isolated worker per task. No shared B02 files or global RNG overrides.
    def log(*items, **kw):
        print(*(TASK if isinstance(v, str) and v == "B02" else v for v in items), **kw)

    with (patch.multiple(u32, T02=T06, OPTIONS=OPTIONS), patch.object(u32, "print", log, create=True),
          patch.object(supply, "data", _SeededData())):
        yield

class _Run(u32._Run):
    """Retain U32's native loop, optimization callbacks, checkpointing and restore, with explicit R01 identity."""
    def __init__(self, cfg, owned, session, progress, *, args=None, policy=None, smoke_done=None):
        from scripts.pcss_phase6b.engine import worker
        from tools.pcss_phase5 import runtime
        from tools.pcss_v04 import pilot_run
        require(cfg["p7_task"] == TASK and cfg["r01"] == specification() and u32.T02 == T06 and
                u32.OPTIONS == OPTIONS and os.environ["PYTHONHASHSEED"] == str(SEED), "Missing R01 context")
        _base(cfg)
        self.worker, self.rt, self.io = worker, runtime, pilot_run
        self.cfg, self.owned, self.session, self.progress = cfg, owned, session, progress
        self.args, self.policy, self.smoke_done = args, policy, smoke_done
        self.probing = args is None
        self.stage = "probe" if self.probing else ("smoke" if args.stage == "smoke" else "formal")
        self.trial = self.stage == "smoke"
        self.resuming = not self.probing and args.stage == "resume"
        self.horizon = 5 if self.trial else 200
        self.open_step, self.preview = None, {}
        self.ctx = _build(session/"in")
        if not self.probing:
            self.sealed = worker.binding(policy, self.stage)

    def start(self, trainer):
        from ultralytics.engine.trainer import RANK
        require(RANK == -1 and trainer.args.seed == SEED and trainer.args.workers == 0
                and os.environ["PYTHONHASHSEED"] == str(SEED), "Trainer seed or rank differs")
        _initial(self.identity)
        self.identity["r01"] = specification()
        super().start(trainer)
        _setup(self.identity)

    def record(self, row):
        if self.step == 1:
            _record_order([row])
        super().record(row)

    def finish(self, guard, start_clock):
        # Retain the U32 closure checks and publish the R01 seed directly in its new DONE.
        from tools.exp18.storage_journal import fsync_directory
        w, io, owned = self.worker, self.io, self.owned
        resume_hash = self.verify_reload() if self.trial else None
        self.progress["phase"] = "CLOSURE"
        self.ctx.postcheck()
        rows = w.lines(owned/"steps.jsonl")
        observed = audit(rows, self.horizon)
        live = digest(self.live_inputs)
        require(observed["observed_native_sha256"] == live, "Journal differs from live U32 inputs")
        stats = w.validate_journals(owned, dict(self.policy, native_sha256=live), self.horizon, 0)
        require(guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0 and
                set(self.best) == {"MASTER", "EMA"} and self.saved["step"] == self.horizon*21,
                "Invalid R01 closure")
        stats["seconds_this_session"] = monotonic()-start_clock
        write_json_exclusive(self.session/"FINISHED.json", dict(seconds=stats["seconds_this_session"],
                             pool=sha256(self.session/"in/POOL.json"), end=w.sample("close")))
        stats["seconds"] = (sum(r["seconds"] for r in w.lines(owned/"epochs.jsonl")) if self.resuming
                            else stats["seconds_this_session"])
        doc = dict(status="TRAIN_COMPLETE", arm="j0", stage=self.stage, seed=SEED,
                   started_at=self.start_doc["started_at"], finished_at=io.now(), effective_updates=len(rows),
                   val_passes=self.horizon//5*4, TEST=0, amp_skips=0, policy_sha256=digest(self.policy),
                   start_sha256=sha256(owned/"START.json"), resume_sha256=resume_hash,
                   endpoint=dict(checkpoint=self.saved, val=self.jobs, best=self.best),
                   e2e_endpoints={}, **observed, **stats)
        pin = write_json_exclusive(owned/"DONE.json", doc)["sha256"]
        fsync_directory(owned)
        print("COMPLETE", TASK, self.stage, "j0", len(rows), pin, flush=True)


def probe(cfg, root):
    """One TRAIN update inside the independently metered L1 worker. No VAL, weights or slot."""
    from scripts.pcss_phase6b.b02.isolation import train_io
    require(root.parent == BASE/TASK and root.name in {f"l1_{i:02d}" for i in range(1,100)},
            "Unexpected R01 L1 directory")
    tal = u32._scratch(root)
    guard = train_io(root)
    with guard.scope(), tal, _treatment():
        run = _Run(cfg, root, root, {})
        run.launch()
        run.ctx.postcheck()
        require(not any(guard.train.events.values()), "L1 data guard events")
        row = run.probe_row
        doc = dict(status="PASS_L1", task=TASK, update=run.worker.row_identity(row), identity=run.identity,
                   TEST=0, VAL=0, peak=row["peak_allocated_bytes"], reserved=row["peak_reserved_bytes"],
                   post=run.worker.snapshot(run.adapter, 0))
        print("PASS", write_json_exclusive(root/"L1.json", doc)["sha256"], doc["peak"], flush=True)


def execute(args, policy, owned, session, smoke_done, progress):
    """Called only under dual.wrap_execute, after the engine's lease, gate and slot checks."""
    from ..architectures import dual
    start_clock = monotonic()
    prepare_options(args, policy)
    stage = args.trial if args.stage == "smoke" else "formal"
    require(dual.TASK == TASK and dual.SEED == SEED and dual.STOP == 200 and
            policy["assignment"] == slots.SLOTS[TASK] and owned == BASE/TASK/stage/"j0"
            and owned/"checkpoints" == Path(dual.DATA)/stage/"j0/checkpoints"
            and session.parent == owned/"run" and (session/"MOUNTS.json").is_file(), "Missing R01 dual route")
    if stage == "formal":
        require(smoke_done["seed"] == SEED and smoke_done["policy_sha256"] == digest(policy)
                and smoke_done["stage"] == "smoke" and smoke_done["effective_updates"] == 105,
                "Unmatched R01 Smoke")
    tal = u32._scratch(session)
    from scripts.pcss_phase6b.engine.evaluation import Validation
    from tools.pcss_phase5.run import approved_val
    from tools.pcss_phase5.eval import frozen_evaluator
    from tools.pcss_v04 import pilot_run as io
    cfg = policy["config"]
    val, val_identity = approved_val(cfg)
    require(frozen_evaluator(val) == val_identity and digest(val_identity) == EVALUATOR,
            "Expected the T06 154-image isolated VAL evaluator")
    guard = io.PilotIO(owned, val)
    with guard.scope(), tal, _treatment():
        run = _Run(cfg, owned, session, progress, args=args, policy=policy, smoke_done=smoke_done)
        run.val_identity = val_identity
        run.validator = Validation(output=owned/"val", scratch=owned/"val_runtime",
                                   frozen=val, guard=guard, bindings=run.sealed)
        run.launch()
        run.finish(guard, start_clock)


def _receipts(directory, task, pin, smoke=False):
    """Read exactly four control or candidate ledgers. Never load weights, images or predictions."""
    from scripts.pcss_phase6b.p00.archive import load_bytes
    is_target = task == TASK
    require(task in (TASK, "T06", "B02") and (is_target or not smoke), "Unexpected receipt role")
    def fetch(name, expected=None):
        raw = load_bytes(directory/name)
        require(expected is None or hash_bytes(raw).hexdigest() == expected, "Changed "+task+" "+name)
        return raw
    done = json.loads(fetch("DONE.json", pin))
    policy = json.loads(fetch("POLICY.json"))
    cfg = policy["config"]
    start = json.loads(fetch("START.json", done["start_sha256"]))
    binding = start["bindings"]
    stage = "smoke" if smoke else "formal"
    seed = 42 if task == "B02" else SEED
    n = 5 if smoke else 200
    require(done["status"] == "TRAIN_COMPLETE" and done["effective_updates"] == n*21 and
            done["val_passes"] == 4*n//5 and done["amp_skips"] == done["TEST"] == done["active"] == 0
            and (task != "T06" or done["start_sha256"] == T06_START)
            and policy["task"] == binding["execution_id"] == task and policy["schedule"] == "H200"
            and policy["arm"] == binding["arm_id"] == start["arm"] == done["arm"] == "j0"
            and done["stage"] == binding["stage"] == start["stage"] == stage
            and policy["manifest"] == binding["replay_summary_sha256"] == REPLAY[seed][0]
            and digest(policy) == done["policy_sha256"] == binding["approval_sha256"]
            and digest(cfg) == binding["config_sha256"] == start["config_sha256"]
            and binding["seed"] == start["seed"] == done["seed"] == cfg["seed"] == cfg["decoder_seed"] == seed
            and binding["prediction_view"] == "one_to_many" and start["evaluator_sha256"] == EVALUATOR
            and start["e0_checkpoint"]["role_state_sha256"] == dict.fromkeys(
                ("MASTER", "EMA"), u32.T02 if task == "B02" else T06), "Arm or evaluation identity")
    if task != "B02":
        _base(cfg)
        _initial(start)
        require(policy["recipe_sha256"] == T06_RECIPE and policy["native_sha256"] == T06_STREAM,
                "Wrong T06 clock")
    if is_target:
        _check_policy(policy)
        _setup(start)
        require(cfg["p7_task"] == TASK and start["r01"] == cfg["r01"] == specification()
                and policy["assignment"] == slots.SLOTS[TASK], "R01 configuration mismatch")
    raw = fetch("steps.jsonl", done["steps_sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    require(raw.endswith(b"\n") and len(rows) == 21*n and all(
        row["step"] == i == row["ema_updates"] and row["adamw_calls"] == 1 and row["amp_skips"] == 0 and
        row["epoch"] == (i-1)//21+1 and row["images"] == (28 if i%21 == 0 else 32)
        for i,row in enumerate(rows, 1)), "Incomplete arm")
    stream = digest([(r["native_batch_sha256"], r["trace_sha256"]) for r in rows])
    if task == "T06":
        require(start["recipe"] == "A0" and stream == T06_STREAM, "A0 control changed")
    else:
        observed = audit(rows, n) if is_target else supply.audit(rows, n)
        require(stream == done["observed_native_sha256"] and all(done[k] == v for k,v in observed.items()),
                "Augmentation exposure mismatch")
    return start, done, rows


def compare(smoke=False):
    """Windows receipt-only comparison to T06. Return a public aggregate without writing anything."""
    from scripts.pcss_phase6b.p00.archive import load_bytes
    from ..baselines.compare_u32 import period
    root = Path(os.environ["P7_ARCH"])
    require(root.parts[-2:] == ("exp18","pcss-phase7-20261215"), "Unexpected Windows archive")
    public = Path(__file__).resolve().parents[3]/"results/pcss_phase7/r01"
    receipt = json.loads(load_bytes(public/("smoke_01.json" if smoke else "formal01/ARCHIVE.json")))
    pin = receipt["gate" if smoke else "done_sha256"]
    require(receipt["task"] == TASK and receipt["status"] == ("PASS_SMOKE" if smoke else "PASS_FORMAL_ARCHIVE"),
            "Missing independent receipt")
    a, da, x = _receipts(root.parent/"pcss-phase6-final-20261214/d06/input01", "T06", EVIDENCE["T06"])
    b, db, y = _receipts(root/TASK/("smoke01/j0" if smoke else "input01"), TASK, pin, smoke)
    require(a["adamw_group_parameter_tensors"] == b["adamw_group_parameter_tensors"] and
            all(r["criterion"] == s["criterion"] for r,s in zip(x[:len(y)], y, strict=True)), "Criterion mismatch")
    same = sum(r["native_batch_sha256"] == s["native_batch_sha256"] for r,s in zip(x, y))
    n = len(y)
    periods = [(1,63),(64,105)] if smoke else [(1,63),(64,1680),(1681,3990),(3991,4200)]
    records = {k:dict(total=period(v[:n]), periods=[period(v[lo-1:hi]) for lo,hi in periods],
                      journal=d["steps_sha256"], warmup_start=v[0]["lr"], first_postwarmup=v[63]["lr"],
                      endpoint=v[n-1]["lr"]) for k,v,d in (("T06",x,da),(TASK,y,db))}
    return dict(task=TASK, seed=SEED, status="SMOKE_IN_MEMORY_ONLY" if smoke else "PASS_U32_FULL_BUDGET",
                reference=EVIDENCE["T06"], candidate=pin, original_treatment=EVIDENCE["B02"],
                common_native=T06, evaluator=EVALUATOR, updates_each=n, matched_tensor_batches=same,
                u32_supply=audit(y,n//21), arms=records, TEST=0, notes=["JOINT_RECIPE_PIPELINE_IMPLEMENTATION",
                "DONORS_ARE_RAW_DRAWS_NOT_VISIBLE_INSTANCES","LR_SUM_IS_NOT_PARAMETER_DISPLACEMENT"])


def self_check():
    """Integer-only CPU loader, synthetic source journals and role-independent dual paths. No asset access."""
    import torch
    from torch.utils.data import DataLoader
    from ..architectures import dual
    require(torch.__version__.split("+")[0] == "2.8.0" and not torch.cuda.is_initialized(),
            "Run this check in an isolated Torch 2.8.0 CPU process")
    original = torch.get_rng_state().clone()
    rows = []
    for epoch in range(200):
        seed = data.epoch_seed(SEED, epoch)
        loader = DataLoader(range(668), batch_size=32, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed))
        for index, values in enumerate(loader):
            primary = values.tolist()
            width = 4 if epoch < 190 else 1
            sources = [(v+i)%668 for v in primary for i in range(width)]
            step = len(rows)+1
            rows.append(dict(step=step, epoch=epoch+1, batch_index=index, images=len(primary),
                             primary=primary, sources=sources, mosaic_donors=len(sources)-len(primary),
                             trace_sha256=digest([data.TRAIN_LIST_SHA256, seed, index, sources]),
                             native_batch_sha256=digest(["synthetic", step]), adamw_calls=1, amp_skips=0,
                             ema_updates=step, accumulate=1, criterion=dict(updates=epoch),
                             lr=[u32.lr(step)]*3, betas=[.9,.999], weight_decay=[.0005,0.,0.]))
    _record_order(rows[:1])
    require(audit(rows[:105],5)["mosaic_donors"] == 10020 and audit(rows,200)["mosaic_donors"] == 380760,
            "Unexpected synthetic stream")
    for bad in (dict(primary=rows[1]["primary"]), dict(sources=rows[0]["sources"]+[0]),
                dict(trace_sha256="0"*64), dict(adamw_calls=2)):
        try:
            audit([dict(rows[0], **bad), *rows[1:105]],5)
        except ValueError:
            continue
        raise AssertionError("Invalid journal accepted")
    with _treatment():
        require(u32.T02 == T06 and u32.OPTIONS["seed"] == SEED and
                all(supply.data.epoch_seed(42, i) == data.epoch_seed(SEED, i) for i in range(200)),
                "Incomplete seed rebinding")
    require(u32.OPTIONS["seed"] == 42 and u32.T02 != T06 and supply.data is data and
            torch.equal(original, torch.get_rng_state()) and not torch.cuda.is_initialized(), "Context leak")
    with dual.for_task(TASK):
        for stage in ("smoke01", "formal"):
            root = dual.routed(BASE/TASK/stage/"j0")
            for name in ("checkpoints/E000.pt", "checkpoints/E005.receipt.json", "val", "START.json"):
                expected = Path(dual.DATA)/stage/"j0" if name.startswith("checkpoints/") else Path(root)
                require(root/name == expected/name, "Physical route differs")
    return dict(status="PASS_CPU_ONLY", primary=PRIMARY[4200], synthetic_steps=len(rows), optimizer_calls=0,
                images_opened=0, formal_updates=0)


if __name__ == "__main__":
    print(json.dumps(self_check(), sort_keys=True))
