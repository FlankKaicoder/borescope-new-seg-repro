"""Ultralytics 8.4.117 YOLO.train adapter for Phase 7 B02, equal optimizer budget.

Keep the native loop, transform implementations, optimizer selection, warmup,
scheduler, loss, clipping and EMA. Bind TRAIN-only data, T02 initialization,
two precision guards and the historical evaluation/recovery protocol.
"""
from contextlib import ExitStack
import gc
import math
import os
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from . import u32_data as supply


T02 = "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
LR0 = .000909
OPTIONS = dict(data="P7_FROZEN_TRAIN_ONLY", epochs=200, imgsz=640, device="0", optimizer="auto",
               nbs=32, batch=32, workers=0, seed=42, patience=0, amp=True, deterministic=True,
               cache=False, compile=False, save=False, plots=False, val=False, resume=False,
               overlap_mask=True, mask_ratio=4, cls_remap=False, channels_last=False, cls_pw=0.,
               weight_decay=.0005, warmup_epochs=3., cos_lr=False, lrf=.01, **supply.AUG)


class _Finished(Exception):
    """Return before the public API tries to reload an unbound best.pt or last.pt."""


def lr(step):
    require(type(step) is int and 1 <= step <= 4200, "U32 step outside H200")
    ni = step - 1
    return LR0 * ((1 - (ni // 21) / 200) * .99 + .01) * min(1., ni / 63)


def check_optimizer(trainer):
    import torch
    require(type(trainer.optimizer) is torch.optim.AdamW and trainer.accumulate == 1 and
            trainer.args.warmup_bias_lr == 0 and trainer._get_warmup_iterations(21) == 63,
            "Unexpected U32 optimizer/warmup resolution")
    groups = trainer.optimizer.param_groups
    require([g["param_group"] for g in groups] == ["weight", "bn", "bias"] and
            [g["weight_decay"] for g in groups] == [.0005, 0., 0.] and
            all(g["betas"] == (.9, .999) and g["eps"] == 1e-8 and g["initial_lr"] == LR0 for g in groups),
            "U32 AdamW groups differ")


def trainer_type(run):
    """Thin specialization. No replacement of BaseTrainer._do_train."""
    from ultralytics.models.yolo.segment.train import SegmentationTrainer

    class U32Trainer(SegmentationTrainer):
        def get_dataset(self):
            require(self.args.data == OPTIONS["data"], "Unexpected dataset selector")
            return dict(train=run.ctx.config["train_list"], val="P7_MANAGED_VAL", nc=7, channels=3,
                        names=dict(enumerate(supply.data.CLASSES)))

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                require(dataset_path == "P7_MANAGED_VAL", "Only frozen evaluation is allowed")
                return None
            require(mode == "train" and batch_size == 32 and dataset_path == self.data["train"],
                    "U32 TRAIN list or batch drift")
            return supply.Loader(self, run.ctx)

        def get_model(self, cfg=None, weights=None, verbose=True):
            return run.adapter.model

        def get_validator(self):
            return SimpleNamespace(metrics=SimpleNamespace(keys=[]))

        def _build_train_pipeline(self):
            require(self.batch_size == self.args.batch == self.args.nbs == 32 and self.world_size == 1,
                    "Automatic batch reduction or DDP invalidates U32")
            super()._build_train_pipeline()

        def _setup_train(self):
            super()._setup_train()
            require(self.model is run.adapter.model and self.amp and not self.ddp and self.device.type == "cuda"
                    and self.start_epoch == 0 and self.stopper.patience == float("inf")
                    and all(getattr(self.args, key) == val for key, val in OPTIONS.items()),
                    "U32 setup or early stopping differs")
            check_optimizer(self)
            self.scaler = run.adapter.scaler
            self.model.criterion = self.model.init_criterion()
            run.adapter.optimizer, run.adapter.scheduler = self.optimizer, self.scheduler
            run.adapter.ema.native = self.ema
            run.start(self)
            self.add_callback("on_train_epoch_start", run.begin_epoch)
            self.add_callback("on_train_epoch_end", run.end_epoch)

        def preprocess_batch(self, batch):
            run.begin_step(self, batch.pop("_u32"))
            result = super().preprocess_batch(batch)
            n = len(run.inputs["primary"])
            require(tuple(result["img"].shape) == (n, 3, 640, 640)
                    and tuple(result["sem_masks"].shape) == (n, 160, 160), "Image or mask geometry")
            return result

        def optimizer_step(self):
            run.credit(self, super().optimizer_step)

        def validate(self):
            # val=False still invokes this method at the final epoch. All four
            # scheduled passes were completed by end_epoch under the VAL guard.
            require(self.epoch == 199 and run.jobs and run.best, "Unexpected native validation")
            return self.metrics, run.best["MASTER"]["fitness"]

        def save_model(self):
            require(self.epoch == 199 and run.saved["step"] == 4200, "No unbound checkpoints")
            return False

        def final_eval(self):
            require(self.epoch == 199 and self.ema.updates == 4200, "Premature trainer stop")
            raise _Finished("H200")

    return U32Trainer


class _Run:
    def __init__(self, cfg, owned, session, progress, *, args=None, policy=None, smoke_done=None):
        from scripts.pcss_phase6b.engine import worker
        from tools.pcss_phase5 import runtime
        from tools.pcss_v04 import pilot_run
        from scripts.pcss_phase7.stages.inputs import PREFIX
        require(cfg["seed"] == 42 and cfg["prefix"] == PREFIX and cfg["p7_task"] == "B02"
                and cfg["recipe"] == "A0" and cfg["clip_global_norm"] == 10, "U32 T02 binding")
        self.worker, self.rt, self.io = worker, runtime, pilot_run
        self.cfg, self.owned, self.session, self.progress = cfg, owned, session, progress
        self.args, self.policy, self.smoke_done = args, policy, smoke_done
        self.probing = args is None
        self.stage = "probe" if self.probing else ("smoke" if args.stage == "smoke" else "formal")
        self.trial = self.stage == "smoke"
        self.resuming = not self.probing and args.stage == "resume"
        self.horizon = 5 if self.trial else 200
        self.open_step = None
        self.preview = {}
        self.ctx = supply.build(session / "in")
        if not self.probing:
            self.sealed = worker.binding(policy, self.stage)

    def launch(self, *, reload=False):
        import torch
        from ultralytics import YOLO
        from ultralytics.engine import trainer
        from ultralytics.utils import checks
        from scripts.pcss_phase6b.engine.initialize import initialize

        self.reload = reload
        self.adapter, self.identity = initialize("j0", self.cfg)
        name = "u32_reload" if reload else "u32"
        require(not (self.session/name).exists() and self.identity["initial_native_state_sha256"] == T02,
                "Isolated U32 output and pinned E000 required")
        expected = "L1" if self.probing else ("U106" if self.trial else "H200")
        with ExitStack() as stack:
            self.stack = stack
            # No package queries, third-party integrations or auxiliary image /
            # model downloads. AMP is gated by the pinned CUDA runtime and L1.
            stack.enter_context(patch.object(checks, "check_pip_update_available", lambda: None))
            stack.enter_context(patch.object(trainer.callbacks, "add_integration_callbacks", lambda *_: None))
            stack.enter_context(patch.object(trainer, "check_amp", lambda model: model is self.adapter.model
                                             and torch.cuda.is_initialized()))
            api = YOLO(str(self.cfg["coco_path"]), task="segment", verbose=False)
            try:
                api.train(trainer=trainer_type(self), project=str(self.session), name=name, **OPTIONS)
            except _Finished as done:
                require(str(done) == expected, "U32 completion reason differs")
            else:
                raise RuntimeError("Unbound Ultralytics return")
            finally:
                if self.open_step is not None:
                    self.open_step.close()
                del api

    def start(self, trainer):
        from tools.exp18.checkpoint import _tree, state_hash
        from tools.pcss_v04.integration_cuda import optimizer_signature
        a, w, io = self.adapter, self.worker, self.io
        sig = optimizer_signature(a.model, a.optimizer)
        self.identity.update(recipe="U32", adamw_signature_sha256=digest(sig),
                             native_adamw_signature_sha256=digest(sig),
                             adamw_group_parameter_tensors={g["param_group"]: len(g["params"]) for g in sig},
                             u32=dict(options=OPTIONS, effective_lr0=LR0, betas=[.9, .999], warmup_steps=63,
                                      warmup_bias_lr=0., accumulate=1, scaler_init=1.,
                                      runtime="8.4.117", train_list_sha256=supply.data.TRAIN_LIST_SHA256))
        require(state_hash(_tree(a.model.state_dict(), native=True)) == T02 and
                state_hash(_tree(a.ema.ema.state_dict(), native=True)) == T02 and
                a.scaler.get_scale() == 1. and all(p.requires_grad for p in a.model.parameters()) and
                self.identity["proto_fp32"] and self.identity["semantic_precision"], "U32 E000 or precision")
        if self.probing:
            return
        if self.reload:
            require(self.trial and self.identity == self.initial, "U106 initialization")
            self.restored = self.rt.restore(self.owned, a, self.sealed, self.saved)
            require(w.snapshot(a, 5) == self.before, "Restored E005 differs")
            trainer.start_epoch = 5
            return
        self.initial = self.identity
        self.existing, self.history, self.best = [], [], {}
        owned, args = self.owned, self.args
        if self.resuming:
            closed, self.existing, self.history, self.best, self.saved = w.replay_start(
                owned, self.policy, a, self.sealed, args)
            self.start_doc = io.json_read(owned/"START.json")
            require(closed < 200 and all(self.start_doc[k] == v for k, v in self.identity.items()),
                    "Recovery initialization or clock")
            trainer.start_epoch = closed
        else:
            (owned/"checkpoints").mkdir()
            self.saved = self.rt.checkpoint(owned, a, self.sealed, 0, 0)
            self.start_doc = dict(arm="j0", stage=self.stage, started_at=io.now(), code_commit=args.commit,
                                  config_sha256=digest(self.cfg), bindings=self.sealed, from_fresh_coco=False,
                                  **self.identity, e0_checkpoint=self.saved, evaluator_sha256=digest(self.val_identity))
            if not self.trial:
                prior = io.json_read(owned.parents[1]/args.trial/"j0"/"START.json")
                require(all(prior[k] == v for k, v in self.identity.items()) and
                        prior["e0_checkpoint"]["role_state_sha256"] == self.saved["role_state_sha256"],
                        "Smoke initialization differs")
            write_json_exclusive(owned/"START.json", self.start_doc)
        self.reference = [] if self.trial else w.lines(owned.parents[1]/args.trial/"j0"/"steps.jsonl")
        require(self.trial or len(self.reference) == 105, "Smoke trajectory required")
        self.live_inputs = [(r["native_batch_sha256"], r["trace_sha256"])
                            for r in self.existing[:trainer.start_epoch*21]]
        self.steps = self.stack.enter_context(w.journal(owned/"steps.jsonl", self.existing))
        self.epochs = self.stack.enter_context(w.journal(owned/"epochs.jsonl", self.history))
        print("ADMITTED", self.stage, "B02", "j0", digest(self.policy), w.sample("start"), flush=True)

    def begin_epoch(self, trainer):
        self.epoch, self.index, self.costs = trainer.epoch + 1, 0, []
        self.progress.update(phase="TRAIN", epoch=self.epoch)
        self.clock = monotonic()
        self.metrics = dict(epoch=self.epoch, resources=self.worker.sample(f"E{self.epoch:03}"))
        require(trainer.scheduler.last_epoch == trainer.epoch-1 and not trainer.stop
                and trainer.ema.updates == trainer.epoch*21, "U32 epoch clock")

    def begin_step(self, trainer, inputs):
        import torch
        require(self.open_step is None and self.index == inputs["batch_index"], "Gradient accumulation drift")
        self.step = trainer.epoch * 21 + self.index + 1
        check_optimizer(trainer)
        self.lrs = [float(g["lr"]) for g in trainer.optimizer.param_groups]
        require(all(math.isclose(value, lr(self.step), rel_tol=1e-12) for value in self.lrs)
                and trainer.ema.updates == self.step-1 and trainer.scheduler.last_epoch == trainer.epoch,
                "U32 warmup or EMA clock differs")
        self.progress.update(phase="TRAIN", attempted_step=self.step, adamw_calls=0, proto_cv2=None)
        self.inputs = inputs
        if not self.probing and self.step <= self.horizon*21:
            require(len(self.live_inputs) == self.step-1, "U32 input clock")
            self.live_inputs.append((inputs["native_batch_sha256"], inputs["trace_sha256"]))
        self.started = monotonic()
        torch.cuda.reset_peak_memory_stats()
        self.bn = self.rt.tracked_bn(trainer.model)
        self.scaler = trainer.scaler.state_dict()
        self.criterion = self.rt.criterion_state(trainer.model, trainer.epoch)
        self.open_step = ExitStack()
        self.precision = self.open_step.enter_context(self.adapter.precision)
        self.precision.begin_step(self.step)
        self.progress["proto_cv2"] = self.precision.evidence
        self.parts = {}

        def observe(branch, original):
            def call(*args, **kwargs):
                value, parts = original(*args, **kwargs)
                require(branch not in self.parts and tuple(parts) == self.rt.NATIVE_LOSSES,
                        "Unexpected native E2E loss")
                self.parts[branch] = (value.detach().sum(), {k: v.detach() for k, v in parts.items()})
                return value, parts
            return call

        criterion = trainer.model.criterion
        for branch, sub in (("o2m", criterion.one2many), ("o2o", criterion.one2one)):
            self.open_step.enter_context(patch.object(sub, "loss", observe(branch, sub.loss)))

    def credit(self, trainer, official_step):
        import torch
        a, rt, step = self.adapter, self.rt, self.step
        require(self.open_step and set(self.parts) == {"o2m", "o2o"} and torch.isfinite(trainer.loss.detach()),
                "Invalid native loss")
        precision = self.precision
        precision.forward_receipt(expect_normal=False)
        precision.backward_receipt(scale=self.scaler["scale"])
        native = {k: float(v.detach()) for k, v in trainer.loss_items.items()}
        for branch, (loss, components) in self.parts.items():
            native.update({f"{branch}_{k}": float(v) for k, v in components.items()})
            native[branch+"_loss"] = float(loss)
            native[branch+"_weight"] = self.criterion[branch]
        require(all(map(math.isfinite, native.values())), "Non-finite E2E components")
        calls, norms, clip = [], {}, torch.nn.utils.clip_grad_norm_

        def observed_clip(parameters, max_norm, **kwargs):
            require(max_norm == 10 and not norms, "Clipping procedure differs")
            norms["preclip"] = rt._training_norms(torch, a.model)
            value = clip(parameters, max_norm, error_if_nonfinite=True, **kwargs)
            norms["postclip"] = rt._training_norms(torch, a.model)
            return value

        with self.open_step:
            hook = a.optimizer.register_step_post_hook(lambda *_: calls.append(True))
            self.open_step.callback(hook.remove)
            with patch.object(torch.nn.utils, "clip_grad_norm_", observed_clip):
                self.progress.update(phase="ADAMW")
                official_step()
                self.progress.update(adamw_calls=len(calls))
        self.open_step = None
        require(len(calls) == 1 and len(norms) == 2, "Skipped or repeated AdamW/clip")
        expected = self.scaler.copy()
        expected["_growth_tracker"] += 1
        if expected["_growth_tracker"] == expected["growth_interval"]:
            expected["_growth_tracker"] = 0
            expected["scale"] *= expected["growth_factor"]
        rt.assert_optimizer_clocks(torch, a, step, 0)
        require(trainer.scaler.state_dict() == expected and bool((rt.tracked_bn(a.model)-self.bn).eq(1).all())
                and all(p.grad is None for p in a.model.parameters())
                and rt.criterion_state(a.model, trainer.epoch) == self.criterion, "BN, scaler or criterion drift")
        torch.cuda.synchronize()
        value = float(trainer.loss.detach())
        row = dict(step=step, epoch=self.epoch, images=len(self.inputs["primary"]), **self.inputs,
                   lr=self.lrs, betas=[.9, .999], weight_decay=[.0005, 0., 0.], accumulate=trainer.accumulate,
                   criterion=self.criterion, matching_sha256=None, roi_target_sha256=None, n_replay_sha256=None,
                   selected_rois=0, selected_class_exposures=[0]*6, eligible_class_exposures=[0]*6,
                   class_exposures=[0]*6, active_rois=0, normal_images=0, n_bn_unchanged=None,
                   loss=value, yolo_loss=value, loss_weights=dict(yolo=1., supcon=0., pcss=0.),
                   supcon_loss=None, pcss_loss=None, pcss_ce=None, pcss_dice=None, native_loss_parts=native,
                   gradient_diagnostic=None, inactive_decoder_bitwise_unchanged=None,
                   amp_scale=self.scaler["scale"], amp_skips=0, adamw_calls=len(calls),
                   ema_updates=trainer.ema.updates, decoder_updates=0, **norms, proto_cv2=precision.evidence,
                   seconds=monotonic()-self.started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
        self.index += 1
        self.record(row)

    def record(self, row):
        w, step = self.worker, self.step
        identity = w.row_identity(row)
        if self.probing:
            require(step == 1, "L1 update")
            self.probe_row = row
            raise _Finished("L1")
        if self.trial and step == 106:
            self.preview[self.reload] = dict(batch=row["native_batch_sha256"], trace=row["trace_sha256"],
                                              update=digest(identity), state=w.snapshot(self.adapter, 5))
            raise _Finished("U106")
        require(not self.reload and step <= self.horizon*21, "Update outside authorized horizon")
        if not self.trial and step <= 105:
            require(identity == w.row_identity(self.reference[step-1]), "Smoke/formal prefix mismatch")
        if step <= len(self.existing):
            require(identity == w.row_identity(self.existing[step-1]), "Uncommitted suffix drift")
        else:
            self.io.append_row(self.steps, row)
        self.costs.append(row["seconds"])
        self.progress["last_committed_step"] = step

    def end_epoch(self, trainer):
        w, epoch, step, metrics = self.worker, self.epoch, self.step, self.metrics
        require(not self.reload and self.index == 21 and step == trainer.ema.updates == epoch*21 and
                trainer.scheduler.last_epoch == epoch-1 and epoch <= self.horizon, "U32 epoch credit")
        self.rt.criterion_state(self.adapter.model, epoch)
        metrics.update(step=step, train_seconds=sum(self.costs), input_and_train_seconds=monotonic()-self.clock)
        if epoch % 5 == 0:
            self.boundary()
        metrics["seconds"] = monotonic()-self.clock
        if epoch > len(self.history):
            self.io.append_row(self.epochs, metrics)
        else:
            require(epoch % 5 and self.history[epoch-1]["step"] == step, "Recovered suffix differs")
        print("CREDIT", "B02", self.stage, "j0", epoch, step, round(metrics["seconds"], 2),
              round(sum(self.costs), 2), metrics.get("boundary_free"), flush=True)
        if epoch % 5 == 0:
            require(metrics["boundary_free"] > 8*w.GIB + metrics["projected_remaining_bytes"], "Forecast reserve")
            if self.trial:
                self.before = w.snapshot(self.adapter, 5)
                self.progress.update(phase="U106")

    def boundary(self):
        from scripts.pcss_phase6b.engine.evaluation import verify_epoch
        from tools.exp18.checkpoint import state_hash
        w, io, rt = self.worker, self.io, self.rt
        epoch, a, root, metrics = self.epoch, self.adapter, self.owned, self.metrics
        self.progress["phase"] = "CHECKPOINT"
        metrics["checkpoint_free"] = w.sample("checkpoint")["root_free"]
        name = root/"checkpoints"/f"E{epoch:03}.pt"
        if self.resuming and name.exists():
            saved = io.json_read(name.with_suffix(".receipt.json"))
            payload = rt.read_checkpoint(root, self.sealed, saved)
            check = w.snapshot(a, epoch)
            require(all(check[k] == state_hash(payload["state" if k == "master" else k])
                        for k in ("master", "optimizer", "ema", "scheduler", "scaler", "rng"))
                    and check["criterion"] == payload["criterion"] and check["backend"] == payload["backend"],
                    "Interrupted boundary could not be reproduced")
            del payload
        else:
            saved = rt.checkpoint(root, a, self.sealed, epoch, self.step)
        self.saved = metrics["checkpoint"] = saved
        if not self.trial and epoch == 5:
            prior = self.smoke_done["endpoint"]["checkpoint"]
            require(saved["role_state_sha256"] == prior["role_state_sha256"]
                    and saved["bytes"] <= prior["bytes"] + 2*w.MIB, "Formal E005 vs Smoke")
        self.progress["phase"] = "VAL"
        clock = monotonic()
        jobs = self.validator.run_epoch(a, epoch=epoch, checkpoint_path=io.verify_file(root, saved),
                                        role_state_sha256=saved["role_state_sha256"])
        require(set(jobs) == set(io.VAL_JOBS), "Incomplete validation")
        self.jobs = jobs
        io.read_candidate_eval(root, jobs, saved, epoch, self.best)
        pred = self.validator.prediction_usage[epoch]
        metrics.update(val=jobs, val_seconds=monotonic()-clock, predictions=pred)
        if self.trial or epoch == 200:
            require(verify_epoch(root, epoch)["status"] == "PASS", "Prediction readback")
        remain = (self.horizon-epoch)//5
        metrics["projected_remaining_bytes"] = remain*(saved["bytes"]+2*w.MIB+int(pred["bytes"]*1.35))
        metrics["boundary_free"] = w.sample("post-val")["root_free"]

    def verify_reload(self):
        import torch
        del self.adapter
        gc.collect()
        torch.cuda.empty_cache()
        self.launch(reload=True)
        require(self.preview[False] == self.preview[True], "U106 differs after restore")
        doc = dict(status="PASS", restored=self.restored, continuous=self.preview[False],
                   reloaded=self.preview[True], e005=self.before, TEST=0)
        return write_json_exclusive(self.owned/"RESUME.json", doc)["sha256"]

    def finish(self, guard, start_clock):
        from tools.exp18.storage_journal import fsync_directory
        w, io, owned = self.worker, self.io, self.owned
        resume_hash = self.verify_reload() if self.trial else None
        self.progress["phase"] = "CLOSURE"
        self.ctx.postcheck()
        rows = w.lines(owned/"steps.jsonl")
        observed = supply.audit(rows, self.horizon)
        live = digest(self.live_inputs)
        require(observed["observed_native_sha256"] == live, "Committed TRAIN inputs differ from live stream")
        # A0 is the pinned T02 comparator. U32 has a different augmentation
        # stream; validate its own per-step source membership in supply.audit.
        stats = w.validate_journals(owned, {**self.policy, "native_sha256": live}, self.horizon, 0)
        require(guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0 and
                set(self.best) == {"MASTER", "EMA"} and self.saved["step"] == self.horizon*21,
                "Invalid U32 closure")
        stats["seconds_this_session"] = monotonic()-start_clock
        write_json_exclusive(self.session/"FINISHED.json", dict(seconds=stats["seconds_this_session"],
                             pool=sha256(self.session/"in/POOL.json"), end=w.sample("close")))
        stats["seconds"] = (sum(r["seconds"] for r in w.lines(owned/"epochs.jsonl")) if self.resuming
                            else stats["seconds_this_session"])
        end = dict(checkpoint=self.saved, val=self.jobs, best=self.best)
        doc = dict(status="TRAIN_COMPLETE", arm="j0", stage=self.stage, seed=42,
                   started_at=self.start_doc["started_at"], finished_at=io.now(), effective_updates=len(rows),
                   val_passes=self.horizon//5*4, TEST=0, amp_skips=0, policy_sha256=digest(self.policy),
                   start_sha256=sha256(owned/"START.json"), endpoint=end, resume_sha256=resume_hash,
                   e2e_endpoints={}, **observed, **stats)
        pin = write_json_exclusive(owned/"DONE.json", doc)["sha256"]
        fsync_directory(owned)
        print("COMPLETE", self.stage, "j0", len(rows), pin, flush=True)


def _scratch(session):
    from tools.pcss_v04 import pilot_run as io
    os.chdir(io.set_scratch(session)/"tmp")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")
    from ultralytics.utils.tal import TaskAlignedAssigner
    original = TaskAlignedAssigner._forward

    def on_gpu(assigner, scores, *args, **kwargs):
        require(scores.is_cuda, "CPU TAL fallback forbidden")
        return original(assigner, scores, *args, **kwargs)

    return patch.object(TaskAlignedAssigner, "_forward", on_gpu)


def probe(cfg, root):
    """Disposable one-update TRAIN gate. No VAL, checkpoint or formal charge."""
    from scripts.pcss_phase6b.b02.isolation import train_io
    tal = _scratch(root)
    guard = train_io(root)
    with guard.scope(), tal:
        run = _Run(cfg, root, root, {})
        run.launch()
        run.ctx.postcheck()
        require(not any(guard.train.events.values()), "Guard events")
        row = run.probe_row
        doc = dict(status="PASS_L1", task="B02", update=run.worker.row_identity(row), identity=run.identity,
                   TEST=0, VAL=0, peak=row["peak_allocated_bytes"], reserved=row["peak_reserved_bytes"],
                   post=run.worker.snapshot(run.adapter, 0))
        print("PASS", write_json_exclusive(root/"L1.json", doc)["sha256"], doc["peak"], flush=True)


def execute(args, policy, owned, session, smoke_done, progress):
    """PCSS Phase 6-compatible single-arm worker for B02 only."""
    start_clock = monotonic()
    require(args.task == "B02" and args.arm == "j0" and args.stage in ("smoke", "formal", "resume")
            and policy["task"] == args.task and policy["arm"] == args.arm, "U32 admission")
    tal = _scratch(session)
    from scripts.pcss_phase6b.engine.evaluation import Validation
    from tools.pcss_phase5.run import approved_val
    from tools.pcss_phase5.eval import frozen_evaluator
    from tools.pcss_v04 import pilot_run as io

    cfg = policy["config"]
    val, val_identity = approved_val(cfg)
    require(frozen_evaluator(val) == val_identity, "Frozen evaluation")
    guard = io.PilotIO(owned, val)
    with guard.scope(), tal:
        run = _Run(cfg, owned, session, progress, args=args, policy=policy, smoke_done=smoke_done)
        run.val_identity = val_identity
        run.validator = Validation(output=owned/"val", scratch=owned/"val_runtime",
                                   frozen=val, guard=guard, bindings=run.sealed)
        run.launch()
        run.finish(guard, start_clock)
