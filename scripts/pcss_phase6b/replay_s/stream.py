"""Serve the sealed TRAIN replay from an isolated CPU process through a bounded private pipe."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.exp18 import data
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .ledger import read_epoch, read_manifest, verified
from .produce import BASE, check_environment, packets, plan_rows
from .runtime import worker

MODULE = "scripts.pcss_phase6b.replay_s.stream"
ARMS = ("j0", "j1", "pcss")
AUX = ("normal_images", "boxes_a", "boxes_n", "target", "foreground_class")
LIMIT = 2**20


def _send(pipe, message):
    line = json.dumps(message, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
    require(len(line) < LIMIT, "Control frame too large")
    pipe.write(line)
    pipe.flush()


def _read(pipe):
    line = pipe.readline(LIMIT)
    require(line.endswith(b"\n") and len(line) < LIMIT, "Incomplete control frame, check CPU.log")
    return json.loads(line)


def _region_digest(regions):
    if regions is None:
        return None
    return digest({k:v.tolist() if hasattr(v, "tolist") else v for k,v in vars(regions).items()})


def _frame(packet, raw, pipe):
    """Send CPU tensors only as bounded typed bytes. No pickle, IPC files or shared CUDA state."""
    batch = packet["native_batch"]
    values = {k:batch[k] for k in data.SIX_TENSORS}
    if packet["auxiliary"] is not None:
        require(set(packet["auxiliary"]) == set(AUX), "PCSS fields changed")
        values.update(packet["auxiliary"])
    buffers, infos = {}, {}
    for key, tensor in values.items():
        if tensor is None:
            require(key == "normal_images", "Missing tensor")
            infos[key] = None
            continue
        require(tensor.device.type == "cpu" and not tensor.requires_grad, "CPU input only")
        array = tensor.detach().contiguous().numpy()
        view = memoryview(array.reshape(-1)).cast("B")
        buffers[key] = view
        infos[key] = [array.dtype.str, list(array.shape), hashlib.sha256(view).hexdigest()]
    meta = {k:packet[k] for k in ("groups", "evidence", "source_step", "selected_class_exposures", "replay_evidence")}
    envelope = dict(kind="batch", packet=meta, row_sha256=raw["row_sha256"],
                    names=list(map(str,batch["im_file"])), regions=_region_digest(packet["regions"]), tensors=infos)
    _send(pipe, envelope)
    for view in buffers.values():
        require(pipe.write(view) == len(view), "Incomplete tensor write")
    pipe.flush()


def _receive(pipe, row, arm, plan):
    import numpy as np
    import torch
    from tools.exp15.regions import inspect_regions

    head = _read(pipe)
    require(head["kind"] == "batch" and head["row_sha256"] == digest(row), "Wrong replay row")
    tensors = {}
    expected = (*data.SIX_TENSORS, *(AUX if arm == "pcss" else ()))
    require(tuple(head["tensors"]) == expected, "Unexpected wire schema")
    total = 0
    for name, info in head["tensors"].items():
        if info is None:
            require(name == "normal_images", "Missing CPU tensor")
            tensors[name] = None
            continue
        code, shape, pin = info
        require(code in {"|u1", "|i1", "|b1", "<i2", "<i4", "<i8", "<f2", "<f4", "<f8"}
                and 1 <= len(shape) <= 4 and all(type(s) is int and 0 <= s <= 65536 for s in shape), "Unsafe tensor")
        size = np.dtype(code).itemsize * math.prod(shape)
        total += size
        require(total <= 256*1024**2, "Tensor budget")
        buf = bytearray(size)
        require(pipe.readinto(buf) == len(buf) and hashlib.sha256(buf).hexdigest() == pin, "Tensor SHA")
        tensors[name] = torch.from_numpy(np.frombuffer(buf, dtype=code).reshape(shape))

    packet = head["packet"]
    evidence, native, selected = packet["evidence"], row["native"], packet["selected_class_exposures"]
    batch = {k:tensors[k] for k in data.SIX_TENSORS}
    batch["im_file"] = tuple(head["names"])
    require(data.native_batch_digest(batch) == evidence["native_batch_sha256"] == native["augmented_tensors_sha256"]
            and packet["replay_evidence"]["native"] == native and packet["source_step"] == native["step"]
            and evidence["replay_trace_sha256"] == row["trace_sha256"] and len(head["names"]) == native["images"]
            and list(batch["img"].shape) == [native["images"],3,640,640] and batch["img"].dtype == torch.uint8
            and len(selected) == 6 and all(type(c) is int and c>=0 for c in selected), "TRAIN packet identity")
    packet["native_batch"] = batch
    packet["regions"] = inspect_regions(batch, packet["groups"]) if arm != "j0" else None
    require(head["regions"] == _region_digest(packet["regions"]), "SupCon region identity")
    packet["auxiliary"] = None
    if arm == "pcss":
        from tools.pcss_phase2.runtime import branch_exposures

        aux = packet["auxiliary"] = {k:tensors[k] for k in AUX}
        evidence["decoder_class_counts"] = {int(k):v for k,v in evidence["decoder_class_counts"].items()}
        frozen = row["b04"]
        normal = aux["normal_images"]
        require((0 if normal is None else len(normal)) == evidence["normal_image_count"] == frozen["slots"]
                and (normal is None or (normal.dtype == torch.float32 and list(normal.shape[1:]) == [3,640,640]))
                and sum(selected) == len(frozen["historical"]) == len(aux["target"]), "N/ROI budget")
        for k in ("target", "boxes_a", "boxes_n"):
            require(data.tensor_summary(aux[k])["bytes_sha256"] == evidence[k+"_bytes_sha256"], "ROI tensor")
        if plan:
            require(plan["b04_sha256"] == row["b04_sha256"] and plan["step"] == native["step"]
                    and plan["classes"] == selected[:5]+[0]+selected[5:]
                    and [data.tensor_summary(t)["bytes_sha256"] for t in aux["target"]] == plan["target_sha256"],
                    "Strict exposure or target mismatch")
        else:
            require(evidence["matching_sha256"] == frozen["matching"]
                    and evidence["target_bytes_sha256"] == frozen["target"], "Baseline exposure drift")
        branch_exposures(aux, evidence, selected)
    else:
        require(not any(selected) and evidence["matching_sha256"] is None, "Native packet acquired PCSS")
    return packet, selected


def _config(root, pin, arm, plan, plan_sha, probe):
    require(arm in ARMS and (plan is None) == (plan_sha is None) and (not plan or arm == "pcss"),
            "Arm and strict plan must agree")
    header = read_manifest(root, pin, full=not probe)
    spec = dict(root=str(Path(root).absolute()), manifest=pin, seed=header["seed"], recipe=header["recipe"],
                arm=arm, plan=str(Path(plan).absolute()) if plan else None, plan_sha=plan_sha, probe=probe,
                mode="strict" if plan else ("baseline" if arm=="pcss" else "native"), stream=sha256(__file__))
    return header, spec


def _work(out, pin):
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2,1)
    spec = json.loads(verified(out, "SPEC.json", pin).read_bytes())
    _, expected = _config(spec["root"], spec["manifest"], spec["arm"], spec["plan"], spec["plan_sha"], spec["probe"])
    require(spec == expected and out.is_relative_to(BASE), "CPU spec")
    check_environment(spec["seed"])
    history = []
    with worker(out, spec["seed"], spec["recipe"], auxiliary=spec["arm"]=="pcss") as state:
        from tools.pcss_phase5.packets import prepared_packet

        _send(channel, ["ready", pin])
        while True:
            command = _read(sys.stdin.buffer)
            if command == "stop":
                break
            epoch, count = command
            require(0 <= epoch < 200 and (not spec["probe"] or epoch==0) and count in (1,21), "Epoch request")
            iterator = packets(state, Path(spec["root"]), spec["manifest"], epoch, spec["mode"],
                               plan=spec["plan"], plan_sha=spec["plan_sha"])
            n = 0
            try:
                while n < count:
                    if n:
                        ack = _read(sys.stdin.buffer)
                        if ack == "cancel":
                            break
                        require(ack == "next", "Unknown request")
                    raw = next(iterator)
                    packet, selected = prepared_packet(raw, spec["arm"], state.context.index)
                    _frame(packet, raw, channel)
                    del raw, packet, selected
                    n += 1
                if n == 21:
                    require(next(iterator, None) is None, "Extra source step")
            finally:
                iterator.close()
            if spec["arm"] != "pcss":
                require(not state.assets.decodes["N"], "Native control touched N")
            require(not any(state.guard.events.values()), "TRAIN scope")
            history.append([epoch, count, n])
            _send(channel, ["end", history[-1]])
    receipt = dict(spec_sha256=pin, history=history, guard=dict(state.guard.events))
    stamp = write_json_exclusive(out / "WORKER.json", receipt)["sha256"]
    _send(channel, ["stopped", stamp])
    channel.close()


class ReplayStream:
    """Exclusive CPU replay. Each yielded (packet, selected) can go straight to Phase 5 runtime."""

    def __init__(self, root, manifest_sha256, out, arm, *, plan=None, plan_sha=None, probe=False):
        self.header, self.spec = _config(root, manifest_sha256, arm, plan, plan_sha, probe)
        self.out = Path(out).absolute()
        self.root, self.pin = Path(self.spec["root"]), manifest_sha256
        self.child = self.active = None
        self.history = []
        self.failed = False

    def __enter__(self):
        from . import produce
        from scripts.pcss_phase6b.b02 import observer
        from scripts.pcss_phase6b.b04 import adapter

        out = self.out
        require(out.is_relative_to(BASE) and out.resolve() == out and out != BASE and out.parent.is_dir()
                and not out.is_relative_to(self.root) and (not self.spec["plan"] or not out.is_relative_to(self.spec["plan"]))
                and len(os.fsencode(out / "ipc")) <= 82, "Fresh, short path under the current run required")
        out.mkdir(exist_ok=False)
        self.spec_pin = write_json_exclusive(out / "SPEC.json", self.spec)["sha256"]
        paths = [Path(p).resolve().parents[3] for p in (__file__,produce.__file__,observer.__file__,adapter.__file__)]
        paths.append(Path(data.__file__).resolve().parents[2])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED=str(self.spec["seed"]),
                   PYTHONPATH=os.pathsep.join(dict.fromkeys(str(p) for p in paths)),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        args = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(out), self.spec_pin]
        with (out / "CPU.log").open("xb") as log:
            self.child = subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        try:
            require(_read(self.child.stdout) == ["ready", self.spec_pin], "Wrong CPU worker")
        except BaseException:
            self._reap()
            raise
        return self

    def _reap(self):
        proc, self.child = self.child, None
        proc.stdin.close()
        proc.stdout.close()
        try:
            return proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise

    def _finish(self, ticket):
        require(ticket is self.active, "Stale cursor")
        if ticket[2] < ticket[1]:
            _send(self.child.stdin, "cancel")
        require(_read(self.child.stdout) == ["end", ticket], "CPU epoch incomplete")
        self.history.append(list(ticket))
        self.active = None

    def _iterate(self, epoch, count):
        require(self.child and not self.failed and self.active is None, "Replay cursor is not ready")
        require(type(epoch) is int and 0 <= epoch < 200 and (not self.spec["probe"] or epoch == 0), "Epoch is zero-based")
        rows = read_epoch(self.root, self.pin, epoch)
        spec = self.spec
        plans = plan_rows(spec["plan"], spec["plan_sha"], epoch, self.header, self.pin) if spec["plan"] else [None]*21
        ticket = self.active = [epoch, count, 0]
        try:
            _send(self.child.stdin, [epoch, count])
            for i in range(count):
                require(ticket is self.active, "Closed epoch")
                if i:
                    _send(self.child.stdin, "next")
                pair = _receive(self.child.stdout, rows[i], spec["arm"], plans[i])
                ticket[2] += 1
                if ticket[2] == count:
                    self._finish(ticket)
                yield pair
                del pair
        except GeneratorExit:
            if ticket is self.active:
                self._finish(ticket)
            raise
        except BaseException:
            self.failed = True
            raise

    def epoch(self, epoch0):
        """One fresh loader, 21 steps. Breaking early is audited as partial consumption."""
        return self._iterate(epoch0, 21)

    def first_batch(self, epoch0):
        """One fresh loader for independent restore checks, e.g. epoch0=5 produces U106 only."""
        pair, = self._iterate(epoch0, 1)
        return pair

    def close(self):
        if self.child is None:
            return
        try:
            require(not self.failed, "Replay stream failed earlier")
            if self.active is not None:
                self._finish(self.active)
            _send(self.child.stdin, "stop")
            status, pin = _read(self.child.stdout)
            doc = json.loads(verified(self.out, "WORKER.json", pin).read_bytes())
            require(status == "stopped" and doc["history"] == self.history and doc["spec_sha256"] == self.spec_pin
                    and not any(doc["guard"].values()), "CPU worker shutdown")
        finally:
            self.active = None
            code = self._reap()
        require(code == 0, "CPU replay worker exit")
        write_json_exclusive(self.out / "STREAM.json", dict(spec_sha256=self.spec_pin,
                             worker_sha256=pin, history=self.history, stream=self.spec["stream"]))

    def __exit__(self, exc_type, exc_value, traceback):
        if self.failed:
            self.active = None
            if self.child:
                self._reap()
            require(exc_type is not None, "A failed replay cannot continue")
        else:
            self.close()


def main():
    if sys.argv[1:2] == ["--worker"]:
        _work(Path(sys.argv[2]), sys.argv[3])
        return
    parser = argparse.ArgumentParser(description="CPU-only transport verification, no model")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--epoch", type=int, default=1, help="one-based for CLI only")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha")
    parser.add_argument("--probe", action="store_true", help="E1 preview using a partial source ledger")
    parser.add_argument("--first", action="store_true", help="read only the first batch, using a fresh loader")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU verification")
    import torch
    torch.set_num_threads(1)
    rows = []
    start = time.monotonic()
    with ReplayStream(args.root, args.manifest, args.out, args.arm,
                      plan=args.plan, plan_sha=args.plan_sha, probe=args.probe) as reader:
        before = data.cpu_rng_snapshot()
        ep = args.epoch-1
        batches = [reader.first_batch(ep)] if args.first else reader.epoch(ep)
        for packet, selected in batches:
            e = packet["evidence"]
            rows.append([e["native_batch_sha256"], e["replay_trace_sha256"], e["normal_replay_sha256"],
                         e["target_bytes_sha256"], sum(selected), e.get("normal_image_count",0)])
            del packet
        require(data.cpu_rng_equal(before, data.cpu_rng_snapshot()) and len(rows)==(1 if args.first else 21),
                "Parent RNG or packet count differs")
    result = dict(arm=args.arm, epoch=args.epoch, manifest=args.manifest, steps=len(rows),
                  native_digest=digest([r[:2] for r in rows]), auxiliary_digest=digest([[r[3],r[2],*r[4:]] for r in rows]),
                  slots=sum(r[5] for r in rows), roi=sum(r[4] for r in rows),
                  seconds=round(time.monotonic()-start,2), parent_rng_unchanged=True)
    write_json_exclusive(args.out / "CHECKED.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
