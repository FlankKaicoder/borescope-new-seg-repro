"""Local synthetic formal receipt test. No SSH, GPU, raw data, real index operations or production output."""
import argparse
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.pcss_phase6b.p00.archive import RUN, digest, encoded, guarded, require, save_once
from . import receive as r
from .inspect_state import inspect, schedule, state_check, tree_hash


def _simulate(folder, order, support, smoke):
    # The formal path is simulated with tiny state mappings. Real ZIP grammar is checked separately on smoke.
    protocol = dict(order=tree_hash(order), arch="nano", coco=r.COCO["nano"])
    student = OrderedDict({"model.0.bn.num_batches_tracked":np.array(0, np.int64),
                           "model.0.conv.weight":np.array([1.], np.float32),
                           "project.weight":np.zeros((384,128,1,1), np.float32)})
    protocol.update(initial=tree_hash(dict(list(student.items())[:2])), initialized_student_sha256=tree_hash(student))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    resources, data, checkpoint = [], {}, {}
    def telemetry(stage, i):
        resources.append(dict(stage=stage, update=i, utc=(start+timedelta(seconds=i)).isoformat(), root_free=9*2**30,
                              data_free=2000, cuda_free=500, cuda_allocated=20, cuda_peak=100, reserved_peak=200))
    telemetry("start", 0)
    telemetry("teacher_complete", 0)
    trace = []
    rng = dict(python=(3, (0,)*625, None), numpy=("MT19937", [0]*624, 1, 0, 0.0),
               cpu=np.zeros(4, np.uint8), cuda=[np.zeros(8, np.uint8)])
    for i in range(2001):
        if i:
            batch = order[i-1]
            row = smoke[i-1] if i <= 3 else dict(update=i, batch_sha256=tree_hash(batch), lr=schedule(i), loss=.5,
                valid_points=int(support[batch].sum()), backbone_grad=.05, projection_grad=.1)
            trace.append(row)
            if i%20 == 0:
                resources.append(row)
            if i*32//668 != (i-1)*32//668:
                telemetry("pass_or_timer", i)
        if i not in r.STEPS:
            continue
        telemetry("checkpoint", i)
        student["model.0.bn.num_batches_tracked"] = np.array(i, np.int64)
        params = [student["model.0.conv.weight"], student["project.weight"]]
        group = dict(params=[0,1], lr=schedule(max(1,i)), betas=(.9, .999), eps=1e-8, weight_decay=.01, amsgrad=False,
                     maximize=False, foreach=False, capturable=False, differentiable=False, fused=False,
                     decoupled_weight_decay=True)
        moments = {j:dict(step=np.array(i,np.float32), exp_avg=p, exp_avg_sq=p) for j,p in enumerate(params)} if i else {}
        obj = dict(protocol=protocol, update=i, sample_order=order, student=student.copy(), rng=rng,
                   optimizer=dict(state=moments, param_groups=[group]), next_lr=schedule(i+1) if i<2000 else None)
        stem = f"state_{i:04d}"
        content = tree_hash(obj)
        checkpoint[stem+".pt"] = obj
        data[stem+".pt"] = content.encode()
        data[stem+".json"] = encoded(dict(update=i, bytes=64, file_sha256=digest(data[stem+".pt"]),
                                            content_sha256=content, identity_sha256=tree_hash(protocol)))
    prefix = dict(list(student.items())[:2])
    packed = dict(format="B05_P4_v1", scope="FINAL", arch="nano", seed=42, updates=2000, prefix_sha256=tree_hash(prefix),
                  source_prefix_sha256=protocol["initial"], state_dict=prefix, coco_sha256=r.COCO["nano"],
                  teacher_sha256=r.TEACHER)
    checkpoint["prefix_final.pt"] = packed
    data["prefix_final.pt"] = tree_hash(packed).encode()
    data["gate.sha256"] = (r.GATE+"\n").encode()
    data["trace.jsonl"] = b"".join((json.dumps(row)+"\n").encode() for row in trace)
    telemetry("complete", 2000)
    transfer = dict(prefix_sha256=tree_hash(prefix), source_prefix_sha256=protocol["initial"], transferred_keys=2,
                    retained_other_tensors=True, restored_p4_exact=True, smoke_excluded=False,
                    transfer_sha256=digest(data["prefix_final.pt"]))
    summary = dict(status="FORMAL_COMPLETE", formal_identifier=r.FORMAL, formal_starts=1,
                   reexecuted_smoke_updates=0, start_update=0, final_update=2000, resume_exact=True,
                   resumed_sha256=None, gate_sha256=r.GATE, state_sha256=content, transfer=transfer,
                   resources=resources[-1], protocol=protocol, trace_sha256=digest(data["trace.jsonl"]),
                   total_seconds=2000, setup_seconds=10, update_loop_seconds=1980)
    data["summary.json"] = encoded(summary)
    data["protocol.json"] = encoded(protocol)
    pin = digest(data["summary.json"])
    data["log/job.log"] = ("\n".join(json.dumps(row) for row in resources)+"\nFORMAL_COMPLETE "+pin+"\n").encode()
    data["log/start"] = start.isoformat().encode()
    data["log/end"] = (start+timedelta(seconds=2001)).isoformat().encode()
    data["log/exit"] = b"0\n"
    gate = dict(protocol=protocol, transfer=dict(transferred_keys=2))
    simulated = (gate, order, support, smoke)
    job = "b05_simulation"
    with patch.dict(r.os.environ, {"P6_REMOTE": r.ROOT}):
        _, paths = r._source(job, pin)
        source = {p:data[name] for p, name in zip(paths, r.MEMBERS, strict=True)}
        def read_block(command):
            if "tar -cf - -- " in command:
                stream = io.BytesIO()
                with tarfile.open(fileobj=stream, mode="w") as tar:
                    for name in command.split("tar -cf - -- ")[1].split():
                        member = tarfile.TarInfo(name)
                        member.size = len(source[name])
                        tar.addfile(member, io.BytesIO(source[name]))
                return stream.getvalue()
            return ("".join(f"{len(x)}\n" for x in source.values()) +
                    "".join(f"{digest(x)}  {name}\n" for name,x in source.items())).encode()

        with patch.object(r.remote, "run", side_effect=read_block):
            for _ in range(2):
                r._collect(folder, job, pin)
    with patch.object(r, "inspect", side_effect=lambda path: checkpoint[path.name].copy()):
        receipt, report = r.verify(folder, pin, job, r.GATE, simulated)
        require(report["steps"] == 2000 and report["files"] == 51 and receipt["status"] == "PASS", "Coverage")
        def rejected(fn):
            try:
                fn()
            except ValueError:
                return
            raise AssertionError("Unexpected acceptance")
        rejected(lambda: r.verify(folder, "a"*64, job, r.GATE, simulated))
        changed = deepcopy(trace)
        changed[450]["update"] += 1
        rejected(lambda: r._trace(b"".join((json.dumps(x)+"\n").encode() for x in changed), order,support,smoke))
        altered = dict(summary, resources=dict(resources[-1], root_free=1))
        rejected(lambda: r._resources(folder/"log",altered,pin,trace))
        checkpoint["state_0200.pt"]["update"] = 300
        rejected(lambda: r.verify(folder, pin, job, r.GATE, simulated))
        before = data["summary.json"]
        resumed = encoded(dict(summary, start_update=100, resumed_sha256="a"*64))
        (folder/"summary.json").write_bytes(resumed)
        rejected(lambda: r.verify(folder, pin, job, r.GATE, simulated))
        (folder/"summary.json").write_bytes(before)
        save_once(folder/"extra.json", b"{}")
        rejected(lambda: r.verify(folder, pin, job, r.GATE, simulated))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-root", type=Path, required=True)
    root = cli.parse_args().index_root
    smoke_dir = root/RUN/"b05/distill_smoke_01"
    gate, order, support, smoke = r._gate(smoke_dir, r.GATE, root/r.PHASE6A)
    full = inspect(smoke_dir/"state_0002.pt")
    transfer = inspect(smoke_dir/"smoke_prefix_only.pt")
    meta = json.loads(r._read(smoke_dir/"state_0002.json"))
    require(tree_hash(full) == meta["content_sha256"] and tree_hash(full["protocol"]) == meta["identity_sha256"]
            and tree_hash(transfer["state_dict"]) == gate["transfer"]["prefix_sha256"]
            and digest(r._read(smoke_dir/"smoke_prefix_only.pt")) == gate["transfer"]["transfer_sha256"]
            and digest(r._read(smoke_dir/"state_0002.pt")) == meta["file_sha256"], "Smoke inspection")
    state_check(full, gate["protocol"], order, 2)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve(strict=True)
        guarded(folder, True)
        _simulate(folder/"synthetic",order,support,smoke)
    print("PASS historical smoke ZIP/CRC and state hashes, simulated 51 members, 2000 updates, 21 states")


if __name__ == "__main__":
    main()
