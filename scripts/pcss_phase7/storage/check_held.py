"""No network or disk output. Optional audit of exactly four pinned interrupted journals."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path
import pickle
import tarfile
from unittest import TestCase
from unittest.mock import patch
import zipfile

from . import held as h

fail = TestCase().assertRaises
pin = "b"*64


def row(name, i, raw):
    path = h.PATHS[name]
    return dict(relative=name, member=path[1:], server_path=path, device=2 if path.startswith(h.VOLUME) else 1,
                bytes=len(raw), sha256=h.digest(raw), nlink=1, inode=i+1, uid=0, gid=0, mode="0o600",
                mtime_ns=12345, ctime_ns=12346, allocated_bytes=4096)


def inventory():
    rows = [row(n,i,b"data") for i,n in enumerate(h.PATHS)]
    for r in rows:
        if r["relative"] in h.PINS:
            r["sha256"] = h.PINS[r["relative"]]
    plan = dict(h.envelope(pin),members=rows)
    refs = h.validate(plan,pin)
    assert len(rows)==460 and sum(k.endswith(".pt") for k in refs)==30
    assert sum(k.endswith(".npz") for k in refs)==58 and sum("/val/" in k for k in refs)==261
    assert not any(k.endswith("DONE.json") for k in refs)
    assert not any(h.p00.exclusion(p) for n in h.PATHS for p in n.split("/"))
    for change in [dict(formal_complete=True),dict(release_allowed=True),dict(logged=3072),
                   dict(members=rows[1:]),dict(members=rows+[rows[-1]]),dict(reader_sha256="a"*64)]:
        with fail(ValueError):
            h.validate(dict(plan,**change),pin)
    for change in [dict(sha256="a"*64),dict(device=1),dict(nlink=2),
                   dict(server_path="/foreign/arm"),dict(relative="../unsafe")]:
        altered = deepcopy(plan)
        target = next(r for r in altered["members"] if r["relative"].endswith("E145.pt"))
        target.update(change)
        with fail(ValueError):
            h.validate(altered,pin)
    return refs


def supplies(refs, policy, epochs):
    manifest = policy["manifest"]
    modules = policy["implementation"]["modules"]
    stream = modules["scripts/pcss_phase6b/replay_s/stream.py"]
    prefetch = modules["scripts/pcss_phase6b/engine/prefetch.py"]
    files = {}
    def put(n,doc):
        files[n] = raw = h.encoded(doc)
        refs[n]["sha256"] = h.digest(raw)
        return refs[n]["sha256"]
    put("CLAIM.json",dict(task="B04",arm="j0",budget=h.scope.PIN,assignment=policy["assignment"],
         policy_sha256=h.POLICY,gate=h.SMOKE,trial="smoke02"))
    spec = dict(root=policy["root"],manifest=manifest,arm="j0",seed=42,recipe="A0",
                plan=None,plan_sha=None,probe=False,mode="native",stream=stream)
    for j in range(2):
        root = h.PREFIX+f"run/s0{j+1}/"
        stage = ("formal","resume")[j]
        put(root+"ATTEMPT.json",dict(task="B04",arm="j0",gate=h.SMOKE,stage=stage,
            resume=epochs[114]["checkpoint"]["sha256"] if j else None))
        put(root+"MOUNTS.json",dict(system=h.ROOT+"/formal/j0",checkpoints=h.VOLUME+"/checkpoints",
            stage=stage,system_dev=1,data_dev=2,checkpoint_count=(41,17)[j]))
        for i in range(2):
            spec_pin = put(root+f"in/p{i}/SPEC.json",spec)
    put(root+"HOLD.json",dict(attempted_step=3072,last_committed_step=3071,adamw_calls=0,
                              failure="Nonfinite J1 yolo"))
    folder = root+"in/"
    hist = [dict(epoch=e,reader=((e-1)%5)%2,received=21,consumed=21) for e in range(116,149)]
    hist[-2]["consumed"],hist[-1]["consumed"] = 6,0
    receipts = []
    for i in range(2):
        base = folder+f"p{i}/"
        tickets = [[j["epoch"]-1,21,21] for j in hist if j["reader"]==i]
        worker = put(base+"WORKER.json",dict(spec_sha256=spec_pin,history=tickets,guard=dict(blocked=0)))
        receipts.append(put(base+"STREAM.json",dict(spec_sha256=spec_pin,worker_sha256=worker,
                                                    history=tickets,stream=stream)))
        assert len(files[base+"STREAM.json"])==(1134,833)[i]
    pool = dict(manifest=manifest,seed=42,recipe="A0",arm="j0",plan_sha=None,cancelled=True,
                history=hist,stream_sha256=stream,prefetch_sha256=prefetch,workers=2,last_epoch=200,
                receipts=receipts)
    put(folder+"POOL.json",pool)
    h.sessions(files.__getitem__,policy,epochs,refs)
    for key, val in [("cancelled",False),("workers",1),("receipts",list(reversed(receipts)))]:
        put(folder+"POOL.json",dict(pool,**{key:val}))
        with fail(ValueError):
            h.sessions(files.__getitem__,policy,epochs,refs)
    for i, n in [(-3,20),(-2,5),(-1,1)]:
        altered = deepcopy(pool)
        altered["history"][i]["consumed"] = n
        put(folder+"POOL.json",altered)
        with fail(ValueError):
            h.sessions(files.__getitem__,policy,epochs,refs)


def frames():
    data = {name:name.encode() for name in list(h.PATHS)[:4]}
    members = [row(n,i,b) for i,(n,b) in enumerate(data.items())]
    @contextmanager
    def stable(path,previous):
        assert path.as_posix()==previous["server_path"]
        yield BytesIO(data[previous["relative"]]),previous
    def encoded(start,rows=members):
        stream = BytesIO()
        with patch.object(h.tx,"stable",stable):
            h.tx.send(stream,h.Physical(),rows,start)
        return stream.getvalue()
    raw = encoded(0)
    received = {}
    with fail(EOFError):
        h.decode(BytesIO(raw[:16+int.from_bytes(raw[8:16],"big")+9]),members,0,received.__setitem__)
    assert list(received)==list(data)[:1]
    h.decode(BytesIO(encoded(1)),members,1,received.__setitem__)
    h.decode(BytesIO(encoded(len(data))),members,len(data),received.__setitem__)
    assert received == data
    for change in [dict(sha256="0"*64),dict(member="alien"),dict(bytes=31)]:
        altered = [dict(members[0],**change),*members[1:]]
        with fail(ValueError):
            h.decode(BytesIO(raw),altered,0,received.__setitem__)
    with fail(ValueError):
        h.decode(BytesIO(raw+b"x"),members,0,received.__setitem__)


def recovery():
    buf = BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        keys = ("PCSS_PHASE5_FULL_CHECKPOINT_V1 bindings owner step epoch state ema optimizer "
                "optimizer_names scheduler criterion role_state_sha256 policy scaler backend rng "
                "training_modes ema_modes class_names model_config 0").split()
        z.writestr("archive/data.pkl",pickle.dumps(dict.fromkeys(keys),protocol=4))
        z.writestr("archive/data/0",b"fixture")
        z.writestr("archive/version",b"3")
        z.writestr("archive/byteorder",b"little")
    state = buf.getvalue()
    entry = row(h.PREFIX+"checkpoints/E145.pt",0,state)
    plan = dict(members=[entry])
    package = BytesIO()
    with tarfile.open(mode="w:gz",fileobj=package) as tar:
        info = tarfile.TarInfo(h.SOURCE+"/"+entry["relative"])
        info.size = len(state)
        tar.addfile(info,BytesIO(state))
    @contextmanager
    def stable(_path):
        yield BytesIO(package.getvalue()),{}
    with patch.object(h,"stable",stable):
        with fail(ValueError):
            h.restore_sample(Path("fixture"),plan)
        with patch.object(h,"E145",entry["sha256"]):
            h.restore_sample(Path("fixture"),plan)
            entry["bytes"] += 1
            with fail(ValueError):
                h.restore_sample(Path("fixture"),plan)
    with fail(ValueError):
        h.check_blob(BytesIO(state),dict(entry,sha256="b"*64))


def prediction():
    import numpy as np
    from scripts.pcss_phase6b.engine.evaluation import FIELDS
    name = h.PREFIX+"predictions/145_EMA.npz"
    state = np.array([0],dtype=np.uint8)
    arrays = {f"{i:03d}_{k}":state for i in range(154) for k in FIELDS}
    arrays.update(ap_mask=state,ap_box=state,receipt=np.array('{"example":1}'))
    buf = BytesIO()
    np.savez(buf,**arrays)
    buf.seek(0)
    assert h.check_blob(buf,row(name,0,buf.getvalue())) == {"example":1}
    buf = BytesIO()
    np.savez(buf,receipt=arrays["receipt"])
    buf.seek(0)
    with fail(ValueError):
        h.check_blob(buf,row(name,0,buf.getvalue()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journals",action="store_true")
    args = parser.parse_args()
    refs = inventory()
    frames()
    recovery()
    prediction()
    if args.journals:
        home = Path(os.environ["P7_ARCH"])/"B04/interrupt02/B04"
        def read(name):
            assert name in {h.PREFIX+k for k in ("START.json","POLICY.json","steps.jsonl","epochs.jsonl")}
            return h.load_bytes(home/name)
        policy, _, epochs = h.journals(read)
        with fail(ValueError):
            h.journals(lambda n:read(n)+(b"x" if n.endswith("epochs.jsonl") else b""))
    else:
        policy = dict(manifest="1"*64,root="fixture",assignment=h.scope.TASKS["B04"],
                      implementation=dict(modules={"scripts/pcss_phase6b/replay_s/stream.py":"2"*64,
                                                   "scripts/pcss_phase6b/engine/prefetch.py":"3"*64}))
        epochs = [dict(checkpoint=dict(sha256="4"*64)) for _ in range(146)]
    supplies(refs,policy,epochs)
    print("PASS_HELD_FIXTURES",len(refs),"pinned_journals",args.journals)


if __name__ == "__main__":
    main()
