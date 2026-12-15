"""Record native tie permutations. Send only anonymous native-precision scores over authenticated SSH."""
import argparse
import hashlib
import io
from pathlib import Path
import shlex

import numpy as np

from scripts.pcss_phase6b import remote
from .common import ROLES, outdir, read, require, safe, save_json, sha256

NATIVE = """import io,sys,numpy as np
assert np.__version__=='2.3.2'
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as z:
    orders={k:np.argsort(-z[k]).astype('<i4') for k in z.files}
buf=io.BytesIO()
np.savez(buf,**orders)
sys.stdout.buffer.write(buf.getvalue())
"""


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def check(scores, idx):
    require(scores.dtype in (np.dtype('<f4'),np.dtype('<f8')) and scores.ndim==1 and np.isfinite(scores).all()
            and idx.dtype==np.dtype('<i4') and idx.shape==scores.shape
            and np.array_equal(np.sort(idx),np.arange(len(scores)))
            and np.array_equal(scores[idx],scores[np.argsort(-scores)]), "Invalid native confidence permutation")


def capture(root, pin, dest, python):
    require(sha256(safe(root/"DONE.json"))==pin, "DONE binding")
    count=read(root/"DONE.json")["val_passes"]//4
    require(count in (1,40), "Stage")
    arrays, records = {}, {}
    for epoch in range(5,count*5+1,5):
        for role in ROLES:
            key=f"{epoch:03d}_{role}"
            path=safe(root/"predictions"/(key+".npz"))
            with np.load(path,allow_pickle=False) as z:
                scores=np.concatenate([z[f"{i:03d}_conf"] for i in range(154)])
            require(scores.dtype in (np.dtype('<f4'),np.dtype('<f8')) and scores.ndim==1 and len(scores)<=46200,"Score schema")
            arrays[key]=scores
            records[key]=dict(file=sha256(path),scores=sha(scores),n=len(scores))
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    data=remote.remote(shlex.join([python,"-B","-c",NATIVE]),buf.getvalue())
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        require(z.files==list(arrays),"Stream list")
        for key,scores in arrays.items():
            idx=z[key]
            check(scores,idx)
            records[key].update(order=sha(idx),different=int((idx!=np.argsort(-scores)).sum()))
    outdir(dest)
    with (dest/"orders.npz").open("xb") as f:
        f.write(data)
    save_json(dest/"orders.json",dict(done=pin,orders=sha256(dest/"orders.npz"),streams=records,
              local=np.__version__,native="2.3.2",code=hashlib.sha256(NATIVE.encode()).hexdigest()))
    print("orders",len(records),sha256(dest/"orders.json"),flush=True)


def order_for(dest, key, rows, path):
    rec=read(dest/"orders.json")["streams"][key]
    scores=np.concatenate([row["conf"] for row in rows])
    with np.load(safe(dest/"orders.npz"),allow_pickle=False) as z:
        idx=z[key]
    require(rec["file"]==sha256(path) and rec["scores"]==sha(scores) and rec["order"]==sha(idx)
            and rec["n"]==len(scores), "Order receipt")
    check(scores,idx)
    return idx


def validate(dest,pin,count):
    info=read(dest/"orders.json")
    require(info["done"]==pin and info["orders"]==sha256(safe(dest/"orders.npz"))
            and info["code"]==hashlib.sha256(NATIVE.encode()).hexdigest()
            and set(info["streams"])=={f"{e:03d}_{r}" for e in range(5,5*count+1,5) for r in ROLES},
            "Order manifest")
    return dict(orders_sha256=sha256(dest/"orders.json"),native_numpy=info["native"],
                local_numpy=info["local"],tie_positions=sum(x["different"] for x in info["streams"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--done-sha",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--python",required=True)
    a=p.parse_args()
    capture(safe(a.root),a.done_sha,a.out.absolute(),a.python)
