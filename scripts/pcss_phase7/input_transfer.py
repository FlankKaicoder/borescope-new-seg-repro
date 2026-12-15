"""Only pinned TRAIN diagnostics, never user paths or new source datasets."""
import json
import os
import re
from pathlib import Path
import time
from scripts.pcss_phase6b.remote import remote
from scripts.pcss_phase6b.p00.archive import digest,load_bytes,require,save_once,encoded
from .preflight import P7,PY
from .stages.inputs import CHECKPOINTS

INPUTS={
    "a01_states":("a01/states01","spec.json","de59635bb7389374fc27f8b8f3752ccf148a2949cc60f31cf0c32ff39bb9d58f"),
    "a02_states":("a02_full","spec.json","a4e61894c98c3cf4d952ec0f0d5ee53c6c0b155cdf365eedd810d5e89bd7fd6b"),
    "a03_input":("a03","QUALIFICATION.json","d6d5dee5e3d1e7f9fdbed0d0ac039fe1876982ef1344f9665b11e0436ca1a0ab")}

RECEIVER="""
import hashlib,sys,os,shutil
from pathlib import Path
name,pin,size=sys.argv[1:]
path=Path.cwd()/name
if path.resolve()!=path or path.is_symlink():raise RuntimeError("Unsafe path")
path.parent.mkdir(exist_ok=True)
def check(p):
 if not p.is_file() or p.stat().st_nlink!=1 or p.stat().st_size!=int(size):return False
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==pin
if len(sys.argv)==4 and os.getenv("STATUS_ONLY")=="1":
 if path.exists() and not check(path):raise RuntimeError("Existing diagnostic differs")
 print("OK" if path.exists() else "MISSING")
else:
 if path.exists() or shutil.disk_usage(path.parent).free<11*2**30+int(size):raise RuntimeError("State or capacity")
 staging=path.with_suffix(".new_"+os.urandom(8).hex())
 with staging.open("xb") as out:
  shutil.copyfileobj(sys.stdin.buffer,out,2**20)
  out.flush()
  os.fsync(out.fileno())
 if not check(staging):raise RuntimeError("Transfer hash")
 os.link(staging,path)
 staging.unlink()
 if not check(path):raise RuntimeError("Publication mismatch")
 print("OK")
"""


def materialize(group):
    import shlex
    base=Path(os.environ["P7_ARCH"])
    src,filename,pin=INPUTS[group]
    raw=load_bytes(base/src/filename)
    require(digest(raw)==pin,"Unexpected specification")
    rows={filename:pin}
    if filename=="spec.json":
        states=json.loads(raw)["states"]
        require((group=="a02_states" and states==CHECKPOINTS) or (group=="a01_states" and len(states)==4),
                "State population")
        require(all(re.fullmatch(r"(?:H[012]|T0[245678])/E[0-9]{3}\.pt",key) for key in states),"State key")
        rows.update(states)
    root=P7+"/"+group
    for name,sha in rows.items():
        data=load_bytes(base/src/name)
        require(digest(data)==sha,"Unexpected TRAIN diagnostic")
        start=(f'set -eu; umask 077; test ! -L {root}; mkdir -p {root}; cd {root}; test "$PWD" = "$(pwd -P)"; ')
        cmd=shlex.join([PY,"-B","-c",RECEIVER,name,sha,str(len(data))])
        for i in range(4):
            try:
                if remote(start+"STATUS_ONLY=1 "+cmd).strip()==b"OK":
                    break
                require(remote(start+cmd,data).strip()==b"OK","Unconfirmed copy")
                break
            except RuntimeError:
                if i==3:
                    raise
                time.sleep(3+i)
        print(group,name,len(data),flush=True)
    save_once(base/(group+"_sent.json"),encoded(rows))


if __name__=="__main__":
    for group in ("a03_input","a01_states","a02_states"):
        materialize(group)
