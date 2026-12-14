"""Read-only Linux qualification of one closed B06 GCC PCH, with no remote or cleanup entry point.

inspect_one(job) returns an immutable-by-comparison JSON row or raises ValueError.
Call again and require exact equality before acting. The caller owns process/GPU
checks, concurrent-run exclusion, the cross-job inode/prefix checks and archiving.
"""
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import SimpleNamespace

from scripts.pcss_storage_r3.supplement_pch import METHOD, REMOTE_ASSERTIONS, STEM, TAIL


ROOT = "/root/p6final_20261214"
PYTHON = "/root/p5env_y26_seed42_20261210/.venv/bin/python"
P5 = "/root/p5h200_y26_seed42_20261210_r3/source"
PEAKS = {f"b06_peak_{seed}_{step}_01": (seed, step, roi, slots)
         for seed, step, roi, slots in ((42,355,None,16), (42,2129,25,None),
                                       (142,901,22,None), (142,1157,None,16))}
DIAGNOSTICS = {"b06_native03":"native", "b06_native04":"native", "b06_native05":"native",
               "b06_dense03":"dense", "b06_p205":"p2", "b06_small05":"small"}
JOBS = (*PEAKS, *DIAGNOSTICS)
# Peak identities pinned by b04.peak_check. No replay files are needed here.
NATIVE = {42:"65f44b4939fd73293764f6887c32923ebfa2c6753d5b9215ecd350e05d47d4fc",
          142:"f2bf99c503f213045d4acc0e1109d5357bba40e72ea35d7d1c2b1f8ac4ccc6a2"}
PLAN = {42:"2e0230544cc6e958606a73f315af5fa39acf5be0ef7e72717ced207585c3d433",
        142:"532bacb5e78b1bfd2f68707d484775eda88c200cbd46cae22b3ecdaaa4475c56"}
PREFIX = "e485da55701013052c6a8c248e216355d73a5e4c7e1178510deb944eeb4baad6"
PEAK_CODE = "bf16904488e0efe86d0393bf52ad179f7058819c34837043375b05f464afc26c"
ASSERTIONS = "448e041e340753b20e6f603452b14ead52054107eb67ab48f5af3b279b4030ad"
HEADER = b"#include <torch/csrc/inductor/cpp_prefix.h>\n"
SECOND = 10**9


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _r3():
    # Only the fixed assertion library. Never evaluate the stage/stream programs.
    _check(_sha(REMOTE_ASSERTIONS.encode()) == ASSERTIONS
           and STEM == "cylmy3yysf67n6jehyxeyrjk723cprcekhspzm54t5oiduzm5ejy"
           and TAIL == f"runtime/tmp/torchinductor_root/precompiled_headers/{STEM}.h.gch", "R3 source changed")
    namespace = {}
    exec(compile(REMOTE_ASSERTIONS, "<pinned-r3-assertions>", "exec"), namespace)
    return SimpleNamespace(**{k:namespace[k] for k in ("regular","stamp","exact_open","fiemap")})


def _stable(r3, p, size_limit=16*2**20):
    meta = r3.stamp(r3.regular(p))
    _check(meta["bytes"] <= size_limit, "Unexpected metadata size")
    with r3.exact_open(p) as f:
        _check(r3.stamp(os.fstat(f.fileno())) == meta, "Descriptor changed")
        raw = f.read(size_limit+1)
        _check(len(raw) == meta["bytes"] and r3.stamp(os.fstat(f.fileno())) == meta, "Read changed")
    _check(meta == r3.stamp(r3.regular(p)), "Path changed")
    return raw, dict(meta, server_path=str(p), sha256=_sha(raw))


def _producer(r3):
    """Current generation environment only. The original argv was not recorded."""
    torch = Path(importlib.util.find_spec("torch").origin).resolve(strict=True).parent
    distribution = importlib.metadata.distribution("torch")
    _check(torch.name == "torch" and torch.parent.name == "site-packages"
           and distribution.locate_file("torch").resolve(strict=True) == torch, "Unexpected torch origin")
    names = ("_inductor/codecache.py", "_inductor/cpp_builder.py", "_inductor/runtime/cache_dir_utils.py",
             "include/torch/csrc/inductor/cpp_prefix.h")
    texts = [_stable(r3, torch/name)[0] for name in names]
    _check(all(k in texts[0] for k in (b"def _precompile_header(", b"def _get_cpp_prefix_header(",
           b'os.path.join(default_cache_dir(), "precompiled_headers")', b"preprocessor_hash", b"get_compiler_version_info",
           b"CppTorchDeviceOptions(**compile_command, precompiling=True)", b"_worker_compile_cpp("))
           and all(k in texts[1] for k in (b'not is_gcc() else ".gch"', b"-x c++-header"))
           and all(k in texts[2] for k in (b"tempfile.gettempdir()", b'"torchinductor_" + sanitized_username'))
           and texts[3], "Torch compiler producer changed")
    source = Path(P5)/"tools/pcss_v04/pilot_run.py"
    launch, launcher = _stable(r3, source)
    _check(all(key in launch for key in (b"def set_scratch(arm_root):", b'scratch = arm_root / "runtime"',
           b'"TMPDIR": "tmp"', b'tempfile.tempdir = str(scratch / "tmp")')), "Unexpected scratch layout")
    cc = Path("/usr/bin/g++").resolve(strict=True)
    _check(cc.parent == Path("/usr/bin") and "g++" in cc.name, "Unexpected compiler path")
    compiler = _stable(r3, cc, 64*2**20)[1]
    _check(compiler["uid"] == 0 and not int(compiler["mode"],8) & 0o022, "Unsafe compiler")
    version = subprocess.check_output([str(cc), "-dumpfullversion"], text=True, timeout=10).strip()
    _check(re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version)
           and Path("/usr/bin/g++").resolve(strict=True) == cc
           and _stable(r3, cc, 64*2**20)[1] == compiler, "Unstable GCC")
    return dict(torch_version=distribution.version, torch_package=str(torch), python=PYTHON, python_version=sys.version,
                cpp_prefix="torch/csrc/inductor/cpp_prefix.h", cache_key=STEM, launcher_sha256=launcher["sha256"],
                launcher=str(source), generator_hashes={str(torch/n):_sha(t) for n,t in zip(names,texts,strict=True)},
                gcc_path=str(cc), gcc_sha256=compiler["sha256"], gcc_version=version,
                cache_key_inputs=["include text","compile command","preprocessed header","compiler version"],
                historical_argv_directly_logged=False, assertions_sha256=ASSERTIONS)


def _terminal(job, doc, lines):
    _check(doc["optimizer_steps"] == 0 and lines, "Not a completed zero-update job")
    if job in PEAKS:
        seed, step, k, n = PEAKS[job]
        request, m, model = doc["input"], doc["measurement"], doc["identity"]
        _check(doc["status"] == "PASS_L1_PEAK_ONLY" and doc["model_epoch"] == doc["model_updates"] ==
               doc["VAL"] == doc["TEST"] == 0 and doc["restored"] is True and doc["formal_training_approved"] is False
               and doc["probe_code_sha256"] == PEAK_CODE and request["seed"] == seed == model["seed"] == model["decoder_seed"]
               and request["step"] == step and request["recipe"] == model["recipe"] == "A0"
               and model["prefix"]["transfer_sha256"] == PREFIX and model["pcss_weight"] == 24
               and request["source_manifest_sha256"] == NATIVE[seed] and request["plan_sha256"] == PLAN[seed]
               and request["slots"] == m["actual_slots"] and request["rois"] == m["actual_rois"]
               and (n is None or request["slots"] == n) and (k is None or request["rois"] == k)
               and 0 < m["peak_allocated_bytes"] <= m["peak_reserved_bytes"] < m["device_bytes"],
               "Peak terminal identity or counters differ")
        tail = [doc["status"],str(step),str(m["peak_allocated_bytes"]),str(m["peak_reserved_bytes"])]
        events = doc["guard"]
    else:
        obs = doc["observations"]
        _check(doc["name"] == DIAGNOSTICS[job] and doc["status"] == "PASS_L1"
               and [(r["arm"],r["step"]) for r in obs] == [(a,s) for a in ("j0","pcss") for s in (13,21,355,2129)]
               and all(r.get("status","PASS") == "PASS" and r["peak_allocated"] > 0 for r in obs),
               "B06 job or terminal observations differ")
        tail, events = [doc["status"]], doc["events"]
    _check(events and events["blocked_TEST"] == 0 and not any(events.values())
           and lines[-1].split() == tail and sum(s.startswith("PASS_L1") for s in lines) == 1,
           "Scope violation or missing terminal log")


def _locks(records):
    keys = {(os.major(r["device"]),os.minor(r["device"]),r["inode"]) for r in records}
    _check(len(keys) == 3, "Aliased header or lock")
    for line in Path("/proc/locks").read_text().splitlines():
        addresses = re.findall(r"\b([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9]+)\b", line)
        _check(addresses, "Unrecognized kernel lock record")
        for major, minor, inode in addresses:
            _check((int(major,16),int(minor,16),int(inode)) not in keys, "Active PCH lock")


def _layout(run, path, lock):
    _check(not os.path.lexists(run/"HOLD.json") and not os.path.lexists(run/"FAILED.json"), "Unresolved job")
    _check(sorted(p.name for p in path.parent.iterdir()) == sorted([STEM+".h",STEM+".h.gch","locks"])
           and [p.name for p in lock.parent.iterdir()] == [lock.name], "Unexpected PCH directory")


def _inspect(job):
    _check(type(job) is str and job in JOBS, "Job outside closed L1 allowlist")
    _check(sys.platform == "linux" and sys.executable == PYTHON and sys.dont_write_bytecode
           and sys.prefix == str(Path(PYTHON).parents[1]), "Run with the isolated Phase 5 Python and -B")
    r3 = _r3()
    root = Path(ROOT)
    run = root/(job.replace("b06_peak_", "pcss_peak_") if job in PEAKS else job)
    logs = root/("log_"+job)
    done = run/("PEAK.json" if job in PEAKS else "RESULT.json")
    path = run/TAIL
    sibling, lock = path.with_suffix(""), path.parent/"locks"/(STEM+".lock")
    dev = Path("/").stat().st_dev
    directories = {}
    for p in (root.parent,root,logs,run,run/"runtime",run/"runtime/tmp",path.parent.parent,path.parent,lock.parent):
        st = p.lstat()
        _check(stat.S_ISDIR(st.st_mode) and st.st_dev == dev and st.st_uid == 0
               and p.resolve(strict=True) == p, "Untrusted directory")
        # Exclude unrelated directory times such as ROOT/log_<other> creation.
        directories[p] = (st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_gid)
    _layout(run,path,lock)
    evidence, raw = {}, {}
    for p in (done, *(logs/n for n in ("start","end","exit","job.log")), sibling, lock):
        raw[p], evidence[p] = _stable(r3,p)
        row = evidence[p]
        _check(row["device"] == dev and row["nlink"] == 1 and row["uid"] == 0, "Unexpected auxiliary identity")
    _check(raw[logs/"exit"].strip() == b"0" and raw[sibling] == HEADER and raw[lock] == b"", "Exit, header or lock")
    doc = json.loads(raw[done])
    _terminal(job,doc,raw[logs/"job.log"].decode().splitlines())
    start, end = (datetime.fromisoformat(raw[logs/key].decode().strip()) for key in ("start","end"))
    _check(start.utcoffset() is not None and end.utcoffset() is not None and start <= end
           and start.microsecond == end.microsecond == 0, "Supervisor clock")
    lo, hi = int(start.timestamp())*SECOND, (int(end.timestamp())+1)*SECOND
    initial = r3.stamp(r3.regular(path))
    _check(initial["device"] == dev and initial["nlink"] == 1 and initial["bytes"] == 115198612
           and initial["allocated_bytes"] == 115200000 and initial["mode"] == "0o600" and initial["uid"] == 0,
           "PCH file identity or block allocation")
    # The wrapper clock uses whole seconds. The terminal file gives a finer upper bound.
    finish = evidence[done]["mtime_ns"]
    _check(lo <= finish < hi and lo <= evidence[logs/"job.log"]["mtime_ns"] < hi
           and all(lo <= r["mtime_ns"] <= finish for r in (initial,evidence[sibling],evidence[lock])),
           "PCH or terminal outside job lifetime")
    trio = (initial,evidence[sibling],evidence[lock])
    _locks(trio)
    producer = _producer(r3)
    with r3.exact_open(path) as f:
        _check(r3.stamp(os.fstat(f.fileno())) == initial, "PCH descriptor mismatch")
        prefix = f.read(24)
        _check(len(prefix) == 24 and prefix[:8] == b"gpch+014", "Unexpected GCC PCH")
        f.seek(0)
        hash_value = hashlib.file_digest(f,"sha256").hexdigest()
        extents = r3.fiemap(f,initial["allocated_bytes"])
        frag = subprocess.check_output(["/usr/sbin/filefrag","-v",str(path)],text=True,timeout=10)
        parts = re.findall(r"^\s*\d+:\s*.*$",frag,re.M)
        _check(parts and not re.search(r"shared|delalloc|unknown|unwritten|inline",frag,re.I)
               and r3.stamp(os.fstat(f.fileno())) == initial, "Unexpected physical allocation or PCH change")
    for folder, identity in directories.items():
        st = folder.lstat()
        _check(identity == (st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_gid), "Directory replaced")
    _layout(run,path,lock)
    for leaf, meta in evidence.items():
        _check(all(meta[k] == v for k,v in r3.stamp(r3.regular(leaf)).items()), "Auxiliary identity changed")
    _check(initial == r3.stamp(r3.regular(path)), "PCH replaced")
    _locks(trio)
    return dict(initial, job=job, phase=6, stage="L1", arm="pcss" if job in PEAKS else DIAGNOSTICS[job],
                server_path=str(path), relative=path.relative_to(root).as_posix(), member=path.as_posix().lstrip("/"),
                status="ELIGIBLE", source="pch", method=METHOD, sha256=hash_value, gcc_prefix_hex=prefix.hex(),
                fiemap=extents, extent_count=len(parts), extent_sha256=_sha("\n".join(parts).encode()),
                done_sha256=evidence[done]["sha256"], wrapper_sha256=evidence[logs/"exit"]["sha256"],
                terminal=evidence[done], supervisor={p.name:v for p,v in evidence.items() if p.parent == logs},
                arm_started_at=start.isoformat(), arm_finished_at=end.isoformat(),
                sibling_header_path=str(sibling), sibling_header_sha256=evidence[sibling]["sha256"],
                lock_path=str(lock), sibling_header=evidence[sibling], lock=evidence[lock],
                launcher_sha256=producer["launcher_sha256"], producer=producer,
                producer_sha256=_sha(json.dumps(producer,sort_keys=True,separators=(",",":")).encode()))


def inspect_one(job: str) -> dict:
    """Qualification evidence only. Any unavailable or inconsistent fact disqualifies this item."""
    try:
        return _inspect(job)
    except (OSError, ImportError, AttributeError, KeyError, IndexError, TypeError, RuntimeError,
            OverflowError, subprocess.SubprocessError) as exc:
        raise ValueError("PCH qualification unavailable for this job") from exc
