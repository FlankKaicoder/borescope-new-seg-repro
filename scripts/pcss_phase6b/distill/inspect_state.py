"""Inspect the exact B05 torch.save format with no PyTorch, pickle.load, import or callable resolution."""
from collections import OrderedDict
from hashlib import sha256
import math
import pickletools
import re
import zipfile

import numpy as np

from scripts.pcss_phase6b.p00.archive import require, stable

NAMES = {"torch LongStorage": "<i8", "torch FloatStorage": "<f4", "torch ByteStorage": "u1"}
TORCH = {np.dtype(dtype): "torch."+label for dtype, label in [("<i8", "int64"), ("<f4", "float32"),
                                                        ("u1", "uint8"), ("?", "bool")]}
ORDERED, TENSOR = "collections OrderedDict", "torch._utils _rebuild_tensor_v2"
FIXED = {"archive/version": b"3\n", "archive/byteorder": b"little", "archive/.format_version": b"1",
         "archive/.storage_alignment": b"64"}


def tree_hash(value):
    """Mirror prefix.tree_hash for primitives, containers and C-contiguous CPU array views."""
    h = sha256()

    def add(v):
        if isinstance(v, np.ndarray):
            h.update(f"Tensor:{TORCH[v.dtype]}:{tuple(v.shape)}:".encode())
            h.update(v.tobytes())
        else:
            h.update((type(v).__name__ + ":").encode())
            if isinstance(v, dict):
                for key in sorted(v, key=repr):
                    add(key)
                    add(v[key])
            elif isinstance(v, (list, tuple)):
                for item in v:
                    add(item)
            else:
                require(type(v) in (str, int, float, bool, type(None)), "Unexpected metadata")
                h.update(repr(v).encode())
        h.update(b";")

    add(value)
    return h.hexdigest()


def _decode(z, count):
    # Interpret a small, closed protocol-2 grammar. The only GLOBAL symbols are inert tokens.
    raw = z.read("archive/data.pkl")
    stack, marks, memo, used = [], [], {}, set()
    symbols = {key: object() for key in (*NAMES, ORDERED, TENSOR)}
    dtypes = {symbols[key]: np.dtype(val) for key, val in NAMES.items()}

    def group():
        i = marks.pop()
        items = stack[i:]
        del stack[i:]
        return items

    def tensor(args):
        storage, offset, shape, strides, grad, hooks = args
        key, dtype, size = storage
        require(offset == 0 and type(shape) is tuple and len(shape) <= 4 and type(strides) is tuple
                and all(type(n) is int and n > 0 for n in shape) and math.prod(shape) == size
                and strides == tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
                and grad is False and isinstance(hooks, OrderedDict) and not hooks, "Unexpected tensor layout")
        data = z.read("archive/data/"+key)
        require(len(data) == dtype.itemsize*size and key not in used, "Shared or mismatched tensor storage")
        used.add(key)
        arr = np.frombuffer(data, dtype=dtype).reshape(shape)
        require(np.isfinite(arr).all(), "Nonfinite state tensor")
        return arr

    require(len(raw) <= 2**20 and raw.startswith(b"\x80\x02"), "Wrong metadata format")
    for opcode, a, pos in pickletools.genops(raw):
        op = opcode.name
        if op == "PROTO":
            require(pos == 0 and a == 2, "Protocol")
        elif op == "MARK":
            marks.append(len(stack))
        elif op in ("BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT"):
            require(type(a) is not float or math.isfinite(a), "Nonfinite metadata")
            stack.append(a)
        elif op in ("NONE", "NEWTRUE", "NEWFALSE", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_DICT"):
            stack.append({"NONE":None, "NEWTRUE":True, "NEWFALSE":False, "EMPTY_LIST":[],
                          "EMPTY_TUPLE":(), "EMPTY_DICT":{}}[op])
        elif op in ("BINPUT", "LONG_BINPUT"):
            require(a == len(memo), "Noncanonical memo")
            memo[a] = stack[-1]
        elif op in ("BINGET", "LONG_BINGET"):
            value = memo[a]
            require(type(value) in (str, object, tuple), "Shared mutable object")
            stack.append(value)
        elif op in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(op[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif op == "TUPLE":
            stack.append(tuple(group()))
        elif op in ("APPEND", "APPENDS"):
            items = group() if op == "APPENDS" else [stack.pop()]
            require(type(stack[-1]) is list, "Unexpected list")
            stack[-1].extend(items)
        elif op in ("SETITEM", "SETITEMS"):
            if op == "SETITEM":
                value, key = stack.pop(), stack.pop()
                items = [key, value]
            else:
                items = group()
            require(isinstance(stack[-1], dict) and len(items)%2 == 0, "Unexpected mapping")
            for key, value in zip(items[::2], items[1::2]):
                require(type(key) in (str, int) and key not in stack[-1], "Duplicate mapping key")
                stack[-1][key] = value
        elif op == "GLOBAL":
            require(a in symbols, "Unexpected global symbol")
            stack.append(symbols[a])
        elif op == "BINPERSID":
            kind, token, key, device, size = stack.pop()
            require(kind == "storage" and token in dtypes and key == str(len(used)) and len(used) < count
                    and device in ("cpu", "cuda:0") and type(size) is int and size > 0, "Storage identity")
            stack.append((key, dtypes[token], size))
        elif op == "REDUCE":
            args, token = stack.pop(), stack.pop()
            require(type(args) is tuple and (token is symbols[TENSOR] or (token is symbols[ORDERED] and not args)),
                    "Unexpected tensor or mapping token")
            stack.append(tensor(args) if token is symbols[TENSOR] else OrderedDict())
        elif op == "BUILD":
            meta = stack.pop()
            require(isinstance(stack[-1], OrderedDict) and set(meta) == {"_metadata"}
                    and isinstance(meta["_metadata"], OrderedDict)
                    and all(set(m) == {"version"} and m["version"] in (1, 2) for m in meta["_metadata"].values()),
                    "Unexpected model metadata")
        elif op == "STOP":
            require(pos == len(raw)-1 and len(stack) == 1 and not marks and type(stack[0]) is dict
                    and len(used) == count, "Incomplete tensor structure")
            return stack[0]
        else:
            raise ValueError("Unsupported state opcode")
    raise ValueError("Truncated state")


def inspect(path):
    with stable(path) as (stream, info), zipfile.ZipFile(stream) as z:
        files = z.infolist()
        n = len(files) - 6
        require(0 < n <= 2048 and info["bytes"] <= 64*2**20 and not z.comment
                and all(x.compress_type == zipfile.ZIP_STORED and x.file_size == x.compress_size
                        and not x.flag_bits & 1 for x in files)
                and sum(x.file_size for x in files) < info["bytes"] and files[0].header_offset == 0,
                "Unexpected ZIP structure")
        expected = set(FIXED) | {"archive/data.pkl", "archive/.data/serialization_id"}
        expected.update(f"archive/data/{i}" for i in range(n))
        require(set(z.namelist()) == expected and all(z.read(k) == v for k, v in FIXED.items())
                and re.fullmatch(rb"[0-9]{40}", z.read("archive/.data/serialization_id"))
                and z.testzip() is None, "Unexpected Torch archive members or CRC")
        return _decode(z, n)


def schedule(step):
    require(1 <= step <= 2000, "Invalid update")
    return 1e-4*step/100 if step <= 100 else 1e-6 + .5*(1e-4-1e-6)*(1+math.cos(math.pi*(step-100)/1900))


def lr_ok(actual, step):
    # Windows and Linux scalar libm cosine can differ by one unit in the last place.
    return math.isclose(actual, schedule(step), rel_tol=1e-12, abs_tol=1e-18)


def state_check(obj, protocol, order, step, initial=None):
    require(set(obj) == {"protocol", "update", "sample_order", "student", "optimizer", "rng", "next_lr"}
            and obj["protocol"] == protocol and obj["update"] == step
            and np.array_equal(obj["sample_order"], order) and tree_hash(obj["sample_order"]) == protocol["order"]
            and (lr_ok(obj["next_lr"], step+1) if step < 2000 else obj["next_lr"] is None), "Full checkpoint clock")
    student = obj["student"]
    prefix = {k:v for k, v in student.items() if re.fullmatch(r"model\.[0-6]\..+", k)}
    require(set(student) == set(prefix) | {"project.weight"}
            and student["project.weight"].shape == (384, {"nano":128, "small":256}[protocol["arch"]], 1, 1),
            "Student scope")
    bn = {k:int(v) for k, v in prefix.items() if k.endswith(".num_batches_tracked")}
    require(bn and all((v >= 0).all() for k, v in prefix.items() if k.endswith(".running_var")), "BN state")
    if step == 0:
        require(tree_hash(student) == protocol["initialized_student_sha256"]
                and tree_hash(prefix) == protocol["initial"], "Initial student")
    if initial is not None:
        require(list(student) == list(initial) and all(v.shape == initial[k].shape and v.dtype == initial[k].dtype
                for k, v in student.items()) and all(n == int(initial[k])+step for k, n in bn.items()), "Student or BN clock")

    params = [v for k, v in student.items() if k.endswith((".weight", ".bias"))]
    opt = obj["optimizer"]
    lr = opt["param_groups"][0]["lr"]
    group = dict(params=list(range(len(params))), lr=lr, betas=(.9, .999), eps=1e-8,
                 weight_decay=.01, amsgrad=False, maximize=False, foreach=False, capturable=False,
                 differentiable=False, fused=False, decoupled_weight_decay=True)
    require(set(opt) == {"param_groups", "state"} and lr_ok(lr, max(1, step)) and opt["param_groups"] == [group]
            and list(opt["state"]) == (group["params"] if step else []), "AdamW group or credit")
    for i, entry in opt["state"].items():
        require(set(entry) == {"step","exp_avg","exp_avg_sq"} and entry["step"].shape == ()
                and float(entry["step"]) == step and entry["exp_avg"].shape == entry["exp_avg_sq"].shape == params[i].shape
                and (entry["exp_avg_sq"] >= 0).all(), "AdamW moment or update mismatch")
    rng = obj["rng"]
    require(set(rng) == {"python","numpy","cpu","cuda"} and rng["python"][0] == 3 and len(rng["python"][1]) == 625
            and rng["numpy"][0] == "MT19937" and len(rng["numpy"][1]) == 624 and len(rng["cuda"]) == 1
            and all(x.dtype == np.uint8 and x.ndim == 1 and x.size for x in [rng["cpu"], *rng["cuda"]]), "RNG layout")
    return prefix
