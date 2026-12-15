"""Offline conditional VAL entry point. No training, claims or edits to the X budget."""
from contextlib import contextmanager
from pathlib import Path
import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

from ..a04 import contrast as ct, run
from scripts.pcss_phase6b.analysis import common as c


def _registry():
    from .slots import SLOTS, PINS
    return SLOTS, PINS


def _binding(spec, slots, pins):
    task = spec["id"]
    c.require(re.fullmatch(r"[RF]0[1-4]", task) and task in slots and
              spec == slots[task] and c.digest(spec) == c.digest(slots[task]) and
              re.fullmatch("[0-9a-f]{64}", pins[task]), "Unfrozen replication assignment")
    c.require(spec["kind"] == ("H200" if task[0] == "R" else "F50") and
              spec["arm"] in c.ARMS and spec["seed"] in (42, 142) and
              {"name", "hours", "planningGiB", "control"} <= spec.keys(), "Wrong slot")
    first = {"R01": (142, "j0", "T06"), "R02": (42, "j0", "T02/B02")}
    if task in first:
        c.require((spec["seed"], spec["arm"], spec["control"]) == first[task], "Changed primary control")
    c.require(c.sha256(c.safe(ct.PLAN)) == ct.PINS["budget"], "Core budget changed")
    return dict(replication_sha256=pins[task], assignment_sha256=c.digest(spec),
                adapter_sha256=c.sha256(c.safe(Path(__file__))))


def _formal(spec, pin, done, policy):
    n = 200 if spec["kind"] == "H200" else 50
    c.require(policy["task"] == spec["id"] and policy["assignment"] == spec and
              policy["replication_sha256"] == pin and policy["config"]["seed"] == done["seed"] == spec["seed"]
              and policy["arm"] == done["arm"] == spec["arm"] and done["policy_sha256"] == c.digest(policy)
              and done["status"] == "TRAIN_COMPLETE" and done["stage"] == "formal"
              and done["effective_updates"] == 21*n and done["val_passes"] == 4*n//5
              and done["TEST"] == done["amp_skips"] == 0, "Formal slot, budget or policy mismatch")


def _receipt(seal, task, binding, done):
    c.require(seal["inputs"] == [task] and seal["done"] == {task: done} and seal["split"] == "VAL"
              and seal["status"] == "PASS" and seal["gt"] == c.GT_SHA
              and seal["evaluator"] == run.val.EVALUATOR_SHA256 and seal["val"] == run.val.VAL_FILES_SHA
              and seal.get("replication") == binding, "Wrong conditional replay")


def verify_replay(task, done, public):
    """Optional publication check for storage.close.replay_pair, including interrupted runs."""
    slots, pins = _registry()
    seal = ct.bs.verify(public)
    _receipt(seal, task, _binding(slots[task], slots, pins), done)
    return seal


def _references(task):
    refs = ct.design(task, None)
    c.require(len(refs) == len(set(refs)) and refs, "Duplicate or missing primary comparison")
    return refs


def _controls(task, refs, pin):
    """Validate the public comparison inputs before opening the result writer."""
    from .slots import EVIDENCE, PINS
    c.require(PINS[task] == pin, "Decision changed")
    controls = EVIDENCE[task]["controls"]
    for key in refs:
        folder, _ = ct.archive_paths(Path("."), key)
        seal = ct.bs.verify(folder)
        c.require(seal["done"][key] == controls[key], "Frozen comparator changed")
        if key in ct.HIST:
            c.require(c.sha256(c.safe(folder/"REPLAY.json")) == ct.PINS["replay"], "Unpinned historical replay")
        elif re.fullmatch("[RF]0[1-4]", key):
            verify_replay(key, controls[key], folder)


def _published(task, refs, binding):
    """runner.compare may reuse an existing contrast without calling contrast.execute."""
    home = ct.PUBLIC/task.lower()
    path = home/"contrast01/CONTRAST.json"
    if not path.exists() and not (home/"formal01/REPLAY.json").exists():
        return
    seal = ct.bs.verify(home/"formal01")
    done = seal["done"][task]
    _receipt(seal, task, binding, done)
    if not path.exists():
        return
    row = c.read(path)
    c.require(row["status"] == "PASS_CONTRAST" and not row["replication_authorized"]
              and row["task"] == task and row["references"] == refs and row["pins"] == ct.PINS and
              row["sources"][task]["done"] == done and row["split"] == "VAL" and row["TEST"] == 0 and
              [r["reference"] for r in row["review"]] == refs and set(row["sources"]) == {task, *refs},
              "Stale comparison or different controls")
    for key, source in row["sources"].items():
        pub = ct.PUBLIC/("a04/replay01" if key in ct.HIST else key.lower()+"/formal01")
        c.require(source["pin"] == c.sha256(c.safe(pub/"REPLAY.json")), "Comparison input changed")
        if key in ct.HIST:
            c.require(source["pin"] == ct.PINS["replay"], "Historical source changed")
        else:
            seal = ct.bs.verify(pub)
            c.require(seal["done"] == {key: source["done"]}, "Comparison arm changed")
            if key != task and re.fullmatch("[RF]0[1-4]", key):
                verify_replay(key, source["done"], pub)


@contextmanager
def activate(spec):
    """Scope A04 and report lookups to a frozen comparison. Use in a single coordinator thread."""
    from .. import report
    from ..storage import scope

    slots, pins = _registry()
    task = spec["id"]
    binding = _binding(spec, slots, pins)
    for table in (ct.TASKS, scope.TASKS, report.TASKS):
        c.require(all(table[k] == slots[k] for k in table.keys() & slots.keys()), "Conflicting assignment")
    c.require(not set(slots).intersection(ct.HIST) and all(re.fullmatch("[RF]0[1-4]", k) for k in slots),
              "Only conditional slots may extend the table")
    with (patch.multiple(ct, TASKS={**ct.TASKS, **slots}, PINS={**ct.PINS, **binding}),
          patch.object(scope, "TASKS", {**scope.TASKS, **slots}),
          patch.object(report, "TASKS", {**report.TASKS, **slots})):
        refs = _references(task)
        for key in refs:
            if key in slots:
                _binding(slots[key], slots, pins)
        _controls(task, refs, binding["replication_sha256"])
        _published(task, refs, binding)
        yield
        _controls(task, refs, binding["replication_sha256"])
        _published(task, refs, binding)


def replay():
    """Use run.main's parser, original ProcessPool workers and exclusive publication."""
    make_jobs = run.make_jobs
    view = SimpleNamespace(**vars(c))

    def checked(args):
        slots, pins = _registry()
        task = args.task
        c.require(task in slots and not args.history and args.arm and args.orders and args.done_sha,
                  "Only a sealed conditional arm is eligible")
        spec = slots[task]
        binding = _binding(spec, slots, pins)
        root = Path(os.environ["P7_ARCH"])/task
        attempt = re.fullmatch("analysis_([0-9a-f]{32})", args.private.name)
        c.require(attempt and args.private.parent == root and
                  args.out == ct.PUBLIC/task.lower()/("stage_"+attempt[1]) and
                  args.arm == root/"input01" and args.orders == root/"order01" and
                  args.gt == root.parents[1]/"pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv",
                  "Use storage.close.project with formal publication 01")

        def verify():
            c.require(args.done_sha == c.sha256(c.safe(args.arm/"DONE.json")), "Changed DONE")
            _formal(spec, pins[task], c.read(args.arm/"DONE.json"), c.read(args.arm/"POLICY.json"))

        def save(path, row):
            c.require(path == args.out/"REPLAY.json" and "replication" not in row, "Unexpected replay write")
            verify()
            enriched = dict(row, replication=binding)
            _receipt(enriched, task, binding, args.done_sha)
            c.save_json(path, enriched)

        verify()
        view.save_json = save
        return make_jobs(args)

    with patch.multiple(run, make_jobs=checked, c=view):
        run.main()


def selfcheck():
    """No private files, temporary publications, processes, SSH or GPU."""
    from .. import report
    from ..storage import scope

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Invalid replication case accepted")

    slots = {key: dict(ct.TASKS["B02"], id=key, kind="F50" if key[0] == "F" else "H200",
                       seed=seed, arm=arm, control=control)
             for key, seed, arm, control in (("R01", 142, "j0", "T06"), ("R02", 42, "j0", "T02/B02"),
                                             ("F01", 42, "j0", "R02-170"), ("F02", 42, "j1", "F01"))}
    pins = {t: ("a" if t.startswith("R") else "b")*64 for t in slots}
    try:
        frozen, frozen_pins = _registry()
    except ModuleNotFoundError as exc:
        if exc.name != __package__+".slots":
            raise
    else:
        slots.update(frozen)
        pins.update(frozen_pins)
        for key in ("R01", "R02"):
            with activate(frozen[key]):
                c.require(_references(key) == frozen[key]["control"].split("/"), "Frozen controls")
    tables = ct.TASKS, ct.PINS, scope.TASKS, report.TASKS
    spec = slots["R02"]
    binding = _binding(spec, slots, pins)
    policy = dict(task="R02", arm="j0", assignment=spec, replication_sha256=pins["R02"], config=dict(seed=42))
    done = dict(status="TRAIN_COMPLETE", stage="formal", policy_sha256=c.digest(policy), seed=42,
                arm="j0", effective_updates=4200, val_passes=160, TEST=0, amp_skips=0)
    _formal(spec, pins["R02"], done, policy)
    reject(lambda: _formal(spec, pins["R02"], dict(done, effective_updates=1050), policy))
    reject(lambda: _formal(spec, pins["R02"], dict(done, seed=142), policy))
    reject(lambda: _formal(spec, "c"*64, done, policy))
    reject(lambda: _binding(dict(spec, control="B02"), slots, pins))
    reject(lambda: _binding(dict(spec, id="R05"), slots, pins))

    def accepted(*args):
        c.require(args[0] in slots and args[2]["assignment_sha256"] == c.digest(slots[args[0]]), "Binding")
    with (patch.object(sys.modules[__name__], "_registry", return_value=(slots, pins)),
          patch.object(sys.modules[__name__], "_controls"),
          patch.object(sys.modules[__name__], "_published", side_effect=accepted)):
        for key in slots:
            with activate(slots[key]):
                c.require(report.TASKS[key] == slots[key] and scope.horizon(key) == (50 if key[0] == "F" else 200)
                          and ct.PINS["replication_sha256"] == pins[key], "Lookup")
                if key in ("R01", "R02"):
                    c.require(_references(key) == (["T06"] if key == "R01" else ["T02", "B02"]), "References")
        def fail():
            with activate(spec):
                raise ValueError("Expected failure")
        reject(fail)
    c.require(all(a is b for a,b in zip(tables, (ct.TASKS, ct.PINS, scope.TASKS, report.TASKS))),
              "Activation leaked")

    # Exercise both replay dispatch and the added receipt without resolving private input paths.
    root = c.BASE/"unused"/"P7"
    token = "a"*32
    args = SimpleNamespace(task="R02", history=None, arm=root/"R02/input01", orders=root/"R02/order01",
                           done_sha="e"*64, private=root/"R02"/("analysis_"+token),
                           gt=root.parent/"pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv",
                           out=ct.PUBLIC/"r02"/("stage_"+token))
    receipt = dict(status="PASS", split="VAL", gt=c.GT_SHA, val=run.val.VAL_FILES_SHA,
                   evaluator=run.val.EVALUATOR_SHA256, inputs=["R02"], done={"R02": args.done_sha})

    def dispatch():
        reject(lambda: run.make_jobs(SimpleNamespace(**{**vars(args), "history": Path(".")})))
        reject(lambda: run.make_jobs(SimpleNamespace(**{**vars(args), "arm": root/"R01/input01"})))
        run.make_jobs(args)
        run.c.save_json(args.out/"REPLAY.json", receipt)

    sha = c.sha256
    safe = c.safe
    with (patch.object(sys.modules[__name__], "_registry", return_value=(slots, pins)),
          patch.dict(os.environ, P7_ARCH=str(root)), patch.object(run, "main", dispatch),
          patch.object(c, "safe", lambda x: x if x.is_relative_to(root) else safe(x)),
          patch.object(c, "sha256", lambda x: args.done_sha if x.is_relative_to(root) else sha(x)),
          patch.object(c, "read", side_effect=lambda x: {"DONE.json": done, "POLICY.json": policy}[x.name]),
          patch.object(c, "save_json") as writer):
        replay()
        writer.assert_called_once_with(args.out/"REPLAY.json", dict(receipt, replication=binding))
    c.require(run.c is c, "Replay context leaked")

    with (patch.object(sys.modules[__name__], "_registry", return_value=(slots, pins)),
          patch.object(ct.bs, "verify", return_value=writer.call_args.args[1])):
        verify_replay("R02", args.done_sha, args.out)
        reject(lambda: verify_replay("R02", "d"*64, args.out))
        reject(lambda: verify_replay("R01", args.done_sha, args.out))
    hist = {t: ct.trajectory(Path("."), t, ct.frozen(Path("."), t)) for t in ("T02", "T06")}
    for t in ("B01", "B02"):
        folder = ct.PUBLIC/t.lower()/"formal01"
        public = report.verify_public(folder, t)
        proof = dict(seed=42, horizon=200, sealed_best=public["protection"]["best"])
        model = ct.trajectory(Path("."), t, proof)
        endpoints = report.endpoints(folder, t, model["best"], 200)
        prior = c.read(folder.parent/"contrast01/CONTRAST.json")
        _, rows = ct.contrasts(hist["T02"], model)
        delta = rows[0]["mask_ap50_95"]
        c.require(len(rows) == 86 and len(endpoints) == 6 and abs(delta-prior["review"][0]["best_pp"]) < 1e-12
                  and "T02" in report.increment(prior), "Published endpoint differs")
        print(t, "MASTER Best", round(endpoints[0]["ap50_95"], 3), "delta vs T02", round(delta, 3))
    print("PASS_REPLICATION_EVAL_OFFLINE", sorted(slots), "T06", hist["T06"]["best"])


if __name__ == "__main__":
    if sys.argv[1:] == ["selfcheck"]:
        selfcheck()
    else:
        replay()
