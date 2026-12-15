"""B04 only. Extend the original claim at the failed forward, never start another arm."""
from contextlib import ExitStack
from pathlib import Path
import os
import sys
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256
from scripts.pcss_phase7.engine import downstream as d
from . import forensic as f, lineage as chain, repair_probe

CLAIM="0c50a067daf610c5ea6c8b4de16bb8db92db30d0cfca669e4925057d12331bda"
GATE="0162ba1584bde20674362abf1629fec0bd6b3400b87375db2490943c17d71c4d"
FIRST="15c1c1885aa7b661d79cf2266e10e1ddc085930bad53c5df3ab078b06e9ada02"
PROBE_MODULES="c98d8ef5966c48fd9286fdef9466af8605ea710ce4088a88189a7d85001c20a8"
TRACE_PIN="451996b8602fedde4aa59186fdbfc0e7fe1782a5a443e801138ed37a19bd2bfd"
SESSION=f.OWNER/"run/s03"


def read(path, expected=None):
    require(path.resolve(strict=True)==path and path.is_file() and
            (expected is None or sha256(path)==expected),"Missing or changed B04 evidence")
    return f.io.json_read(path)


def trace(n,bundle):
    job="b04_trace"+n
    folder=d.BASE/("log_"+job)
    start=read(folder/"BEGIN.json")
    end=read(folder/"END.json")
    out=d.BASE/job
    require(start["job"]==end["job"]==job and start["source"]==bundle and start["seed"]=="42" and
            start["command"]==[sys.executable,"-u","-B","-m","scripts.pcss_phase7.architectures.repair_probe",
                               "--out",str(out)] and start["budget"]==d.PIN and end["elapsed_ns"]>0 and
            end["begin"]==sha256(folder/"BEGIN.json") and end["exit"]==0 and end["status"]=="PASS",
            "Different TRAIN replay")
    doc=read(out/"TRACE.json",TRACE_PIN)
    require(doc["status"]=="PASS_REPAIR_U3072" and doc["updates_verified"]==26 and doc["native_matches"]==14
            and doc["identity"]==chain.BOUND and doc["checkpoint"]==chain.PIN and doc["reference"]==repair_probe.TRACE
            and doc["TEST"]==doc["VAL"]==doc["formal_updates"]==0 and doc["target_update"] is True,"Replay proof")
    return doc["result"]


def admission(args, gate, reference):
    require(args.task=="B04" and args.stage=="resume" and args.gate==GATE and args.trial=="smoke02"
            and args.l1==2 and args.resume_pin==chain.PIN==f.PIN and args.workers==2 and
            f.BOUND==chain.BOUND and gate==reference==TRACE_PIN and not SESSION.exists()
            and not SESSION.is_symlink(),"Only the held E145 to E200 continuation")
    policy,_,_,_,_=f.inputs()
    require(sha256(f.OWNER.parents[1]/"CLAIM.json")==CLAIM and
            policy["code_commit"]==chain.PARENT_COMMIT and policy["implementation"]["bundle"]==chain.PARENT_BUNDLE
            and sha256(d.BASE/"src_arch03/source.tgz")==chain.PARENT_BUNDLE,"Original B04 policy")
    actual=d.prepare(args)
    impl=actual["implementation"]
    # Both packages run the same complete TRAIN diagnostic. Additional files only bind the formal suffix.
    common=impl["modules"].copy()
    for module in ("lineage","recover"):
        common.pop(f"scripts/pcss_phase7/architectures/{module}.py")
    require(digest(common)==PROBE_MODULES and all(impl[key]==policy["implementation"][key]
            for key in ("runtime","protocol")) and
            dict(actual,code_commit=chain.PARENT_COMMIT,implementation=policy["implementation"])==policy,
            "TRAIN modules, P5 runtime, native H200 exposure, environment or configuration changed")
    require(Path(os.environ["P7_LEASE"])==d.BASE/"log_b04_resume02" and
            read(d.BASE/"log_b04_resume02/BEGIN.json")["source"]==impl["bundle"],"Unbound repair package")
    extension=chain.validate(dict(**chain.BASE_FIELDS,bundle=impl["bundle"],code_commit=args.commit,
                             implementation_sha256=digest(impl),gate_sha256=gate,reference_sha256=reference))
    proof=trace("04",FIRST)
    require(proof==trace("05",impl["bundle"]),"Independent repair replays disagree")
    smoke=read(f.OWNER.parents[1]/"smoke02/j0/DONE.json",GATE)
    require(smoke["policy_sha256"]==digest(policy) and smoke["status"]=="TRAIN_COMPLETE" and
            smoke["effective_updates"]==105 and smoke["amp_skips"]==smoke["TEST"]==0 and
            read(f.OWNER.parents[1]/"smoke02/j0/RESUME.json",smoke["resume_sha256"])["status"]=="PASS",
            "Original Smoke or recovery changed")
    return policy,extension,proof


def main():
    from scripts.pcss_phase6b.engine import worker
    require(sys.argv[-4::2]==["--repair-gate","--repair-reference"],"Missing explicit dual receipt")
    with patch.object(sys,"argv",sys.argv[:-4]):
        args=d.parser()
    with ExitStack() as stack:
        original_replay=worker.replay_start
        write=worker.write_json_exclusive
        clock=[]

        def prepare(entered):
            require(entered is args and not clock,"One admission")
            policy,extension,proof=admission(args,sys.argv[-3],sys.argv[-1])
            update=f.rt.update

            def restore(owned,parent,adapter,sealed,options):
                require(Path(owned)==f.OWNER and parent==policy and options is entered and not clock,
                        "Changed owner or policy")
                result=original_replay(owned,parent,adapter,sealed,options)
                require(result[0]==145 and len(result[1])==3071 and len(result[2])==146
                        and result[-1]["sha256"]==chain.PIN and sealed==worker.binding(parent,"formal"),
                        "Expected original E145 plus 26 TRAIN updates")
                write(SESSION/"EXTENSION.json",extension)
                sealed.update(semantic_recovery=extension)
                clock.append(3045)
                return result

            def advance(adapter,packet,arm,cfg,step,selected,**kwargs):
                require(clock and step==clock[-1]+1 and cfg is policy["config"] and arm=="j0","B04 chronology")
                if step<f.TARGET:
                    row=update(adapter,packet,arm,cfg,step,selected,**kwargs)
                else:
                    row=repair_probe.guarded(update,adapter,packet,arm,cfg,step,selected,**kwargs)
                    if step==f.TARGET:
                        require(digest(repair_probe.identity(adapter,row))==digest(proof),
                                "Formal U3072 differs from the two TRAIN replays")
                    if row["semantic_repair"]["applied"]:
                        print("SEMANTIC_FP32_RETRY",step,row["semantic_repair"]["bad"],flush=True)
                clock.append(step)
                return row

            def publish(path,doc):
                if path==f.OWNER/"DONE.json":
                    require(clock==list(range(3045,4201)) and doc["policy_sha256"]==digest(policy)
                            and doc["effective_updates"]==4200 and read(SESSION/"EXTENSION.json")==extension,
                            "Incomplete recovery")
                    doc=dict(doc,semantic_recovery=extension)
                return write(path,doc)

            stack.enter_context(patch.multiple(worker,replay_start=restore,write_json_exclusive=publish))
            stack.enter_context(patch.object(f.rt,"update",advance))
            return policy

        stack.enter_context(patch.multiple(worker,BASE=d.BASE,parser=lambda:args,prepare=prepare))
        worker.main()


if __name__=="__main__":
    main()
