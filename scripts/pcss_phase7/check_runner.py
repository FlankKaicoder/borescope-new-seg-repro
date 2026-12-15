"""In-memory dispatch tests. Never launch a process or publish a result."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
from . import runner as r
from .follow import follow as follow_job
from .storage import close


class Dispatch(TestCase):
    def setUp(self):
        ctx=ExitStack()
        self.addCleanup(ctx.close)
        self.launch=ctx.enter_context(patch.object(r,"launch",side_effect=AssertionError("No real launch")))
        self.remote=ctx.enter_context(patch.object(r,"remote"))
        self.tag=r.TAGS["B04"]
        self.pin=r.SOURCES[self.tag]
        self.task="B04"
        self.job="b04_formal01"
        self.argv=["formal","--task",self.task,"--trial","smoke01","--l1","1","--commit",r.RELEASES[self.tag][1],
                   "--decision","a"*64,"--gate","b"*64]
        self.start=dict(job=self.job,seed="42",source=self.pin,budget=r.account.PIN,limit_s=31500,
                        command=[r.PY,"-u","-B","-m","scripts.pcss_phase7.engine.downstream",*self.argv])
        self.first=dict(status="PASS_L1",task="B04",seed=42,lease={"source":self.pin},sha256="a"*64)
        self.smoke=dict(status="PASS_SMOKE",task="B04",seed=42,lease={"source":self.pin},source_commit=r.RELEASES[self.tag][1],
                        decision="a"*64,gate="b"*64,steps=105,amp_skips=0,TEST=0,val_passes=4,identical_u1=True)
        self.seal=dict(status="PASS_CONTRAST",task=self.task)
        ctx.enter_context(patch.object(r,"sources",return_value=self.tag))
        ctx.enter_context(patch.object(r,"read",side_effect=lambda f:{
            "l1_01.json":self.first,"smoke_01.json":self.smoke,"CONTRAST.json":self.seal}[f.name]))
        self.cost=ctx.enter_context(patch.object(r,"arch_cost",return_value=dict(
            accounting=dict(stress_exceeds_X_ceiling=False,stress_exceeds_committed_ceiling=False,
                            candidate_high_within_lease_ceiling=True),
            formal=dict(projected_h=dict(high=9.)))))
        ctx.enter_context(patch.object(r,"exists",return_value=False))
        self.follow=ctx.enter_context(patch.object(r.follow,"follow",return_value=dict(status="PASS",exit=0)))
        self.book=ctx.enter_context(patch.object(r,"record_job"))
        self.project=ctx.enter_context(patch.object(close,"close"))
        self.review=ctx.enter_context(patch.object(r,"compare"))

    def test_existing_success(self):
        raw=json.dumps(self.start).encode()
        self.remote.side_effect=[raw,b"c"*64+b"  DONE.json"]
        self.book.return_value=dict(begin=r.digest(raw))
        r.call(self.task,"formal")
        self.launch.assert_not_called()
        self.cost.assert_not_called()
        self.review.assert_called_once()
        self.project.assert_called_once()
        self.assertEqual(self.project.call_args.args[0].done,"c"*64)

    def test_changed_lease(self):
        for k,v in (("job","b04_formal02"),("source","d"*64),("command",self.start["command"][:-1]),
                    ("limit_s",1),("seed","142"),("budget","e"*64)):
            self.remote.return_value=json.dumps(dict(self.start,**{k:v})).encode()
            with self.assertRaises(ValueError):
                r.call(self.task,"formal")
        self.launch.assert_not_called()
        self.follow.assert_not_called()

    def test_existing_failure(self):
        self.remote.return_value=json.dumps(self.start).encode()
        self.follow.return_value=dict(status="HOLD",exit=1)
        with self.assertRaises(ValueError):
            r.call(self.task,"formal")
        self.book.assert_called_once_with(self.job)
        self.project.assert_not_called()
        self.launch.assert_not_called()

    def test_actual_lease_limit(self):
        self.remote.return_value=b""
        with self.assertRaises(ValueError):
            r.call(self.task,"formal")
        self.cost.assert_called_once()
        self.launch.assert_not_called()

    def test_replication_reserves(self):
        self.remote.return_value=b""
        self.cost.return_value["accounting"]["stress_exceeds_committed_ceiling"]=True
        self.cost.return_value["formal"]["projected_h"]["high"]=5.
        with self.assertRaisesRegex(ValueError,"Architecture estimate needs review"):
            r.call(self.task,"formal")
        self.cost.assert_called_once()
        self.launch.assert_not_called()

    def test_attach_only(self):
        self.remote.return_value=b""
        with self.assertRaises(ValueError):
            r.call(self.task,"formal",attach_only=True)
        self.cost.assert_not_called()
        self.launch.assert_not_called()

    def test_transient_transport(self):
        end={"status":"PASS","elapsed_ns":3,"total_ns":5}
        with patch.object(r.follow,"query",side_effect=[RuntimeError("Connection timed out")]*6+[end]), \
                patch.object(r.follow.time,"sleep") as sleeping:
            self.assertEqual(follow_job(self.job,3600),end)
            self.assertEqual(sleeping.call_count,6)
        with patch.object(r.follow,"query",side_effect=RuntimeError("Host key verification failed")):
            with self.assertRaises(RuntimeError):
                follow_job(self.job,3600)
        self.launch.assert_not_called()

    def test_resource_only_snapshot(self):
        begin=json.dumps(dict(self.start,used_ns=1)).encode()
        payload=dict(utc="2026-12-15T00:00:00+00:00",gpu_pct_used_mib_free_mib_power_w="98,512,8012,106",
                     memory_bytes=234,anon_bytes=135,root_bytes_free=99,data_bytes_free=88,run_allocated_kib=2)
        raw=begin+b"---\n---\n"+json.dumps(payload).encode()
        with TemporaryDirectory() as home,patch.dict(r.os.environ,P7_ARCH=home),patch.object(r.follow,"remote") as fetch:
            fetch.return_value=raw
            self.assertIsNone(r.follow.query(self.job,snapshot=True))
            self.assertFalse((Path(home)/"observations").exists())
            fetch.return_value=raw+b"\n"
            for _ in range(2):
                self.assertIsNone(r.follow.query(self.job,snapshot=True))
            record,=(Path(home)/"observations"/self.job).glob("*.json")
            self.assertEqual(json.loads(record.read_bytes()),dict(job=self.job,begin=r.digest(begin),sample=payload))
            fetch.return_value=begin+b"---\n"+json.dumps(dict(job=self.job,begin=r.digest(begin),
                elapsed_ns=112,total_ns=299)).encode()+b"---\n"
            with self.assertRaises(ValueError):
                r.follow.query(self.job,snapshot=True)

    def test_gate_drift(self):
        self.remote.return_value=b""
        for k,v in (("identical_u1",False),("steps",104),("decision","f"*64),("amp_skips",1),("val_passes",3)):
            with patch.dict(self.smoke,{k:v}),self.assertRaises(ValueError):
                r.call(self.task,"formal")
        self.cost.assert_not_called()
        self.launch.assert_not_called()

    def test_space_clock_and_accounting(self):
        self.remote.return_value=(self.pin+"  source.tgz\n16000000000\n9452081152\n"+"1"*64+"  END.json\n").encode()
        def ready(data):
            r.precheck("B04","formal",self.job,"B04/formal/j0",self.tag,31500,
                       dict(system_required=12*2**30,data_required=data))
        log=[dict(receipt="1"*64)]
        with patch.object(r,"latest",return_value=(log,0)):
            ready(8*2**30)
            with self.assertRaises(ValueError):
                ready(9*2**30)
        for rows,spent in (([],0),(log,145000*10**9)):
            with patch.object(r,"latest",return_value=(rows,spent)),self.assertRaises(ValueError):
                ready(8*2**30)
        self.launch.assert_not_called()


if __name__=="__main__":
    main()
