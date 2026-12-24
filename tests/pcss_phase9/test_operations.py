"""In-memory or isolated temporary fixtures only. No production permit, no GPU claim."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from scripts.pcss_phase9 import operations as ops, supervise as server, coordinator, link
from scripts.pcss_phase9.policy import (ARCHIVED_BUDGET,PLAN,PIN,HOST,OPS,OPS_PIN,LIMITS,OUT,SOURCE,
                                      require,read,seal,digest,sha256)
from scripts.pcss_phase9.queue import graph,budgets
from scripts.pcss_phase9.resources import bind,admit,forecast


class Operations(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(PIN,'f737c57240caf902cd58de675ef83aae0af95fb8ff87e5f1ff1c67b5d443a6a8')
        self.assertEqual(ARCHIVED_BUDGET,read(OUT/'PROTOCOL.json')['caps'])
        self.assertEqual(LIMITS,{k:v for k,v in ARCHIVED_BUDGET.items() if not k.endswith('_seconds')})
        self.assertEqual(len(LIMITS),11)
        self.assertEqual((sum(LIMITS[k] for k in ('formal','engineering','replay')),
                          sum(LIMITS[k] for k in ('val','history_val','repair_val'))),(55420,2019))
        self.assertEqual(digest(graph()),read(OUT/'QUEUE_V3.json')['graph'])
        self.assertEqual(ops.migrate(),ops.local_policy())
        self.assertFalse(OPS['price_evidence_required'] or OPS['cumulative_time_caps'] or OPS['new_paid_resources'])
        self.assertTrue(OPS['per_job_watchdogs'] and OPS['keep_online_until_final_review'])
        self.assertEqual(ops.basis()['initial_state'],'AWAIT_GOAL_RESUME')

    def test_pause_and_no_price(self):
        with TemporaryDirectory() as tmp,patch.object(ops,'local_root',return_value=Path(tmp)), \
             patch.object(ops,'local_policy',return_value='b'*64),patch.object(link,'upload') as send, \
             patch.object(link,'readback') as remote:
            with self.assertRaisesRegex(ValueError,'waiting for user'):
                ops.authorize_dispatch()
            send.assert_not_called()
            remote.return_value=ops.resume_binding('b'*64)
            op=ops.authorize_dispatch(True)
            self.assertEqual(op,ops.authorize_dispatch())
            self.assertFalse((Path(tmp)/'current_rate.json').exists())

    def test_stale_deployment(self):
        with TemporaryDirectory() as tmp,patch.object(coordinator,'private',return_value=Path(tmp)), \
             patch.object(coordinator,'local_policy',return_value='b'*64):
            old='a'*40
            seal(Path(tmp)/f'ledger/deploy_{old[:12]}.json',dict(commit=old,protocol=PIN))
            with self.assertRaisesRegex(ValueError,'stale deployment'):
                coordinator.root_for(old)

    def test_final_review_is_conjunctive(self):
        proof=dict.fromkeys(OPS['final_power_review'],True)
        self.assertEqual(len(proof),9)
        for key in proof:
            self.assertFalse(ops.final_review({**proof,key:False}))
            self.assertFalse(ops.final_review({k:v for k,v in proof.items() if k!=key}))
        self.assertTrue(ops.final_review(proof))
        self.assertFalse(ops.final_review({}))

    def test_long_execution_and_guardrails(self):
        from scripts.pcss_phase9 import authority
        # A closed synthetic job with 10 days of cumulative time and an obsolete, expired ledger.
        # Exercise the actual server admission path with a fake host, no worker launch.
        with TemporaryDirectory() as tmp,patch.object(server,'ROOT',Path(tmp).resolve()), \
             patch.object(ops,'ROOT',Path(tmp).resolve()), patch.object(authority,'ROOT',Path(tmp).resolve()):
            root=server.ROOT
            boot=dict(boot='fixture',container='session',host=HOST,limit=30<<30,
                      gpu=[11912,12288,0],available=27<<30,
                      root=[11<<30,500000,1,4],data=[2<<30,500000,2,5],shm=[15<<30,500000,3,6])
            seal(root/'START.json',dict(cut_unix=0,price=None))
            s=seal(root/'START_V2.json',ops.basis())
            permit=seal(root/'GOAL_RESUMED.json',ops.resume_binding(s))
            args=dict(protocol=PIN,operations=OPS_PIN,start=s,permit=permit,graph=digest(graph()),
                      id='legacy_42_unit',node='legacy_42',gate='unit',commit='c'*40,cpu=18)
            gate=dict(source=args['commit'],operations=OPS_PIN,start=s,protocol=PIN,host=boot,pass_cpu=True,
                      identities={'J0_42':{}})
            from scripts.pcss_phase9.qualification import qualified
            args['observer']=qualified()
            args['engineering']=seal(root/'ENGINEERING_V3.json',authority.envelope(s,permit))
            args['gate_sha']=seal(root/'admission/unit/PASS.json',gate)
            job=root/'jobs/prior'
            h=seal(job/'CLAIM.json',dict(cpu=18,protocol=PIN,node='legacy_142'))
            with self.assertRaisesRegex(ValueError,'reconcile'):
                server.account(18)
            seal(job/'CLOSE.json',dict(seconds=864000,charges={'engineering':105},ok=True,claim=h))
            with patch.object(server,'validate_sources',return_value=dict(commit=args['commit'],start=s)), \
                 patch.object(server,'snapshot',return_value=boot):
                receipt=server.request(args)
                self.assertEqual(receipt['used']['engineering'],123)
                self.assertTrue(receipt['telemetry']['investigate_runtime'])
                self.assertEqual(receipt['deadline']-receipt['begin'],1200)
                self.assertEqual(receipt['reserve'],dict(engineering=105))
                self.assertFalse((root/'RATE.json').exists())
                for k in ('operations','permit','start','gate_sha','graph','engineering'):
                    with self.assertRaises(ValueError):
                        server.request(dict(args,**{k:'wrong'}))
                seal(root/'accepted/legacy_42.json',dict())
                with self.assertRaisesRegex(ValueError,'duplicate'):
                    server.request(args)
            for field in ('boot','container','host'):
                with self.assertRaises(ValueError):
                    bind({**boot,field:'changed'},boot)
            with self.assertRaises(ValueError):
                admit(dict(boot,gpu=[100,12288,0]),forecast())
            with self.assertRaises(ValueError):
                budgets(dict(engineering=2500),dict(engineering=1))

    def test_effective_adamw_groups(self):
        import copy
        import torch
        from types import SimpleNamespace as NS
        from scripts.pcss_phase9.state import check_optimizer
        from scripts.pcss_phase9.policy import private
        for seed in (42,142):
            x=torch.load(private()/f'history/{seed}/E000.pt',map_location='cpu',weights_only=True)
            for legacy in (True,False):
                groups=copy.deepcopy(x['optimizer']['param_groups'])
                defaults=dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
                args=NS(lr0=.01,momentum=.937,warmup_bias_lr=.1)
                if not legacy:
                    args=NS(lr0=.000909,momentum=.9,warmup_bias_lr=0.)
                    for group in [defaults,*groups]:
                        group.update(lr=.000909,betas=(.9,.999))
                opt=NS(defaults=defaults,param_groups=groups)
                check_optimizer(args,opt,legacy)
                for i in range(3):
                    for k,val in [('lr',.1),('betas',(.8,.98)),('eps',1e-5),('weight_decay',.05)]:
                        bad=copy.deepcopy(opt)
                        bad.param_groups[i][k]=val
                        with self.assertRaisesRegex(ValueError,'effective group'):
                            check_optimizer(args,bad,legacy)
                opt.defaults['lr']=.2
                with self.assertRaisesRegex(ValueError,'constructor'):
                    check_optimizer(args,opt,legacy)

    def test_alert_only(self):
        for t in (0,215999,216000,259200,259201,10**9):
            r=ops.telemetry(t)
            self.assertEqual(r['investigate_runtime'],t>=216000)
            self.assertEqual(r['gpu_seconds'],t)
        self.assertTrue(all(server.limits(r)>0 for r in graph()['nodes'].values()))

    def test_no_lifecycle_side_effects(self):
        import re
        for f in (SOURCE/'scripts/pcss_phase9').glob('*.py'):
            src=f.read_text(encoding='utf8')
            self.assertIsNone(re.search(r'(?i)\b(shutdown|poweroff|halt|reboot|stop-computer|restart-computer)\b',src),f)
            self.assertFalse(any(key in src for key in ('cut_unix','current_rate.json','RATE.json',
                'rate_sha','fee binding','wall admission','paid time reserve','account price required')),f)
