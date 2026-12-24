import unittest
from unittest.mock import patch
from scripts.pcss_phase9.coordinator import final_capacity
from scripts.pcss_phase9.dispatch_rejection import verify_refusal
from scripts.pcss_phase9.resources import forecast
from scripts.pcss_phase9.policy import GIB


class Rejection(unittest.TestCase):
    def test_cause_and_no_work(self):
        args=dict(id='formal_S1_142_050_123',node='formal_S1_142_050',commit='a'*40)
        trace=("Traceback (most recent call last):\n  File x in supervise\n    c=request(args)\n"
               "  File y in request\n    admit(s,need)\n  File z in admit\n    require(s['available'])\n"
               "ValueError: cgroup reserve including packets\n")
        e=dict(args=args,id=args['id'],pid='5',verified_source=args['commit'],error=dict(trace=trace),log=trace)
        keys=('absent','exited','unclaimed','unaccepted','no_open','lock')
        e.update({k:True for k in keys})
        verify_refusal(args,'5',e)
        for update in [{k:False} for k in keys]+[dict(id='other'),dict(pid='6'),dict(log=''),
             dict(error=dict(trace='ValueError: domain joint L2')),dict(verified_source='f'*40)]:
            with self.assertRaises(ValueError):
                verify_refusal(args,'5',{**e,**update})

    @patch('scripts.pcss_phase9.coordinator.time.sleep')
    @patch('scripts.pcss_phase9.coordinator.live')
    def test_live_recheck(self,live,sleep):
        s={k:[40*GIB,10**9,k] for k in ('root','data','shm')}
        s.update(gpu=[11900,12288,0],available=20*GIB,host='host',limit=32*GIB,boot='a',container='c')
        low={**s,'available':20*GIB-1}
        need=forecast(5,10)
        live.side_effect=[low,s]
        self.assertTrue(final_capacity('code',s,need))
        live.side_effect=[low]*4
        with self.assertRaisesRegex(ValueError,'cgroup reserve'):
            final_capacity('code',s,need)
        live.side_effect=[{**s,'boot':'b'}]
        with self.assertRaisesRegex(ValueError,'changed instance'):
            final_capacity('code',s,need)
        live.side_effect=[{**s,'root':[7*GIB,10**9,'root']}]
        with self.assertRaisesRegex(ValueError,'insufficient capacity'):
            final_capacity('code',s,need)
