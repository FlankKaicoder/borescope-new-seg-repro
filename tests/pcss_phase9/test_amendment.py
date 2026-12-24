import unittest
from scripts.pcss_phase9.queue import physical_counts,graph,budgets
from scripts.pcss_phase9.authority import ENGINEERING,TARGETS
from scripts.pcss_phase9.policy import LIMITS
from scripts.pcss_phase9.probe_link import CASES
from scripts.pcss_phase9.dual_vjp import coefficients


class Amendment(unittest.TestCase):
    def test_physical_not_nominal(self):
        calls=physical_counts(dict(engineering=9000,formal=50400,replay=7000,val=1920,diagnostics=111,
                                   history_val=3,repair_val=3000,virtual=5000),{})
        self.assertEqual(calls['physical'],66400)
        self.assertEqual(calls['all_val'],4923)
        self.assertGreater(calls['diagnostics'],TARGETS['diagnostics'])
        with self.assertRaises(ValueError):
            budgets(calls,{})
        for d in [dict(unknown=1),dict(physical=-1),dict(val=1.),dict(formal=True)]:
            with self.assertRaises(ValueError):
                physical_counts(d,{})

    def test_effective(self):
        plan=graph()
        self.assertEqual(len(plan['nodes']),130)
        for k,v in TARGETS.items():
            if k not in ('segments','arms'):
                self.assertEqual(v,plan['nominal'][k])
        self.assertEqual(len(CASES),6)
        self.assertFalse(ENGINEERING['physical_caps'])

    def test_output_seeds(self):
        self.assertEqual(coefficients('SP',(True,True),{'Y','S1','AN'},[4.,7.]),dict(Y=1.,S1=4.,AN=7.))
        self.assertEqual(coefficients('A0',(False,True),{'Y','A'},[4.,7.]),dict(Y=1.,A=7.))
        with self.assertRaises(ValueError):
            coefficients('A0',(True,True),{'Y','S1','AN'},[4.,7.])
