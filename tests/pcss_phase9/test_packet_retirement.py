import unittest
from scripts.pcss_phase9.packet_retirement import gap,GIB,generation
from scripts.pcss_phase9.smoke_audit import detail,check_bounds


class Retention(unittest.TestCase):
    def test_separate_resources(self):
        sample=dict(shm=[8*GIB],available=21*GIB)
        self.assertEqual(gap(sample,'formal'),0)
        self.assertEqual(gap({**sample,'available':20*GIB-37},'cold'),37)
        self.assertEqual(gap(dict(shm=[5*GIB],available=20*GIB-37),'smoke'),GIB)
        with self.assertRaises(ValueError):
            gap(sample,'calibrate')

    def test_protect_failure_and_unknown_leases(self):
        for n in ('smoke_S0_42','smoke_S1_42','smoke_S0_142','smoke_P0_42','smoke_A0_42','smoke_SP_42','smoke_P0_142','smoke_A0_142'):
            _,e,last,lo,hi=generation(n)
            self.assertEqual(hi-lo,20)
            self.assertNotIn(last-21*e,range(lo,hi))
        self.assertEqual(generation('smoke_P0_142'),('c2',0,0,1,21))
        self.assertEqual(generation('smoke_SP_42'),('c2',3,63,1,21))
        for n in ('formal_SP_42_025','smoke_SP_142','calibrate','unknown'):
            with self.assertRaises(ValueError):
                generation(n)

    def test_numerical_ruling(self):
        x,=detail('S0_42',105,{'backbone':.14},{'backbone':.1+1e-7},True)
        self.assertAlmostEqual(x['relative_percent'],1.4)
        self.assertTrue(x['exceeded'])
        p={'ratios':{'S0':{'y':{'backbone':2.},'aux':{'backbone':1.}}},
           'reconstruction':{'limit':{'backbone':.05+1e-7}}}
        self.assertEqual(check_bounds({'observation':p},[3.,5.]),1)
        with self.assertRaises(ValueError):
            check_bounds({'observation':p},[4.,5.])
