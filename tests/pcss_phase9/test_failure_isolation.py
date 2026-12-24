import math
import unittest
import numpy as np
from scripts.pcss_phase9.failure_isolation import failure_shape, stored_sum_error


class FailureIsolation(unittest.TestCase):
    def test_separate_fp32_multiply_and_add(self):
        x=np.array([1.,3.],dtype=np.float32)
        y=np.array([1.,-1.],dtype=np.float32)
        # Halfway addition rounds to the even significand for both entries.
        self.assertEqual(stored_sum_error([(1.,x),(2.**-24,y)]),2.*2.**-48)
        self.assertEqual(stored_sum_error([(1.,x),(2.,y)]),0.)
        with self.assertRaises(ValueError):
            stored_sum_error([(1.,x.astype(np.float64))])
        with self.assertRaises(ValueError):
            stored_sum_error([(1.,np.array([np.inf],dtype=np.float32))])

    def test_p3_is_nested_in_neck(self):
        e=dict(backbone=3.,neck=4.,p3=4.,other=0.,proto=0.,native=5.,projection=.001)
        g=dict(error=e,limit={k:1.0000001 for k in e},failed=['backbone','native','neck','p3'])
        v=failure_shape(g)
        self.assertTrue(math.isclose(v['native_error_squared_percent']['backbone'],36.))
        self.assertTrue(math.isclose(v['p3_of_native_error_squared_percent'],64.))
        self.assertTrue(math.isclose(v['head_error_percent']['projection'],.001))
        with self.assertRaises(ValueError):
            failure_shape({**g,'error':dict(e,p3=5.)})
        with self.assertRaises(ValueError):
            failure_shape({**g,'error':dict(e,native=6.)})
        with self.assertRaises(ValueError):
            failure_shape({**g,'failed':[]})
