import unittest
import numpy as np
import torch
from types import SimpleNamespace
from scripts.pcss_phase9.evaluate import observe_ap
from scripts.pcss_phase9.gradients import combine,reconstruct,ratios,norms
from scripts.pcss_phase9.virtual import coefficients
from scripts.pcss_phase9.methods import total


class Evidence(unittest.TestCase):
    def test_exact_order(self):
        scores=np.array([.25,.99,.25,.25],np.float32)
        class Custom:
            def argsort(self,x):
                return np.array([1,3,0,2])
        lib=SimpleNamespace(np=Custom())
        def rank(tp,conf):
            order=lib.np.argsort(-conf)
            return None,None,None,None,None,order,np.arange(7)
        lib.ap_per_class=rank
        receipts=[]
        got=observe_ap(lib,receipts)(None,scores)
        self.assertTrue(np.array_equal(got[5],receipts[0][1]))
        self.assertFalse(np.array_equal(receipts[0][1],np.argsort(-scores,kind='stable')))

    def test_domain_error(self):
        a,b='model.0.v','model.16.a'
        y={a:torch.tensor([2.,0.]),b:torch.tensor([3.,0.])}
        z={a:torch.tensor([-1.,0.]),b:torch.tensor([6.,0.]),'region_projection.v':torch.tensor([3.])}
        vectors={'Y':y,'S1':z}
        coeff=coefficients('S1',[.5,.2])
        joint=combine(vectors,coeff)
        joint[a][1]=.02
        self.assertIn('projection',reconstruct(joint,vectors,coeff)['error'])
        joint[a][1]=.026
        with self.assertRaises(ValueError):
            reconstruct(joint,vectors,coeff)
        self.assertEqual(ratios(y,z,['backbone','p3'])['cosine']['backbone'],-1)
        self.assertNotIn('projection',ratios(y,z,['p3'])['ratio'])

    def test_unramped(self):
        parts={'Y':torch.tensor(2.),'S1':torch.tensor(3.),'AN':torch.tensor(4.)}
        self.assertEqual(float(total(parts,[.5,.125])),4.)
        self.assertEqual(coefficients('A0',[.5,.125]),{'Y':1.,'S1':.5,'A':.125})
        self.assertEqual(coefficients('P0',[.5,.125]),{'Y':1.,'AN':.125})
        self.assertEqual(coefficients('J0',[.5,.125]),{'Y':1.})
