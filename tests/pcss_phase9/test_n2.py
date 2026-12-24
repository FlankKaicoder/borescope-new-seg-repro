import unittest
from types import SimpleNamespace
import torch
from scripts.pcss_phase9.numeric_gate import certify,validate,scalar,support
from scripts.pcss_phase9.dual_vjp import coefficients,independent
from scripts.pcss_phase9.qualification import qualified,compatible,N2
from scripts.pcss_phase9.queue import physical_counts
from scripts.pcss_phase9.recovery import schedule,tags


class Gate(unittest.TestCase):
    def setUp(self):
        self.params={}
        for n in ['model.0.w','model.11.w','model.16.w','model.23.proto.cv2.w','model.23.w',
                  *['region_projection.'+str(i) for i in range(4)],*['pcss_decoder.'+str(i) for i in range(4)],
                  *['model.1.p'+str(i) for i in range(285)]]:
            self.params[n]=torch.tensor([1.],requires_grad=True)
        self.adapter=SimpleNamespace(model=SimpleNamespace(named_parameters=self.params.items,parameters=self.params.values))
        y=sum(x for n,x in self.params.items() if n.startswith('model.')).sum()
        p=self.params['model.16.w']
        dec=self.params['model.23.proto.cv2.w']
        s=sum(x for n,x in self.params.items() if n.startswith('region_'))
        a=sum(x for n,x in self.params.items() if n.startswith('pcss_'))
        self.parts={'Y':y,'S1':(p*s).sum(),'AN':((p+dec)*a).sum()}
        self.co=coefficients('SP',(True,True),self.parts,N2['lambda'])
        self.actual={}
        self.vectors={}
        for k,v in self.parts.items():
            gs=torch.autograd.grad(v,tuple(self.params.values()),retain_graph=True,allow_unused=True)
            self.vectors[k]={n:x for n,x in zip(self.params,gs) if x is not None}
        self.other=independent(self.adapter,self.parts,self.co,8.,None)
        self.value=sum(v*self.co[k] for k,v in self.parts.items())
        (self.value*8.).backward(retain_graph=True)
        self.actual={n:p.grad/8. for n,p in self.params.items()}

    def certified(self):
        return certify(self.actual,self.vectors,self.co,self.other)

    def test_good_and_telemetry(self):
        support(self.params,self.vectors,self.co)
        scalar(self.parts,self.co,self.value)
        good=self.certified()
        self.assertTrue(good['reconstruction']['legacy_passed'])
        # Simulate separate reverse rounding while the actual weighted derivative is intact.
        self.vectors['S1']['model.16.w']+=.30
        x=self.certified()
        self.assertIn('p3',x['reconstruction']['legacy_failed'])
        validate(dict(x,vjps=3),[True,True],'SP',N2['lambda'])
        x['independent']['error']['p3']=1.
        with self.assertRaises(ValueError):
            validate(dict(x,vjps=3),[True,True],'SP',N2['lambda'])

    def test_wrong_loss_and_scale(self):
        with self.assertRaises(ValueError):
            scalar(self.parts,self.co,self.value+self.parts['S1'])
        self.actual={k:v*2 for k,v in self.actual.items()}
        with self.assertRaises(ValueError):
            self.certified()

    def test_wrong_weight(self):
        for p in self.params.values():
            p.grad=None
        self.other=independent(self.adapter,self.parts,dict(self.co,AN=self.co['S1']),8.,None)
        with self.assertRaises(ValueError):
            self.certified()

    def test_missing_leaf_and_head(self):
        del self.actual['region_projection.0']
        with self.assertRaises(ValueError):
            self.certified()
        del self.vectors['AN']['model.23.proto.cv2.w']
        with self.assertRaises(ValueError):
            support(self.params,self.vectors,self.co)
        with self.assertRaises(ValueError):
            coefficients('A0',(True,True),self.parts,N2['lambda'])

    def test_nonfinite_or_reversed(self):
        name='model.16.w'
        self.actual[name][0]=float('inf')
        with self.assertRaises(ValueError):
            self.certified()
        self.actual={k:-v for k,v in self.other.items()}
        self.other=self.actual
        with self.assertRaises(ValueError):
            self.certified()

    def test_mismatch_on_proto_hook(self):
        self.actual['model.23.proto.cv2.w']*=.9999
        with self.assertRaises(ValueError):
            self.certified()

    def test_scope(self):
        self.assertEqual(len(qualified()),64)
        self.assertTrue(compatible(N2['original'],N2['qualified']))
        self.assertFalse(compatible(N2['original'],'0'*64))
        x=physical_counts(dict(formal=50400,engineering=3100,diagnostics=111),dict(replay=4040,repair_val=200))
        self.assertEqual((x['physical'],x['diagnostics']),(57540,111))


class Repair(unittest.TestCase):
    def test_explicit_orphan(self):
        c=dict(start=25,end=50,stage='formal',arm='S1')
        steps=[dict(step=i,amp_skips=0,adamw_calls=1,observation=None) for i in range(526,1040)]
        charges=[dict(kind='formal',tag=r['step']) for r in steps]
        charges.extend(dict(kind='val',tag=t) for t in tags(25,45))
        charges.append(dict(kind='diagnostics',tag=1040))
        with self.assertRaises(ValueError):
            schedule(c,45,steps,charges)
        s=schedule(c,45,steps,charges,resample=True)
        self.assertEqual(s['reserve'],dict(formal=11,replay=94,val=4,diagnostics=1))
        self.assertEqual((s['prefix'],s['resample']),(420,[1040]))
        with self.assertRaises(ValueError):
            schedule(c,45,steps,charges+charges[-1:],resample=True)
        retry=dict(c,**s,repair='previous')
        repeated=[dict(kind='replay',tag=i) for i in range(946,1040)]
        self.assertEqual(schedule(retry,45,steps,repeated,resample=True)['reserve'],s['reserve'])
        charges[-1]['tag']=1041
        with self.assertRaises(ValueError):
            schedule(c,45,steps,charges,resample=True)
