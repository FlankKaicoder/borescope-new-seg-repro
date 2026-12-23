import copy
import unittest
import torch
from types import SimpleNamespace
from scripts.pcss_phase9.state import DualEMA,check_grad,clocks,group,families
from scripts.pcss_phase9.policy import check,PLAN,LIMITS,PIN,read,seal,private,require,OUT,GIB
from scripts.pcss_phase9.resources import admit,forecast,gaps,bind


class Native:
    def __init__(self,m):
        self.ema=copy.deepcopy(m)
        self.updates=0

    @torch.no_grad()
    def update(self,m):
        self.updates+=1
        for x,y in zip(self.ema.parameters(),m.parameters(),strict=True):
            x.lerp_(y,.5)


class Core(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(check(),read(OUT/'PROTOCOL.json'))
        self.assertEqual(families('P0'),(False,True))
        self.assertEqual(families('A0'),(True,True))
        self.assertEqual(families('S0'),(True,False))

    def test_budget(self):
        s=dict(root=[10352160768,200000,65,3],data=[1519751168,200000,66,4],
               shm=[15*GIB,200000,155,1],gpu=[11912,12288,0],available=29*GIB,limit=30*GIB,
               boot='session',host='server',container='runtime')
        self.assertTrue(admit(s,forecast()))
        self.assertGreater(gaps(s,forecast(41,80))['root'],0)
        with self.assertRaises(ValueError):
            admit(s,forecast(41,80))
        with self.assertRaises(ValueError):
            bind(dict(s,root=[10352160768,200000,74,3]),s)
        with self.assertRaises(ValueError):
            admit(dict(s,available=19*GIB),forecast())

    def test_two_heads(self):
        # Reserve the exact physical CPU steps before invoking a real AdamW optimizer.
        import time
        folder=private()/'ledger/cpu'
        attempts=sum(read(p)['reserved'] for p in folder.glob('*.json'))
        require(attempts+6<=80,'CPU test budget')
        journal=folder/f'{time.time_ns()}.json'
        seal(journal,dict(protocol=PIN,reserved=6))
        m=torch.nn.Module()
        m.model=torch.nn.Linear(3,2)
        m.model.dfl=torch.nn.Linear(2,1,bias=False).requires_grad_(False)
        m.region_projection=torch.nn.Linear(2,3)
        m.pcss_decoder=torch.nn.Linear(2,5)
        opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.2)
        a=SimpleNamespace(model=m,optimizer=opt,ema=DualEMA(Native(m)))
        def copy_head(i):
            vals=[]
            for k,p in m.named_parameters():
                if group(k)==i:
                    vals.extend([p.detach().clone(),a.ema.ema.state_dict()[k].clone()])
                    vals.extend([v.clone() for v in opt.state.get(p,{}).values()])
            return vals
        for step,flags in enumerate([(0,0),(1,0),(0,1),(1,1),(0,0),(0,1)],1):
            active=tuple(map(bool,flags))
            old=[copy_head(i) for i in (0,1)]
            x=m.model(torch.ones(2,3))
            loss=x.sum()
            for on,head in zip(active,(m.region_projection,m.pcss_decoder),strict=True):
                if on:
                    loss=loss+head(x).sum()
            loss.backward()
            check_grad(m,active)
            if step==1:
                m.region_projection.weight.grad=torch.zeros_like(m.region_projection.weight)
                with self.assertRaises(ValueError):
                    check_grad(m,active)
                m.region_projection.weight.grad=None
            opt.step()
            opt.zero_grad(set_to_none=True)
            a.ema.update(m,active)
            if step==4:
                saved=copy.deepcopy(a.ema.state_dict())
                a.ema=DualEMA(Native(m))
                a.ema.load_state_dict(saved)
                state=copy.deepcopy(opt.state_dict())
                opt=torch.optim.AdamW(m.parameters())
                opt.load_state_dict(state)
                a.optimizer=opt
            clocks(a,step)
            for i in (0,1):
                if not active[i]:
                    self.assertTrue(all(torch.equal(b,c) for b,c in zip(old[i],copy_head(i),strict=True)))
        self.assertEqual(a.ema.counts,[2,3])
        seal(journal.with_suffix('.done'),dict(adamw=6,pass_all=True))

if __name__=='__main__':
    unittest.main()
