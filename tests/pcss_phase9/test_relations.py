import unittest
from types import SimpleNamespace
import numpy as np
import torch
from scripts.pcss_phase9.methods import relation,contrast


class Relation(unittest.TestCase):
    def check(self,c,g):
        z=torch.nn.functional.normalize(torch.arange(1,4*len(c)+1,dtype=torch.float32).view(-1,4))
        r=SimpleNamespace(cells=np.ones(len(c)),classes=np.array(c),groups=np.array(g))
        for mode in ('ordinary','custom'):
            links=relation(r,mode)
            got=contrast(z,mode,links)
            independent={}
            for i,l in enumerate(c):
                use=[j for j in range(len(c)) if j!=i and (mode=='ordinary' or g[j]!=g[i])]
                pos=[j for j in use if c[j]==l]
                if not pos or (mode=='custom' and len(pos)==len(use)):
                    continue
                logits=(z.double()@z[i].double())/.10
                value=torch.logsumexp(logits[use],0)-logits[pos].mean()
                independent.setdefault(l,[]).append(float(value))
            if not independent:
                self.assertIsNone(got)
            else:
                want=np.mean([np.mean(x) for x in independent.values()]) if mode=='custom' else np.mean(sum(independent.values(),[]))
                self.assertLess(abs(float(got)-want),3e-6)
                self.assertEqual(links[-1]['anchors'],sum(map(len,independent.values())))

    def test_relations(self):
        for c,g in [([0,1],[1,2]),([1,1],[1,1]),([1,1,1],[1,2,3]),
                    ([1,1,2,2,2,0],[1,1,3,4,4,1]),([0,0,1,1,1,1,2],[1,2,3,3,4,5,1])]:
            self.check(c,g)
