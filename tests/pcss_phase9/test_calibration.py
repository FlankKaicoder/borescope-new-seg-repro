import copy
import unittest
from scripts.pcss_phase9.calibration import select,decide,projections,ROUTES,CAL


def make():
    choices={}
    rows=[]
    for s in CAL['seeds']:
        for e in CAL['states']:
            batch=[dict(u=e*21+i,S0=i,S1=0 if i==1 else i,roi=0 if i==2 else i,valid=2*i,
                        relations=i*i,slots=i,coverage=[i%7]) for i in range(1,22)]
            c=choices[s,e]=select(batch,e)
            d={'backbone':1.,'p3':1.,'proto':1.}
            for u in c['selected']:
                rows.append(dict(seed=s,epoch=e,u=u,ratio={k:d.copy() for k in ('S0','S1','A','AN')},
                    gram={k:{z:[1.,1.,1.] for z in d} for k in ('SP','A0')},
                    updates=[{k:{'D':d.copy()} for k in ROUTES} for _ in (0,1)]))
    return choices,rows


class Calibration(unittest.TestCase):
    def test_caps(self):
        c,r=make()
        self.assertEqual(decide(c,r)['weights'],[.125,.125])
        self.assertNotIn(1,c[42,0]['intersection'])
        self.assertNotIn(2,c[42,0]['intersection'])
        pressure=next(a for a in r if a['u']==21 and a['seed']==42)
        pressure['ratio']['S0']['p3']=8
        x=decide(c,r)
        self.assertEqual(x['S']['cap'],.75/8)
        self.assertEqual(x['S']['Q']['u'],21)
        self.assertEqual(x['S']['R']['value'],1.)

    def test_missing(self):
        c,r=make()
        with self.assertRaises(ValueError):
            decide(c,r[:-1])
        for a in r:
            if a['epoch'] in (0,5):
                a['updates'][0]['J0']['D']['p3']=1e-12
        with self.assertRaises(ValueError):
            projections(c,r,0)
        c,r=make()
        for a in r:
            if a['u'] in c[42,0]['P']['regular'][:2]:
                a['updates'][0]['S1']['D']['proto']=0
        with self.assertRaises(ValueError):
            projections(c,r,0)

    def test_conditional(self):
        c,r=make()
        for a in r:
            a['updates'][0]['S1']['D']['p3']=2
            a['updates'][1]['S1']['D']['p3']=1.1
        self.assertEqual(projections(c,r,0)['status'],'HALVE_ONCE')
        self.assertEqual(projections(c,r,1)['status'],'PASS')
        for a in r:
            a['updates'][1]['S1']['D']['p3']=2
        self.assertEqual(projections(c,r,1)['status'],'HOLD')
