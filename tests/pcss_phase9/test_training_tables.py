import unittest
from scripts.pcss_phase9.training_tables import distribution, sparse, summarize


class TrainingTables(unittest.TestCase):
    def test_sparse_na(self):
        row=dict(step=1,epoch=1,clip=1.,active=[False,False],
                 observation=dict(vjps=1,ratios={},movement={}))
        items=list(sparse('SP',42,row,(1.,2.)))
        self.assertEqual({item['component'] for item in items},{'S1','AN','joint'})
        self.assertTrue(all(x['weighted'] is None and not x['active'] for x in items))
        self.assertTrue(all(not x['n'] and x['positions']==1 and x['median'] is None for x in
                            summarize(items,('component','domain'))))

    def test_joint_is_already_weighted(self):
        def part(domains,value,weight):
            y={k:1. for k in domains.split()}
            raw={k:value for k in y}
            return dict(y=y,ratio=raw,aux=raw,weighted={k:value*weight for k in y},
                        cosine={k:-.125 for k in y})
        ratios={'S1':part('backbone p3',.25,2.),'AN':part('backbone p3 proto',.5,3.),
                'joint':part('backbone p3 proto',1.7,1.)}
        row=dict(step=106,epoch=6,clip=.5,active=[True,True],
                 observation=dict(vjps=3,ratios=ratios,movement={'p3':.04}))
        values={r['component']:r for r in sparse('SP',142,row,(2.,3.)) if r['domain']=='p3'}
        self.assertEqual([values[k]['weighted'] for k in ('S1','AN','joint')],[.5,1.5,1.7])
        self.assertIsNone(values['joint']['raw_ratio'])
        self.assertEqual(values['AN']['applied_norm'],1.5)
        with self.assertRaises(ValueError):
            list(sparse('SP',142,row,(1.,3.)))

    def test_quantiles(self):
        self.assertIsNone(distribution([])['median'])
        self.assertEqual(distribution([2.])['p10'],2.)
        x=distribution([10.,0.])
        self.assertEqual((x['median'],x['maximum'],x['p10'],x['p90']),(5.,10.,1.,9.))
