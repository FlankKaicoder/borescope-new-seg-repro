import unittest
from scripts.pcss_phase9.queue import graph,budgets
from scripts.pcss_phase9.policy import PLAN
from scripts.pcss_phase9.recovery import schedule,tags
from collections import Counter


def interrupted(last,nval,arm='SP'):
    c=graph()['nodes'][f'formal_{arm}_42_025']
    a=[]
    b=[]
    for i in range(1,last+1):
        watch=i in PLAN['observations'] and arm!='J0'
        if watch:
            b.append(dict(kind='diagnostics',tag=i))
        b.append(dict(kind='formal',tag=i))
        a.append(dict(step=i,amp_skips=0,adamw_calls=1,observation={} if watch else None))
    b.extend(dict(kind='val',tag=t) for t in tags(0,25)[:nval])
    return c,a,b


class Recovery(unittest.TestCase):
    def test_split(self):
        for arm in ('SP','J0'):
            for last,nval,cut in [(0,0,0),(22,0,0),(104,0,0),(105,3,0),(105,4,5),
                                  (108,4,5),(211,8,10),(525,18,20)]:
                c,rows,log=interrupted(last,nval,arm)
                b=schedule(c,cut,rows,log)
                counted=budgets(dict(Counter(r['kind'] for r in log)),b['reserve'])
                self.assertEqual((counted['formal'],counted['val']),(525,20))
                self.assertEqual(counted['diagnostics'],0 if arm=='J0' else 5)
                self.assertEqual(counted['replay'],last-cut*21)
                self.assertEqual(counted['repair_val'],nval-4*cut//5)

    def test_archived_inputs(self):
        from scripts.pcss_phase9.policy import private,read,digest,TRACK,point
        from scripts.pcss_phase9.integrity import trace
        for s in ('42','142'):
            original=read(private()/f'history/{s}/reference.json')['inputs']
            mock=[]
            for row in original:
                mock.append(dict(**dict(zip(TRACK,row)),lr=point(row[0])['lr'],clip=1.,amp_skips=0,
                       adamw_calls=1,ema_updates=row[0],head_updates=[0,0],active=[False,False],
                       n_forward=False,spatial=None,contrast={},observation=None))
            self.assertEqual(trace('J0_'+s,mock)['input'],digest(original))
            mock[-1]['trace_sha256']='0'*64
            with self.assertRaises(ValueError):
                trace('J0_'+s,mock)

    def test_reject(self):
        c,rows,log=interrupted(106,4)
        with self.assertRaises(ValueError):
            schedule(c,0,rows,log)
        with self.assertRaises(ValueError):
            schedule(c,5,rows[:-1],log)
        with self.assertRaises(ValueError):
            schedule(c,5,rows,log[:-1])
        with self.assertRaises(ValueError):
            schedule(c,5,rows,log+[dict(tag=0,kind='history_val')])
        c['stage']='calibrate'
        with self.assertRaises(ValueError):
            schedule(c,5,rows,log)
