"""Synthetic 200-epoch summaries. No prediction files, network calls or model calls."""
from unittest import TestCase
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from scripts.pcss_phase9 import tabulate as t
from scripts.pcss_phase9.study_index import read_csv
from scripts.pcss_phase9.policy import read


def synthetic(method,seed,epoch,role,mode):
    success=epoch in (160,200) and (seed==42 and epoch==160 or seed==142 and epoch==200)
    box,mask=(.75,.25) if success else (.1,.4)
    cls=[]
    by=[]
    for i,sup in enumerate([20,30,40,50,60,70,26]):
        row={d+'_'+k:(box if d=='box' else mask) for k in t.METRICS for d in t.DOMAINS}
        cls.append({'id':i,'class':str(i),'support':sup,**row})
        n=2 if mode=='STANDARD' else 1
        by.append({'id':i,'class':str(i),'gt':sup,'detections':n,'mask_tp':n,'mask_fp':0,'mask_fn':sup-n,
                   'box_tp':0,'box_fp':n,'box_fn':sup})
    overall={k:sum(r[k] for r in by) for k in t.POINT_KEYS}
    metrics={d+'_'+f:cls[0][d+'_'+f.replace('map','ap')] for d in t.DOMAINS
             for f in ('map50','precision','recall')}
    summary=dict(per_class=cls,fixed_counts=dict(per_class=by,overall=overall),mask_map=mask,box_map=box,**metrics)
    return SimpleNamespace(method=method,seed=seed,epoch=epoch,role=role,mode=mode,
                           state=str(epoch),receipt='test',summary=summary)


class TableFixture(TestCase):
    def test_complete_synthetic_design(self):
        with TemporaryDirectory() as temp,patch.object(t,'PUBLIC',Path(temp)):
            def old(_,s,e,r,m):
                return t.reduce_one(synthetic('legacy',s,e,r,m),sample['support'],sample['class_order'])[0]
            sample=dict(support=[20,30,40,50,60,70,26],class_order=list(map(str,range(7))))
            fake=SimpleNamespace(pin='synthetic',evaluation=synthetic)
            with patch.object(t,'design',return_value=(None,None,None,None,sample)),patch.object(t,'historical',old):
                t.tabulate(fake)
            x=read(t.PUBLIC/'METRICS.json')
            self.assertEqual(len(x['candidates']),6)
            pts=read_csv(t.PUBLIC/'endpoints.csv')
            self.assertEqual(len(pts),84)
            self.assertEqual(len(read_csv(t.PUBLIC/'paired_changes.csv')),198)
            for item in pts:
                self.assertEqual(float(item['mask_tp']),7)
                if item['span']=='best':
                    self.assertEqual(float(item['mask_ap50_95']),.25)
                    self.assertEqual(item['epochs'],'160' if item['seed']=='42' else '200')
                if item['span']=='tail6':
                    self.assertEqual(item['points'],'6')
            for row in read_csv(t.PUBLIC/'tiers.csv'):
                self.assertEqual(float(row['best_pp']),0)

    def test_zero_detections_keep_precision_undefined(self):
        row=dict(gt=3,detections=0,box_tp=0,box_fp=0,box_fn=3,mask_tp=0,mask_fp=0,mask_fn=3)
        data=t.counts(row)
        for d in t.DOMAINS:
            self.assertIsNone(data['fixed_'+d+'_precision'])
            self.assertEqual(data['fixed_'+d+'_recall'],0)
        with self.assertRaisesRegex(ValueError,'fixed counts'):
            t.counts(dict(row,mask_fn=2))

    def test_class_reductions(self):
        d=synthetic('SP',42,160,'MASTER','STANDARD').summary
        c=d['per_class']
        c[5]['mask_ap50_95']=.95
        d['mask_map']=.35
        a=t.aggregate(c,d,[x['support'] for x in c])
        self.assertEqual(a['macro6_mask_ap50_95'],.25)
        self.assertAlmostEqual(a['weighted_mask_ap50_95'],(.25*226+.95*70)/296)
        c[0]['mask_precision']=0.
        with self.assertRaisesRegex(ValueError,'class reduction'):
            t.aggregate(c,d,[x['support'] for x in c])
