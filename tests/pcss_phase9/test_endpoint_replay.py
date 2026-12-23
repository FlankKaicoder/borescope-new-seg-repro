"""Synthetic ties and paired count checks for the offline report only."""
from unittest import TestCase
import numpy as np
from scripts.pcss_phase9 import endpoint_replay as ep


class EndpointReplay(TestCase):
    def test_saved_ties_are_authoritative(self):
        scores=np.array([.9,.9,.5])
        passed=np.zeros((3,10),bool)
        passed[0]=True
        row=dict(tp_m=passed,pred_cls=np.array([0,0,0]),target_cls=np.arange(7),
                 conf=scores,tp=passed)
        data=ep.flatten({'image':row},np.array([1,0,2]))
        ep.watch_order(data,data['order'],scores)
        actual=ep.common.ap_matrix([row],'mask',data['order'])
        other=ep.common.ap_matrix([row],'mask',np.arange(3))
        self.assertGreater(float(other[0,0]),float(actual[0,0]))
        for wrong in ([0,2,1],[1,1,2],[0,1]):
            with self.assertRaisesRegex(ValueError,'permutation'):
                ep.watch_order(data,np.array(wrong),scores)

    def test_group_eligibility(self):
        table,_,samples,valid,signature=ep.design()
        self.assertEqual(signature['bootstrap_valid'],[1740,1995])
        matrix=np.zeros((len(samples),2,9,3))
        for k in range(2):
            matrix[~valid[:,k],:,k,:]=np.nan
        ep.check_matrix(matrix,valid,0.)
        summary=ep.grouped(matrix)
        self.assertEqual(len(summary),54)
        self.assertEqual((summary[0]['valid'],summary[3]['valid']), (1740,1995))
        self.assertEqual([len(ep.strata(table)[key]) for key in ep.FOCUS],[31,26,19])
        matrix[1,0,0,0]=0. if np.isnan(matrix[1,0,0,0]) else np.nan
        with self.assertRaises(ValueError):
            ep.check_matrix(matrix,valid,0.)

    def test_fixed_same_class_and_paired_gt(self):
        gt={'a':{0:0,1:1}}
        table=(gt,{'a':0},{('a',0):'tiny',('a',1):'large'},[('a',0),('a',1)])
        iou=np.array([[.5,.4,.4],[.3,1.,.99]])
        row=dict(target_cls=np.array([0,1]),gt_ordinals=np.array([0,1]),pred_cls=np.array([0,0,1]),
                 mask_iou=iou,box_iou=iou,conf=np.array([.8,.25,.249]))
        counts=dict(gt=2,detections=2,mask_tp=1,box_tp=1,box_fp=1,mask_fp=1,box_fn=1,mask_fn=1)
        per=[dict(mask_tp=int(i==0),mask_fp=int(i==0)) for i in range(7)]
        summary=dict(fixed_counts=dict(overall=counts,per_class=per))
        hits,fp=ep.fixed({'a':row},table,summary)
        self.assertEqual(hits.tolist(),[1,0])
        self.assertEqual(fp.tolist(),[1]+[0]*6)
