"""Synthetic endpoint tests. No experimental observations enter these cases."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
from scripts.pcss_phase9 import study_index as ix


class Endpoints(TestCase):
    def test_permission_required_before_data(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(ix,'private',return_value=Path(temp)), \
                patch.object(ix,'read') as read:
            with self.assertRaisesRegex(ValueError,'130 nodes'):
                ix.CompletedStudy()
            read.assert_not_called()

    def test_history_roster_without_scores(self):
        p=ix.HISTORY/'val_overall_by_epoch.csv'
        self.assertEqual(ix.sha256(p),ix.LEGACY_PIN)
        rows=[(int(r['seed']),int(r['epoch']),r['role'],r['mode']) for r in ix.read_csv(p) if r['arm']=='j0']
        self.assertEqual(len(rows),320)
        self.assertEqual(set(rows),{(s,e,r,m) for s in ix.SEEDS for e in ix.EPOCHS
                                    for r in ix.PLAN['val']['roles'] for m in ix.PLAN['val']['modes']})

    def test_joint_unrounded_tie_and_missing(self):
        rows={k:(.1,.2) for k in ix.EPOCHS}
        rows.update({10:(.5,.25),15:(.25,.5),20:(.01,.70)})
        self.assertEqual(ix.joint_best(rows),15)
        rows[10]=(.5,.250000000000001)
        self.assertEqual(ix.joint_best(rows),10)
        rows.pop(200)
        with self.assertRaises(ValueError):
            ix.joint_best(rows)

    def test_interaction_and_seed_pairing(self):
        data={(m,s):0. for m in ix.METHODS for s in ix.SEEDS}
        data.update({('J0',42):10.,('S1',42):7.,('P0',42):12.,('SP',42):11.,('legacy',142):2.})
        v=ix.paired_effects(data)
        self.assertEqual((v['K0',142],v['K0',42]),(-2.,10.))
        self.assertEqual((v['K6',42],v['K8',42],v['K9',42],v['K10',42]),(4.,-1.,1.,2.))
        self.assertEqual(len(v),22)

    def test_tier_and_candidate_boundaries(self):
        self.assertEqual(ix.grade('K0',[.25,.75],0,0,0),'B')
        self.assertEqual(ix.grade('K0',[.25,.75],0,.1,0),'A')
        self.assertEqual(ix.grade('K2',[.25,.75],-1,-1,-1),'较强重复正向信号')
        self.assertEqual(ix.grade('K2',[-.1,1.2],0,0,0),'有限正向信号')
        self.assertEqual(ix.grade('K2',[-.5,.5],0,0,0),'未获得主指标支持')
        v=dict.fromkeys(ix.MATRIX['arms'],59.5)
        v.update(J0=60.,SP=59.501)
        self.assertEqual(ix.candidates(v),('J0','SP'))
