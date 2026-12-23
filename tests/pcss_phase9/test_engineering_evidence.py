"""Read-only offline receipt checks, no models or solver steps."""
from unittest import TestCase
from unittest.mock import patch
from scripts.pcss_phase9 import engineering_evidence as evidence
from scripts.pcss_phase9.policy import OUT, private, read, sha256, digest, PLAN
from scripts.pcss_phase9.evaluate import EVALUATOR


class EngineeringEvidence(TestCase):
    def test_immutable_reference(self):
        pairs=[]
        for archive in read(OUT/'HISTORY.json')['archives']:
            seed=archive['seed']
            directory=private()/'history'/str(seed)
            path=directory/'reference.json'
            self.assertEqual(sha256(path),archive['reference_sha'])
            body=read(path)
            self.assertEqual(len(body['numerical']),105)
            for e in archive['targets']:
                receipt=body['val'][str(e)]
                b=receipt['binding']
                self.assertEqual(digest(receipt['evaluator']),b['evaluator_sha256'])
                self.assertEqual(b['evaluator_sha256'],EVALUATOR)
                self.assertEqual(digest(receipt['evaluation']),receipt['evaluation_sha256'])
                self.assertEqual(sha256(directory/f'E{e:03}.pt'),b['checkpoint_sha256'])
                self.assertEqual([b[k] for k in ('role','mode','epoch','step','split')],
                                 ['MASTER','STANDARD',e,21*e,'VAL'])
                pairs.append([seed,e])
        self.assertEqual(sorted(pairs),sorted(PLAN['historic_val']))

    def test_independent_comparison(self):
        row={'step':1,'loss':1.0,'seconds':45}
        observed={**row,'seconds':65}
        evidence.comparison('legacy_42',[observed],[row],('step','loss'))
        for bad in ([],[{**observed,'loss':1.00000000001}],[observed,observed]):
            with self.assertRaisesRegex(ValueError,'step correspondence'):
                evidence.comparison('legacy_42',bad,[row],('step','loss'))

    def test_unaccepted_node(self):
        with patch.object(evidence, 'verify_node') as verify:
            for order in ([],['legacy_42','legacy_42'],['NOT_IN_GRAPH']):
                with self.assertRaisesRegex(ValueError,'unique nodes'):
                    evidence.collect(order)
            verify.assert_not_called()
