import unittest
from scripts.pcss_phase9.queue import graph, budgets, next_node
from scripts.pcss_phase9.recovery import schedule, tags
from scripts.pcss_phase9.policy import ARMS, LIMITS, PLAN


class FormalBoundary(unittest.TestCase):
    def test_diagnostic_without_a_committed_update(self):
        c=graph()['nodes']['formal_S1_142_050']
        records=[]
        events=[]
        for i in range(526,1040):
            records.append(dict(step=i,amp_skips=0,adamw_calls=1,observation=None))
            events.append(dict(kind='formal',tag=i))
            if i%105==0:
                events.extend(dict(kind='val',tag=tag) for tag in tags(i//21-5,i//21))
        self.assertEqual(len(events),530)
        # Distinguish a clean interruption before U1040 from a charged, incomplete observation.
        self.assertEqual(schedule(c,45,records,events)['reserve'],
                         dict(formal=11,replay=94,val=4,diagnostics=1))
        events.append(dict(kind='diagnostics',tag=1040))
        with self.assertRaisesRegex(ValueError,'unrecoverable diagnostic'):
            schedule(c,45,records,events)

    def test_duplicate_diagnostic_not_affordable(self):
        self.assertEqual(len(PLAN['observations'])*len(ARMS[2:]),LIMITS['diagnostics'])
        self.assertEqual(budgets(dict(diagnostics=6),dict(diagnostics=104))['diagnostics'],110)
        with self.assertRaisesRegex(ValueError,'diagnostics exhausted'):
            budgets(dict(diagnostics=6),dict(diagnostics=105))

    def test_all_branches_accounted(self):
        nodes=graph()['nodes']
        accepted={n for n,c in nodes.items() if c['stage'] in ('history','legacy','disabled','calibrate')
                  or c['arm']=='J0' or (c['task']=='S1_142' and c['stage'] in ('smoke','cold'))}
        accepted.add('formal_S1_142_025')
        blocked={'smoke_'+t for t in ARMS[2:] if t!='S1_142'}
        self.assertEqual(len(accepted),33)
        self.assertEqual(next_node(accepted,blocked),'formal_S1_142_050')
        blocked.add('formal_S1_142_050')
        self.assertIsNone(next_node(accepted,blocked))
        self.assertEqual(len(nodes.keys()-accepted-blocked),87)
