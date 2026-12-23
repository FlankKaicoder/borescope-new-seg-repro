import unittest
from scripts.pcss_phase9.gradient_hold import measure
from scripts.pcss_phase9.queue import graph,next_node


class GradientHold(unittest.TestCase):
    def test_scope(self):
        prefix='ValueError: domain joint L2 '
        error=dict(native=1.,backbone=2.,neck=1.,p3=1.,proto=0.)
        guard={k:1. for k in error}
        self.assertEqual(measure(prefix+repr((error,guard)))['failed'],['backbone'])
        for text in ('unrelated',prefix+repr((guard,guard)),prefix+repr(({},guard))):
            with self.assertRaises(ValueError):
                measure(text)

    def test_dependency_exclusion(self):
        rows=graph()['order']
        accepted=set(rows[:rows.index('smoke_S0_42')])
        held={'smoke_S0_42'}
        self.assertEqual(next_node(accepted,held),'smoke_S1_42')
        while node:=next_node(accepted,held):
            accepted.add(node)
        self.assertEqual(set(rows)-accepted,
                         {'smoke_S0_42','cold_S0_42'}|{f'formal_S0_42_{i:03}' for i in range(25,201,25)})
