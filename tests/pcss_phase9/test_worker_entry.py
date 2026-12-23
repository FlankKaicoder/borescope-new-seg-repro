import os
import unittest
from scripts.pcss_phase9.worker_entry import ROOT,socket_root
from scripts.pcss_phase9.queue import graph
from scripts.pcss_phase9.recovery import schedule,tags


class IPC(unittest.TestCase):
    def test_addresses(self):
        for node in graph()['nodes']:
            key=node+'_'+'9'*19
            root=socket_root(ROOT/'jobs'/key)
            self.assertLess(len(os.fsencode(root+'/listener-abcdefgh')),108)
        bad=ROOT/'jobs'/('formal_J0_142_025_'+'9'*19)
        self.assertEqual(len(os.fsencode(str(bad/'run/runtime/tmp/pymp-abcdefgh/listener-abcdefgh'))),108)
        with self.assertRaises(ValueError):
            socket_root(ROOT/'dispatch'/bad.name)

    def test_first_validation_replay(self):
        c=graph()['nodes']['formal_J0_142_025']
        steps=[dict(step=i,amp_skips=0,adamw_calls=1,observation=None) for i in range(1,106)]
        bills=[dict(kind='formal',tag=r['step']) for r in steps]
        bills.append(dict(kind='val',tag=tags(0,25)[0]))
        r=schedule(c,0,steps,bills)
        self.assertEqual(r['reserve'],dict(formal=420,val=19,replay=105,repair_val=1))
        self.assertEqual(r['prefix'],0)
        self.assertEqual(r['repeat_val'],['005_MASTER_STANDARD'])
