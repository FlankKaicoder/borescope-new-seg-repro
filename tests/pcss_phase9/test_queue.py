import hashlib
import io
import tarfile
import unittest
import tempfile
from pathlib import Path
from scripts.pcss_phase9.archive import restore_package,read_index
from scripts.pcss_phase9.policy import LIMITS
from scripts.pcss_phase9.queue import graph,next_node,budgets
from scripts.pcss_phase9.rotation import candidates


class Queue(unittest.TestCase):
    def test_calibration_actual(self):
        from scripts.pcss_phase9.archive import validate_counts
        row=graph()['nodes']['calibrate']
        for k in (6,11):
            validate_counts(row,dict(combinations=84,virtual=84*k))
        for n,v in [(0,0),(141,846),(84,501)]:
            with self.assertRaises(ValueError):
                validate_counts(row,dict(combinations=n,virtual=v))

    def test_legacy_scope(self):
        from scripts.pcss_phase9.legacy_storage import allowlist,validate
        from collections import Counter
        identities=allowlist()
        self.assertEqual(Counter(identities.values()),dict(B2=125,B3=5))
        self.assertFalse(any('R04' in p and 'E000' in p for p in identities))
        with self.assertRaises(ValueError):
            validate(dict(identities,extra='wrong'))

    def test_paths(self):
        from scripts.pcss_phase9.policy import ROOT,TMP,PY
        for p in (ROOT,TMP,PY,ROOT/'dispatch'/'A_42'):
            self.assertTrue(p.is_absolute() and str(p).startswith('/') and str(p)==p.as_posix())

    def test_counts(self):
        g=graph()
        self.assertEqual((len(g['nodes']),g['nominal']['physical'],g['nominal']['all_val']),(130,52314,1923))
        off=[k for k in g['order'] if k.startswith('disabled_')]
        self.assertEqual(len(off),4)
        self.assertTrue(set(off)<=set(g['nodes']['calibrate']['deps']))
        self.assertEqual(next_node({},set()),'legacy_42')
        self.assertEqual(next_node({}, {'legacy_42'}),'legacy_142')
        self.assertIsNone(next_node({}, {'legacy_42','legacy_142'}))
        for key in ('formal','engineering','replay','virtual','history_val','val','repair_val','diagnostics','combinations'):
            with self.assertRaises(ValueError):
                budgets({key:LIMITS[key]},{key:1})

    def test_segments(self):
        rows=[]
        for e in (25,50,75):
            c=dict(stage='formal',task='J0_42',arm='J0',end=e,id=str(e))
            idx={f'run/checkpoints/E{i:03}.pt':[] for i in range(0 if e==25 else e-20,e+1,5)}
            idx.update({'run/steps.jsonl':[],'run/val/005_MASTER_STANDARD.npz':[]})
            rows.append((c,idx))
        for cal in (False,True):
            f={p for files in candidates(rows,cal).values() for p in files}
            self.assertFalse(any(p.endswith(('070.pt','075.pt','.jsonl')) for p in f))
            self.assertEqual('run/checkpoints/E050.pt' in f,cal)
            self.assertIn('run/checkpoints/E045.pt',f)

    def test_archive(self):
        data=b'one segment'
        sha=hashlib.sha256(data).hexdigest()
        def sample(k):
            b=io.BytesIO()
            with tarfile.open(mode='w',fileobj=b) as tar:
                h=tarfile.TarInfo(k)
                h.size=len(data)
                tar.addfile(h,io.BytesIO(data))
            return b.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp).resolve()
            idx={'run/tiny':[sha,len(data)]}
            for _ in range(2):
                restore_package(sample('run/tiny'),target,idx)
                read_index(target,idx)
            for k in ('../escape','run/wrong','/abs','C:/unc'):
                with self.assertRaises(ValueError):
                    restore_package(sample(k),target,idx)
            with self.assertRaises(ValueError):
                read_index(target,{'run/tiny':['f'*64,len(data)]})
