"""No optimizer, dataset or network in these checks."""
from collections import Counter
from itertools import product
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import torch
from scripts.pcss_phase9 import cases,final_archive,final_audit,figures,gallery,native_exports,server_archive,study_index
from scripts.pcss_phase9.policy import digest,seal,sha256


class Delivery(TestCase):
    def test_no_early_analysis(self):
        with TemporaryDirectory() as tmp, patch.object(study_index,'private',return_value=Path(tmp)), \
                patch.object(server_archive,'remote') as contact:
            for operation in (cases.run,final_archive.final,final_audit.recover,native_exports.publish,server_archive.collect,figures.main,gallery.main):
                with self.assertRaisesRegex(ValueError,'130 nodes'):
                    operation()
            contact.assert_not_called()

    def test_paired_examples(self):
        counts=Counter()
        for a,b,c,d in product(range(2),repeat=4):
            kind=cases.category((a,b),(c,d))
            self.assertEqual(kind,cases.category((b,a),(d,c)))
            counts[kind]+=1
        self.assertEqual(counts,dict(repeated_gain=1,repeated_loss=1,single_gain=4,single_loss=4,
                                     opposite=2,both_hit=1,both_miss=1,same_mixed=2))
        self.assertEqual(cases.category([0,1],[1,0]),'opposite')
        self.assertEqual(cases.category([0,0],[0,1]),'single_gain')

    def test_archive_mutation_detection(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            d=base/'restored'
            d.mkdir()
            f=d/'sample'
            f.write_bytes(b'original')
            idx={'sample':[sha256(f),8]}
            seal(base/'MANIFEST.json',idx)
            seal(base/'VERIFIED.json',dict(content=digest(idx),bytes=8,members=1))
            self.assertEqual(final_archive.member_group(base)[0],idx)
            f.write_bytes(b'mutation')
            with self.assertRaisesRegex(ValueError,'restored member'):
                final_archive.member_group(base)

    def test_head_removal_and_corrupt_export(self):
        state={f'model.{i}':torch.tensor([i]) for i in range(560)}
        state['model.23.dfl.conv.weight']=torch.ones(16)
        state['pcss_decoder.layer']=torch.zeros(5)
        state['region_projection.layer']=torch.ones(7)
        params=list(state)[:290]+list(state)[560:]
        mock=dict(state=state,optimizer_names=[params],model_config=dict(nc=7,scale='n'),
                  class_names=dict(enumerate('ABCDEFG')),ema=dict(state=state))
        out,count=native_exports.extract(mock,'MASTER')
        self.assertEqual((count['native'],count['decoder'],count['projection']),(306,5,7))
        self.assertEqual(len(out['state_dict']),561)
        out['state_dict']['model.0'][0]=1
        self.assertEqual(state['model.0'][0],0)
        stream=io.BytesIO()
        torch.save(out,stream)
        stream.seek(0)
        with self.assertRaisesRegex(ValueError,'inference payload'):
            native_exports.decode(stream)
