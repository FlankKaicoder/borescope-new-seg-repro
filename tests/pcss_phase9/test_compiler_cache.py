from pathlib import Path
import tempfile
import unittest
from scripts.pcss_phase9.policy import sha256
from scripts.pcss_phase9.rotation import HEADER,HEADER_SHA,PCH,candidates,check_header


class TemporaryHeaders(unittest.TestCase):
    def test_closed_claim_filter(self):
        index={HEADER:[HEADER_SHA,44],PCH:['abc',100],PCH+'.part':['abc',100],
               'run/runtime/tmp/shared.gch':['abc',100],'run/steps.jsonl':['abc',5]}
        for stage in ('smoke','cold','calibrate','formal','disabled','legacy','history'):
            for arm in ('J0','S0','S1','P0','A0','SP'):
                claim=dict(id='job',stage=stage,task=arm+'_42',arm=arm,end=25)
                allow=stage in ('smoke','cold','calibrate','formal') and arm in ('P0','A0','SP')
                self.assertEqual(candidates([(claim,index)],True),{'job':{PCH:index[PCH]}} if allow else {})
                for bad in ({HEADER:['other',44]},{PCH:['a',0]},{PCH:['a',2**31]}):
                    self.assertFalse(candidates([(claim,{**index,**bad})],True))

    def test_header_and_binary(self):
        claim=dict(id='job',stage='formal',task='A0_42',arm='A0',end=100)
        with tempfile.TemporaryDirectory() as root:
            d=Path(root).resolve()
            header=d/HEADER
            blob=d/PCH
            header.parent.mkdir(parents=True)
            header.write_bytes(b'#include <torch/csrc/inductor/cpp_prefix.h>\n')
            blob.write_bytes(b'gpch+014')
            pins={HEADER:[sha256(header),44],PCH:[sha256(blob),8]}
            check_header(d,claim,pins)
            blob.write_bytes(b'not gch!')
            with self.assertRaises(ValueError):
                check_header(d,claim,pins)
            blob.write_bytes(b'gpch+014')
            header.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                check_header(d,claim,pins)
